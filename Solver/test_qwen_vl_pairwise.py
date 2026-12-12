"""Offline tests for pairwise Qwen-VL ordering and exact search."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from PIL import Image
from torch import nn

from Solver.agent.qwen_vl_pairwise_solver import (
    PANEL_PAIRS,
    PairwiseProcessor,
    PairwisePuzzle,
    ANSWERS,
    answer_index,
    next_token_logits,
    score_pair_batch,
    decode_order,
    enumerate_orders,
    pairwise_prompt,
    relation_targets,
)


class PairwiseOrderingTests(unittest.TestCase):
    def test_relation_targets_cover_precedence_and_directional_adjacency(self):
        order = [3, 1, 4, 2]
        self.assertEqual(relation_targets(order, (1, 2)), (0, 2))
        self.assertEqual(relation_targets(order, (1, 3)), (1, 1))
        self.assertEqual(relation_targets(order, (3, 4)), (0, 2))
        self.assertEqual(relation_targets(order, (1, 4)), (0, 0))

    def test_decoder_finds_order_that_maximizes_all_pair_scores(self):
        for target in enumerate_orders():
            scores = {}
            for pair in PANEL_PAIRS:
                values = torch.full((4,), -5.0)
                values[answer_index(target, pair)] = 5.0
                scores[pair] = values
            predicted, score = decode_order(scores)
            self.assertEqual(predicted, list(target))
            self.assertLess(score, 0.0)
            constrained, _ = decode_order(scores, given_start=3)
            self.assertEqual(constrained[0], 3)
        self.assertEqual(len(enumerate_orders(3)), 6)

    def test_prompt_is_english_and_contains_each_ocr(self):
        panels = [Image.new("RGB", (8, 8), (index * 30, 0, 0)) for index in range(4)]
        messages = pairwise_prompt("The characters enter the station.", panels,
                                   ["dialog one", "dialog two", "dialog three || next balloon", "dialog four"], (1, 4))
        prompt = messages[1]["content"]
        self.assertIn("exactly one letter", prompt[-1]["text"])
        self.assertEqual([b["text"].strip() for b in prompt if "target" in b.get("text", "")],
                         ["Panel 1 (target X)", "Panel 4 (target Y)"])
        self.assertIn("immediately precedes", prompt[-1]["text"])
        self.assertIn("OCR for Panel 3 (Manga reading order)\ndialog three\nnext balloon", "\n".join(
            block.get("text", "") for block in prompt
        ))
        self.assertEqual(sum(block["type"] == "image" for block in prompt), 4)

    def test_processor_creates_aligned_examples_and_images(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(4):
                path = Path(directory) / f"panel_{index}.png"
                Image.new("RGB", (8, 8), (index * 30, 0, 0)).save(path)
                paths.append(path)
            puzzle = PairwisePuzzle("p1", "Chapter.", (1, 2, 3, 4), tuple(paths), ("a", "b", "c", "d"))
            processor = Mock()
            processor.tokenizer.encode.side_effect = lambda text, **_: [ord(text)]
            processor.apply_chat_template.side_effect = lambda messages, **_: str(messages)
            processor.side_effect = lambda **kwargs: {
                "input_ids": torch.ones(len(kwargs["text"]), 5, dtype=torch.long),
                "attention_mask": torch.ones(len(kwargs["text"]), 5, dtype=torch.long),
                "num_images": len(kwargs["images"]),
            }
            examples = [(puzzle, pair) for pair in PANEL_PAIRS]
            batch, targets = PairwiseProcessor(processor)(examples)
            self.assertEqual(processor.tokenizer.padding_side, "left")
            self.assertEqual(batch["num_images"], 24)
            self.assertEqual(targets.tolist(), list(map(ord, "ACCACA")))
            reverse = (4, 3, 2, 1)
            self.assertEqual([ANSWERS[answer_index(reverse, pair)] for pair in PANEL_PAIRS],
                             list("BDDBDB"))

    def test_training_uses_vocab_and_inference_reads_same_four_tokens(self):
        class FakeLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(10))

            def forward(self, input_ids, use_cache, logits_to_keep):
                assert logits_to_keep == 1 and not use_cache
                return SimpleNamespace(logits=self.weight.expand(len(input_ids), 1, -1))

        model = FakeLM()
        batch = {"input_ids": torch.tensor([[0, 2, 3], [4, 5, 6]])}
        logits = next_token_logits(model, batch, dtype=torch.float32)
        torch.nn.functional.cross_entropy(logits, torch.tensor([7, 7])).backward()
        self.assertLess(model.weight.grad[7], 0)
        self.assertGreater(model.weight.grad[9], 0)  # even vocabulary outside A/B/C/D participates
        with torch.no_grad():
            model.weight[7] = 3
        collator = Mock(answer_ids=[2, 7, 4, 1])
        collator.encode.return_value.to.return_value = batch
        scores = score_pair_batch(model, collator, [None, None], dtype=torch.float32)
        self.assertEqual(scores.argmax(dim=-1).tolist(), [1, 1])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA autocast")
    def test_cuda_forward_handles_fp32_hidden_states_and_low_precision_lm_head(self):
        class MixedDtypeLM(nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.embedding = nn.Embedding(8, 4, device="cuda", dtype=torch.float32)
                self.lm_head = nn.Linear(4, 8, device="cuda", dtype=dtype).requires_grad_(False)

            def forward(self, input_ids, use_cache, logits_to_keep):
                hidden = self.embedding(input_ids[:, -logits_to_keep:])
                return SimpleNamespace(logits=self.lm_head(hidden))

        dtypes = [torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        batch = {"input_ids": torch.tensor([[1, 2], [3, 4]], device="cuda")}
        targets = torch.tensor([3, 1], device="cuda")
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                model = MixedDtypeLM(dtype)
                with self.assertRaisesRegex(RuntimeError, "same dtype|expected scalar type"):
                    model(**batch, use_cache=False, logits_to_keep=1)

                logits = next_token_logits(model, batch, dtype=dtype)
                self.assertEqual(logits.dtype, torch.float32)
                torch.nn.functional.cross_entropy(logits, targets).backward()
                gradient = model.embedding.weight.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0)

                collator = Mock(answer_ids=[2, 3, 4, 5])
                collator.encode.return_value.to.return_value = batch
                scores = score_pair_batch(model, collator, [None, None], dtype=dtype)
                torch.testing.assert_close(scores, logits.detach().cpu()[:, collator.answer_ids])


if __name__ == "__main__":
    unittest.main()
