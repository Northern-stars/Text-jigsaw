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
    QwenVLPairwiseScorer,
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
        target = (3, 1, 4, 2)
        scores = {}
        for pair in PANEL_PAIRS:
            before, adjacent = relation_targets(target, pair)
            order_logits = torch.tensor([-5.0, -5.0])
            adjacency_logits = torch.tensor([-5.0, -5.0, -5.0])
            order_logits[before] = 5
            adjacency_logits[adjacent] = 5
            scores[pair] = order_logits, adjacency_logits
        predicted, score = decode_order(scores)
        self.assertEqual(predicted, list(target))
        self.assertLess(score, 0.0)
        self.assertEqual(len(enumerate_orders(3)), 6)
        constrained, _ = decode_order(scores, given_start=3)
        self.assertEqual(constrained[0], 3)

    def test_prompt_is_english_and_contains_each_ocr(self):
        panels = [Image.new("RGB", (8, 8), (index * 30, 0, 0)) for index in range(4)]
        messages = pairwise_prompt("The characters enter the station.", panels,
                                   ["dialog one", "dialog two", "dialog three || next balloon", "dialog four"], (1, 4))
        prompt = messages[1]["content"]
        self.assertIn("Which of these two panels is read first?", prompt[-1]["text"])
        self.assertIn("immediately before", prompt[-1]["text"])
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
            processor.apply_chat_template.side_effect = lambda messages, **_: str(messages)
            processor.side_effect = lambda **kwargs: {
                "input_ids": torch.ones(len(kwargs["text"]), 5, dtype=torch.long),
                "attention_mask": torch.ones(len(kwargs["text"]), 5, dtype=torch.long),
                "num_images": len(kwargs["images"]),
            }
            batch, targets = PairwiseProcessor(processor)([(puzzle, (1, 2))])
            self.assertEqual(batch["num_images"], 4)
            self.assertEqual(targets.tolist(), [[0, 0]])

    def test_qwen_hidden_state_is_pooled_at_last_unmasked_token(self):
        class FakeVL(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=3)
                self.model = FakeText()

            def get_base_model(self):
                return self

        class FakeText(nn.Module):
            def forward(self, **inputs):
                values = inputs["input_ids"].unsqueeze(-1).expand(-1, -1, 3).float()
                return SimpleNamespace(last_hidden_state=values)

        model = QwenVLPairwiseScorer(FakeVL(), 3)
        pooled = []
        model.order_head[0].register_forward_pre_hook(lambda _module, args: pooled.append(args[0].detach().clone()))
        order, adjacency = model(
            input_ids=torch.tensor([[1, 2, 0], [3, 4, 5]]),
            attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
        )
        self.assertEqual(pooled[0].tolist(), [[2, 2, 2], [5, 5, 5]])
        self.assertEqual(order.shape, (2, 2))
        self.assertEqual(adjacency.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()

