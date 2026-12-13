import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from PIL import Image

from Solver.train_qwen_vl_chapter_context import Puzzle, PuzzleCollator, sinkhorn_log_assignment


class PuzzleCollatorTest(unittest.TestCase):
    def test_completion_keeps_multimodal_token_types_aligned(self):
        tokenizer = Mock(pad_token_id=0, eos_token_id=9, return_value={"input_ids": [[6, 7], [6, 8]]})
        processor = Mock(tokenizer=tokenizer)
        collator = PuzzleCollator(processor, "Order the panels.")
        puzzles = [SimpleNamespace(reference_order=[2, 1, 3, 4]), SimpleNamespace(reference_order=[1, 2, 4, 3])]
        for with_token_types in (True, False):
            with self.subTest(with_token_types=with_token_types):
                prompt = {
                    "input_ids": torch.tensor([[1, 4, 4, 2], [1, 4, 2, 0]]),
                    "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
                    "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 1]]),
                }
                if with_token_types:
                    prompt["mm_token_type_ids"] = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0]])
                collator.encode_prompt = Mock(return_value=prompt.copy())
                batch = collator(puzzles)
                self.assertEqual(batch["input_ids"].tolist(), [[1, 4, 4, 2, 6, 7, 9], [1, 4, 2, 6, 8, 9, 0]])
                self.assertEqual(batch["labels"].tolist(), [[-100, -100, -100, -100, 6, 7, 9],
                                                           [-100, -100, -100, 6, 8, 9, -100]])
                self.assertIs(batch["image_grid_thw"], prompt["image_grid_thw"])
                self.assertEqual(batch["attention_mask"].tolist(), [[1] * 7, [1] * 6 + [0]])
                if with_token_types:
                    token_types = batch["mm_token_type_ids"]
                    self.assertEqual(token_types.shape, batch["attention_mask"].shape)
                    self.assertEqual(token_types.tolist(), [[0, 1, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]])
                else:
                    self.assertNotIn("mm_token_type_ids", batch)

    def test_five_image_prompt_and_sinkhorn_targets_follow_display_order(self):
        tokenizer = Mock(pad_token_id=0, eos_token_id=9, return_value={"input_ids": [[6, 7], [6, 8]]})
        processor = Mock(tokenizer=tokenizer, image_token_id=4)
        collator = PuzzleCollator(processor, "Order the panels.", panel_crops=True, sinkhorn=True)
        content = processor.apply_chat_template.call_args.args[0][0]["content"]
        self.assertEqual([block["type"] for block in content],
                         ["image", "text", "image", "text", "image", "text", "image", "text", "image", "text"])
        self.assertEqual([block["text"].split()[1] for block in content[1:-1:2]], list("1234"))
        ids = [
            [4, 4, 1, 4, 1, 4, 4, 1, 4, 1, 4, 1],
            [4, 1, 4, 4, 1, 4, 1, 4, 1, 4, 0, 0],
        ]
        processor.return_value = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(ids).ne(0)}
        with TemporaryDirectory() as temp:
            paths = tuple(Path(temp) / f"{index}.png" for index in range(10))
            for index, path in enumerate(paths):
                Image.new("RGB", (4, 4), (index, 0, 0)).save(path)
            puzzles = [Puzzle("one", paths[0], [4, 1, 3, 2], paths[1:5]),
                       Puzzle("two", paths[5], [1, 2, 3, 4], paths[6:])]
            batch = collator(puzzles)
        encoded = processor.call_args.kwargs
        self.assertEqual(len(encoded["text"]), 2)
        self.assertEqual([image.getpixel((0, 0))[0] for image in encoded["images"]], list(range(10)))
        self.assertEqual(batch["panel_positions"].tolist(), [[1, 3, 2, 0], [0, 1, 2, 3]])
        self.assertEqual(batch["panel_token_mask"].nonzero().tolist(), [
            [0, 0, 3], [0, 1, 5], [0, 1, 6], [0, 2, 8], [0, 3, 10],
            [1, 0, 2], [1, 0, 3], [1, 1, 5], [1, 2, 7], [1, 3, 9],
        ])

    def test_sinkhorn_preserves_a_permutation_and_backpropagates(self):
        positions = torch.tensor([1, 3, 2, 0])
        scores = (torch.nn.functional.one_hot(positions).float() * 2 - 1).requires_grad_()
        log_assignment = sinkhorn_log_assignment(scores.unsqueeze(0))
        assignment = log_assignment.exp().squeeze(0)
        torch.testing.assert_close(assignment.sum(0), torch.ones(4))
        torch.testing.assert_close(assignment.sum(1), torch.ones(4))
        self.assertTrue(torch.equal(assignment.argmax(1), positions))
        loss = -log_assignment[0, torch.arange(4), positions].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(scores.grad.abs().sum().item(), 0)
