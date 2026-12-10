import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from Solver.train_qwen_vl_chapter_context import PuzzleCollator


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
