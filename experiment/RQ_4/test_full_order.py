"""Regression checks for complete panel permutations and candidate parsing."""
import json
import unittest

import torch
from PIL import Image

from experiment.full_order import FullOrderQwen, build_messages, ordering_metrics, parse_order, shuffle_panels
from experiment.RQ_4.rq4_prompting import error_profile, instruction


class FullOrderTests(unittest.TestCase):
    def test_shuffle_preserves_image_text_and_label_alignment(self):
        batch = dict(sequence_id=["abc"], panel_images=torch.arange(4)[None],
                     dialog_texts=[list("abcd")], target_order=torch.tensor([[2, 0, 1, 3]]))
        orders = set()
        for seed in range(32):
            shown = shuffle_panels(batch, seed)
            images = shown["panel_images"][0].tolist()
            orders.add(tuple(images))
            self.assertEqual(shown["dialog_texts"][0], ["abcd"[i] for i in images])
            self.assertEqual([images[i] for i in shown["target_order"][0]], [2, 0, 1, 3])
            self.assertEqual(images, shuffle_panels(batch, seed)["panel_images"][0].tolist())
        self.assertTrue(any(row[0] != 0 and row[-1] != 3 for row in orders))

    def test_full_training_answer_and_scores(self):
        solver = FullOrderQwen.__new__(FullOrderQwen)
        solver.prompt_generator = build_messages
        messages = solver._chat_messages([Image.new("RGB", (8, 8))] * 4, None, [3, 1, 2, 0])
        self.assertEqual(json.loads(messages[-1]["content"]), {"order": [4, 2, 3, 1]})
        self.assertNotIn("given opening", str(messages))
        scores = ordering_metrics([3, 1, 2, 0], [0, 1, 2, 3])
        self.assertEqual(scores["exact_match"], 0)
        self.assertEqual(scores["position_accuracy"], 0.5)
        self.assertAlmostEqual(scores["pairwise_accuracy"], 1 / 6)

    def test_final_answer_only(self):
        candidates = "Candidate A: [4,2,1,3]\nCandidate B: [4,2,3,1]\n"
        answer = candidates + 'Compare: transition\nFINAL ORDER: {"order":[4,2,3,1]}'
        prediction = parse_order(answer, 4)
        self.assertEqual(prediction, [3, 1, 2, 0])
        profile = error_profile(prediction, [3, 1, 0, 2], answer, True)
        self.assertTrue(profile["selected_candidate"])
        self.assertEqual(profile["error_type"], "local_adjacent_swap")
        self.assertIn("Candidate B", instruction("contrastive"))
        self.assertNotIn("Candidate B", instruction("evidence"))
        fence = chr(96) * 3
        self.assertEqual(parse_order(fence + 'json\n{"order":["4","2","3","1"]}\n' + fence, 4), prediction)
        for bad in (candidates, "[2,3]", "[1,2,2,4]", "[true,2,3,4]", "[0,1,2,3]"):
            with self.assertRaises(ValueError):
                parse_order(bad, 4)
