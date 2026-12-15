"""Regression checks for complete panel permutations and candidate parsing."""
import json
import unittest

import torch
from PIL import Image

from experiment.full_order import FullOrderQwen, build_messages, ordering_metrics, parse_order, shuffle_panels
from experiment.RQ_4.rq4_prompting import error_profile, instruction, parse_rq4_order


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

    def test_rq4_terminal_answers(self):
        with self.assertRaises(ValueError):
            parse_rq4_order('Candidate A:\n{"order":[4,2,3,1]}', 4)
        for answer in (
            'Explanation.\n\n{"order":[4,2,3,1]}',
            '### Final Order:\n**FINAL ORDER:** {"order":[4,2,3,1]}',
            'Reasoning\n**Final Order: {"order":[4-2-3-1]}**',
            'FINAL ORDER:["order":[4,2,3,1]]',
            'Therefore, the final order is {"order":[4,2,3,1]}.',
            '### Final Order:\n```json\n{"order":["4",2,3,1]}\n```',
            'FINAL ORDER: Panel 4 → Panel 2 → Panel 3 → Panel 1',
        ):
            self.assertEqual(parse_rq4_order(answer, 4), [3, 1, 2, 0], answer)

    def test_rq4_candidates_are_not_answers(self):
        raw = ("### Evidence:\n### Relations:\n- **Candidate A:** 4 -> 2 -> 3 -> 1\n"
               "**Candidate B: [1, 2, 3, 4]**\n### Comparison:\n")
        profile = error_profile([3, 1, 2, 0], [3, 1, 2, 0], raw, True)
        for key in ("evidence_sections", "two_candidates", "selected_candidate", "has_comparison"):
            self.assertTrue(profile[key], key)
        for suffix in ("", "FINAL ORDER: [4,2,3,", "FINAL ORDER: [1,2,2,4]",
                       "FINAL ORDER: [1,2,3,4]\nFINAL ORDER: [4,3,2,1]",
                       "FINAL ORDER: [1,2,3,4] or [4,3,2,1]", "FINAL ORDER: [0,1,2,3]",
                       "FINAL ORDER: [1,2,3]", 'FINAL ORDER: {"order":[1,2,3,4]'):
            with self.assertRaises(ValueError, msg=suffix):
                parse_rq4_order(raw + suffix, 4)

    def test_balanced_layouts(self):
        from experiment.RQ_4.permutation import layouts, summarize
        rows = list(layouts("id", 42))
        self.assertEqual(len(set(map(tuple, rows))), 8)
        for column in zip(*rows):
            self.assertEqual([column.count(i) for i in range(1, 5)], [2]*4)
        copied = summarize({"id": [(row, row) for row in rows]})
        self.assertEqual(copied["permutation_consistency"], 0)
        self.assertEqual(copied["input_order_rate_valid"], 1)
        correct = summarize({"id": [([4, 1, 2, 3], row) for row in rows[:4]] + [None]*4,
                             "bad": [None]*8})
        self.assertEqual(correct["permutation_consistency"], 1)
        self.assertEqual(correct["valid_pairs"], 6)
        self.assertEqual(correct["puzzles_without_pairs"], 1)

    def test_composite_alignment(self):
        from dataclasses import make_dataclass
        from io import BytesIO
        from experiment.RQ_4.permutation import variants
        image = Image.new("RGB", (1212, 538), "#e8e8e8")
        for i in range(4):
            x = 12 + 300*i
            image.paste((i+1, 0, 0), (x, 151, x+288, 439))
            image.putpixel((x, 450), (i+1, 1, 0))
            image.putpixel((x, 135), (i+1, 2, 0))
        buf = BytesIO()
        image.save(buf, "PNG")
        Puzzle = make_dataclass("Puzzle", ["puzzle_id", "image_path", "reference_order", "panel_paths"])
        original = Puzzle("p", buf, [3, 1, 4, 2], (1, 2, 3, 4))
        for p, info in variants([original], 42):
            ids = info["display_to_original"]
            self.assertEqual(list(p.panel_paths), ids)
            self.assertEqual([ids[j-1] for j in p.reference_order], original.reference_order)
            with Image.open(p.image_path) as view:
                for j, old in enumerate(ids):
                    x = 12 + 300*j
                    self.assertEqual(view.getpixel((x, 151))[0], old)
                    self.assertEqual(view.getpixel((x, 450))[0], old)
                    self.assertEqual(view.getpixel((x, 135))[0], j+1)
