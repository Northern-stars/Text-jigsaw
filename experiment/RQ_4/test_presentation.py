import csv
from pathlib import Path
import random
import unittest
from unittest.mock import Mock

from PIL import Image

from Solver.data.four_panel_puzzles import load_puzzles
from Solver.train_qwen_vl_chapter_context import PuzzleCollator
from experiment.RQ_4.presentation import FACTORS, assignments, panel_top, presentation_variants, summarize_factors

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Mangazero/output/chapter_context_4panel_distill_v2"
ARCHIVE = ROOT / "docs/rq4_permutation_30/puzzles.csv"


class PresentationTests(unittest.TestCase):
    def test_cues_and_invalid_outputs(self):
        group = {}
        for factor, labels, columns, crops in assignments("test", 42):
            cues = dict(number=labels, composite=columns, crop=crops)
            group[factor] = dict(cue_orders=cues, original_prediction=labels,
                                 metrics=dict(exact_match=0., pairwise_accuracy=.5,
                                              adjacency_f1=0., valid_output=True))
        base = group["control"]["cue_orders"]
        self.assertEqual(len(set(map(tuple, base.values()))), 1)
        joint = group["independent"]["cue_orders"]
        self.assertEqual(len(set(map(tuple, joint.values()))), 3)
        for factor, cue in zip(FACTORS[1:4], base):
            self.assertEqual(group[factor]["cue_orders"], {**base, cue: joint[cue]})
            self.assertNotEqual(base[cue], joint[cue])
        group["crop_order"].update(original_prediction=None)
        group["crop_order"]["metrics"].update(valid_output=False, pairwise_accuracy=0.)
        scores = summarize_factors({"test": group})
        self.assertEqual(scores["control"]["cue_comparisons"]["number_vs_crop"]["eligible"], 0)
        self.assertEqual(scores["independent"]["cue_comparisons"]["number_vs_crop"]["number"], 1)
        self.assertIsNone(scores["crop_order"]["copy_rate_valid"]["crop"])

    def test_labels_in_actual_chat_template_input(self):
        processor = Mock()
        PuzzleCollator(processor, "prompt", panel_crops=True, crop_labels=[3, 1, 4, 2])
        content = processor.apply_chat_template.call_args.args[0][0]["content"]
        self.assertEqual([item["text"].split()[1] for item in content[1:-1:2]], list("3142"))

    @unittest.skipUnless(DATA.exists() and ARCHIVE.exists(), "requires local MangaZero and experiment A")
    def test_all_150_real_layouts(self):
        puzzles = load_puzzles(DATA, "validation", panel_crops=True)
        batch = random.Random(42).sample(sorted(puzzles, key=lambda p: p.puzzle_id), 30)
        with ARCHIVE.open(encoding="utf-8-sig") as file:
            old = {r["puzzle_id"]: r["display_orders_0_to_7"].split("|")[0] for r in csv.DictReader(file)}
        self.assertEqual(set(old), {p.puzzle_id for p in batch})
        for p in batch:
            with Image.open(p.image_path) as f:
                src = f.convert("RGB")
            top = panel_top(src)
            factors = []
            for v, m in presentation_variants([p], 42):
                factors.append(m["factor"])
                with Image.open(v.image_path) as f:
                    im = f.copy()
                ids = m["display_to_original"]
                if m["factor"] == "control":
                    self.assertEqual("".join(map(str, ids)), old[p.puzzle_id])
                self.assertEqual([ids[i-1] for i in v.reference_order], p.reference_order)
                self.assertEqual(src.crop((0, 0, 1212, top-20)), im.crop((0, 0, 1212, top-20)))
                for k, label in enumerate(m["composite_labels"]):
                    x = 12 + 300*k
                    y = 12 + 300*(label-1)
                    self.assertEqual(im.crop((x, top-20, x+300, top)), src.crop((y, top-20, y+300, top)))
                    i = ids[label-1]
                    y = 12 + 300*(i-1)
                    self.assertEqual(im.crop((x, top, x+300, im.height)), src.crop((y, top, y+300, im.height)))
                    self.assertEqual(v.panel_paths[m["crop_labels"].index(label)], p.panel_paths[i-1])
            self.assertEqual(tuple(factors), FACTORS)
