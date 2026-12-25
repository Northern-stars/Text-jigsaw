import csv
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import random
import unittest
from unittest.mock import Mock, patch
import torch

from PIL import Image

from Solver.data.four_panel_puzzles import load_puzzles
from Solver.train_qwen_vl_chapter_context import PuzzleCollator
from experiment.RQ_4.presentation import FACTORS, assignments, panel_top, presentation_variants, summarize_factors
from experiment.RQ_4.presentation import matched_assignments
from experiment.RQ_4.rq4_prompting import parse_args, run_scheme_a, load_controls

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Mangazero/output/chapter_context_4panel_distill_v2"
ARCHIVE = ROOT / "docs/experiments/rq4_permutation_30/puzzles.csv"


class PresentationTests(unittest.TestCase):
    def test_matched_schedule(self):
        with Path(__file__).with_name("matched_validation_seed42.csv").open() as file:
            rows = list(csv.reader(file))[1:]
        ids = sorted(set(row[0] for row in rows))
        self.assertEqual(len(ids), 100)
        expected = []
        for pid in ids:
            plan = list(matched_assignments(pid, 42, 5))
            base = [1, 2, 3, 4]
            self.assertEqual(plan[0], (0, "control", base, base, base))
            self.assertEqual(len({tuple(row[2]) for row in plan[1::4]}), 5)
            for i in range(1, 21, 4):
                order = plan[i][2]
                self.assertNotEqual(order, base)
                self.assertEqual(plan[i+1][2:], (base, order, base))
                self.assertEqual(plan[i+2][2:], (base, base, order))
            for repeat, factor, *orders in plan:
                expected.append([pid, str(repeat), factor, *["".join(map(str, p)) for p in orders]])
        self.assertEqual(rows, expected)

    @unittest.skipUnless(DATA.exists(), "requires local MangaZero")
    def test_matched_run_with_reused_control(self):
        with TemporaryDirectory() as root, patch("Solver.train_qwen_vl_chapter_context.load_model") as load, \
                patch("Solver.train_qwen_vl_chapter_context.PuzzleCollator") as collator, \
                patch("experiment.run_logger.ExperimentLogger.log"):
            model, processor = Mock(), Mock()
            load.return_value = model, processor
            collator.return_value.encode_prompt.return_value.to.return_value = {"input_ids": torch.ones(1, 2)}
            model.generate.return_value = torch.ones(1, 5)
            processor.tokenizer.batch_decode.return_value = ['{"order":[1,2,3,4]}']
            args = parse_args(["--dataset-dir", str(DATA), "--device", "cpu", "--limit", "1",
                               "--modes", "direct", "--matched-repeats", "2", "--run-root", root,
                               "--run-id", "matched"])
            puzzle = random.Random(42).sample(sorted(load_puzzles(DATA, "validation", panel_crops=True),
                                                    key=lambda p: p.puzzle_id), 1)[0]
            args.control_run = Path(root)
            config = vars(args).copy()
            old = dict(config, presentation_controls=False, input_format="composite-crops",
                       compute_dtype="torch.float32", prompts={"direct": (DATA/"prompt.txt").read_text().strip()})
            (Path(root)/"config.json").write_text(json.dumps(old, default=str))
            row = dict(type="prediction", condition="direct", puzzle_id=puzzle.puzzle_id,
                       target=puzzle.reference_order, raw_output='{"order":[1,2,3,4]}',
                       metrics=dict(generated_tokens=3, latency_seconds=1))
            (Path(root)/"metrics.jsonl").write_text(json.dumps(row))
            _, result = run_scheme_a(args, config)
            self.assertEqual(model.generate.call_count, 8)
            stats = result["direct"]["by_factor"]
            self.assertEqual([stats[f]["count"] for f in FACTORS], [1, 2, 2, 2, 2])
            self.assertEqual(stats["numbering"]["reversed_cue_pairs"]["follow_rate"], 1)
            self.assertEqual(stats["composite"]["reversed_cue_pairs"]["flip_rate"], 0)
            with self.assertRaisesRegex(ValueError, "adapter"):
                load_controls(Path(root), dict(config, adapter="wrong"), [puzzle])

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
