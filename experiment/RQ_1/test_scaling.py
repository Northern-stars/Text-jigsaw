from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from experiment.RQ_1 import build_scaling as b, scaling as s


class ScalingTests(unittest.TestCase):
    def test_full_nested_quotas(self):
        pool = [dict(chapter_id=str(i), questions=[
            dict(side="cross_page" if j % 4 == 0 else "left", id=(i, j)) for j in range(100)])
                for i in range(100)]
        plan = b.select(pool, 42)
        self.assertEqual(plan, b.select(pool, 42))
        qs = [q for c in plan for q in c["questions"]]
        self.assertEqual(len({q["id"] for q in qs}), 9000)
        for size in b.SIZES[1:]:
            part = [q for q in qs if q["target"] == size]
            self.assertEqual(len(part), 3000)
            self.assertEqual(sum(q["side"] == "cross_page" for q in part), 750)
        with self.assertRaises(ValueError):
            b.select(pool[:1], 42)

    def test_resume_and_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "old"
            for step in [752, 1128]:
                cp = legacy / f"checkpoint-{step}"
                cp.mkdir(parents=True)
                for name in ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                             "scheduler.pt", "rng_state.pth", "training_args.bin"]:
                    (cp / name).write_bytes(b"x")
                (cp / "trainer_state.json").write_text(json.dumps(dict(
                    global_step=step, max_steps=1880, num_train_epochs=10,
                    best_model_checkpoint=str(legacy / "checkpoint-752"))))
            for n, steps in zip(b.SIZES, (1880, 3750, 5630, 7500)):
                cmd = s.command(n, root, root / "new", legacy, "train")
                self.assertEqual(cmd[cmd.index("--max-steps") + 1], str(steps))
                self.assertNotIn("--stop-at-step", cmd)
                if n == 3000:
                    self.assertEqual(cmd[-1], str(cp))
                else:
                    self.assertNotIn("--resume-from-checkpoint", cmd)
            (cp / "rng_state.pth").unlink()
            with self.assertRaises(ValueError):
                s.command(3000, root, root / "new", legacy, "train")

    def test_preview_never_executes(self):
        with patch.object(s, "BASE", Path("experiment/RQ_1")), patch.object(s, "verify"), \
                patch.object(s, "command", return_value=["preview"]), \
                patch.object(Path, "read_bytes", return_value=b"prompt"), \
                patch.object(s.sys, "argv", ["scaling", "train", "--sizes", "3000"]), \
                patch.object(s.subprocess, "run") as launch:
            s.main()
            launch.assert_not_called()

    def test_verify_rejects_changed_inputs_and_leaks(self):
        from itertools import permutations
        from Solver.data.four_panel_puzzles import Puzzle
        orders = list(permutations(range(1, 5)))
        splits = {split: [Puzzle(f"{split}{i}", Path("img"), list(orders[i % 24]))
                          for i in range(n)]
                  for split, n in [("train", 3000), ("validation", 100), ("test", 100)]}
        contexts = [dict(chapter_id=k, work="a", split=k, source_chapter_hash=k,
                         context_evidence_spreads=[]) for k in splits]
        sources = {p.puzzle_id: dict(split=k, chapter_id=k, source_page_hashes=[k], source_image_path=k,
                                     displayed_source_panel_ids=[p.puzzle_id + str(j) for j in range(4)],
                                     window_type="cross_page" if i % 4 == 0 else "same_page")
                   for k, ps in splits.items() for i, p in enumerate(ps)}
        with patch.object(s, "load_puzzles", side_effect=lambda root, split, **kw: splits[split]), \
                patch.object(s, "read_rows", return_value=contexts), \
                patch.object(s, "load_records", return_value=sources):
            prior = s.verify(Path("."), 3000)
            prior["train0"] = None
            with self.assertRaisesRegex(ValueError, "changed earlier"):
                s.verify(Path("."), 3000, prior)
            sources["test0"]["source_page_hashes"] = ["train"]
            with self.assertRaisesRegex(ValueError, "Page overlaps"):
                s.verify(Path("."), 3000)

    def test_render_increment_and_merge(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, raw, base = root / "work", root / "raw", root / "base"
            (work / "puzzles").mkdir(parents=True)
            raw.mkdir()
            (base / "local").mkdir(parents=True)
            (base / "prompt.txt").write_text("Order")
            for name in ("train", "validation", "test", "pairwise_assets", "local/provenance",
                         "local/chapter_contexts", "local/validation_answers", "local/test_answers"):
                b.mz.write_rows(base / (name + ".jsonl"), [])
            for name in ["l.png", "r.png"]:
                Image.new("RGB", (100, 100), "white").save(raw / name)
            ann = dict(meta=dict(width1=100, width2=100),
                       frames=[dict(bbox=[i*20, 0, i*20+19, 40]) for i in range(7)],
                       _local_pages=dict(url1_path="l.png", url2_path="r.png"))
            (raw / "a.json").write_text(json.dumps(ann))
            src = "book/01.jpg"
            b.mz.write_rows(raw / "manifest.jsonl", [dict(image_path=src, annotation_path="a.json")])
            qs = [dict(indices=list(range(i, i+4)), side="left", target=8, start=i,
                       source_image_path=src, annotation_path="a.json", page_hashes=["a", "b"]) for i in range(4)]
            b.mz.write_rows(work / "plan.jsonl", [dict(chapter_id="A", split="train", questions=qs,
                                                       evidence=[], work="book", chapter_hash="ch")])
            b.mz.write_rows(work / "puzzles/A.jsonl", [dict(source_image_path=src, lines=[])])
            b.mz.write_rows(work / "synopses_auto.jsonl", [dict(chapter_id="A", story_context="story " * 20)])
            with patch.object(b, "STEP", 4):
                shard = b.append_shard(Namespace(root=root, raw_dir=raw), work, 8, 42)
            b.merge(base, [shard], root / "8")
            puzzles = s.load_puzzles(root / "8", "train", panel_crops=True)
            self.assertEqual([p.puzzle_id for p in puzzles], [f"MZT{i:04}" for i in range(5, 9)])
            self.assertTrue(all(len(p.panel_paths) == 4 for p in puzzles))
