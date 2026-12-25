"""Ten-epoch MangaZero Order SFT. Commands are previews unless --execute is supplied."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

from Mangazero.build_chapter_context_distill import read_rows
from experiment.RQ_1.build_scaling import BASE, ROOT, SIZES, STEP
from Solver.data.four_panel_puzzles import load_puzzles, load_records

LEGACY = Path("Solver/checkpoints/qwen_vl_7b_chapter_context_crops")
OUTPUT = Path("Solver/checkpoints/rq1_order")
EPOCHS = 10


def verify(root, size, previous=None):
    sources = load_records(root / "local/provenance.jsonl")
    contexts = {c["chapter_id"]: c for c in read_rows(root / "local/chapter_contexts.jsonl")}
    evidence = {path for c in contexts.values() for path in c["context_evidence_spreads"]}
    windows, chapters, pages, inputs = set(), {}, {}, {}
    for split, count in [("train", size), ("validation", 100), ("test", 100)]:
        puzzles = load_puzzles(root, split, panel_crops=True)
        if len(puzzles) != count:
            raise ValueError(f"{root}: expected {count} {split} puzzles")
        orders, cross = Counter(), 0
        for p in puzzles:
            src = sources[p.puzzle_id]
            key = tuple(sorted(src["displayed_source_panel_ids"]))
            if src["split"] != split or key in windows or len(set(key)) != 4:
                raise ValueError(f"Duplicate or invalid source: {p.puzzle_id}")
            windows.add(key)
            c = contexts[src["chapter_id"]]
            if c["split"] != split or src["source_image_path"] in evidence:
                raise ValueError(f"Invalid chapter or evidence overlap: {p.puzzle_id}")
            if chapters.setdefault((c["work"], c["source_chapter_hash"]), split) != split:
                raise ValueError("Chapter overlaps splits")
            for page in src["source_page_hashes"]:
                if pages.setdefault(page, split) != split:
                    raise ValueError("Page overlaps splits")
            cross += src["window_type"] == "cross_page"
            orders[tuple(p.reference_order)] += 1
            inputs[p.puzzle_id] = (key, p.reference_order, p.image_path.resolve(),
                                   tuple(f.resolve() for f in p.panel_paths))
        if cross * 4 != count or len(orders) != 24 or max(orders.values()) - min(orders.values()) > 1:
            raise ValueError(f"{root}: {split} cross-page or permutation imbalance")
    if len(inputs) != len(sources) or any(inputs.get(k) != v for k, v in (previous or {}).items()):
        raise ValueError(f"{root}: inconsistent provenance or changed earlier examples")
    works = Counter(contexts[src["chapter_id"]]["work"] for src in sources.values() if src["split"] == "train")
    print(f"Verified {root}: {size} train, 100 validation, 100 test. Training works: {dict(works)}")
    return inputs


def state(path):
    return json.loads((path / "trainer_state.json").read_text())


def resume_path(run, total):
    checkpoints = sorted(run.glob("checkpoint-[0-9]*"), key=lambda p: int(p.name.split("-")[-1]))
    if not checkpoints:
        if run.exists() and any(run.iterdir()):
            raise ValueError(f"No resumable checkpoint in existing directory {run}")
        return None
    path = checkpoints[-1]
    for name in ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt",
                 "rng_state.pth", "trainer_state.json", "training_args.bin"]:
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise ValueError(f"Incomplete checkpoint: {path / name}")
    info = state(path)
    if (info["max_steps"] != total or info["global_step"] != int(path.name.split("-")[-1])
            or info["num_train_epochs"] != EPOCHS or info["global_step"] > total):
        raise ValueError(f"Unexpected training schedule in {path}")
    best = info.get("best_model_checkpoint")
    if best and not (Path(best) / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing previous best: {best}. Run from the repository root.")
    return path


def command(size, data, output, legacy, stage):
    run = output / str(size)
    total = math.ceil(size / 16) * EPOCHS
    cmd = [sys.executable, "-m", "Solver.train_qwen_vl_chapter_context",
           "--dataset-dir", str(data), "--model-name", "Qwen/Qwen2.5-VL-7B-Instruct",
           "--panel-crops", "--load-in-4bit", "--sinkhorn-loss-weight", "0",
           "--batch-size", "1", "--grad-accum-steps", "16", "--eval-batch-size", "1",
           "--learning-rate", "1e-4", "--lora-rank", "16", "--max-image-tokens", "512",
           "--max-new-tokens", "32", "--seed", "42"]
    if stage == "test":
        if state(run)["global_step"] != total or not (run / "best_adapter/adapter_model.safetensors").is_file():
            raise ValueError(f"Training not complete: {run}")
        dest = output / "test" / str(size)
        if (dest / "test_metrics.json").exists():
            return None
        return cmd + ["--eval-only", "--eval-split", "test", "--adapter", str(run / "best_adapter"),
                      "--save-dir", str(dest)]
    source = run
    if size == STEP and not any(run.glob("checkpoint-*")):
        source = legacy
    checkpoint = resume_path(source, total)
    if checkpoint and state(checkpoint)["global_step"] == total:
        if not (run / "best_adapter/adapter_model.safetensors").is_file() or not (run / "trainer_state.json").is_file():
            raise ValueError(f"Final checkpoint exists but best export is missing: {source}")
        return None
    cmd += ["--save-dir", str(run), "--epochs", str(EPOCHS), "--max-steps", str(total)]
    if checkpoint:
        cmd += ["--resume-from-checkpoint", str(checkpoint)]
    elif size == STEP:
        raise FileNotFoundError("Expected the original 3k checkpoint. Refusing to silently retrain.")
    return cmd


def report(output, sizes):
    writer = csv.writer(sys.stdout)
    writer.writerow(["size", "best_epoch", "validation_em", "test_em", "test_pa", "valid_rate"])
    for size in sizes:
        info = state(output / str(size))
        metrics = json.loads((output / "test" / str(size) / "test_metrics.json").read_text())
        best = int(Path(info["best_model_checkpoint"]).name.split("-")[-1])
        writer.writerow([size, best / math.ceil(size / 16), info["best_metric"], metrics["exact_match"],
                         metrics["pairwise_accuracy"], metrics["valid_order_rate"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "test", "report"])
    p.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.stage == "report":
        return report(args.output, args.sizes)
    previous = None
    commands = []
    for size in SIZES:
        if size > max(args.sizes):
            break
        data = BASE if size == STEP else args.root / str(size)
        if (data / "prompt.txt").read_bytes() != (BASE / "prompt.txt").read_bytes():
            raise ValueError("Changed prompt")
        previous = verify(data, size, previous)
        if size not in args.sizes:
            continue
        cmd = command(size, data, args.output, LEGACY, args.stage)
        if cmd:
            print(shlex.join(cmd), flush=True)
            commands.append(cmd)
        else:
            print(size, "already completed")
    if args.execute:
        for cmd in commands:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
