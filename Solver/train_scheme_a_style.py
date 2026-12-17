"""Run fixed-step Scheme A style comparisons from the repository root."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from PIL import Image

from Solver.data.four_panel_puzzles import load_puzzles, load_records

MANGA = Path("Mangazero/output/chapter_context_4panel_distill_v2")
COMICS = Path("comix/output/chapter_context_4panel_distill")
BASE = Path("Solver/checkpoints/qwen_vl_7b_chapter_context_crops")
DATA = Path("experiments/rq2/scheme_a")
STEPS = 752


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def comics_assets():
    """Crop in displayed order, never GT order. Share a verified cache across runs."""
    rows = load_records(COMICS / "local/provenance.jsonl")
    assets = {}
    for pid, row in rows.items():
        boxes = row["displayed_source_panel_bboxes"]
        if len(boxes) != 4:
            raise ValueError(pid)
        digest = row["source_page_hash"]
        key = hashlib.sha256(json.dumps([digest, boxes]).encode()).hexdigest()[:16]
        directory = DATA / "crops" / pid / key
        files = [directory / f"{i}.png" for i in range(1, 5)]
        if not all(path.is_file() for path in files):
            raw = Path("Data/comix/raw") / row["source_image_path"]
            if hashlib.sha256(raw.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected COMIX page: {raw}")
            directory.mkdir(parents=True, exist_ok=True)
            with Image.open(raw) as image:
                page = image.convert("RGB")
            for box, path in zip(boxes, files):
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                page.crop(box).save(tmp, format="PNG", compress_level=1)
                tmp.replace(path)
        assets[pid] = dict(split=row["split"], panel_files=files)
    return assets


def prepare(condition):
    target = DATA / condition
    target.mkdir(parents=True, exist_ok=True)
    prompt = (MANGA / "prompt.txt").read_text(encoding="utf8")
    (target / "prompt.txt").write_text(prompt, encoding="utf8")
    crops = {COMICS: comics_assets(), MANGA: load_records(MANGA / "pairwise_assets.jsonl")}
    rng = random.Random(42)
    sidecar, answers = [], []
    splits = ("validation",) if condition == "manga_eval" else ("train", "validation")
    for split in splits:
        examples = []
        for root in (MANGA, COMICS):
            rows = load_records(root / f"{split}.jsonl")
            if split == "train":
                if len(rows) != 3000:
                    raise ValueError(f"Expected 3000 training examples in {root}")
                if condition == "comics_only" and root == MANGA:
                    continue
                ids = sorted(rows)
                if condition == "mixed":
                    ids = rng.sample(ids, 1500)
            else:
                labels = load_records(root / "local/validation_answers.jsonl")
                if rows.keys() != labels.keys() or len(rows) != 100:
                    raise ValueError(f"Invalid validation set in {root}")
                ids = list(rows)
                answers.extend(labels.values())
            for pid in ids:
                row = rows[pid]
                asset = crops[root][pid]
                if asset["split"] != split:
                    raise ValueError(f"Split mismatch for {pid}")
                files = asset["panel_files"]
                if root == MANGA:
                    files = [root / p for p in files]
                sidecar.append(dict(puzzle_id=pid, split=split,
                                    panel_files=[Path(os.path.relpath(p, target)).as_posix() for p in files]))
                image = Path(os.path.relpath(root / row["image_file"], target)).as_posix()
                examples.append(dict(row, image_file=image))
        if split == "train":
            rng.shuffle(examples)
        save_rows(target / f"{split}.jsonl", examples)
    save_rows(target / "local/validation_answers.jsonl", answers)
    save_rows(target / "pairwise_assets.jsonl", sidecar)
    for split in splits:
        puzzles = load_puzzles(target, split, panel_crops=True)
        print(condition, split, len(puzzles), "puzzles verified", flush=True)
    return target


def training_args(condition, base):
    cfg = json.loads((base / "startup_config.json").read_text(encoding="utf8"))["arguments"]
    if not cfg["panel_crops"] or cfg.get("sinkhorn_loss_weight", 0) or cfg.get("train_limit"):
        raise ValueError("Expected a full Scheme A sequence training run")
    args = ["--dataset-dir", str(DATA / condition), "--panel-crops",
            "--save-dir", f"Solver/checkpoints/rq2_scheme_a_{condition}"]
    for name in ("model_name", "revision", "batch_size", "eval_batch_size", "grad_accum_steps",
                 "learning_rate", "lora_rank", "max_image_tokens", "max_new_tokens", "seed"):
        if cfg.get(name) is not None:
            args.extend(["--" + name.replace("_", "-"), str(cfg[name])])
    if cfg.get("local_files_only"):
        args.append("--local-files-only")
    args.append("--load-in-4bit" if cfg["load_in_4bit"] else "--no-load-in-4bit")
    if condition == "manga_eval":
        args.extend(["--eval-only", "--adapter", str(base / f"checkpoint-{STEPS}")])
    else:
        args.extend(["--epochs", str(cfg["epochs"]), "--max-steps", str(cfg.get("max_steps", -1)),
                     "--stop-at-step", str(STEPS)])
        if cfg.get("eval_before_training"):
            args.append("--eval-before-training")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["mixed", "comics_only", "manga_eval"])
    parser.add_argument("--baseline-dir", type=Path, default=BASE)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.condition)
        return
    options = training_args(args.condition, args.baseline_dir)
    prepare(args.condition)
    from Solver.train_qwen_vl_chapter_context import main as train
    train(options)


if __name__ == "__main__":
    main()
