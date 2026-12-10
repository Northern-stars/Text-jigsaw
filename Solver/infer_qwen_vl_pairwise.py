"""Predict panel order by globally decoding Qwen pairwise relation scores."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Solver.agent.qwen_vl_pairwise_solver import PANEL_LABELS
from Solver.train_qwen_vl_pairwise import (
    DEFAULT_DATASET, collect_scores, decode_predictions, load_scoring_model,
    load_split, prediction_metrics, select_device, write_predictions,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-name", help="Override the base model path saved with the LoRA adapter")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of pairwise questions per forward batch")
    parser.add_argument("--max-image-tokens", type=int, help="Override the saved processor image budget")
    parser.add_argument("--adjacency-score-weight", type=float, help="Override the validation-selected weight")
    parser.add_argument("--given-start", type=int, choices=PANEL_LABELS, help="Fix this display label at the start of every puzzle")
    parser.add_argument("--no-labels", action="store_true", help="Infer without loading local answer labels")
    args = parser.parse_args(argv)
    if args.cpu and args.load_in_4bit:
        parser.error("--cpu requires --no-load-in-4bit")
    if any(value is not None and value <= 0 for value in (args.batch_size, args.max_image_tokens)):
        parser.error("Batch size and image token budget must be positive")
    if args.adjacency_score_weight is not None and (
        not math.isfinite(args.adjacency_score_weight) or args.adjacency_score_weight < 0
    ):
        parser.error("Adjacency score weight must be finite and non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    device, dtype = select_device(args.cpu)
    puzzles = load_split(args.dataset_dir, args.split, include_answers=not args.no_labels)
    weight = args.adjacency_score_weight
    if weight is None:
        config = json.loads((args.adapter / "pairwise_config.json").read_text(encoding="utf-8"))
        weight = config["adjacency_score_weight"]
    model, processor = load_scoring_model(args, device, dtype, training=False)
    scores = collect_scores(model, processor, puzzles, args.batch_size)
    predictions = decode_predictions(scores, weight, args.given_start)
    output_path = args.output or args.adapter.parent / f"{args.split}_predictions.jsonl"
    write_predictions(output_path, predictions)
    print(f"Wrote {len(predictions)} predictions to {output_path}")
    if not args.no_labels:
        metrics = {"puzzles": len(puzzles), "adjacency_score_weight": weight,
                   **prediction_metrics(puzzles, predictions, scores)}
        report = json.dumps(metrics, indent=2)
        output_path.with_suffix(".metrics.json").write_text(report + "\n", encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()

