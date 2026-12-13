"""Scheme A input, one X/Y precedence question per puzzle per training epoch."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import set_seed

from Solver.fast_slow.core import ACTIONS, PAIRS
from Solver.fast_slow.vlm import VLM, fit
from Solver.train_qwen_vl_chapter_context import valid_order
from Solver.train_qwen_vl_pairwise import DEFAULT_DATASET, DEFAULT_MODEL, index_by_id, load_split, read_jsonl


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", "--dataset-dir", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out", "--save-dir", type=Path, required=True)
    p.add_argument("--baseline-predictions", type=Path, help="Scheme A validation JSONL, e.g. eval_predictions_step_752.jsonl")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--revision")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max-image-tokens", type=int, default=512)
    p.add_argument("--bidirectional", action="store_true", help="Also swap X/Y and average aligned log odds at evaluation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accum", "--grad-accum-steps", type=int, default=16)
    p.add_argument("--lr", "--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--validation-limit", type=int)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--init-adapter", type=Path,
                   help="Start a new binary run from a Scheme A LoRA (weights only, no optimizer state)")
    p.add_argument("--eval-before-training", action="store_true", help="Score all validation pairs at step zero")
    p.set_defaults(resume_from_checkpoint=None, sinkhorn_loss_weight=0., fast_input="composite-crops", no_context=False)
    args = p.parse_args(argv)
    if args.eval_only and (args.init_adapter or args.eval_before_training):
        p.error("--init-adapter and --eval-before-training are training options")
    if args.init_adapter and not (args.init_adapter / "adapter_config.json").is_file():
        p.error("--init-adapter must point to a LoRA checkpoint containing adapter_config.json")
    if (args.adapter and not args.eval_only) or (args.cpu and args.load_in_4bit):
        p.error("Use --adapter with --eval-only and --cpu with --no-load-in-4bit")
    if any(v is not None and (v <= 0 or not math.isfinite(v)) for v in (
            args.epochs,args.batch_size,args.accum,args.lr,args.lora_rank,args.max_image_tokens,
            args.train_limit,args.validation_limit)):
        p.error("Training settings and limits must be positive")
    if args.out.exists():
        p.error("Choose a new output directory")
    return args


def baseline_orders(path, validation):
    if path is None:
        return {}
    indexed = index_by_id(read_jsonl(path), path)
    if set(indexed) != {p.puzzle_id for p in validation}:
        raise ValueError("Scheme A predictions must cover the same validation IDs")
    if any(not valid_order(row.get("order")) for row in indexed.values()):
        raise ValueError("Expected a valid four-panel order for every Scheme A prediction")
    return {key: row["order"] for key, row in indexed.items()}


def evaluate_pairs(vlm, puzzles, baseline, output):
    counts = Counter()
    was_training = vlm.model.training
    vlm.model.eval()
    try:
        with output.open("w", encoding="utf-8") as handle:
            for puzzle in tqdm(puzzles, desc="Validation (six pairs per puzzle)"):
                pid = puzzle.puzzle_id
                gt = puzzle.reference_order
                pairs = {}
                for i, j in PAIRS:
                    obs = vlm.observe(puzzle, ACTIONS.index((i,j,0)))
                    delta = obs["log_odds"]
                    target = gt.index(i) < gt.index(j)
                    ok = (delta > 0) == target
                    group = None
                    if baseline:
                        order = baseline[pid]
                        group = "fast_correct" if (order.index(i) < order.index(j)) == target else "fast_wrong"
                        counts[group] += 1
                        counts[group+"_hits"] += ok
                    counts["pairs"] += 1
                    counts["hits"] += ok
                    counts["ties"] += delta == 0
                    counts["x"] += delta > 0
                    p = 1/(1+math.exp(-max(-60.,min(60.,delta))))
                    counts["brier"] += (p-int(target))**2
                    if "reverse" in obs:
                        counts["consistent"] += obs["forward"] * obs["reverse"] < 0
                        counts["forward_hits"] += (obs["forward"] > 0) == target
                    pairs[f"{i}_{j}"] = dict(obs, p_x=p, answer="X" if delta > 0 else "Y",
                                              target="X" if target else "Y", baseline_group=group)
                handle.write(json.dumps({"puzzle_id":pid, "pairs":pairs}, allow_nan=False)+"\n")
    finally:
        vlm.model.train(was_training)
    n = counts["pairs"]
    metrics = {"pairs": n, "pair_accuracy": counts["hits"]/n, "brier": counts["brier"]/n,
               "x_rate": counts["x"]/n, "ties": counts["ties"]}
    if baseline:
        for group in ("fast_wrong","fast_correct"):
            size = counts[group]
            metrics[group+"_count"] = size
            metrics[group+"_accuracy"] = counts[group+"_hits"]/size if size else None
        metrics["fixed_pairs"] = counts["fast_wrong_hits"]
        metrics["broken_pairs"] = counts["fast_correct"]-counts["fast_correct_hits"]
    if vlm.bidirectional:
        metrics.update(swap_consistency=counts["consistent"]/n, forward_accuracy=counts["forward_hits"]/n)
    return metrics


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    validation = load_split(args.dataset, "validation")
    baseline = baseline_orders(args.baseline_predictions, validation)
    validation = validation[:args.validation_limit]
    train = [] if args.eval_only else load_split(args.dataset,"train")[:args.train_limit]
    for puzzle in train + validation:
        if puzzle.image_path is None or not puzzle.image_path.is_file():
            raise FileNotFoundError(f"Missing composite for {puzzle.puzzle_id}")
    args.out.mkdir(parents=True)

    def evaluate(vlm, puzzles, step):
        metrics = evaluate_pairs(vlm, puzzles, baseline, args.out / f"pair_predictions_step_{step}.jsonl")
        record = json.dumps(dict(step=step, **metrics), allow_nan=False)
        print(record, flush=True)
        with (args.out/"metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(record+"\n")
        return metrics

    if args.eval_only:
        vlm = VLM(args, binary=True)
        with torch.autocast("cuda", dtype=vlm.dtype, enabled=vlm.device.type=="cuda"):
            evaluate(vlm, validation, 0)
    else:
        fit(args, train, validation, evaluate)


if __name__ == "__main__":
    main()
