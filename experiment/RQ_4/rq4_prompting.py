"""Compare direct, chain-of-thought, and structured-evidence prompting."""

from __future__ import annotations
# Resolve the project config package when this file is run directly.
import sys as _cli_sys
from pathlib import Path as _CliPath
_cli_root = next((p for p in _CliPath(__file__).resolve().parents if (p / "config" / "cli.py").is_file()), None)
if _cli_root is not None and str(_cli_root) not in _cli_sys.path:
    _cli_sys.path.insert(0, str(_cli_root))
from config.cli import parse_args_with_config

import argparse
import random
import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict
from experiment.RQ_4.permutation import variants, summarize
from experiment.RQ_4.presentation import FACTORS, presentation_variants, summarize_factors
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiment.full_order import TASK, OUTPUT, build_messages, parse_order, ordering_metrics
from experiment.eval_utils import add_model_args, build_solver, load_dataset, run_condition, snapshot_checkpoint
from experiment.run_logger import ExperimentLogger


MODES = ("direct", "cot", "evidence", "contrastive")
EVIDENCE = (
    "Use separate lines with these headings.\n"
    "Evidence: briefly list visible people, objects, actions, expressions and text by panel ID.\n"
    "Relations: connect panels using shared objects, gaze, dialogue references, action and reaction, "
    "or transitions such as memories. Use any supplied synopsis only when relevant. "
    "Separate observations from hypotheses. State which clues favor a direction and which are ambiguous. "
    "Recover published reading order even when story time jumps."
)
GUIDANCE = {
    "cot": "Briefly explain the sequence step by step using the available clues.",
    "evidence": EVIDENCE,
    "contrastive": EVIDENCE + (
        " Propose two distinct plausible orders using only the requested IDs, on separate lines "
        "labeled Candidate A: [...] and Candidate B: [...]. "
        "\nCompare: identify a pair whose order differs and explain which evidence favors one candidate. "
        "Choose one of the two."
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Full-order RQ2 manifest")
    parser.add_argument("--dataset-dir", type=Path, help="Scheme A dataset with numbered crops")
    parser.add_argument("--adapter", type=Path, help="Scheme A LoRA directory (omit for base model)")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-image-tokens", type=int, default=512)
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--matched-repeats", type=int, choices=range(1, 24), metavar="N",
                         help="Original control plus N matched perturbations per factor (1-23)")
    parser.add_argument("--control-run", type=Path,
                        help="Reuse original Direct outputs from a compatible full Scheme A run")
    layouts.add_argument("--presentation-controls", action="store_true",
                         help="Run five Scheme A presentation controls on a seeded sample")
    layouts.add_argument("--permutation-consistency", action="store_true",
                        help="Run eight balanced layouts per Scheme A puzzle; --limit samples by seed")
    parser.add_argument("--limit", type=int, help="First N validation puzzles for smoke testing")
    parser.add_argument("--split", choices=("val", "validation", "test"), default="validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    add_model_args(parser, require_checkpoint=False)
    parser.set_defaults(max_new_tokens=512, torch_dtype="auto")
    args = parse_args_with_config(parser, argv, script_file=__file__)
    if args.matched_repeats:
        args.presentation_controls = True
    if args.control_run and (not args.matched_repeats or list(args.modes) != ["direct"]):
        parser.error("--control-run requires --matched-repeats and --modes direct")
    if bool(args.dataset_dir) == bool(args.manifest):
        parser.error("Choose exactly one of --dataset-dir and --manifest")
    if args.batch_size != 1 or args.max_new_tokens < 1 or args.max_image_tokens < 1:
        parser.error("Use batch size 1 and positive token budgets")
    if not args.modes or len(set(args.modes)) != len(args.modes):
        parser.error("Select distinct prompt modes")
    if (args.permutation_consistency or args.presentation_controls) and not args.dataset_dir:
        parser.error("Layout experiments require --dataset-dir")
    if args.dataset_dir:
        if args.checkpoint or args.panel_count != 4:
            parser.error("Scheme A uses four panels and accepts --adapter for fine-tuned weights")
        if args.limit is not None and (args.limit < 1 or args.split == "test"):
            parser.error("--limit requires a positive validation subset")
        args.model_name = args.model_name or "Qwen/Qwen2.5-VL-7B-Instruct"
        if args.split == "val":
            args.split = "validation"
    else:
        if not args.checkpoint or not args.model_name or args.adapter or args.limit is not None:
            parser.error("--manifest requires --checkpoint and --model-name, without --adapter or --limit")
        if args.split == "validation":
            args.split = "val"
    return args


def instruction(mode):
    if mode == "direct":
        return OUTPUT
    return GUIDANCE[mode] + ' End with a separate line: FINAL ORDER: {"order":[...]} using each ID once.'


def _plain(raw):
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|[-*][ \t]+(?=[*A-Za-z]))?", "", str(raw))
    return text.replace("**", "").replace("__", "").strip()


def _permutation(value, count):
    """Normalize only complete answer shapes, then use the shared ID validator."""
    value = value.strip().removesuffix(".").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, re.I | re.S)
    if fence:
        value = fence[1]
    wrapped = re.fullmatch(r'[\[{]\s*"order"\s*:\s*(\[[^\[\]]+\])\s*[\]}]', value)
    if wrapped:
        value = wrapped[1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1]
    else:
        inner = value
    item = r"(?:Panel\s+)?[0-9]+"
    if re.fullmatch(rf"{item}(?:\s*(?:->|\u2192|-|,)\s*{item})+", inner.strip(), re.I):
        value = "[" + ",".join(re.findall(r"[0-9]+", inner)) + "]"
    if not value.startswith(("[", "{")):
        raise ValueError("Expected a complete order")
    return parse_order(value, count)


def parse_rq4_order(raw, count):
    """Read a terminal answer only. Never fall back to an intermediate candidate."""
    text = _plain(raw)
    markers = list(re.finditer(
        r"(?im)^(?:therefore,?\s+)?(?:the\s+)?final order(?:\s+(?:is|should be)\b\s*:?|\s*:)[ \t]*", text))
    if markers:
        for previous, current in zip(markers, markers[1:]):
            section = text[previous.end():current.start()].strip()
            # A Markdown section may precede the actual final answer.
            if re.match(r'(?:```|\[|\{|(?:Panel\s+)?[0-9])', section, re.I):
                raise ValueError("Multiple final orders")
        return _permutation(text[markers[-1].end():], count)
    # Some free-form explanations introduce a separate terminal JSON object.
    if not re.search(r"(?i)\bcandidate\b", text):
        tail = re.search(r'(?m)^\{\s*"order"\s*:', text)
        if tail and not re.search(r'[\[\]{}]', text[:tail.start()]) and '```' not in text:
            return _permutation(text[tail.start():], count)
    return _permutation(text, count)


def error_profile(prediction, target, raw, valid):
    raw = _plain(raw)
    wrong = [i for i, (a, b) in enumerate(zip(prediction or [], target)) if a != b]
    if not valid:
        category = "invalid_output"
    elif not wrong:
        category = "none"
    elif len(wrong) == 2 and wrong[1] == wrong[0] + 1:
        category = "local_adjacent_swap"
    elif 0 in wrong or len(target) - 1 in wrong:
        category = "boundary_or_transition"
    else:
        category = "other_permutation_error"
    candidates = []
    for label in ("A", "B"):
        match = re.search(rf"(?im)^[ \t]*Candidate {label}:[ \t]*([^\n]+)", raw)
        if match:
            try:
                candidates.append(_permutation(match[1], len(target)))
            except ValueError:
                continue
    distinct = len(candidates) == 2 and candidates[0] != candidates[1]
    return {
        "error_type": category,
        "evidence_sections": all(re.search(rf"(?im)^\s*{label}:", raw) for label in ("Evidence", "Relations")),
        "two_candidates": distinct,
        "selected_candidate": distinct and prediction in candidates,
        "has_comparison": bool(re.search(r"(?im)^\s*(?:Compare|Comparison):", raw)),
    }


def load_controls(directory, config, puzzles):
    previous = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    current = json.loads(json.dumps(config, default=str))
    keys = ("dataset_dir", "split", "adapter", "model_name", "model_revision", "load_in_4bit",
            "compute_dtype", "attn_implementation", "max_image_tokens", "min_pixels", "max_pixels",
            "max_new_tokens", "batch_size", "input_format")
    mismatches = [key for key in keys if previous.get(key) != current.get(key)]
    if previous.get("prompts", {}).get("direct") != current["prompts"]["direct"]:
        mismatches.append("direct prompt")
    if previous.get("presentation_controls") or previous.get("permutation_consistency") or mismatches:
        raise ValueError(f"Expected an original-layout Direct run, incompatible settings: {mismatches}")
    rows = {}
    with (directory / "metrics.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row.get("type") != "prediction" or row.get("condition") != "direct":
                continue
            pid = row["puzzle_id"]
            if pid in rows:
                raise ValueError(f"Duplicate control: {pid}")
            rows[pid] = row
    for p in puzzles:
        if rows.get(p.puzzle_id, {}).get("target") != p.reference_order:
            raise ValueError(f"Missing or incompatible control: {p.puzzle_id}")
    return rows


@torch.inference_mode()
def run_scheme_a(args, config):
    from Solver.train_qwen_vl_chapter_context import PuzzleCollator, load_model, load_puzzles

    device = torch.device(args.device)
    if device.type == "cpu" and args.load_in_4bit:
        raise ValueError("Use CUDA for 4-bit inference")
    dtype = getattr(torch, args.torch_dtype) if args.torch_dtype != "auto" else (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else
        torch.float16 if device.type == "cuda" else torch.float32
    )
    puzzles = load_puzzles(args.dataset_dir, args.split, panel_crops=True)
    if args.permutation_consistency or args.presentation_controls:
        puzzles = sorted(puzzles, key=lambda p: p.puzzle_id)
        if args.limit:
            puzzles = random.Random(args.seed).sample(puzzles, args.limit)
        config["puzzle_ids"] = [p.puzzle_id for p in puzzles]
    else:
        puzzles = puzzles[:args.limit]
    count = len(puzzles) * (1 + (len(FACTORS)-1)*args.matched_repeats if args.matched_repeats else
                            len(FACTORS) if args.presentation_controls else
                            8 if args.permutation_consistency else 1)
    prompt = (args.dataset_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    prefix, separator, _ = prompt.partition("Return a JSON object")
    if not separator:
        raise ValueError("Expected Scheme A prompt.txt with the JSON output instruction")
    prompts = {mode: prompt if mode == "direct" else prefix + instruction(mode) for mode in args.modes}
    config.update(prompts=prompts, input_format="composite-crops", compute_dtype=str(dtype))
    if args.matched_repeats:
        config["layout_protocol"] = "matched-v1"
    controls = load_controls(args.control_run, config, puzzles) if args.control_run else {}
    logger = ExperimentLogger(args.run_root / args.run_id, config)
    options = argparse.Namespace(**vars(args), revision=args.model_revision, resume_from_checkpoint=None, eval_only=True)
    model, processor = load_model(options, device, dtype)
    model.eval()
    results = {}
    for mode, question in prompts.items():
        collator = PuzzleCollator(processor, question, panel_crops=True)
        sums, errors = Counter(), Counter()
        groups = defaultdict(list)
        factor_groups = defaultdict(dict)
        collators = {(1, 2, 3, 4): collator}
        rows = variants(puzzles, args.seed) if args.permutation_consistency else ((p, {}) for p in puzzles)
        if args.presentation_controls:
            rows = presentation_variants(puzzles, args.seed, args.matched_repeats)
        for index, (puzzle, layout) in enumerate(rows, 1):
            if args.presentation_controls:
                labels = tuple(layout["crop_labels"])
                if labels not in collators:
                    collators[labels] = PuzzleCollator(processor, question, panel_crops=True, crop_labels=labels)
                collator = collators[labels]
            if controls and layout["factor"] == "control":
                cached = controls[puzzle.puzzle_id]
                raw = cached["raw_output"]
                generated = cached["metrics"]["generated_tokens"]
                elapsed = cached["metrics"]["latency_seconds"]
                layout["reused_from"] = str(args.control_run)
            else:
                started = perf_counter()
                inputs = collator.encode_prompt([puzzle], padding_side="left").to(device)
                with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda" and dtype != torch.float32):
                    output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
                tokens = output[:, inputs["input_ids"].shape[1]:]
                generated = tokens.size(1)
                raw = processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
                elapsed = perf_counter() - started
            target = [x - 1 for x in puzzle.reference_order]
            try:
                order = parse_rq4_order(raw, 4)
            except ValueError:
                order = None
            profile = error_profile(order, target, raw, order is not None)
            errors[profile["error_type"]] += 1
            metrics = ordering_metrics(order, target) if order else dict(
                exact_match=0., position_accuracy=0., pairwise_accuracy=0.)
            metrics.update(valid_output=order is not None, generated_tokens=generated,
                           latency_seconds=elapsed, reached_budget=generated == args.max_new_tokens)
            if layout:
                ids = layout["display_to_original"]
                original = [ids[i] for i in order] if order else None
                layout["original_prediction"] = original
                if args.presentation_controls:
                    edges = set(zip(target, target[1:]))
                    metrics["adjacency_f1"] = (len(edges.intersection(zip(order, order[1:]))) / 3
                                               if order else 0.)
                    key = (layout["factor"], layout["repeat"]) if layout.get("repeat") else layout["factor"]
                    factor_groups[puzzle.puzzle_id][key] = dict(layout, metrics=metrics)
                else:
                    groups[puzzle.puzzle_id].append((original, ids) if original else None)
            sums.update(metrics)
            sums.update({k: v for k, v in profile.items() if isinstance(v, bool)})
            logger.log_metrics({
                **layout, "type": "prediction", "condition": mode, "puzzle_id": puzzle.puzzle_id,
                "target": puzzle.reference_order, "prediction": [x + 1 for x in order] if order else None,
                "raw_output": raw, "metrics": metrics, **profile,
            })
            if index % 10 == 0:
                logger.log(f"{mode} {index}/{count}")
        results[mode] = {key: total / count for key, total in sums.items()}
        results[mode].update(count=count, errors=dict(errors))
        if groups:
            results[mode].update(summarize(groups))
        if factor_groups:
            results[mode]["by_factor"] = summarize_factors(factor_groups, args.matched_repeats)
        logger.log(f"{mode} {results[mode]}")
    return logger, results


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    run_dir = args.run_root / args.run_id
    config = dict(vars(args), task=TASK, experiment="RQ4_prompting", same_checkpoint=True, same_decoding_budget=True)
    if args.dataset_dir:
        logger, results = run_scheme_a(args, config)
    else:
        solver = build_solver(args)
        dataset = load_dataset(args.manifest, args.split, args)
        if not len(dataset):
            raise ValueError(f"manifest has no {args.split} samples")
        config.update(snapshot_checkpoint(args.checkpoint, run_dir))
        logger = ExperimentLogger(run_dir, config)
        results = {}
        for mode in args.modes:
            results[mode] = run_condition(
                solver, dataset, args, logger, condition=mode,
                prompt_factory=lambda panels, texts: build_messages(panels, texts, instruction=instruction(mode)),
                include_images=True, include_text=True, seed=args.seed, answer_parser=parse_rq4_order, extra=error_profile,
            )
            logger.log(f"{mode} {results[mode]}")
    logger.log_metrics({"type": "final", "experiment": "RQ4", "split": args.split, "results": results})
    (run_dir / "rq4_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
