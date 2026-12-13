"""Train and evaluate the four-panel Fast-Slow system."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from Solver.train_qwen_vl_pairwise import DEFAULT_MODEL, read_jsonl
from .core import ACTIONS, Config, run
from .data import DEFAULT_DATASET, partition, references
from .experiment import oracle, summarize
from .policy import calibrated_config, fit_policy, restore


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("sft", "cache", "train-policy", "infer", "score", "oracle"):
        p = commands.add_parser(name)
        p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--seed", type=int, default=42)
        if name in ("sft", "cache", "infer"):
            p.add_argument("--limit", type=int)
            p.add_argument("--model-name", default=DEFAULT_MODEL)
            p.add_argument("--revision")
            p.add_argument("--max-image-tokens", type=int, default=512)
            p.add_argument("--fast-input", choices=("composite-crops", "crops"), default="composite-crops")
            p.add_argument("--bidirectional", action="store_true", help="Average X/Y and reversed Y/X log odds")
            p.add_argument("--no-context", action="store_true")
            p.add_argument("--local-files-only", action="store_true")
            p.add_argument("--cpu", action="store_true")
            p.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
            p.set_defaults(resume_from_checkpoint=None, adapter=None, eval_only=name!="sft",
                           sinkhorn_loss_weight=0.)
        if name in ("cache", "infer"):
            p.add_argument("--adapter", type=Path)
            p.add_argument("--slow-adapter", type=Path, help="Optional separate Slow LoRA on the same base and processor")
        if name in ("sft", "train-policy"):
            p.add_argument("--epochs", type=int, default=3 if name=="sft" else 12)
            p.add_argument("--batch-size", type=int, default=1 if name=="sft" else 64)
            p.add_argument("--lr", type=float, default=.0001 if name=="sft" else .001)
        if name == "sft":
            p.add_argument("--tasks", choices=("joint","fast","slow"), default="joint")
            p.add_argument("--accum", type=int, default=8)
            p.add_argument("--lora-rank", type=int, default=16)
        if name in ("cache", "infer", "score"):
            p.add_argument("--split", choices=("train","validation","test") if name=="cache"
                           else ("validation","test"), default="validation")
        if name == "cache":
            p.add_argument("--role", choices=("policy","calibrate"))
        if name in ("train-policy","oracle"):
            p.add_argument("--cache", type=Path, required=True)
        if name == "train-policy":
            p.add_argument("--calibration", type=Path, required=True)
            p.add_argument("--ppo-epochs", type=int, default=0)
            p.add_argument("--graph", action="store_true")
        if name in ("train-policy","infer","oracle"):
            p.add_argument("--cost-weight", type=float, default=.04)
            p.add_argument("--beta", type=float, help="Fixed Fast prior weight, otherwise calibrated by train-policy")
            p.add_argument("--objective", choices=("pairwise","exact","mixed"), default="pairwise")
            p.add_argument("--fast-temperature", type=float, help="Override Fast calibration (default: fit on calibration chapters)")
        if name == "oracle":
            p.add_argument("--random-trials", type=int, default=3)
        if name in ("infer","oracle"):
            p.add_argument("--policy", type=Path, help="Also restores calibration for baseline comparisons")
        if name == "infer":
            p.add_argument("--cache", type=Path, help="Replay selected queries instead of running the VLM")
            p.add_argument("--mode", choices=("fast","random","heuristic","fixed","policy","policy-fixed","six","review"),
                           default="heuristic")
            p.add_argument("--budget", type=int, choices=(0,1,2), default=2)
        if name == "score":
            p.add_argument("--predictions", type=Path, required=True)
            p.add_argument("--allow-subset", action="store_true")
    return root


def adapter_digest(adapter):
    # Hash the actual adapter contents, including processor/tokenizer and training configuration.
    digest = sha256()
    if adapter:
        for path in sorted(p for p in adapter.iterdir() if p.is_file() and p.suffix in
                           (".safetensors", ".bin", ".json", ".jinja", ".txt", ".model")):
            digest.update(path.name.encode())
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024*1024), b""):
                    digest.update(chunk)
    return digest.hexdigest() if adapter else None


def signature(args):
    return {"version": 2, "model": args.model_name, "revision": args.revision,
            "fast_input": args.fast_input, "bidirectional": args.bidirectional,
            "adapter": adapter_digest(args.adapter), "slow_adapter": adapter_digest(args.slow_adapter),
            "no_context": args.no_context, "image_tokens": args.max_image_tokens, "nf4": args.load_in_4bit}


def dataset_key(dataset):
    digest = sha256()
    for name in ("train.jsonl","validation.jsonl","test.jsonl","pairwise_assets.jsonl"):
        path = dataset / name
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def read_cache(path, split, role, dataset):
    with path.open(encoding="utf-8") as handle:
        meta = json.loads(next(handle))
        if (meta["split"], meta["role"], meta["dataset"]) != (split, role, dataset_key(dataset)):
            raise ValueError(f"Cache split, training role or dataset mismatch: {path}")
        rows = [json.loads(line) for line in handle if line.strip()]
    if meta["signature"].get("version") != 2:
        raise ValueError("Rebuild v1 caches with Fast permutation scores and visual features")
    if not rows or len(set(r["puzzle_id"] for r in rows)) != len(rows):
        raise ValueError(f"Empty cache or duplicate puzzle IDs in {path}")
    if any(len(r["queries"]) != len(ACTIONS) for r in rows) or len(rows) != meta["count"]:
        raise ValueError(f"Incomplete observation cache: {path}")
    return meta["signature"], rows


def write_line(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False, allow_nan=False)+"\n")


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "no_context", False) and args.fast_input != "crops":
        raise ValueError("Use --fast-input crops with --no-context: composites contain a printed synopsis")
    if getattr(args, "slow_adapter", None) and not args.adapter:
        raise ValueError("--slow-adapter requires --adapter for Fast")
    if any(getattr(args, k, 1) <= 0 for k in ("epochs","batch_size","lr","accum","max_image_tokens","lora_rank")):
        raise ValueError("Training parameters and token budgets must be positive")
    if getattr(args, "ppo_epochs", 0) < 0 or (getattr(args, "cpu", False) and args.load_in_4bit):
        raise ValueError("Check PPO epochs or use --cpu --no-load-in-4bit")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"Choose a new output path: {args.out}")

    if args.command == "sft":
        from .vlm import fit
        fit(args, partition(args.dataset, "train", "sft", args.limit))
        return
    if args.command == "score":
        rows = read_jsonl(args.predictions)
        refs = references(args.dataset, args.split)
        if not args.allow_subset and {r["puzzle_id"] for r in rows} != set(refs):
            raise ValueError("Prediction and reference IDs differ; use --allow-subset for a pilot")
        groups = defaultdict(list)
        meta = {r["puzzle_id"]: r for r in read_jsonl(args.dataset/"local/provenance.jsonl")}
        for row in rows:
            m = meta[row["puzzle_id"]]
            groups[m["window_type"]].append(row)
            groups[m["chapter_id"]].append(row)
        report = {"overall": summarize(rows, refs), "groups": {k: summarize(v, refs) for k,v in groups.items()}}
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["overall"], indent=2))
        return
    if args.command == "train-policy":
        sig, rows = read_cache(args.cache, "train", "policy", args.dataset)
        other, calibration = read_cache(args.calibration, "train", "calibrate", args.dataset)
        if other != sig:
            raise ValueError("Calibration and policy caches use different VLM settings")
        labels = references(args.dataset,"train")
        config = calibrated_config(calibration, labels, args.beta, args.cost_weight,
                                   args.fast_temperature, args.objective)
        print("Calibration:", config, flush=True)
        fit_policy(args, rows, labels, config, sig)
        return
    if args.command == "oracle":
        sig, rows = read_cache(args.cache, "validation", None, args.dataset)
        config = restore(args.policy,sig)[1] if args.policy else baseline_config(args)
        refs = references(args.dataset,"validation")
        gains = [oracle(row,refs[row["puzzle_id"]],config) for row in tqdm(rows)]
        one, two = np.mean(gains, axis=0)
        from .experiment import random_oracle
        report = {"validation_puzzles":len(rows),"one_step_net_gain":one,"two_step_net_gain":two}
        if args.random_trials:
            report["random_sign_control"] = random_oracle(rows, refs, config, args.random_trials, args.seed)
        args.out.write_text(json.dumps(report,indent=2), encoding="utf-8")
        return

    from .vlm import VLM
    role = getattr(args, "role", None)
    puzzles = partition(args.dataset, args.split, role, args.limit)
    cached = {}
    if args.command == "infer" and args.cache:
        sig, rows = read_cache(args.cache,args.split,None,args.dataset)
        cached = {r["puzzle_id"]:r for r in rows}
        if args.limit is None:
            puzzles = [p for p in puzzles if p.puzzle_id in cached]
        if not puzzles or any(p.puzzle_id not in cached for p in puzzles):
            raise ValueError("Requested puzzle IDs are missing from cache")
        vlm = None
    else:
        sig = signature(args)
        vlm = VLM(args)
    if args.command == "infer":
        policy, config = restore(args.policy,sig) if args.policy else (None,baseline_config(args))
        if args.mode in ("policy","policy-fixed") and policy is None:
            raise ValueError("--mode policy requires --policy")
        if args.mode == "review" and not args.budget:
            raise ValueError("Whole-group review takes one extra call")
    # A killed cache job may leave one truncated row. Resume only complete rows
    # from the same experiment, in exactly the original puzzle order.
    partial = args.out.with_name(args.out.name+".partial")
    header = None
    completed = 0
    if args.command == "cache":
        header = {"signature":sig,"split":args.split,"role":role,"count":len(puzzles),
                  "dataset":dataset_key(args.dataset)}
        if partial.exists():
            with partial.open("rb+") as saved:
                if json.loads(saved.readline()) != header:
                    raise ValueError("Partial cache belongs to a different experiment")
                while True:
                    start = saved.tell()
                    line = saved.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        saved.truncate(start)
                        break
                    previous = json.loads(line)
                    if (completed >= len(puzzles) or previous["puzzle_id"] != puzzles[completed].puzzle_id
                            or len(previous["queries"]) != len(ACTIONS)):
                        raise ValueError("Unexpected puzzle in partial cache")
                    completed += 1
    resume = header is not None and partial.exists()
    with partial.open("a" if resume else "x", encoding="utf-8") as handle:
        if header is not None and not resume:
            write_line(handle, header)
            handle.flush()
        for n,p in enumerate(tqdm(puzzles[completed:], initial=completed,total=len(puzzles)), start=completed):
            started = perf_counter()
            fast = cached[p.puzzle_id]["fast"] if cached else vlm.observe(p)
            if args.command == "cache":
                row = {"puzzle_id":p.puzzle_id, "fast":fast, "ocr":p.panel_ocr,
                       "queries":[vlm.observe(p,a) for a in range(len(ACTIONS))],
                       "review":vlm.observe(p,review=fast["order"])}
            else:
                def query(a):
                    return cached[p.puzzle_id]["queries"][a] if cached else vlm.observe(p,a)
                review = args.mode == "review"
                row = run(fast,p.panel_ocr,query,config,"fast" if review else args.mode,args.budget,
                          policy, args.seed+n)
                row.update(puzzle_id=p.puzzle_id, fast_response=fast, mode=args.mode, budget=args.budget)
                if review:
                    obs = cached[p.puzzle_id]["review"] if cached else vlm.observe(p,review=fast["order"])
                    row.update(order=obs["order"] if obs["valid"] else fast["order"],
                               trace=[{"review":obs}], queries=1, early_stop=False, cost=None,
                               tokens=fast["tokens"]+obs["tokens"], vlm_seconds=fast["seconds"]+obs["seconds"])
                row["replay"] = bool(cached)
                elapsed = perf_counter() - started
                row["seconds"] = elapsed + (row["vlm_seconds"] if cached else 0.)
            write_line(handle,row)
            handle.flush()
    partial.rename(args.out)


def baseline_config(args):
    return Config(1. if args.beta is None else args.beta, args.cost_weight, objective=args.objective,
                  fast_temperature=1. if args.fast_temperature is None else args.fast_temperature)


if __name__ == "__main__":
    main()
