"""Plan once, then append immutable 3k MangaZero shards to the existing v2 set."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil

from Mangazero import build_chapter_context_distill as mz
from Solver.prepare_qwen_vl_pairwise_data import prepare

BASE = mz.CORRECTED_OUTPUT
ROOT = Path("experiments/rq1/mangazero")
STEP = 3000
SIZES = (3000, 6000, 9000, 12000)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(chapters, seed, increment=STEP, batches=3):
    """Disjoint questions, shared chapter evidence, balanced cross-page quota per increment."""
    rng = random.Random(seed)
    pool = sorted(chapters, key=lambda c: c["chapter_id"])
    rng.shuffle(pool)
    selected = {}
    for cross, quota in [(False, increment * 3 // 4), (True, increment // 4)]:
        candidates = []
        for c in pool:
            qs = [q for q in c["questions"] if (q["side"] == "cross_page") == cross]
            rng.shuffle(qs)
            candidates.extend((c, q) for q in qs)
        if len(candidates) < batches * quota:
            raise ValueError(f"cross_page={cross}: need {batches * quota}, found {len(candidates)}")
        for i, (c, q) in enumerate(candidates[:batches * quota]):
            key = c["chapter_id"]
            if key not in selected:
                selected[key] = dict(c, questions=[])
            selected[key]["questions"].append(dict(q, target=(2 + i // quota) * increment))
    return list(selected.values())


def plan(args, work):
    if work.exists():
        raise FileExistsError(f"Use a fresh root or reuse the existing plan: {work}")
    local = args.base / "local"
    contexts = mz.read_rows(local / "chapter_contexts.jsonl")
    blocked = {(c["work"], c["source_chapter_hash"]) for c in contexts}
    reserved = {r["source_image_path"] for r in mz.read_rows(local / "provenance.jsonl")}
    reserved.update(p for c in contexts for p in c["context_evidence_spreads"])
    if args.exclude_spreads:
        reserved.update(s.strip() for s in args.exclude_spreads.read_text().splitlines() if s.strip())
    else:
        print("No legacy exclusion list supplied. Only v2 splits and requested works are reserved.")
    raw = args.raw_dir
    groups, uses, protected = defaultdict(list), Counter(), set()
    entries = mz.read_rows(raw / "manifest.jsonl")
    missing = reserved - {e["image_path"] for e in entries}
    if missing:
        raise ValueError(f"Unknown reserved spreads: {sorted(missing)[:3]}")
    for item in entries:
        path = item["image_path"]
        title = path.split("/")[0]
        annotation = mz.load_annotation(item, raw)
        chapter, pages = mz.chapter_and_pages(annotation)
        key = (title, chapter)
        uses.update(pages)
        if path in reserved:
            blocked.add(key)
        groups[key].append(dict(source_image_path=path, annotation_path=item["annotation_path"],
                                page_hashes=pages))
    # Compare actual image bytes too, since different source URLs can contain the same page.
    def hashes(spread):
        files = mz.load_annotation(spread, raw)["_local_pages"]
        return {fingerprint(raw / files[k]) for k in ("url1_path", "url2_path")}

    for key in blocked:
        for spread in groups.get(key, []):
            protected.update(hashes(spread))
    chapters = []
    for (title, chapter), spreads in groups.items():
        if not chapter or (title, chapter) in blocked or title in args.exclude_work:
            continue
        spreads = sorted((s for s in spreads if all(uses[p] == 1 for p in s["page_hashes"])),
                         key=lambda s: s["source_image_path"])
        if len(spreads) < 5:
            continue
        evidence = spreads[::5]
        questions = []
        for i, s in enumerate(spreads):
            if i % 5:
                windows = mz.four_panel_windows(mz.load_annotation(s, raw), include_cross_page=True)
                questions.extend(dict(q, **s) for q in windows)
        if questions:
            chapters.append(dict(work=title, chapter_hash=chapter, chapter_id=f"RQ{len(chapters):05}",
                                 split="train", questions=questions, evidence=evidence))
    checked = set()
    while True:
        chosen = select(chapters, args.seed)
        conflicts = set()
        for c in chosen:
            if c["chapter_id"] in checked:
                continue
            checked.add(c["chapter_id"])
            unique = {s["source_image_path"]: s for s in c["evidence"] + c["questions"]}
            if any(hashes(s) & protected for s in unique.values()):
                conflicts.add(c["chapter_id"])
        if not conflicts:
            break
        chapters = [c for c in chapters if c["chapter_id"] not in conflicts]
    work.mkdir(parents=True)
    mz.write_rows(work / "plan.jsonl", chosen)
    config = dict(seed=args.seed, exclude_work=args.exclude_work,
                  legacy_exclusions=bool(args.exclude_spreads), base_hash=fingerprint(args.base / "train.jsonl"),
                  raw_hash=fingerprint(raw / "manifest.jsonl"), plan_hash=fingerprint(work / "plan.jsonl"))
    (work / "config.json").write_text(json.dumps(config, indent=2))
    print(len(chosen), "new chapters", Counter(c["work"] for c in chosen))


def summarize(work, model_path, batch_size, through):
    """Local model only. Persist each completed batch so a failed run can resume."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = work / "synopses_auto.jsonl"
    rows = mz.read_rows(cache) if cache.exists() else []
    done = {r["chapter_id"] for r in rows}
    remaining = [c for c in mz.read_rows(work / "plan.jsonl") if c["chapter_id"] not in done
                 and any(q["target"] <= through for q in c["questions"])]
    if not remaining:
        return
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype="auto",
                                                 device_map="auto").eval()
    for start in range(0, len(remaining), batch_size):
        batch = remaining[start:start + batch_size]
        prompts = []
        for c in batch:
            evidence = mz.read_rows(work / "evidence" / (c["chapter_id"] + ".jsonl"))
            text = "\n".join(line["text"] for page in evidence for line in page["lines"])
            if not text.strip():
                text = "\n".join(cap for page in evidence for cap in page["captions"])
            if not text.strip():
                raise ValueError(f"No evidence for {c['chapter_id']}. Supply a reviewed summary in {cache}.")
            prompt = ("Use only the comic excerpts below. Write an English chapter synopsis of 30 to 65 "
                      "words describing the characters, setting and conflict. Omit unsupported details, "
                      "panel or page numbers, credits and direct quotes. Output plain prose only.\n" + text[:8000])
            prompts.append(tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False))
        inputs = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        for c, out in zip(batch, tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)):
            rows.append(dict(chapter_id=c["chapter_id"], story_context=" ".join(out.split()),
                             summary_model=str(model_path)))
        mz.write_rows(cache, rows)
        print("Summaries", len(rows), flush=True)


def append_shard(args, work, size, seed):
    shard = args.root / f"add_{size}"
    if (shard / "pairwise_assets.jsonl").exists():
        return shard
    cache = work / str(size)
    cache.mkdir(exist_ok=True)
    (cache / "puzzles").mkdir(exist_ok=True)
    chapters = []
    for c in mz.read_rows(work / "plan.jsonl"):
        qs = [q for q in c["questions"] if q["target"] == size]
        if qs:
            chapters.append(dict(c, questions=qs))
            name = c["chapter_id"] + ".jsonl"
            shutil.copyfile(work / "puzzles" / name, cache / "puzzles" / name)
    mz.write_rows(cache / "plan.jsonl", chapters)
    summaries = mz.read_rows(work / "synopses_auto.jsonl")
    if any(re.search(r"</?think>", r["story_context"]) for r in summaries):
        raise ValueError("Review invalid synopsis output")
    mz.write_rows(cache / "synopses_batch.jsonl", summaries)
    mz.build(shard, cache, {"train": STEP}, raw_dir=args.raw_dir, train_offset=size - STEP, seed=seed + size)
    prepare(argparse.Namespace(dataset_dir=shard, work_dir=cache, raw_dir=args.raw_dir))
    return shard


def merge(base, shards, dest):
    """Reference immutable images and crops via relative paths. Never edit v2."""
    if dest.exists():
        raise FileExistsError(dest)
    local = dest / "local"
    local.mkdir(parents=True)
    shutil.copyfile(base / "prompt.txt", dest / "prompt.txt")
    manifests = defaultdict(list)
    contexts, assets, sources = {}, [], []
    for root in [base, *shards]:
        def relative(path):
            return Path(os.path.relpath(root / path, dest)).as_posix()
        for split in (["train", "validation", "test"] if root == base else ["train"]):
            for r in mz.read_rows(root / f"{split}.jsonl"):
                manifests[split].append(dict(r, image_file=relative(r["image_file"])))
            if split != "train":
                name = f"{split}_answers.jsonl"
                shutil.copyfile(root / "local" / name, local / name)
        for r in mz.read_rows(root / "pairwise_assets.jsonl"):
            assets.append(dict(r, panel_files=[relative(p) for p in r["panel_files"]]))
        sources.extend(mz.read_rows(root / "local/provenance.jsonl"))
        for c in mz.read_rows(root / "local/chapter_contexts.jsonl"):
            if root != base:
                c["summary_source"] = "rq1_reserved_evidence"
            if contexts.setdefault(c["chapter_id"], c) != c:
                raise ValueError("Conflicting chapter summaries")
    for split, rows in manifests.items():
        mz.write_rows(dest / f"{split}.jsonl", rows)
    mz.write_rows(dest / "pairwise_assets.jsonl", assets)
    mz.write_rows(local / "provenance.jsonl", sources)
    mz.write_rows(local / "chapter_contexts.jsonl", list(contexts.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plan", "ocr", "summarize", "build", "verify"])
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--raw-dir", type=Path, default=Path("Data/Mangazero/raw"))
    p.add_argument("--exclude-work", action="append", default=[])
    p.add_argument("--exclude-spreads", type=Path, help="One source image path per line")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ocr-device", default="gpu:0")
    p.add_argument("--ocr-model-dir", type=Path, default=Path.home() / ".paddlex/official_models")
    p.add_argument("--summary-model", default="Qwen/Qwen3-8B")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--through", type=int, choices=SIZES, default=12000)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Batch size must be positive")
    work = args.root / "work"
    if args.stage == "plan":
        if args.through != 12000:
            p.error("Plan all increments together. Use --through for summarize, build and verify.")
        return plan(args, work)
    if args.stage == "verify":
        from experiment.RQ_1.scaling import verify
        previous = None
        for size in SIZES:
            if size <= args.through:
                previous = verify(args.base if size == STEP else args.root / str(size), size, previous)
        return
    config = json.loads((work / "config.json").read_text())
    if (config["plan_hash"] != fingerprint(work / "plan.jsonl")
            or config["base_hash"] != fingerprint(args.base / "train.jsonl")
            or config["raw_hash"] != fingerprint(args.raw_dir / "manifest.jsonl")):
        raise ValueError("Source or plan changed. Use a fresh root.")
    if args.stage == "ocr":
        return mz.collect_ocr(args.ocr_device, args.ocr_model_dir, work, raw_dir=args.raw_dir)
    if args.stage == "summarize":
        return summarize(work, args.summary_model, args.batch_size, args.through)
    if args.through > STEP:
        marker = work / "built_summaries.json"
        cache = work / "synopses_auto.jsonl"
        # A later increment may add chapters, but the text already rendered must stay unchanged.
        old = json.loads(marker.read_text()) if marker.exists() else {}
        current = {r["chapter_id"]: r["story_context"] for r in mz.read_rows(cache)}
        if any(current.get(k) != v for k, v in old.items()):
            raise ValueError("Previously built summaries changed. Use a fresh root.")
    shards = []
    for size in SIZES[1:]:
        if size <= args.through:
            shards.append(append_shard(args, work, size, config["seed"]))
            dest = args.root / str(size)
            if not dest.exists():
                temp = args.root / f"{size}.building"
                merge(args.base, shards, temp)
                temp.rename(dest)
            for c in mz.read_rows(shards[-1] / "local/chapter_contexts.jsonl"):
                old[c["chapter_id"]] = c["story_context"]
            marker.write_text(json.dumps(old, indent=2))
            print("Dataset", dest)


if __name__ == "__main__":
    main()
