"""Build the COMIX four-panel convergence dataset from local raw pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

from PIL import Image

from Manga109.reading_order_utils import ReadingOrderError, sort_bboxes_reading_order
from Mangazero.build_chapter_context_distill import read_rows, render, write_rows


RAW = Path("Data/comix/raw")
ROOT = Path("comix/output")
OUTPUT = ROOT / "chapter_context_4panel_distill"
WORK = ROOT / "chapter_context_4panel_distill_work"
SEED = 20261205
SIZES = {"train": 3000, "validation": 100}


def ordered_panels(meta):
    width, height = (meta["image"][key] for key in ("width", "height"))
    if width >= height:
        return []
    found = meta["detections"]["fasterrcnn"]["panels"]
    if len(found) < 4:
        return []
    panels = []
    for index, detection in enumerate(found):
        x0, y0, x1, y1 = map(round, detection["bbox"])
        box = [max(0, x0), max(0, y0), min(width, x1), min(height, y1)]
        if box[2] - box[0] < 40 or box[3] - box[1] < 40:
            return []
        panels.append({"index": index, "bbox": box})
    try:
        ordered = sort_bboxes_reading_order(panels, height, rtl=False)
        # Reject layouts whose order is sensitive to small detection offsets.
        inset = [dict(p, bbox=[v + d for v, d in zip(p["bbox"], (5, 5, -5, -5))]) for p in panels]
        if [p["index"] for p in sort_bboxes_reading_order(inset, height, rtl=False)] != [
            p["index"] for p in ordered
        ]:
            return []
        return ordered
    except ReadingOrderError:
        return []


def plan():
    old_pages = {
        row["source_image_path"] for row in read_rows(ROOT / "closed_model_4panel_100_local_answers.jsonl")
    }
    old_pages.update(
        f"pages/{i:06d}/page.jpg"
        for row in read_rows(ROOT / "closed_model_4panel_100_local_answers.jsonl")
        for i in row["context_evidence_pages"]
    )
    books = defaultdict(list)
    for row in read_rows(RAW / "manifest.jsonl"):
        meta = json.loads((RAW / row["annotation_path"]).read_text(encoding="utf-8"))["metadata"]
        books[meta["book_id"]].append((row["url1_path"], meta))
    excluded_books = {book for book, pages in books.items() if any(path in old_pages for path, _ in pages)}

    chapters = []
    used_hashes = set()
    for book, pages in sorted(books.items()):
        if book in excluded_books:
            continue
        stories = []
        for path, meta in sorted(pages, key=lambda p: (p[1]["page_number"], p[0])):
            if meta["page_class"] == "first-page":
                stories.append([])
            if stories and meta["page_class"] in {"first-page", "story"}:
                stories[-1].append((path, meta))
        for story in stories:
            if len(story) < 4:
                continue
            start_path, start = story[0]
            # Use the title/opening page plus one middle page for an independent synopsis.
            evidence = [start_path, story[len(story) // 2][0]]
            candidates = []
            for path, meta in story:
                if path in evidence:
                    continue
                panels = ordered_panels(meta)
                if not panels:
                    continue
                page_hash = hashlib.sha256((RAW / path).read_bytes()).hexdigest()
                if page_hash in used_hashes:
                    continue
                used_hashes.add(page_hash)
                candidates.extend(
                    dict(source_image_path=path, page_number=meta["page_number"], source_page_hash=page_hash,
                         start_rank=i, panels=panels[i:i + 4])
                    for i in range(len(panels) - 3)
                )
            if candidates:
                chapters.append(dict(chapter_id=f"{book}_p{start['page_number']:03d}", book_id=book,
                                     evidence=evidence, questions=candidates))

    rng = random.Random(SEED)
    chapters.sort(key=lambda c: (-len(c["questions"]), c["chapter_id"]))
    selected = []
    val_books = set()
    val_pool = [c for c in chapters if len(c["questions"]) >= 10]
    for chapter in rng.sample(val_pool, len(val_pool)):
        if chapter["book_id"] in val_books:
            continue
        val_books.add(chapter["book_id"])
        selected.append(dict(chapter, split="validation", questions=rng.sample(chapter["questions"], 10)))
        if len(val_books) == 10:
            break
    if len(val_books) != 10:
        raise ValueError("Need ten held-out books with at least ten windows each")
    remaining = SIZES["train"]
    for chapter in chapters:
        if chapter["book_id"] in val_books:
            continue
        questions = chapter["questions"]
        if len(questions) > remaining:
            questions = rng.sample(questions, remaining)
        selected.append(dict(chapter, split="train", questions=questions))
        remaining -= len(questions)
        if not remaining:
            break
    if remaining:
        raise ValueError(f"Training needs {remaining} more windows")
    WORK.mkdir(parents=True, exist_ok=True)
    write_rows(WORK / "plan.jsonl", selected)
    print(Counter(chapter["split"] for chapter in selected))


def collect_ocr(chapters, device):
    import torch  # Load the Windows CUDA runtime before PaddleOCR.
    from paddleocr import PaddleOCR

    model_dir = Path.home() / ".paddlex/official_models"
    model = PaddleOCR(
        text_detection_model_name="PP-OCRv6_medium_det",
        text_detection_model_dir=str(model_dir / "PP-OCRv6_medium_det"),
        text_recognition_model_name="PP-OCRv6_medium_rec",
        text_recognition_model_dir=str(model_dir / "PP-OCRv6_medium_rec"),
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=device,
    )
    for kind in ("evidence", "puzzles"):
        cache = WORK / kind
        cache.mkdir(exist_ok=True)
        for n, chapter in enumerate(chapters, 1):
            destination = cache / f"{chapter['chapter_id']}.jsonl"
            if destination.is_file():
                continue
            paths = chapter["evidence"] if kind == "evidence" else sorted({
                q["source_image_path"] for q in chapter["questions"]
            })
            rows = []
            for path in paths:
                lines = []
                for result in model.predict(str(RAW / path)):
                    lines.extend(
                        {"bbox": list(map(int, box)), "text": " ".join(value.split())}
                        for box, value, score in zip(result["rec_boxes"], result["rec_texts"], result["rec_scores"])
                        if score >= 0.7 and value.strip()
                    )
                rows.append(dict(source_image_path=path, lines=lines))
            write_rows(destination, rows)
            if n % 20 == 0 or n == len(chapters):
                print(kind, n, len(chapters), flush=True)


def transcript(lines, box):
    x0, y0, x1, y1 = box
    result = []
    for line in lines:
        a, b, c, d = line["bbox"]
        if x0 <= (a + c) / 2 < x1 and y0 <= (b + d) / 2 < y1:
            result.append(line)
    result.sort(key=lambda line: (line["bbox"][1], line["bbox"][0]))
    return " / ".join(line["text"] for line in result)


def summarize(chapters, model_dir, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pending_path = WORK / "synopses.jsonl"
    rows = read_rows(pending_path) if pending_path.exists() else []
    existing = {row["chapter_id"] for row in rows}
    pending = [c for c in chapters if c["chapter_id"] not in existing]
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    system = (
        "Write an English comic story synopsis in 2 to 3 sentences, 30 to 65 words. "
        "Use the OCR excerpts from two source pages only as evidence. Summarize the characters, "
        "setting and conflict supported by the text. OCR lines can be noisy or out of order. "
        "Avoid unsupported names, chronology or outcomes. Omit credits, publisher information, "
        "direct quotations, page or panel numbers. Output plain synopsis text without a heading."
    )
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        chats = []
        for chapter in batch:
            snippets = []
            for page in read_rows(WORK / "evidence" / f"{chapter['chapter_id']}.jsonl"):
                lines = sorted(page["lines"], key=lambda line: (line["bbox"][1], line["bbox"][0]))
                snippets.append(" / ".join(line["text"] for line in lines)[:4200])
            chats.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": system},
                 {"role": "user", "content": "\n\n".join(snippets)}],
                tokenize=False, add_generation_prompt=True,
            ))
        encoded = tokenizer(chats, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            result = model.generate(**encoded, max_new_tokens=120, do_sample=False)
        texts = tokenizer.batch_decode(result[:, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        for chapter, value in zip(batch, texts):
            synopsis = " ".join(value.split()).strip('"')
            rows.append(dict(chapter_id=chapter["chapter_id"], story_context=synopsis))
        write_rows(pending_path, rows)
        print("synopses", len(rows), len(chapters), flush=True)


def build(chapters):
    synopsis_rows = read_rows(WORK / "synopses.jsonl")
    synopses = {r["chapter_id"]: r["story_context"].strip() for r in synopsis_rows}
    if set(synopses) != {c["chapter_id"] for c in chapters} or len(synopses) != len(synopsis_rows):
        raise ValueError("Need exactly one synopsis for each story in the plan")
    review_file = WORK / "reviewed_validation_synopses.jsonl"
    reviewed = {}
    if review_file.exists():
        reviewed = {r["chapter_id"]: r["story_context"] for r in read_rows(review_file)}
        if set(reviewed) != {c["chapter_id"] for c in chapters if c["split"] == "validation"}:
            raise ValueError("Reviewed synopses must match the validation stories")
        synopses.update(reviewed)
    if len(set(synopses.values())) != len(synopses):
        raise ValueError("Repeated synopses")
    for chapter_id, synopsis in synopses.items():
        # Some generations append an unrelated passage in another language.
        synopsis = re.split(r"[\u3400-\u9fff\ufffd]", synopsis, maxsplit=1)[0].strip()
        if (
            not 18 <= len(synopsis.split()) <= 90
            or not synopsis.endswith((".", "!", "?"))
            or re.search(r"\b(panel|puzzle)\s+\d", synopsis, re.I)
        ):
            raise ValueError(f"Invalid synopsis for {chapter_id}: {synopsis}")
        synopses[chapter_id] = synopsis

    rng = random.Random(SEED)
    records = defaultdict(list)
    validation_labels = []
    provenance = []
    windows = set()
    stats = defaultdict(Counter)
    displays = list(permutations(range(4)))
    (OUTPUT / "local").mkdir(parents=True, exist_ok=True)
    for split, size in SIZES.items():
        subset = [c for c in chapters if c["split"] == split]
        if sum(len(c["questions"]) for c in subset) != size:
            raise ValueError(f"Unexpected {split} manifest size")
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
        cycles, remainder = divmod(size, len(displays))
        orders = displays * cycles + rng.sample(displays, remainder)
        rng.shuffle(orders)
        ids = list(range(1, size + 1))
        rng.shuffle(ids)
        assignments = iter(zip(ids, orders))
        for chapter in subset:
            cid = chapter["chapter_id"]
            synopsis = synopses[cid]
            ocr = {r["source_image_path"]: r["lines"] for r in read_rows(WORK / "puzzles" / f"{cid}.jsonl")}
            grouped = defaultdict(list)
            for question in chapter["questions"]:
                grouped[question["source_image_path"]].append(question)
            for path, questions in grouped.items():
                with Image.open(RAW / path) as source:
                    page = source.convert("RGB")
                for question in questions:
                    number, permutation = next(assignments)
                    puzzle_id = f"{'CXT' if split == 'train' else 'CXV'}{number:04d}"
                    reference = [permutation.index(rank) + 1 for rank in range(4)]
                    panels = [question["panels"][i] for i in permutation]
                    panel_ids = [f"{path}#{p['index']}" for p in panels]
                    window = tuple(sorted(panel_ids))
                    if window in windows:
                        raise ValueError(f"Duplicate window: {window}")
                    windows.add(window)
                    boxes = [p["bbox"] for p in panels]
                    texts = [transcript(ocr[path], bbox) for bbox in boxes]
                    image_file = f"images/{split}/{puzzle_id}.png"
                    render(OUTPUT / image_file, puzzle_id, synopsis, [page.crop(box) for box in boxes], texts)
                    row = dict(puzzle_id=puzzle_id, image_file=image_file, story_context=synopsis)
                    if split == "train":
                        row["reference_order"] = reference
                    else:
                        validation_labels.append(dict(puzzle_id=puzzle_id, reference_order=reference))
                    records[split].append(row)
                    provenance.append(dict(
                        puzzle_id=puzzle_id, split=split, chapter_id=cid, book_id=chapter["book_id"],
                        source_image_path=path, source_page_hash=question["source_page_hash"],
                        start_rank=question["start_rank"], displayed_source_panel_ids=panel_ids,
                        displayed_source_panel_bboxes=boxes,
                    ))
                    stats[split]["with_ocr"] += int(any(texts))
                    stats[split]["all_four_ocr"] += int(all(texts))
    by_id = lambda row: row["puzzle_id"]
    for split, rows in records.items():
        write_rows(OUTPUT / f"{split}.jsonl", sorted(rows, key=by_id))
    write_rows(OUTPUT / "local/validation_answers.jsonl", sorted(validation_labels, key=by_id))
    write_rows(OUTPUT / "local/provenance.jsonl", sorted(provenance, key=by_id))
    write_rows(OUTPUT / "local/chapter_contexts.jsonl", [
        dict(chapter_id=c["chapter_id"], book_id=c["book_id"], split=c["split"],
             story_context=synopses[c["chapter_id"]], context_evidence_pages=c["evidence"],
             summary_source="reviewed_ocr" if c["chapter_id"] in reviewed else "qwen2.5_3b_ocr")
        for c in chapters
    ])
    (OUTPUT / "prompt.txt").write_bytes(
        Path("Mangazero/output/chapter_context_4panel_distill/prompt.txt").read_bytes()
    )
    print(dict(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "ocr", "summarize", "build"))
    parser.add_argument("--ocr-device", default="gpu:0")
    parser.add_argument("--summary-model-dir", type=Path, default=WORK / "model")
    parser.add_argument("--summary-batch-size", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "ocr":
        collect_ocr(read_rows(WORK / "plan.jsonl"), args.ocr_device)
    elif args.stage == "summarize":
        summarize(read_rows(WORK / "plan.jsonl"), args.summary_model_dir, args.summary_batch_size)
    else:
        build(read_rows(WORK / "plan.jsonl"))


if __name__ == "__main__":
    main()
