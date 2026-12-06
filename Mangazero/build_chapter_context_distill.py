"""Build a four-panel chapter-context convergence set from local MangaZero pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import textwrap
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont

from Mangazero.build_dataset import clamp_bbox, load_page_image_from_raw, make_page_id
from Manga109.reading_order_utils import ReadingOrderError, physical_page_side, sort_bboxes_reading_order


ROOT = Path("Mangazero")
RAW = ROOT / "raw"
OUTPUT = ROOT / "output/chapter_context_4panel_distill"
WORK = ROOT / "output/chapter_context_4panel_distill_work"
SEED = 20261205
SIZES = {"train": 3000, "validation": 100}
BENCHMARKS = ("closed_model_4panel_100", "closed_model_4panel_100_v2")
WORKS = {"20th-century-boys", "ajin-demi-human", "claymore"}


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_rows(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def chapter_and_pages(annotation):
    parts = [urlsplit(annotation["meta"][key]).path.split("/")[-2:] for key in ("url1", "url2")]
    chapters = {chapter for chapter, _ in parts}
    pages = [name.split("-", 1)[-1].rsplit(".", 1)[0] for _, name in parts]
    chapter = parts[0][0] if len(chapters) == 1 else None
    return chapter, pages


def four_panel_windows(annotation):
    frames = [dict(frame, source_index=i) for i, frame in enumerate(annotation["frames"])]
    split_x = annotation["meta"]["width1"]
    try:
        ordered = sort_bboxes_reading_order(frames, 0, page_split_x=split_x, page_rtl=False)
    except ReadingOrderError:
        return []
    pages = defaultdict(list)
    for frame in ordered:
        pages[physical_page_side(frame["bbox"], split_x)].append(frame["source_index"])
    return [
        {"side": side, "indices": indices[start:start + 4], "start": start}
        for side, indices in pages.items()
        for start in range(len(indices) - 3)
    ]


def plan():
    reserved_spreads = set()
    for benchmark in BENCHMARKS:
        for row in read_rows(ROOT / "output" / f"{benchmark}_local_answers.jsonl"):
            reserved_spreads.add(row.get("source_image_path") or f"20th-century-boys/{row['source_spread']:03}.jpg")
            for number in row.get("context_evidence_pages", row.get("context_evidence_spreads", [])):
                reserved_spreads.add(f"20th-century-boys/{number:03}.jpg")
    for row in read_rows(ROOT / "output/mangazero_human_4panel_chapter_context.jsonl"):
        reserved_spreads.add(row["source_image_path"])
        reserved_spreads.update(row.get("context_source_spreads", []))

    chapter_spreads = defaultdict(list)
    reserved_chapters = set()
    page_uses = Counter()
    for entry in read_rows(RAW / "manifest.jsonl"):
        work = entry["image_path"].split("/")[0]
        if work not in WORKS:
            continue
        annotation = json.loads((RAW / entry["annotation_path"]).read_text(encoding="utf-8"))
        chapter, pages = chapter_and_pages(annotation)
        page_uses.update(pages)
        if not chapter:
            continue
        if entry["image_path"] in reserved_spreads:
            reserved_chapters.add((work, chapter))
        chapter_spreads[work, chapter].append({
            "source_image_path": entry["image_path"],
            "annotation_path": entry["annotation_path"],
            "page_hashes": pages,
            "windows": four_panel_windows(annotation),
        })

    candidate_chapters = []
    for (work, chapter), spreads in sorted(chapter_spreads.items()):
        if (work, chapter) in reserved_chapters:
            continue
        spreads = sorted(
            (spread for spread in spreads if all(page_uses[p] == 1 for p in spread["page_hashes"])),
            key=lambda spread: spread["source_image_path"],
        )
        if len(spreads) < 5:
            continue
        # Sample evidence throughout the chapter and reserve its complete spreads.
        evidence_indices = set(range(0, len(spreads), 5))
        questions = [
            dict(window, **{key: value for key, value in spread.items() if key != "windows"})
            for index, spread in enumerate(spreads) if index not in evidence_indices
            for window in spread["windows"]
        ]
        if questions:
            candidate_chapters.append({
                "work": work,
                "chapter_hash": chapter,
                "evidence": [
                    {key: value for key, value in spreads[i].items() if key != "windows"}
                    for i in sorted(evidence_indices)
                ],
                "questions": questions,
            })
    candidate_chapters.sort(key=lambda item: (-len(item["questions"]), item["work"], item["chapter_hash"]))
    rng = random.Random(SEED)
    selected = []
    for split, count in reversed(list(SIZES.items())):
        pool = [chapter for chapter in candidate_chapters if split == "train" or chapter["work"] == "20th-century-boys"]
        if split == "validation":
            # Use multiple held-out chapters from the same series as the v2 benchmark.
            pool = rng.sample(pool[:30], k=6)
        for chapter in pool:
            questions = chapter["questions"]
            if split == "validation":
                questions = rng.sample(questions, k=min(len(questions), 20))
            if len(questions) > count:
                questions = rng.sample(questions, count)
            selected.append(dict(chapter, split=split, questions=questions))
            candidate_chapters.remove(chapter)
            count -= len(questions)
            if count == 0:
                break
        if count:
            raise ValueError(f"{split} needs {count} more unique windows")
    for n, chapter in enumerate(selected, start=1):
        chapter["chapter_id"] = f"C{n:03d}"
    WORK.mkdir(parents=True, exist_ok=True)
    write_rows(WORK / "plan.jsonl", selected)
    print(Counter((chapter["split"], chapter["work"]) for chapter in selected))
    print(Counter(chapter["split"] for chapter in selected for _ in chapter["questions"]))


def load_annotation(entry):
    return json.loads((RAW / entry["annotation_path"]).read_text(encoding="utf-8"))


def collect_ocr(ocr_device, model_dir):
    import torch  # Load its Windows runtime before PaddleOCR imports ModelScope.
    import numpy as np
    from paddleocr import PaddleOCR

    names = ["PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"]
    ocr = PaddleOCR(
        text_detection_model_name=names[0], text_recognition_model_name=names[1],
        text_detection_model_dir=str(model_dir / names[0]),
        text_recognition_model_dir=str(model_dir / names[1]),
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=ocr_device,
    )
    chapters = read_rows(WORK / "plan.jsonl")
    for kind in ("evidence", "puzzles"):
        for chapter in chapters:
            destination = WORK / kind / f"{chapter['chapter_id']}.jsonl"
            if destination.exists():
                continue
            destination.parent.mkdir(exist_ok=True)
            rows = []
            entries = chapter["evidence"] if kind == "evidence" else list({
                entry["source_image_path"]: entry for entry in chapter["questions"]
            }.values())
            for entry in entries:
                annotation = load_annotation(entry)
                with load_page_image_from_raw(annotation, RAW) as spread:
                    split_x = annotation["meta"]["width1"]
                    lines = []
                    for left, right in [(0, split_x), (split_x, spread.width)]:
                        panel = np.asarray(spread.crop((left, 0, right, spread.height)))
                        for result in ocr.predict(panel):
                            for text, score, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"]):
                                if score >= 0.7 and text.strip():
                                    x0, y0, x1, y1 = map(int, box)
                                    lines.append({"text": text.strip(), "bbox": [x0 + left, y0, x1 + left, y1]})
                    row = {"source_image_path": entry["source_image_path"], "lines": lines}
                    if kind == "evidence":
                        row["captions"] = [
                            frame["caption"] for frame in annotation["frames"] if frame.get("caption")
                        ]
                    rows.append(row)
            write_rows(destination, rows)
            print(kind, chapter["chapter_id"], len(rows), flush=True)


def font(size, *, bold=False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)


def wrap(draw, value, face, width):
    lines = []
    current = ""
    for word in value.split():
        combined = f"{current} {word}".strip()
        if current and draw.textlength(combined, font=face) > width:
            lines.append(current)
            current = ""
        if draw.textlength(word, font=face) > width:
            lines.extend(textwrap.wrap(word, max(1, int(width / face.size))))
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def render(path, puzzle_id, summary, panels, transcripts):
    width, panel_size, left, gap = 1212, 288, 12, 12
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    body, small = font(19), font(14)
    summary_lines = wrap(measure, summary, body, width - left * 2)
    panel_top = 105 + 23 * len(summary_lines)
    notes = [wrap(measure, f"Text: {value}", small, panel_size) if value else [] for value in transcripts]
    height = max(538, panel_top + panel_size + 30 + 17 * max(map(len, notes)))
    image = Image.new("RGB", (width, height), "#e8e8e8")
    draw = ImageDraw.Draw(image)
    draw.text((left, 10), f"Puzzle {puzzle_id}", font=font(19, bold=True), fill="black")
    draw.text((left, 46), "Chapter context", font=small, fill="black")
    draw.multiline_text((left, 65), "\n".join(summary_lines), font=body, fill="black", spacing=3)
    for index, (panel, note) in enumerate(zip(panels, notes)):
        x = left + index * (panel_size + gap)
        draw.text((x, panel_top - 20), f"Panel {index + 1}", font=small, fill="black")
        scale = panel_size / max(panel.size)
        resized = panel.resize(tuple(max(1, round(side * scale)) for side in panel.size), Image.Resampling.LANCZOS)
        draw.rectangle((x, panel_top, x + panel_size - 1, panel_top + panel_size - 1), fill="black")
        image.paste(resized, (x + (panel_size - resized.width) // 2, panel_top + (panel_size - resized.height) // 2))
        draw.multiline_text((x, panel_top + panel_size + 9), "\n".join(note), font=small, fill="black", spacing=3)
    image.save(path, compress_level=3)


def transcript(lines, box):
    left, top, right, bottom = box
    selected = []
    for line in lines:
        x0, y0, x1, y1 = line["bbox"]
        if left <= (x0 + x1) / 2 < right and top <= (y0 + y1) / 2 < bottom:
            selected.append(line)
    selected.sort(key=lambda line: (line["bbox"][1], -line["bbox"][0]))
    return " / ".join(line["text"] for line in selected)


def build():
    chapters = read_rows(WORK / "plan.jsonl")
    summaries = {}
    for file in sorted(WORK.glob("synopses_*.jsonl")):
        for row in read_rows(file):
            if row["chapter_id"] in summaries:
                raise ValueError(f"Repeated synopsis for {row['chapter_id']}")
            summaries[row["chapter_id"]] = row["story_context"]
    if set(summaries) != {chapter["chapter_id"] for chapter in chapters}:
        raise ValueError(f"Missing chapter synopses: {sorted({c['chapter_id'] for c in chapters} - set(summaries))}")
    if len({value.casefold().strip() for value in summaries.values()}) != len(summaries):
        raise ValueError("Repeated chapter synopses")
    for synopsis in summaries.values():
        if not (18 <= len(synopsis.split()) <= 90) or re.search(r"\b(panel|puzzle)\s+\d", synopsis, re.I):
            raise ValueError(f"Invalid synopsis: {synopsis}")

    stats = defaultdict(Counter)
    rng = random.Random(SEED)
    display_orders = list(permutations(range(4)))
    records = defaultdict(list)
    validation_labels = []
    provenance = []
    unique_windows = set()
    seen_pages = defaultdict(set)
    for split in SIZES:
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT / "local").mkdir(exist_ok=True)
    id_orders = {}
    for split, size in SIZES.items():
        cycles, remainder = divmod(size, len(display_orders))
        orders = display_orders * cycles + rng.sample(display_orders, remainder)
        rng.shuffle(orders)
        ids = list(range(1, size + 1))
        rng.shuffle(ids)
        id_orders[split] = iter(zip(ids, orders))
    for chapter in chapters:
        chapter_id, split = chapter["chapter_id"], chapter["split"]
        summary = summaries[chapter_id]
        ocr = {row["source_image_path"]: row["lines"] for row in read_rows(WORK / "puzzles" / f"{chapter_id}.jsonl")}
        grouped = defaultdict(list)
        for question in chapter["questions"]:
            grouped[question["source_image_path"]].append(question)
        for source_path, questions in grouped.items():
            annotation = load_annotation(questions[0])
            with load_page_image_from_raw(annotation, RAW) as spread:
                for question in questions:
                    number, permutation = next(id_orders[split])
                    prefix = "MZT" if split == "train" else "MZV"
                    puzzle_id = f"{prefix}{number:04d}"
                    reference_order = [permutation.index(i) + 1 for i in range(4)]
                    cuts = [question["indices"][i] for i in permutation]
                    source_ids = [f"{make_page_id(source_path)}_panel_{i:03d}" for i in cuts]
                    key = tuple(sorted(source_ids))
                    if key in unique_windows:
                        raise ValueError(f"Repeated source window: {key}")
                    unique_windows.add(key)
                    seen_pages[split].update(question["page_hashes"])
                    boxes = [clamp_bbox(annotation["frames"][i]["bbox"], *spread.size) for i in cuts]
                    crops = [spread.crop(box) for box in boxes]
                    texts = [transcript(ocr[source_path], box) for box in boxes]
                    image_file = f"images/{split}/{puzzle_id}.png"
                    render(OUTPUT / image_file, puzzle_id, summary, crops, texts)
                    row = {"puzzle_id": puzzle_id, "image_file": image_file, "story_context": summary}
                    if split == "train":
                        row["reference_order"] = reference_order
                    else:
                        validation_labels.append({"puzzle_id": puzzle_id, "reference_order": reference_order})
                    records[split].append(row)
                    provenance.append({
                        "puzzle_id": puzzle_id, "split": split, "chapter_id": chapter_id,
                        "source_image_path": source_path, "physical_page_side": question["side"],
                        "source_page_hash": question["page_hashes"][0 if question["side"] == "left" else 1],
                        "start_rank": question["start"], "displayed_source_panel_ids": source_ids,
                    })
                    stats[split]["with_ocr_text"] += int(any(texts))
                    stats[split][chapter["work"]] += 1
    if seen_pages["train"] & seen_pages["validation"]:
        raise ValueError("Repeated source pages across train and validation")
    for split, expected in SIZES.items():
        if len(records[split]) != expected:
            raise ValueError(f"Expected {expected} rows for {split}")
        write_rows(OUTPUT / f"{split}.jsonl", sorted(records[split], key=lambda row: row["puzzle_id"]))
    write_rows(OUTPUT / "local/validation_answers.jsonl", sorted(validation_labels, key=lambda row: row["puzzle_id"]))
    write_rows(OUTPUT / "local/provenance.jsonl", sorted(provenance, key=lambda row: row["puzzle_id"]))
    write_rows(OUTPUT / "local/chapter_contexts.jsonl", [
        {"chapter_id": chapter["chapter_id"], "work": chapter["work"], "source_chapter_hash": chapter["chapter_hash"],
         "split": chapter["split"], "story_context": summaries[chapter["chapter_id"]],
         "context_evidence_spreads": [entry["source_image_path"] for entry in chapter["evidence"]]}
        for chapter in chapters
    ])
    print(dict(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "ocr", "build"))
    parser.add_argument("--ocr-device", default="gpu:0")
    parser.add_argument("--ocr-model-dir", type=Path, default=Path.home() / ".paddlex/official_models")
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "ocr":
        collect_ocr(args.ocr_device, args.ocr_model_dir)
    else:
        build()


if __name__ == "__main__":
    main()
