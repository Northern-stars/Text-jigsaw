"""Build a four-panel chapter-context convergence set from local MangaZero pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import textwrap
from collections import Counter, defaultdict
from itertools import combinations, permutations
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
CORRECTED_OUTPUT = ROOT / "output/chapter_context_4panel_distill_v2"
CORRECTED_WORK = ROOT / "output/chapter_context_4panel_distill_v2_work"
CORRECTED_SIZES = {"train": 3000, "validation": 100, "test": 100}
PROMPT = (
    "This image shows a chapter synopsis and four shuffled comic panels labeled 1 to 4.\n"
    "Use the artwork, dialogue or narration, and chapter context to infer the original narrative "
    "reading order. Return the displayed labels from the first panel to the last, using each "
    "integer from 1 to 4 exactly once.\n"
    'Return a JSON object with one key, "order", whose value is the list of labels. Output JSON only.\n'
)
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


def benchmark_source_spreads():
    sources = set()
    for benchmark in BENCHMARKS:
        for row in read_rows(ROOT / "output" / f"{benchmark}_local_answers.jsonl"):
            sources.add(row.get("source_image_path") or f"20th-century-boys/{row['source_spread']:03}.jpg")
            sources.update(f"20th-century-boys/{number:03}.jpg" for number in row.get(
                "context_evidence_pages", row.get("context_evidence_spreads", []),
            ))
    for row in read_rows(ROOT / "output/mangazero_human_4panel_chapter_context.jsonl"):
        sources.add(row["source_image_path"])
        sources.update(row.get("context_source_spreads", []))
    return sources


def four_panel_windows(annotation, *, include_cross_page=False):
    frames = [dict(frame, source_index=i) for i, frame in enumerate(annotation["frames"])]
    split_x = annotation["meta"]["width1"]
    try:
        ordered = sort_bboxes_reading_order(frames, 0, page_split_x=split_x, page_rtl=False)
    except ReadingOrderError:
        return []
    if include_cross_page:
        url_parts = [urlsplit(annotation["meta"][key]).path.split("/") for key in ("url1", "url2")]
        page_numbers = [re.match(r"x?(\d+)[-_]", parts[-1]) for parts in url_parts]
        consecutive = (
            url_parts[0][-2] == url_parts[1][-2]
            and all(page_numbers)
            and int(page_numbers[1][1]) == int(page_numbers[0][1]) + 1
        )
        windows = []
        for start in range(len(ordered) - 3):
            frames_in_window = ordered[start:start + 4]
            sides = {physical_page_side(frame["bbox"], split_x) for frame in frames_in_window}
            is_cross_page = len(sides) == 2
            if is_cross_page and not consecutive:
                continue
            windows.append({
                "side": "cross_page" if is_cross_page else next(iter(sides)),
                "indices": [frame["source_index"] for frame in frames_in_window],
                "start": start,
            })
        return windows
    pages = defaultdict(list)
    for frame in ordered:
        pages[physical_page_side(frame["bbox"], split_x)].append(frame["source_index"])
    return [
        {"side": side, "indices": indices[start:start + 4], "start": start}
        for side, indices in pages.items()
        for start in range(len(indices) - 3)
    ]


def plan_corrected(output_dir, work_dir):
    """Rebuild continuous windows using existing chapter summaries and OCR."""
    if output_dir.resolve() == OUTPUT.resolve() or work_dir.resolve() == WORK.resolve():
        raise ValueError("Use separate paths for the rebuilt dataset and working cache")
    chapters = read_rows(WORK / "plan.jsonl")
    rng = random.Random(SEED)
    for chapter in chapters:
        original_questions = {q["source_image_path"]: q for q in chapter["questions"]}
        questions = []
        for ocr_page in read_rows(WORK / "puzzles" / f"{chapter['chapter_id']}.jsonl"):
            source_path = ocr_page["source_image_path"]
            entry = original_questions[source_path]
            annotation = load_annotation(entry)
            actual_chapter, page_hashes = chapter_and_pages(annotation)
            if actual_chapter != chapter["chapter_hash"] or page_hashes != entry["page_hashes"]:
                raise ValueError(f"Changed chapter/page identity: {source_path}")
            metadata = {key: entry[key] for key in ("source_image_path", "annotation_path", "page_hashes")}
            questions.extend(dict(window, **metadata) for window in four_panel_windows(
                annotation, include_cross_page=True,
            ))
        chapter["questions"] = questions

    # Hold out test chapters beyond the previous training and validation set.
    per_chapter = CORRECTED_SIZES["test"] // 5
    cross_per_chapter = per_chapter // 4
    reserved_chapters = {(chapter["work"], chapter["chapter_hash"]) for chapter in chapters}
    reserved_sources = benchmark_source_spreads()
    page_uses = Counter()
    raw_chapters = defaultdict(list)
    for entry in read_rows(RAW / "manifest.jsonl"):
        work = entry["image_path"].split("/")[0]
        if work not in WORKS:
            continue
        annotation = load_annotation(entry)
        chapter_hash, page_hashes = chapter_and_pages(annotation)
        page_uses.update(page_hashes)
        if entry["image_path"] in reserved_sources:
            reserved_chapters.add((work, chapter_hash))
        raw_chapters[work, chapter_hash].append({
            "source_image_path": entry["image_path"], "annotation_path": entry["annotation_path"],
            "page_hashes": page_hashes, "windows": four_panel_windows(annotation, include_cross_page=True),
        })
    test_pool = []
    for (work, chapter_hash), spreads in sorted(raw_chapters.items()):
        if work != "20th-century-boys" or not chapter_hash or (work, chapter_hash) in reserved_chapters:
            continue
        spreads = sorted((entry for entry in spreads if all(page_uses[h] == 1 for h in entry["page_hashes"])),
                         key=lambda entry: entry["source_image_path"])
        if len(spreads) < 5:
            continue
        evidence_indices = {0, len(spreads) // 2}
        questions = [dict(window, **{key: value for key, value in entry.items() if key != "windows"})
                     for index, entry in enumerate(spreads) if index not in evidence_indices
                     for window in entry["windows"]]
        if (sum(q["side"] == "cross_page" for q in questions) >= cross_per_chapter
                and sum(q["side"] != "cross_page" for q in questions) >= per_chapter - cross_per_chapter):
            test_pool.append({
                "work": work, "chapter_hash": chapter_hash, "split": "test", "questions": questions,
                "evidence": [{key: value for key, value in spreads[i].items() if key != "windows"}
                             for i in sorted(evidence_indices)],
            })
    if len(test_pool) < 5:
        raise ValueError("Need five eligible chapters for the test split")
    for index, chapter in enumerate(rng.sample(test_pool, 5), start=100):
        chapters.append(dict(chapter, chapter_id=f"C{index:03d}"))

    selected = []
    for split, size in CORRECTED_SIZES.items():
        pool = [chapter for chapter in chapters if chapter["split"] == split]
        if split == "train":
            cross_count = size // 4
            chosen = []
            for is_cross_page, count in ((True, cross_count), (False, size - cross_count)):
                candidates = [(chapter["chapter_id"], q) for chapter in pool for q in chapter["questions"]
                              if (q["side"] == "cross_page") == is_cross_page]
                if len(candidates) < count:
                    raise ValueError(f"{split}: need {count} windows, have {len(candidates)}")
                chosen.extend(rng.sample(candidates, count))
            by_chapter = defaultdict(list)
            for chapter_id, question in chosen:
                by_chapter[chapter_id].append(question)
            selected.extend(dict(chapter, questions=by_chapter[chapter["chapter_id"]])
                            for chapter in pool if by_chapter[chapter["chapter_id"]])
        else:
            if len(pool) != 5:
                raise ValueError(f"Need five held-out chapters for {split}")
            for chapter in pool:
                questions = []
                for is_cross_page, count in ((True, cross_per_chapter), (False, per_chapter - cross_per_chapter)):
                    candidates = [q for q in chapter["questions"] if (q["side"] == "cross_page") == is_cross_page]
                    questions.extend(rng.sample(candidates, count))
                rng.shuffle(questions)
                selected.append(dict(chapter, questions=questions))

    work_dir.mkdir(parents=True, exist_ok=True)
    previous_plan = work_dir / "plan.jsonl"
    if previous_plan.exists():
        previous = read_rows(previous_plan)
        old_test = {c["chapter_id"]: c for c in previous if c["split"] == "test"}
        new_test = {c["chapter_id"]: c for c in selected if c["split"] == "test"}
        if old_test != new_test:
            raise ValueError("The test plan changed. Use a new working directory for its OCR and synopses.")
    write_rows(work_dir / "plan.jsonl", selected)
    config = {"sizes": CORRECTED_SIZES, "cross_page_fraction": 0.25, "seed": SEED,
              "page_reading_direction": "ltr", "reading_direction": "rtl",
              "window_policy": "continuous_source_image"}
    (work_dir / "build_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for path in sorted(WORK.glob("synopses_*.jsonl")):
        shutil.copy2(path, work_dir / path.name)
    for kind in ("puzzles", "evidence"):
        (work_dir / kind).mkdir(exist_ok=True)
        for chapter in selected:
            name = f"{chapter['chapter_id']}.jsonl"
            source = WORK / kind / name
            if source.exists():
                shutil.copy2(source, work_dir / kind / name)
    print("planned", Counter(c["split"] for c in selected for _ in c["questions"]), flush=True)


def plan():
    reserved_spreads = benchmark_source_spreads()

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


def load_annotation(entry, raw_dir=RAW):
    return json.loads((raw_dir / entry["annotation_path"]).read_text(encoding="utf-8"))


def collect_ocr(ocr_device, model_dir, work_dir=WORK, *, raw_dir=RAW):
    import sys
    if sys.platform == "win32":
        import torch  # Load the Windows runtime before PaddleOCR imports ModelScope.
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
    chapters = read_rows(work_dir / "plan.jsonl")
    for kind in ("evidence", "puzzles"):
        for chapter in chapters:
            destination = work_dir / kind / f"{chapter['chapter_id']}.jsonl"
            if destination.exists():
                continue
            destination.parent.mkdir(exist_ok=True)
            rows = []
            entries = chapter["evidence"] if kind == "evidence" else list({
                entry["source_image_path"]: entry for entry in chapter["questions"]
            }.values())
            for entry in entries:
                annotation = load_annotation(entry, raw_dir)
                with load_page_image_from_raw(annotation, raw_dir) as spread:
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
    for family in (("arialbd.ttf", "arial.ttf"), ("Arial Bold.ttf", "Arial.ttf"),
                   ("LiberationSans-Bold.ttf", "LiberationSans-Regular.ttf"),
                   ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family[0 if bold else 1], size)
        except OSError:
            continue
    raise OSError("Install Arial, Liberation Sans or DejaVu Sans to render composites")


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
    summary_lines = wrap(measure, summary, body, width - left * 2) if summary else []
    panel_top = 105 + 23 * len(summary_lines) if summary else 54
    notes = [wrap(measure, f"Text: {value}", small, panel_size) if value else [] for value in transcripts]
    height = max(538 if summary else 0, panel_top + panel_size + 30 + 17 * max(map(len, notes)))
    image = Image.new("RGB", (width, height), "#e8e8e8")
    draw = ImageDraw.Draw(image)
    draw.text((left, 10), f"Puzzle {puzzle_id}", font=font(19, bold=True), fill="black")
    if summary:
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


def transcript(lines, box, dialogs=None):
    """Return panel OCR in manga reading order.

    OCR lines are detected independently of speech balloons.  Sorting all of
    them by page coordinates can interleave two balloons in the same panel.
    MangaZero annotations include balloon boxes, so assign each OCR line to its
    containing balloon first, order balloons right-to-left/top-to-bottom, and
    only use the old line ordering for text that has no matching annotation.
    """
    left, top, right, bottom = box
    selected = []
    for line in lines:
        x0, y0, x1, y1 = line["bbox"]
        if left <= (x0 + x1) / 2 < right and top <= (y0 + y1) / 2 < bottom:
            selected.append(line)
    if not selected:
        return ""
    if not dialogs:
        selected.sort(key=lambda line: (line["bbox"][1], -line["bbox"][0]))
        return " / ".join(line["text"] for line in selected)

    panel_dialogs = []
    for index, dialog in enumerate(dialogs):
        dialog_box = dialog.get("bbox") if isinstance(dialog, dict) else None
        if not isinstance(dialog_box, (list, tuple)) or len(dialog_box) < 4:
            continue
        dl, dt, dr, db = map(float, dialog_box[:4])
        if dr <= left or dl >= right or db <= top or dt >= bottom:
            continue
        panel_dialogs.append((index, (dl, dt, dr, db)))

    if not panel_dialogs:
        selected.sort(key=lambda line: (line["bbox"][1], -line["bbox"][0]))
        return " / ".join(line["text"] for line in selected)

    groups = {index: [] for index, _ in panel_dialogs}
    unmatched = []
    for line in selected:
        x0, y0, x1, y1 = map(float, line["bbox"])
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        containing = [
            ((dr - dl) * (db - dt), index)
            for index, (dl, dt, dr, db) in panel_dialogs
            if dl <= cx < dr and dt <= cy < db
        ]
        if containing:
            groups[min(containing)[1]].append(line)
        else:
            unmatched.append(line)

    dialog_items = [{"bbox": list(bbox), "dialog_index": index} for index, bbox in panel_dialogs]

    def ordered_dialogs(items):
        if len(items) <= 1:
            return items
        # Japanese manga speech bubbles prioritize right-to-left columns.
        # Within each column, read top-to-bottom. If the boxes do not separate
        # into columns, split by rows and recurse within each row.
        columns = geometric_groups(items, axis=0)
        if len(columns) > 1:
            return [item for column in reversed(columns) for item in ordered_dialogs(column)]
        rows = geometric_groups(items, axis=1)
        if len(rows) > 1:
            return [item for row in rows for item in ordered_dialogs(row)]
        raise ReadingOrderError("overlapping or inseparable dialogue boxes")

    def geometric_groups(items, axis):
        ordered = sorted(items, key=lambda item: (item["bbox"][axis], tuple(item["bbox"])))
        groups = []
        end = float("-inf")
        for item in ordered:
            start, stop = item["bbox"][axis], item["bbox"][axis + 2]
            if not groups or start >= end:
                groups.append([item])
                end = stop
            else:
                groups[-1].append(item)
                end = max(end, stop)
        return groups

    try:
        ordered_dialog_indices = [item["dialog_index"] for item in ordered_dialogs(dialog_items)]
    except ReadingOrderError:
        ordered_dialog_indices = [
            index for index, _ in sorted(
                panel_dialogs,
                key=lambda item: (-item[1][0], item[1][1], item[0]),
            )
        ]
    parts = []
    for index in ordered_dialog_indices:
        group = groups[index]
        if group:
            group.sort(key=lambda line: (line["bbox"][1], line["bbox"][0]))
            parts.append(" ".join(line["text"] for line in group))
    if unmatched:
        unmatched.sort(key=lambda line: (line["bbox"][1], -line["bbox"][0]))
        parts.extend(line["text"] for line in unmatched)
    return " || ".join(parts)


def build(output_dir=OUTPUT, work_dir=WORK, sizes=None, *, raw_dir=RAW, train_offset=0, seed=SEED):
    sizes = SIZES if sizes is None else sizes
    chapters = read_rows(work_dir / "plan.jsonl")
    summaries = {}
    for file in sorted(work_dir.glob("synopses_*.jsonl")):
        for row in read_rows(file):
            if row["chapter_id"] in summaries:
                raise ValueError(f"Repeated synopsis for {row['chapter_id']}")
            summaries[row["chapter_id"]] = row["story_context"]
    if not {chapter["chapter_id"] for chapter in chapters} <= set(summaries):
        raise ValueError(f"Missing chapter synopses: {sorted({c['chapter_id'] for c in chapters} - set(summaries))}")
    if len({value.casefold().strip() for value in summaries.values()}) != len(summaries):
        raise ValueError("Repeated chapter synopses")
    for synopsis in summaries.values():
        if not (18 <= len(synopsis.split()) <= 90) or re.search(r"\b(panel|puzzle)\s+\d", synopsis, re.I):
            raise ValueError(f"Invalid synopsis: {synopsis}")

    stats = defaultdict(Counter)
    rng = random.Random(seed)
    display_orders = list(permutations(range(4)))
    records = defaultdict(list)
    held_out_labels = defaultdict(list)
    provenance = []
    unique_windows = set()
    seen_pages = defaultdict(set)
    for split in sizes:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "local").mkdir(exist_ok=True)
    id_orders = {}
    for split, size in sizes.items():
        cycles, remainder = divmod(size, len(display_orders))
        orders = display_orders * cycles + rng.sample(display_orders, remainder)
        rng.shuffle(orders)
        offset = train_offset if split == "train" else 0
        ids = list(range(offset + 1, offset + size + 1))
        rng.shuffle(ids)
        id_orders[split] = iter(zip(ids, orders))
    for chapter in chapters:
        chapter_id, split = chapter["chapter_id"], chapter["split"]
        summary = summaries[chapter_id]
        ocr = {row["source_image_path"]: row["lines"] for row in read_rows(work_dir / "puzzles" / f"{chapter_id}.jsonl")}
        grouped = defaultdict(list)
        for question in chapter["questions"]:
            grouped[question["source_image_path"]].append(question)
        for source_path, questions in grouped.items():
            annotation = load_annotation(questions[0], raw_dir)
            with load_page_image_from_raw(annotation, raw_dir) as spread:
                for question in questions:
                    number, permutation = next(id_orders[split])
                    prefix = {"train": "MZT", "validation": "MZV", "test": "MZE"}[split]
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
                    texts = [
                        transcript(ocr[source_path], box, annotation["frames"][index].get("dialogs"))
                        for box, index in zip(boxes, cuts)
                    ]
                    image_file = f"images/{split}/{puzzle_id}.png"
                    render(output_dir / image_file, puzzle_id, summary, crops, texts)
                    row = {"puzzle_id": puzzle_id, "image_file": image_file, "story_context": summary}
                    if split == "train":
                        row["reference_order"] = reference_order
                    else:
                        held_out_labels[split].append({"puzzle_id": puzzle_id, "reference_order": reference_order})
                    records[split].append(row)
                    provenance.append({
                        "puzzle_id": puzzle_id, "split": split, "chapter_id": chapter_id,
                        "source_image_path": source_path, "physical_page_side": question["side"],
                        "source_page_hash": (None if question["side"] == "cross_page" else
                                             question["page_hashes"][0 if question["side"] == "left" else 1]),
                        "source_page_hashes": question["page_hashes"],
                        "window_type": "cross_page" if question["side"] == "cross_page" else "same_page",
                        "page_reading_direction": "ltr", "reading_direction": "rtl",
                        "reading_order_method": "physical_pages_xy_cut", "reading_order_version": "2",
                        "window_policy": "continuous_source_image", "page_split_x": annotation["meta"]["width1"],
                        "displayed_source_panel_bboxes": boxes,
                        "start_rank": question["start"], "displayed_source_panel_ids": source_ids,
                    })
                    stats[split]["cross_page" if question["side"] == "cross_page" else "same_page"] += 1
                    stats[split]["with_ocr_text"] += int(any(texts))
                    stats[split][chapter["work"]] += 1
    for left, right in combinations(sizes, 2):
        if seen_pages[left] & seen_pages[right]:
            raise ValueError(f"Repeated source pages across {left} and {right}")
    for split, expected in sizes.items():
        if len(records[split]) != expected:
            raise ValueError(f"Expected {expected} rows for {split}")
        write_rows(output_dir / f"{split}.jsonl", sorted(records[split], key=lambda row: row["puzzle_id"]))
    for split, labels in held_out_labels.items():
        write_rows(output_dir / "local" / f"{split}_answers.jsonl", sorted(labels, key=lambda row: row["puzzle_id"]))
    write_rows(output_dir / "local/provenance.jsonl", sorted(provenance, key=lambda row: row["puzzle_id"]))
    write_rows(output_dir / "local/chapter_contexts.jsonl", [
        {"chapter_id": chapter["chapter_id"], "work": chapter["work"], "source_chapter_hash": chapter["chapter_hash"],
         "split": chapter["split"], "story_context": summaries[chapter["chapter_id"]],
         "context_scope": "chapter",
         "summary_source": ("authored_and_reviewed_from_reserved_evidence" if chapter["split"] == "test"
                            else "reused_authored_chapter_summary"),
         "context_evidence_spreads": [entry["source_image_path"] for entry in chapter["evidence"]]}
        for chapter in chapters
    ])
    (output_dir / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    if "test" in sizes:
        batches = output_dir / "batches"
        batches.mkdir(exist_ok=True)
        test_rows = sorted(records["test"], key=lambda row: row["puzzle_id"])
        for start in range(0, len(test_rows), 10):
            write_rows(batches / f"batch_{start // 10 + 1:02d}.jsonl", test_rows[start:start + 10])
        config = json.loads((work_dir / "build_config.json").read_text(encoding="utf-8"))
        config["split_statistics"] = dict(stats)
        (output_dir / "local/build_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(dict(stats), flush=True)


def verify_corrected(output_dir, work_dir):
    chapters = read_rows(work_dir / "plan.jsonl")
    contexts = {row["chapter_id"]: row for row in read_rows(output_dir / "local/chapter_contexts.jsonl")}
    provenance_rows = read_rows(output_dir / "local/provenance.jsonl")
    provenance = {row["puzzle_id"]: row for row in provenance_rows}
    assert len(provenance_rows) == len(provenance) == sum(CORRECTED_SIZES.values())
    config = json.loads((work_dir / "build_config.json").read_text(encoding="utf-8"))
    assert config["page_reading_direction"] == "ltr"
    assert config["reading_direction"] == "rtl"
    planned = {}
    chapter_sets, page_sets, panel_sets = defaultdict(set), defaultdict(set), defaultdict(set)
    content_hashes = defaultdict(set)
    file_hash_cache = {}
    for chapter in chapters:
        chapter_id, split = chapter["chapter_id"], chapter["split"]
        chapter_sets[split].add((chapter["work"], chapter["chapter_hash"]))
        context = contexts[chapter_id]
        assert context["split"] == split and context["source_chapter_hash"] == chapter["chapter_hash"]
        evidence_sources = {entry["source_image_path"] for entry in chapter["evidence"]}
        assert set(context["context_evidence_spreads"]) == evidence_sources
        evidence_hashes = {value for entry in chapter["evidence"] for value in entry["page_hashes"]}
        puzzle_hashes = {value for q in chapter["questions"] for value in q["page_hashes"]}
        assert not evidence_hashes & puzzle_hashes
        page_sets[split].update(evidence_hashes | puzzle_hashes)
        unique_sources = {entry["source_image_path"]: entry for entry in chapter["evidence"] + chapter["questions"]}
        for entry in unique_sources.values():
            annotation = load_annotation(entry)
            assert chapter_and_pages(annotation) == (chapter["chapter_hash"], entry["page_hashes"])
            for key in ("url1_path", "url2_path"):
                path = RAW / annotation["_local_pages"][key]
                if path not in file_hash_cache:
                    file_hash_cache[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                content_hashes[split].add(file_hash_cache[path])
        for question in chapter["questions"]:
            assert question["source_image_path"] not in evidence_sources
            key = (chapter_id, question["source_image_path"], tuple(question["indices"]))
            assert key not in planned
            planned[key] = question

    all_ids, all_windows = set(), set()
    ordered_cache = {}
    statistics = {}
    for split, size in CORRECTED_SIZES.items():
        manifest = read_rows(output_dir / f"{split}.jsonl")
        labels = manifest if split == "train" else read_rows(output_dir / "local" / f"{split}_answers.jsonl")
        answers = {row["puzzle_id"]: row["reference_order"] for row in labels}
        assert len(manifest) == len(labels) == len(answers) == size
        assert {row["puzzle_id"] for row in manifest} == set(answers)
        assert len(list((output_dir / "images" / split).glob("*.png"))) == size
        counts, orders = Counter(), Counter()
        for row in manifest:
            puzzle_id = row["puzzle_id"]
            assert puzzle_id not in all_ids
            all_ids.add(puzzle_id)
            expected_fields = {"puzzle_id", "image_file", "story_context"}
            if split == "train":
                expected_fields.add("reference_order")
            assert set(row) == expected_fields
            order = answers[puzzle_id]
            assert all(type(label) is int for label in order) and sorted(order) == [1, 2, 3, 4]
            src = provenance[puzzle_id]
            assert src["split"] == split
            assert row["story_context"] == contexts[src["chapter_id"]]["story_context"]
            assert src["page_reading_direction"] == "ltr" and src["reading_direction"] == "rtl"
            displayed_ids = src["displayed_source_panel_ids"]
            source_indices = [int(panel_id.rsplit("_", 1)[1]) for panel_id in displayed_ids]
            chronological_indices = tuple(source_indices[label - 1] for label in order)
            question = planned[src["chapter_id"], src["source_image_path"], chronological_indices]
            source_path = src["source_image_path"]
            if source_path not in ordered_cache:
                annotation = load_annotation(question)
                frames = [dict(frame, source_index=i) for i, frame in enumerate(annotation["frames"])]
                ordered = sort_bboxes_reading_order(frames, 0, page_split_x=annotation["meta"]["width1"], page_rtl=False)
                ordered_cache[source_path] = (annotation, ordered)
            annotation, ordered = ordered_cache[source_path]
            actual = ordered[question["start"]:question["start"] + 4]
            assert tuple(frame["source_index"] for frame in actual) == chronological_indices
            assert src["start_rank"] == question["start"]
            assert src["source_page_hashes"] == question["page_hashes"]
            seam = annotation["meta"]["width1"]
            sides = [physical_page_side(frame["bbox"], seam) for frame in actual]
            expected_side = "cross_page" if len(set(sides)) == 2 else sides[0]
            assert src["physical_page_side"] == question["side"] == expected_side
            if expected_side == "cross_page":
                assert sides == sorted(sides)
                url_parts = [urlsplit(annotation["meta"][key]).path.split("/") for key in ("url1", "url2")]
                numbers = [int(re.match(r"x?(\d+)[-_]", parts[-1])[1]) for parts in url_parts]
                assert url_parts[0][-2] == url_parts[1][-2] and numbers[1] == numbers[0] + 1
            else:
                assert src["source_page_hash"] == question["page_hashes"][0 if expected_side == "left" else 1]
            for panel_id, box, index in zip(displayed_ids, src["displayed_source_panel_bboxes"], source_indices):
                assert panel_id == f"{make_page_id(source_path)}_panel_{index:03d}"
                assert box == annotation["frames"][index]["bbox"]
            key = tuple(sorted(displayed_ids))
            assert key not in all_windows
            all_windows.add(key)
            panel_sets[split].update(displayed_ids)
            with Image.open(output_dir / row["image_file"]) as image:
                assert image.format == "PNG" and image.width == 1212
                image.verify()
            counts["cross_page" if expected_side == "cross_page" else "same_page"] += 1
            orders[tuple(order)] += 1
        assert len(orders) == 24 and max(orders.values()) - min(orders.values()) <= 1
        assert counts["cross_page"] == round(size * config["cross_page_fraction"])
        statistics[split] = dict(puzzles=size, chapters=len(chapter_sets[split]), **counts,
                                 permutation_min=min(orders.values()), permutation_max=max(orders.values()))
    assert set(provenance) == all_ids
    assert len(all_windows) == len(planned) == sum(CORRECTED_SIZES.values())
    for left, right in combinations(CORRECTED_SIZES, 2):
        for sets in (chapter_sets, page_sets, panel_sets, content_hashes):
            assert not sets[left] & sets[right]
    previous = read_rows(WORK / "plan.jsonl")
    assert not chapter_sets["test"] & {(c["work"], c["chapter_hash"]) for c in previous}
    raw_entries = {entry["image_path"]: entry for entry in read_rows(RAW / "manifest.jsonl")}
    reserved_chapters = set()
    reserved_hashes = set()
    for source in benchmark_source_spreads():
        annotation = load_annotation(raw_entries[source])
        chapter_hash, hashes = chapter_and_pages(annotation)
        reserved_chapters.add((source.split("/")[0], chapter_hash))
        reserved_hashes.update(hashes)
    for split in CORRECTED_SIZES:
        assert not chapter_sets[split] & reserved_chapters
        assert not page_sets[split] & reserved_hashes
    batches = [row for path in sorted((output_dir / "batches").glob("batch_*.jsonl")) for row in read_rows(path)]
    assert batches == read_rows(output_dir / "test.jsonl")
    assert (output_dir / "prompt.txt").read_text(encoding="utf-8") == PROMPT
    result = {"status": "passed", "statistics": statistics, "unique_windows": len(all_windows),
              "chapter_page_panel_content_disjoint": True, "test_chapters_excluded_from_previous_training": True}
    (output_dir / "local/verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "ocr", "build", "corrected-plan", "corrected-ocr", "corrected-build", "verify"))
    parser.add_argument("--ocr-device", default="gpu:0")
    parser.add_argument("--ocr-model-dir", type=Path, default=Path.home() / ".paddlex/official_models")
    parser.add_argument("--output-dir", type=Path, default=CORRECTED_OUTPUT)
    parser.add_argument("--work-dir", type=Path, default=CORRECTED_WORK)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "ocr":
        collect_ocr(args.ocr_device, args.ocr_model_dir)
    elif args.stage == "build":
        build()
    elif args.stage == "corrected-plan":
        plan_corrected(args.output_dir, args.work_dir)
    elif args.stage == "corrected-ocr":
        collect_ocr(args.ocr_device, args.ocr_model_dir, args.work_dir)
    elif args.stage == "corrected-build":
        build(args.output_dir, args.work_dir, CORRECTED_SIZES)
    else:
        verify_corrected(args.output_dir, args.work_dir)


if __name__ == "__main__":
    main()
