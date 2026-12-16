"""Build the three layout-blind RQ3 packs for the fixed MangaZero MZE test."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from Mangazero.build_chapter_context_distill import (
    CORRECTED_OUTPUT, CORRECTED_WORK, load_annotation, read_rows, transcript, write_rows,
)

DEFAULT_OUTPUT = Path("Mangazero/output/rq3_4panel_test_v2")
MODES = ("visual_only", "text_only", "visual_text")
# Review of the 202 distinct test crops. Coordinates refer to native crop pixels
# and are keyed by source identity so all occurrences get the same correction.
EDGE_NUMBERS = {
    "20th-century-boys_943_jpg_panel_017": (0, 0, 14, 5),
    "20th-century-boys_616_jpg_panel_013": (0, 0, 18, 7),
    "20th-century-boys_259_jpg_panel_002": (226, 0, 238, 6),
    "20th-century-boys_613_jpg_panel_007": (0, 235, 16, 238),
}
EXTRA_TEXT = {
    "20th-century-boys_903_jpg_panel_011": [(18, 135, 43, 150)],
    "20th-century-boys_265_jpg_panel_006": [(20, 266, 54, 284)],
    "20th-century-boys_893_jpg_panel_002": [(285, 101, 314, 119)],
    "20th-century-boys_901_jpg_panel_005": [(216, 99, 230, 115)],
    # Stylized Japanese sound effects missing from the OCR.
    "20th-century-boys_616_jpg_panel_003": [(72, 108, 137, 225), (50, 222, 152, 342),
                                            (82, 330, 170, 450), (52, 445, 166, 536)],
    "20th-century-boys_944_jpg_panel_007": [(125, 202, 194, 335)],
    "20th-century-boys_264_jpg_panel_001": [(0, 0, 186, 153), (184, 60, 268, 142),
                                            (322, 44, 414, 131), (452, 88, 530, 153),
                                            (562, 22, 629, 137)],
}
PROMPT = """Recover the published narrative reading order of the four shuffled comic panels.
Use each displayed ID from 1 to 4 exactly once. Return only a JSON object with key "order"
and the list of IDs from first to last.
"""
GUIDE = """# MangaZero four-panel ordering test

Read questions.jsonl or batches/batch_01.jsonl through batch_10.jsonl in order.
Solve one puzzle at a time with prompt.txt. Each array uses displayed panel order.
Label each slot Panel 1 through Panel 4. For each slot, supply its image from panel_files
if present (relative to this directory), then its nonempty panel_ocr text if present.
Keep the ID even when a slot has no evidence. An empty string means no OCR was retained.
Do not use other puzzles or external sources. Do not infer order from filenames.

Record each returned order with the corresponding puzzle_id. Merge the 100 records in
manifest order into closed_model_answers.json, a JSON object with a single key "answers"
whose value is the list of records with keys "puzzle_id" and "order".
"""


def index(rows):
    result = {r["puzzle_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate puzzle ID")
    return result


def intersect(box, panel, pad=0):
    """Clip a page-space box to the raw crop. PIL paste uses exclusive right/bottom."""
    x, y, right, bottom = box
    l, t, r, b = panel
    if right <= l or bottom <= t or x >= r or y >= b:
        return None
    return (max(l, x-pad)-l, max(t, y-pad)-t, min(r, right+pad)-l, min(b, bottom+pad)-t)


def marginal_number(line, panel):
    # Small standalone numbers in the scan margin can reveal panel/page order.
    x, y, r, b = line["bbox"]
    l, t, right, bottom = panel
    return (bool(re.fullmatch(r"[0-9]{1,3}", line["text"].strip()))
            and min(x-l, y-t, right-r, bottom-b) <= 12)


def prepare_panel(image, box, frame, lines, panel_id):
    if frame["bbox"] != box or image.size != (box[2]-box[0], box[3]-box[1]):
        raise ValueError("Crop/annotation mismatch")
    dialogs = frame.get("dialogs", [])
    local_lines = [line for line in lines if intersect(line["bbox"], box)]
    numbers = [line for line in local_lines if marginal_number(line, box)]
    retained = [line for line in local_lines if line not in numbers]
    text = transcript(retained, box, dialogs)
    clean = image.convert("RGB")
    for line in numbers:
        clean.paste("white", intersect(line["bbox"], box, 2))
    if panel_id in EDGE_NUMBERS:
        clean.paste("white", EDGE_NUMBERS[panel_id])
    mask = Image.new("L", image.size)
    for item in dialogs + retained:
        rect = intersect(item["bbox"], box, 3)
        if rect:
            mask.paste(255, rect)
    for rect in EXTRA_TEXT.get(panel_id, []):
        mask.paste(255, rect)
    masked = clean.copy()
    masked.paste("white", (0, 0, *image.size), mask)
    return clean, masked, text, mask.histogram()[255] / (image.width * image.height), numbers


def package(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "batches").mkdir(exist_ok=True)
    (directory / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    (directory / "MODEL_TEST_GUIDE.md").write_text(GUIDE, encoding="utf-8")
    write_rows(directory / "questions.jsonl", rows)
    files = ["questions.jsonl", "prompt.txt", "MODEL_TEST_GUIDE.md"]
    for i in range(0, len(rows), 10):
        name = f"batches/batch_{i//10 + 1:02}.jsonl"
        write_rows(directory / name, rows[i:i+10])
        files.append(name)
    # Explicit allowlist keeps labels, source identities and other modalities private.
    with ZipFile(directory.with_suffix(".zip"), "w", compression=ZIP_DEFLATED) as archive:
        for name in files + [path for row in rows for path in row.get("panel_files", [])]:
            archive.write(directory / name, name)


def build(output):
    local = output / "local"
    local.mkdir(parents=True, exist_ok=True)
    questions = index(read_rows(CORRECTED_OUTPUT / "test.jsonl"))
    answers = index(read_rows(CORRECTED_OUTPUT / "local/test_answers.jsonl"))
    assets = index([r for r in read_rows(CORRECTED_OUTPUT / "pairwise_assets.jsonl") if r["split"] == "test"])
    sources = index([r for r in read_rows(CORRECTED_OUTPUT / "local/provenance.jsonl") if r["split"] == "test"])
    ids = [f"MZE{i:04}" for i in range(1, 101)]
    if any(sorted(d) != ids for d in (questions, answers, assets, sources)):
        raise ValueError("Expected the same 100 MZE IDs in every input")
    pages = {q["source_image_path"]: load_annotation(q) for c in read_rows(CORRECTED_WORK / "plan.jsonl")
             if c["split"] == "test" for q in c["questions"]}
    ocr = {r["source_image_path"]: r["lines"] for chapter in {s["chapter_id"] for s in sources.values()}
           for r in read_rows(CORRECTED_WORK / "puzzles" / f"{chapter}.jsonl")}
    packs = {mode: [] for mode in MODES}
    manifests = {mode: [] for mode in MODES}
    audit = []
    # The legacy tensor loader requires a path even for text-only. No image is
    # passed to the model or included in the public text-only pack.
    Image.new("RGB", (1, 1), "white").save(local / "blank.png")
    for pid in ids:
        source, asset = sources[pid], assets[pid]
        path = source["source_image_path"]
        target = answers[pid]["reference_order"]
        if sorted(target) != [1, 2, 3, 4]:
            raise ValueError(pid)
        texts, files = [], []
        for i, (panel_id, box, filename, old_text) in enumerate(zip(
            source["displayed_source_panel_ids"], source["displayed_source_panel_bboxes"],
            asset["panel_files"], asset["panel_ocr"], strict=True
        ), 1):
            frame = pages[path]["frames"][int(panel_id.rsplit("_", 1)[1])]
            if transcript(ocr[path], box, frame.get("dialogs")) != old_text:
                raise ValueError(f"Stale OCR for {pid} panel {i}")
            with Image.open(CORRECTED_OUTPUT / filename) as image:
                clean, masked, text, fraction, numbers = prepare_panel(image, box, frame, ocr[path], panel_id)
            name = f"panels/{pid}/{i}.png"
            for mode, crop in (("visual_text", clean), ("visual_only", masked)):
                dest = output / mode / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dest, compress_level=2)
            texts.append(text)
            files.append(name)
            audit.append(dict(puzzle_id=pid, slot=i, source_panel=panel_id, mask_fraction=round(fraction, 6),
                              has_ocr=bool(text), removed_numbers=numbers, ocr_changed=text != old_text,
                              extra_edge=EDGE_NUMBERS.get(panel_id), extra_text=EXTRA_TEXT.get(panel_id, [])))
        if len(files) != 4:
            raise ValueError(pid)
        for mode in MODES:
            row = {"puzzle_id": pid}
            panels = []
            if mode != "text_only":
                row["panel_files"] = files
            if mode != "visual_only":
                row["panel_ocr"] = texts
            for name, text in zip(files, texts):
                panel = {"padded_path": "blank.png" if mode == "text_only" else f"../{mode}/{name}"}
                if mode != "visual_only":
                    panel["dialog_text"] = text
                panels.append(panel)
            packs[mode].append(row)
            manifests[mode].append(dict(sequence_id=pid, split="test", dataset="MangaZero", style="manga",
                                        work_id=path.split("/")[0], panel_count=4, panels=panels,
                                        target_order=[n-1 for n in target]))
    for mode in MODES:
        package(output / mode, packs[mode])
        write_rows(local / f"{mode}.jsonl", manifests[mode])
    write_rows(local / "test_answers.jsonl", [answers[pid] for pid in ids])
    write_rows(local / "audit.jsonl", audit)
    stats = dict(puzzles=len(ids), slots=len(audit), unique_panels=len({r["source_panel"] for r in audit}),
                 slots_with_ocr=sum(r["has_ocr"] for r in audit),
                 slots_with_mask=sum(r["mask_fraction"] > 0 for r in audit),
                 ocr_count_histogram=Counter(sum(map(bool, r["panel_ocr"])) for r in packs["text_only"]),
                 no_ocr=[r["puzzle_id"] for r in packs["text_only"] if not any(r["panel_ocr"])],
                 ocr_cleaned=sorted({r["puzzle_id"] for r in audit if r["ocr_changed"]}))
    (local / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    build(parser.parse_args().output_dir)
