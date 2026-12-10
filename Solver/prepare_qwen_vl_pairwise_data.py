"""Extract individual panels and OCR sidecars for the Qwen pairwise solver.

This uses the existing MangaZero v2 chapter-context manifests, OCR work cache,
and raw page annotations. It writes only beneath the selected dataset directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Mangazero.build_chapter_context_distill import transcript
from Mangazero.build_dataset import load_page_image_from_raw


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare(args: argparse.Namespace) -> Path:
    dataset_dir = args.dataset_dir.resolve()
    raw_dir = args.raw_dir.resolve()
    work_dir = args.work_dir.resolve()
    output_dir = dataset_dir / "pairwise_assets"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_entries = {row["image_path"]: row for row in read_jsonl(raw_dir / "manifest.jsonl")}
    provenance_rows = read_jsonl(dataset_dir / "local" / "provenance.jsonl")
    provenance = {row["puzzle_id"]: row for row in provenance_rows}
    if len(provenance) != len(provenance_rows):
        raise ValueError("Duplicate puzzle IDs in local/provenance.jsonl")

    output_rows = []
    for split in ("train", "validation", "test"):
        manifest_path = dataset_dir / f"{split}.jsonl"
        if not manifest_path.is_file():
            continue
        cache_by_chapter: dict[str, dict[str, list[dict]]] = {}
        for row in read_jsonl(manifest_path):
            puzzle_id = row["puzzle_id"]
            source = provenance.get(puzzle_id)
            if source is None:
                raise ValueError(f"Missing provenance for {puzzle_id}")
            source_path = source["source_image_path"]
            raw_entry = raw_entries.get(source_path)
            if raw_entry is None:
                raise FileNotFoundError(f"No raw manifest entry for {source_path}")
            annotation_path = raw_dir / raw_entry["annotation_path"]
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            if "_local_pages" not in annotation:
                raise ValueError(f"Annotation has no local page image paths: {annotation_path}")

            chapter_id = source["chapter_id"]
            if chapter_id not in cache_by_chapter:
                cache_path = work_dir / "puzzles" / f"{chapter_id}.jsonl"
                cache_by_chapter[chapter_id] = {
                    item["source_image_path"]: item["lines"] for item in read_jsonl(cache_path)
                }
            lines = cache_by_chapter[chapter_id].get(source_path)
            if lines is None:
                raise ValueError(f"No cached OCR lines for {source_path} in {chapter_id}")

            panel_ids = source["displayed_source_panel_ids"]
            boxes = source["displayed_source_panel_bboxes"]
            if len(panel_ids) != 4 or len(boxes) != 4:
                raise ValueError(f"Expected four panel boxes for {puzzle_id}")
            with load_page_image_from_raw(annotation, raw_dir) as spread:
                panel_dir = output_dir / split / puzzle_id
                panel_dir.mkdir(parents=True, exist_ok=True)
                panel_files, panel_ocr = [], []
                for panel_number, (panel_id, box) in enumerate(zip(panel_ids, boxes), start=1):
                    frame_index = int(panel_id.rsplit("_", 1)[1])
                    crop_path = panel_dir / f"panel_{panel_number}.png"
                    spread.crop(tuple(map(int, box))).save(crop_path)
                    panel_files.append(crop_path.relative_to(dataset_dir).as_posix())
                    dialog_boxes = annotation["frames"][frame_index].get("dialogs")
                    panel_ocr.append(transcript(lines, box, dialog_boxes))

            output_rows.append({
                "puzzle_id": puzzle_id,
                "split": split,
                "panel_files": panel_files,
                "panel_ocr": panel_ocr,
            })
        print(f"Prepared {split}: {sum(row['split'] == split for row in output_rows)} puzzles")

    sidecar = dataset_dir / "pairwise_assets.jsonl"
    temporary = sidecar.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(sidecar)
    print(f"Wrote panel crops and OCR sidecar to {sidecar}")
    return sidecar


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("Mangazero/output/chapter_context_4panel_distill_v2"))
    parser.add_argument("--raw-dir", type=Path, default=Path("Mangazero/raw"))
    parser.add_argument("--work-dir", type=Path, default=Path("Mangazero/output/chapter_context_4panel_distill_v2_work"))
    return parser.parse_args(argv)


if __name__ == "__main__":
    prepare(parse_args())

