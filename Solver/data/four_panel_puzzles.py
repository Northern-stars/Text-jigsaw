"""Shared four-panel manifests, one-based labels and display-ordered crops."""

import json
from dataclasses import dataclass
from pathlib import Path

PANEL_COUNT = 4


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    image_path: Path
    reference_order: list[int]
    panel_paths: tuple[Path, ...] = ()


def valid_order(order):
    return (isinstance(order, list) and len(order) == 4
            and all(type(label) is int for label in order) and sorted(order) == [1, 2, 3, 4])


def load_records(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                puzzle_id = row["puzzle_id"]
                if not isinstance(puzzle_id, str) or not puzzle_id or puzzle_id in records:
                    raise ValueError(f"Missing or duplicate puzzle ID in {path}: {puzzle_id!r}")
                records[puzzle_id] = row
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return records


def load_puzzles(root, split, *, panel_crops=False, require_composite=True):
    manifest = load_records(root / f"{split}.jsonl")
    answers = manifest
    if split in ("validation", "test"):
        answers = load_records(root / "local" / f"{split}_answers.jsonl")
        if manifest.keys() != answers.keys():
            raise ValueError(f"{split} question and answer IDs differ")

    assets = {}
    if panel_crops:
        sidecar = root / "pairwise_assets.jsonl"
        if not sidecar.is_file():
            raise FileNotFoundError(f"{sidecar} is missing. Run python -m Solver.prepare_qwen_vl_pairwise_data first.")
        assets = load_records(sidecar)

    puzzles = []
    for puzzle_id, row in manifest.items():
        image_path = root / row["image_file"]
        if require_composite and not image_path.is_file():
            raise FileNotFoundError(image_path)
        order = answers[puzzle_id]["reference_order"]
        if not valid_order(order):
            raise ValueError(f"Invalid reference order for {puzzle_id}: {order!r}")
        panel_paths = ()
        if panel_crops:
            asset = assets.get(puzzle_id)
            if asset is None or asset["split"] != split or len(asset["panel_files"]) != PANEL_COUNT:
                raise ValueError(f"Expected four panel crops for {puzzle_id} in {split}. Check {sidecar}.")
            panel_paths = tuple(root / filename for filename in asset["panel_files"])
            for path in panel_paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
        puzzles.append(Puzzle(puzzle_id, image_path, order, panel_paths))
    return puzzles
