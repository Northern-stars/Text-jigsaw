"""Chapter-disjoint roles within the existing training split."""
from pathlib import Path
import hashlib
import random

from Solver.train_qwen_vl_pairwise import DEFAULT_DATASET, load_split, read_jsonl


def partition(dataset, split, role=None, limit=None):
    if split == "train" and role not in ("sft", "policy", "calibrate"):
        raise ValueError("Choose an explicit train role")
    if split != "train" and role is not None:
        raise ValueError("Train roles apply only to train")
    puzzles = load_split(dataset, split, include_answers=(role == "sft"))
    if role:
        chapters = {r["puzzle_id"]: r["chapter_id"] for r in read_jsonl(
            Path(dataset) / "local/provenance.jsonl") if r["split"] == "train"}
        unique = sorted({chapters[p.puzzle_id] for p in puzzles})
        random.Random(42).shuffle(unique)
        if len(unique) < 3:
            raise ValueError("Need at least three training chapters")
        n = max(1, len(unique)//5)
        m = max(1, len(unique)//10)
        groups = {"policy": unique[:n], "calibrate": unique[n:n+m], "sft": unique[n+m:]}
        keep = set(groups[role])
        puzzles = [p for p in puzzles if chapters[p.puzzle_id] in keep]
    puzzles.sort(key=lambda p: hashlib.sha256(p.puzzle_id.encode()).digest())
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    return puzzles[:limit]


def references(dataset, split):
    path = Path(dataset) / ("train.jsonl" if split == "train" else f"local/{split}_answers.jsonl")
    return {r["puzzle_id"]: tuple(r["reference_order"]) for r in read_jsonl(path)}
