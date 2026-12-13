"""Pairwise precedence and adjacency scoring for four-panel Qwen-VL puzzles."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image


PANEL_COUNT = 4
PANEL_LABELS = tuple(range(1, PANEL_COUNT + 1))
PANEL_PAIRS = tuple(itertools.combinations(PANEL_LABELS, 2))
PAIRWISE_SYSTEM_PROMPT = (
    "You analyze the narrative reading order of comic panels. The display labels are arbitrary. "
    "Use the artwork, dialogue, and chapter synopsis as evidence. Read speech balloons from right to left "
    "across columns and from top to bottom within a column. In the OCR, separate lines show separate text groups."
)


def pairwise_prompt(
    story_context: str,
    panels: Sequence[Image.Image],
    panel_ocr: Sequence[str],
    pair: tuple[int, int],
) -> list[dict[str, Any]]:
    """Build an English multimodal prompt for one unordered pair of panels.

    Labels are one-based, matching the MangaZero distillation manifests.
    Images and OCR are both included so the model can inspect visual evidence
    while reading dialogue as text.
    """
    if len(panels) != PANEL_COUNT or len(panel_ocr) != PANEL_COUNT:
        raise ValueError("Pairwise Qwen-VL currently expects exactly four panels and four OCR strings")
    left, right = pair
    if pair not in PANEL_PAIRS:
        raise ValueError(f"Invalid panel pair: {pair}")

    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"Chapter synopsis\n{story_context.strip()}\n\nFour shuffled comic panels follow."}
    ]
    for label, (panel, ocr) in enumerate(zip(panels, panel_ocr), start=1):
        ocr_text = ocr.strip().replace(" || ", "\n") or "[No text detected]"
        role = " (target X)" if label == left else " (target Y)" if label == right else ""
        content.extend([
            {"type": "text", "text": f"\nPanel {label}{role}"},
            {"type": "image", "image": panel},
            {"type": "text", "text": f"\nOCR for Panel {label} (Manga reading order)\n{ocr_text}\n"},
        ])
    content.append({
        "type": "text",
        "text": (
            f"\nConsider the relation between Panel {left} and Panel {right} in the original reading order.\n"
            "Output exactly one letter describing X relative to Y.\n"
            "A = X immediately precedes Y. B = Y immediately precedes X.\n"
            "C = X precedes Y with at least one panel between them. "
            "D = Y precedes X with at least one panel between them."
        ),
    })
    return [
        {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def relation_targets(reference_order: Sequence[int], pair: tuple[int, int]) -> tuple[int, int]:
    """Return order class and directed adjacency class for displayed labels."""
    if (len(reference_order) != PANEL_COUNT or any(type(label) is not int for label in reference_order)
            or tuple(sorted(reference_order)) != PANEL_LABELS):
        raise ValueError("Expected a permutation of displayed labels [1, 2, 3, 4]")
    left, right = pair
    if pair not in PANEL_PAIRS:
        raise ValueError(f"Invalid panel pair: {pair}")
    distance = reference_order.index(right) - reference_order.index(left)
    precedence = int(distance < 0)
    return precedence, precedence if abs(distance) == 1 else 2


def enumerate_orders(given_start: int | None = None) -> list[tuple[int, ...]]:
    """Return all valid displayed-label orders, optionally fixing the first label."""
    if given_start is not None and given_start not in PANEL_LABELS:
        raise ValueError("given_start must be a panel label from 1 to 4")
    return [order for order in itertools.permutations(PANEL_LABELS)
            if given_start is None or order[0] == given_start]


# The four legal assistant answers jointly encode precedence and adjacency.
ANSWERS = ("A", "B", "C", "D")
ANSWER_FORMAT = "pairwise_text_abcd_v1"


def answer_index(order: Sequence[int], pair: tuple[int, int]) -> int:
    before, adjacent = relation_targets(order, pair)
    return before if adjacent != 2 else 2 + before


ORDER_RELATIONS = {
    order: tuple(answer_index(order, pair) for pair in PANEL_PAIRS)
    for order in enumerate_orders()
}


def decode_order(pair_scores, given_start=None):
    if set(pair_scores) != set(PANEL_PAIRS):
        raise ValueError("Expected text scores for all six pairs")
    log_probs = torch.stack([pair_scores[pair] for pair in PANEL_PAIRS]).float().log_softmax(-1)
    candidates = enumerate_orders(given_start)
    indices = torch.tensor([ORDER_RELATIONS[order] for order in candidates], device=log_probs.device)
    totals = log_probs[torch.arange(len(PANEL_PAIRS), device=log_probs.device), indices].sum(-1)
    best = int(totals.argmax())
    return list(candidates[best]), float(totals[best])


@dataclass(frozen=True)
class PairwisePuzzle:
    puzzle_id: str
    story_context: str
    reference_order: tuple[int, ...] | None
    panel_paths: tuple[Path, ...]
    panel_ocr: tuple[str, ...]
    image_path: Path | None = None


class PairwiseProcessor:
    def __init__(self, processor):
        self.processor = processor
        processor.tokenizer.padding_side = "left"
        tokens = [processor.tokenizer.encode(text, add_special_tokens=False) for text in ANSWERS]
        if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != len(ANSWERS):
            raise ValueError("Pairwise SFT requires four distinct single-token text answers A/B/C/D")
        self.answer_ids = [ids[0] for ids in tokens]

    def encode(self, examples):
        texts, images = [], []
        # A scorer batch often contains multiple questions about the same panels.
        panels_by_path = {}
        for puzzle, pair in examples:
            if puzzle.panel_paths not in panels_by_path:
                panels = []
                for path in puzzle.panel_paths:
                    with Image.open(path) as image:
                        panels.append(image.convert("RGB"))
                panels_by_path[puzzle.panel_paths] = panels
            panels = panels_by_path[puzzle.panel_paths]
            messages = pairwise_prompt(puzzle.story_context, panels, puzzle.panel_ocr, pair)
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            images.extend(panels)
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt")

    def __call__(self, examples):
        inputs = self.encode(examples)
        targets = torch.tensor(
            [self.answer_ids[answer_index(puzzle.reference_order, pair)] for puzzle, pair in examples],
            dtype=torch.long,
        )
        return inputs, targets


def next_token_logits(model, inputs, *, dtype: torch.dtype):
    # Left padding places the last assistant-prefix token at the same index in every row.
    device_type = inputs["input_ids"].device.type
    # QLoRA can leave FP32 hidden states feeding the BF16/FP16 vocabulary projection.
    mixed_precision = device_type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    with torch.autocast(device_type, dtype=dtype, enabled=mixed_precision):
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
    return logits[:, -1].float()


@torch.inference_mode()
def score_pair_batch(model, collator, examples, *, dtype: torch.dtype):
    inputs = collator.encode(examples).to(next(model.parameters()).device)
    return next_token_logits(model, inputs, dtype=dtype)[:, collator.answer_ids].cpu()
