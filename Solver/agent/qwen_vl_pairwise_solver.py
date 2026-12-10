"""Pairwise precedence and adjacency scoring for four-panel Qwen-VL puzzles."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from torch import Tensor, nn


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
        content.extend([
            {"type": "text", "text": f"\nPanel {label}"},
            {"type": "image", "image": panel},
            {"type": "text", "text": f"\nOCR for Panel {label} (Manga reading order)\n{ocr_text}\n"},
        ])
    content.append({
        "type": "text",
        "text": (
            f"\nConsider the relation between Panel {left} and Panel {right} in the original reading order.\n"
            "Which of these two panels is read first?\n"
            f"Is Panel {left} immediately before Panel {right}, is Panel {right} immediately before "
            f"Panel {left}, or does at least one of the other panels come between them?"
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


ORDER_RELATIONS = {
    order: tuple(relation_targets(order, pair) for pair in PANEL_PAIRS)
    for order in enumerate_orders()
}


def decode_order(
    pair_logits: dict[tuple[int, int], tuple[Tensor, Tensor]],
    adjacency_weight: float = 0.5,
    given_start: int | None = None,
) -> tuple[list[int], float]:
    """Exhaustively find the highest-scoring order among at most 24 candidates."""
    if set(pair_logits) != set(PANEL_PAIRS):
        raise ValueError("Expected logits for all six panel pairs")
    if not math.isfinite(adjacency_weight) or adjacency_weight < 0:
        raise ValueError("adjacency_weight must be finite and non-negative")
    before = torch.stack([pair_logits[pair][0] for pair in PANEL_PAIRS]).float()
    adjacent = torch.stack([pair_logits[pair][1] for pair in PANEL_PAIRS]).float()
    before = before.log_softmax(dim=-1).tolist()
    adjacent = adjacent.log_softmax(dim=-1).tolist()

    def score(order):
        return sum(
            before[index][precedence] + adjacency_weight * adjacent[index][adjacency]
            for index, (precedence, adjacency) in enumerate(ORDER_RELATIONS[order])
        )

    candidates = enumerate_orders(given_start)
    best_order = max(candidates, key=score)
    return list(best_order), score(best_order)


@dataclass(frozen=True)
class PairwisePuzzle:
    puzzle_id: str
    story_context: str
    reference_order: tuple[int, ...] | None
    panel_paths: tuple[Path, ...]
    panel_ocr: tuple[str, ...]


class QwenVLPairwiseScorer(nn.Module):
    """Qwen2.5-VL backbone with small precedence and adjacency classification heads."""

    def __init__(self, backbone: nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.order_head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 2))
        self.adjacency_head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 3))

    def forward(self, **inputs: Tensor) -> tuple[Tensor, Tensor]:
        # PEFT injects the adapters into this transformer. Calling it directly
        # avoids allocating vocabulary logits or retaining every hidden layer.
        base = self.backbone.get_base_model()
        hidden = base.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        mask = inputs["attention_mask"].to(device=hidden.device, dtype=torch.bool)
        positions = torch.arange(mask.size(1), device=hidden.device)
        final_indices = positions.masked_fill(~mask, -1).amax(dim=1)
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), final_indices]
        pooled = pooled.to(next(self.order_head.parameters()).dtype)
        return self.order_head(pooled), self.adjacency_head(pooled)


class PairwiseProcessor:
    def __init__(self, processor):
        self.processor = processor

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
            [relation_targets(puzzle.reference_order, pair) for puzzle, pair in examples],
            dtype=torch.long,
        )
        return inputs, targets


def score_pair_batch(
    model: QwenVLPairwiseScorer,
    processor,
    examples: Sequence[tuple[PairwisePuzzle, tuple[int, int]]],
) -> list[tuple[Tensor, Tensor]]:
    inputs = PairwiseProcessor(processor).encode(examples)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    order_logits, adjacency_logits = model(**inputs)
    return list(zip(order_logits.float().cpu(), adjacency_logits.float().cpu()))


def get_hidden_size(model: nn.Module) -> int:
    config = model.config
    for value in (
        getattr(config, "hidden_size", None),
        getattr(getattr(config, "text_config", None), "hidden_size", None),
        getattr(getattr(config, "language_config", None), "hidden_size", None),
    ):
        if value is not None:
            return int(value)
    raise ValueError("Cannot determine the Qwen language-model hidden size")


def loss_for_pair_batch(
    order_logits: Tensor,
    adjacency_logits: Tensor,
    order_targets: Tensor,
    adjacency_targets: Tensor,
    adjacency_loss_weight: float = 0.5,
) -> Tensor:
    before_loss = nn.functional.cross_entropy(order_logits.float(), order_targets)
    adjacency_loss = nn.functional.cross_entropy(adjacency_logits.float(), adjacency_targets)
    return before_loss + adjacency_loss_weight * adjacency_loss

