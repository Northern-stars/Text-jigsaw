"""Recover the complete reading order from shuffled panels.

Targets are reading-position -> input-slot permutations, never per-slot ranks.
Images, dialogue, layout and provenance always move together.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

TASK = "order_all"


def validate_order(order: Tensor) -> None:
    if order.ndim != 2 or order.size(1) < 3 or order.dtype != torch.long:
        raise ValueError("Ordering puzzles require long permutations [B,K] with K >= 3")
    expected = torch.arange(order.size(1), device=order.device).expand_as(order)
    if not torch.equal(order.sort(dim=1).values, expected):
        raise ValueError("Expected full permutations of input slots")


def gather_batch_by_order(value: Tensor, order: Tensor) -> Tensor:
    index = order.to(value.device).reshape(*order.shape, *([1] * (value.ndim - 2)))
    return value.gather(1, index.expand(*order.shape, *value.shape[2:]))


def reorder_batch(batch: dict[str, Any], display: Tensor) -> dict[str, Any]:
    result = dict(batch)
    for key in ("panel_images", "layout_features", "input_panel_indices"):
        if key in batch:
            result[key] = gather_batch_by_order(batch[key], display)
    for key in ("panels", "dialog_texts"):
        if key in batch:
            result[key] = [[items[i] for i in row] for items, row in zip(batch[key], display.tolist())]
    result["target_order"] = display.argsort(dim=1).gather(1, batch["target_order"].to(display.device))
    return result


def shuffle_panel_batch(batch: dict[str, Any]) -> dict[str, Any]:
    target = batch["target_order"]
    validate_order(target)
    display = torch.stack([torch.randperm(target.size(1)) for _ in range(target.size(0))])
    return reorder_batch(batch, display.to(target.device))


def ordering_metrics(pred: Tensor, target: Tensor) -> dict[str, float]:
    validate_order(target)
    validate_order(pred)
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    matches = pred.eq(target)
    ranks = pred.argsort(dim=1).gather(1, target)
    pairs = torch.triu_indices(target.size(1), target.size(1), offset=1, device=target.device)
    pairwise = (ranks[:, pairs[0]] < ranks[:, pairs[1]]).float().mean() if pairs.size(1) else matches.float().mean()
    return {"exact_match": matches.all(dim=1).float().mean().item(),
            "position_accuracy": matches.float().mean().item(), "pairwise_accuracy": pairwise.item()}


class OrderingPuzzle:
    """Dispatch solver-specific training/inference through the same puzzle API."""

    def __init__(self, solver):
        self.solver = solver

    def training_loss(self, batch):
        validate_order(batch["target_order"])
        return self.solver.training_loss(batch)

    def infer(self, batch):
        # Inference deliberately exposes no GT order or original panel metadata.
        inputs = {key: batch[key] for key in ("panel_images", "dialog_texts", "layout_features") if key in batch}
        prediction = self.solver.predict(inputs)
        validate_order(prediction)
        return prediction
