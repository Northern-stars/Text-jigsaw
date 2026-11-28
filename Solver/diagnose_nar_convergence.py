"""Controlled decoder learning probes, without Qwen weights or comic data.

Experimental architecture variants live only here. The production loss now
uses the prefix mask; an explicit legacy loss preserves earlier comparisons.
Endpoints determine ascending/descending order of known synthetic panel ranks.
The same held-out puzzles test fitting and generalisation after input shuffling.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from Solver.agent.mangazero_qwen_vl_nonautoregressive import (
    NonAutoregressivePointerDecoder, nonautoregressive_ordering_loss,
)


class ProbeDecoder(NonAutoregressivePointerDecoder):
    """Controlled alternatives; never selected by the solver registry."""

    def __init__(self, variant, dimension=32):
        super().__init__(6, dimension, encoder_layers=1, decoder_layers=1,
                         num_heads=4, dropout=0)
        self.variant = variant
        if "roles" in variant:
            self.roles = nn.Embedding(3, dimension)
        if "fixed" in variant:
            position = torch.arange(6).float()[:, None]
            frequency = torch.exp(torch.arange(0, dimension, 2).float() * (-math.log(10000) / dimension))
            code = torch.empty(1, 6, dimension)
            code[0, :, 0::2] = torch.sin(position * frequency)
            code[0, :, 1::2] = torch.cos(position * frequency)
            self.register_buffer("position_code", code)

    def components(self, memory):
        if "roles" in self.variant:
            roles = torch.tensor([0, 1, 1, 1, 1, 2], device=memory.device)
            memory = memory + self.roles(roles)[None]
        encoded = self.set_encoder(memory)
        queries = self.position_queries
        if "fixed" in self.variant:
            queries = queries + self.position_code
        decoded = self.position_decoder(queries.expand(memory.size(0), -1, -1), encoded)
        query = self.query_projection(self.output_norm(decoded))
        key = self.key_projection(memory)
        return query, key

    def forward(self, memory):
        query, key = self.components(memory)
        if "dot" in self.variant:
            return query @ key.transpose(-1, -2) / math.sqrt(self.d_model)
        if "norm" in self.variant:
            query = F.layer_norm(query, (self.d_model,))
            key = F.layer_norm(key, (self.d_model,))
        return self.score_projection(torch.tanh(query[:, :, None] + key[:, None])).squeeze(-1)


def make_puzzles(batch_size, dimension, generator, *, common_scale=0, reverse=False):
    # Rank signal is known and strong; nuisance values change for every puzzle.
    rank = torch.linspace(-1, 1, 6)[None].expand(batch_size, -1)
    memory = torch.randn(batch_size, 6, dimension, generator=generator) * .05
    memory[:, :, 0] = rank
    memory[:, :, 1] = rank.square()
    memory[:, :, 2] = rank ** 3
    memory[:, :, 3:] += common_scale
    target = torch.arange(6).expand(batch_size, -1).clone()
    if reverse:
        mask = torch.rand(batch_size, generator=generator) > .5
        memory[mask] = memory[mask].flip(1)
    display = torch.stack([torch.cat([torch.tensor([0]), torch.randperm(4, generator=generator) + 1,
                                     torch.tensor([5])]) for _ in range(batch_size)])
    memory = memory.gather(1, display[:, :, None].expand(-1, -1, dimension))
    target = display.argsort(1).gather(1, target)
    return F.layer_norm(memory, (dimension,)), target


def unmasked_assignment_loss(logits, target):
    """Historical row/column objective before the GT prefix mask was added."""
    middle = logits[:, 1:-1, 1:-1]
    order = target[:, 1:-1] - 1
    count = order.size(1)
    row = F.cross_entropy(middle.reshape(-1, count), order.reshape(-1))
    column = F.cross_entropy(middle.transpose(1, 2).reshape(-1, count), order.argsort(1).reshape(-1))
    return row + column


def tied_gradient():
    target = torch.tensor([[0, 3, 1, 4, 2, 5]])
    result = {}
    for name, objective in (("legacy_unmasked", unmasked_assignment_loss),
                            ("prefix_masked", nonautoregressive_ordering_loss)):
        preference = torch.zeros(1, 6, requires_grad=True)
        scores = preference[:, None].expand(1, 6, 6)
        loss = objective(scores, target)
        gradient, = torch.autograd.grad(loss, preference)
        result[name] = {"loss": loss.item(), "shared_preference_gradient": gradient.tolist(),
                        "gradient_norm": gradient.norm().item()}
    # The loss must still give independent rows a training signal at uniform
    # logits. Only summing through a tied parameter cancels those gradients.
    independent = torch.zeros(1, 6, 6, requires_grad=True)
    gradient, = torch.autograd.grad(unmasked_assignment_loss(independent, target), independent)
    result["independent_rows_gradient_norm"] = gradient.norm().item()
    return result


@torch.no_grad()
def describe(model, memory):
    scores = model(memory)[:, 1:-1, 1:-1]
    query, key = model.components(memory)
    q = F.normalize(query[:, 1:-1], dim=-1)
    similarity = q @ q.transpose(-1, -2)
    offdiag = ~torch.eye(4, dtype=torch.bool)
    interaction = scores - scores.mean(1, keepdim=True) - scores.mean(2, keepdim=True) + scores.mean((1, 2), keepdim=True)
    return {"query_cosine": similarity[:, offdiag].mean().item(),
            "interaction_rms": interaction.square().mean().sqrt().item(),
            "raw_additive_abs_gt3": (query[:, :, None] + key[:, None]).abs().gt(3).float().mean().item()}


def run_learning(variant, *, steps, seed, common_scale, reverse):
    torch.manual_seed(seed)
    model = ProbeDecoder(variant)
    generator = torch.Generator().manual_seed(seed + 100)
    heldout, target = make_puzzles(128, 32, generator, common_scale=common_scale, reverse=reverse)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    objective = nonautoregressive_ordering_loss if "prefix" in variant else unmasked_assignment_loss
    trace = []
    for step in range(steps + 1):
        if step in (0, steps // 2, steps):
            model.eval()
            with torch.no_grad():
                logits = model(heldout)
                prediction = model.predict_order(heldout)
                trace.append({"step": step,
                              "loss": unmasked_assignment_loss(logits, target).item(),
                              "training_objective": objective(logits, target).item(),
                              "exact_match": prediction.eq(target).all(1).float().mean().item(),
                              "position_accuracy": prediction[:, 1:-1].eq(target[:, 1:-1]).float().mean().item(),
                              **describe(model, heldout)})
        if step == steps:
            break
        model.train()
        memory, order = make_puzzles(32, 32, generator, common_scale=common_scale, reverse=reverse)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(memory), order)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    return trace


def endpoint_contradiction():
    torch.manual_seed(42)
    decoder = ProbeDecoder("baseline").eval()
    memory = torch.randn(1, 6, 32)
    swapped = memory.clone()
    swapped[:, [0, 5]] = swapped[:, [5, 0]]
    with torch.no_grad():
        difference = (decoder(memory)[:, 1:-1, 1:-1] - decoder(swapped)[:, 1:-1, 1:-1]).abs().max().item()
    return {"endpoint_swap_middle_logits_difference": difference,
            "explanation": "The decoder cannot distinguish these endpoint reversals with identical middle vectors. Full Qwen vectors may carry implicit roles."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("output/nar_recheck/convergence.json"))
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("steps must be at least 2")
    torch.set_num_threads(2)
    report = {"seed": args.seed, "steps": args.steps,
              "loss_definition": "loss is legacy unmasked row+column CE; training_objective uses the prefix mask only for *_prefix variants, as in the production solver.",
              "limits": "Synthetic ranks, float32, tiny decoder; no evidence about real visual feature quality or real-data convergence.",
              "endpoint_contradiction": endpoint_contradiction(),
              "tied_gradient": tied_gradient(), "learning": {}}
    for name, scale, reverse in (("rank_only", 0, False), ("common_component", 5, False),
                                 ("endpoint_direction", 0, True)):
        report["learning"][name] = {}
        variants = ("baseline", "baseline_prefix", "roles", "roles_fixed",
                    "roles_fixed_dot", "roles_fixed_norm", "roles_fixed_prefix")
        for variant in variants:
            trace = run_learning(variant, steps=args.steps, seed=args.seed,
                                 common_scale=scale, reverse=reverse)
            report["learning"][name][variant] = trace
            print(json.dumps({"task": name, "variant": variant, "initial": trace[0], "final": trace[-1]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
