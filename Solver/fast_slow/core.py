"""Exact four-panel decoding and the shared online/replay scheduler."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
import math
import random
from time import perf_counter

import numpy as np

LABELS = (1, 2, 3, 4)
ORDERS = tuple(permutations(LABELS))
PAIRS = tuple(combinations(LABELS, 2))
# A zero reference means only the two targets are shown.
ACTIONS = tuple((i, j, k) for i, j in PAIRS for k in (0, *sorted(set(LABELS) - {i, j})))
DIRECTIONS = np.array([[order.index(i) < order.index(j) for i, j in PAIRS] for order in ORDERS])
DIST = np.mean(DIRECTIONS[:, None] != DIRECTIONS[None, :], axis=2)
STOP = len(ACTIONS)
FEATURES = 25


@dataclass(frozen=True)
class Config:
    beta: float = 1.
    cost_weight: float = .04
    # Cost units are standard two-image queries.
    costs: tuple = (1., 1.5)
    temperatures: tuple = (1., 1.)
    fast_temperature: float = 1.
    reliability: tuple = (1., 1.)
    objective: str = "pairwise"

    def __post_init__(self):
        if self.objective not in ("pairwise", "exact", "mixed"):
            raise ValueError("Unknown policy objective")
        if any(len(v) != 2 for v in (self.costs, self.temperatures, self.reliability)):
            raise ValueError("Expected one cost and temperature per query type")
        if not all(math.isfinite(x) and x > 0 for x in (self.beta, self.fast_temperature,
                                                        *self.reliability, *self.costs, *self.temperatures)):
            raise ValueError("beta, costs and temperatures must be positive and finite")
        if not math.isfinite(self.cost_weight) or self.cost_weight < 0:
            raise ValueError("cost weight must be finite and nonnegative")

    def cost(self, action):
        return self.costs[int(bool(ACTIONS[action][2]))]

    def risk(self, order, target):
        if self.objective == "pairwise":
            return loss(order, target)
        exact = float(tuple(order) != tuple(target))
        if self.objective == "exact":
            return exact
        common = set(zip(order,order[1:])) & set(zip(target,target[1:]))
        return (loss(order,target) + exact + 1 - len(common)/3) / 3


def loss(order, target):
    return float(DIST[ORDERS.index(tuple(order)), ORDERS.index(tuple(target))])


@lru_cache(maxsize=32768)
def rankings(fast, evidence, beta, prior=None, reliability=(1., 1.)):
    # The distance prior is only for callers that supply a bare order (legacy tests).
    scores = (-beta * DIST[ORDERS.index(fast)] if prior is None else beta * np.asarray(prior))
    # Average calibrated probabilities per edge to avoid counting repeated views as independent.
    for edge, (i, j) in enumerate(PAIRS):
        views = [(p, reliability[int(bool(ACTIONS[a][2]))]) for a, p in evidence
                 if ACTIONS[a][:2] == (i, j) and p is not None]
        if views:
            probs, weights = zip(*views)
            p = np.clip(np.average(probs, weights=weights), 1e-6, 1 - 1e-6)
            scores += np.where(DIRECTIONS[:, edge], np.log(p), np.log1p(-p))
    scores.setflags(write=False)
    return scores


def posterior(scores):
    weights = np.exp(scores - np.max(scores))
    return weights / weights.sum()


def entropy(p):
    return -sum(v * math.log2(v) for v in (p, 1-p) if v > 0)


class State:
    def __init__(self, fast, ocr, config):
        response = fast if isinstance(fast, dict) else {"order": fast}
        self.fast = tuple(response["order"])
        self.prior = None
        if "order_scores" in response:
            raw = np.asarray(response["order_scores"], dtype=float)
            if raw.shape != (24,) or not np.isfinite(raw).all() or ORDERS[raw.argmax()] != self.fast:
                raise ValueError("Invalid Fast scores or MAP order")
            self.prior = tuple((raw-raw.max()) / config.fast_temperature)
        self.visual = np.asarray(response.get("similarity", np.eye(4)), dtype=float)
        if self.visual.shape != (4,4) or not np.isfinite(self.visual).all():
            raise ValueError("Expected a finite 4x4 panel similarity matrix")
        self.order = self.fast
        self.ocr = tuple(ocr)
        self.config = config
        self.evidence = ()
        self.scores = rankings(self.fast, self.evidence, config.beta, self.prior, config.reliability)
        self.initial_support = posterior(self.scores) @ DIRECTIONS
        self.used = set()

    def update(self, action, observation):
        if action not in range(STOP) or action in self.used:
            raise ValueError("Invalid or repeated query")
        logit = observation["log_odds"]
        p = None
        if logit is not None and math.isfinite(logit):
            temperature = self.config.temperatures[int(bool(ACTIONS[action][2]))]
            p = 1 / (1 + math.exp(-float(np.clip(logit / temperature, -40, 40))))
        self.used = self.used | {action}
        self.evidence += ((action, p),)
        self.scores = rankings(self.fast, self.evidence, self.config.beta, self.prior, self.config.reliability)
        if self.scores[ORDERS.index(self.order)] < self.scores.max():
            self.order = ORDERS[int(self.scores.argmax())]

    def features(self, remaining):
        """One row per action. Only public inputs and acquired observations enter here."""
        support = posterior(self.scores) @ DIRECTIONS
        gap = np.sort(self.scores)[-1] - np.sort(self.scores)[-2]
        rows = []
        for a, (i, j, k) in enumerate(ACTIONS):
            edge = PAIRS.index((i, j))
            observations = [p for q, p in self.evidence if ACTIONS[q][:2] == (i, j) and p is not None]
            positions = [self.order.index(i), self.order.index(j)]
            texts = [set(self.ocr[x-1].lower().split()) for x in (i, j)]
            ref = set(self.ocr[k-1].lower().split()) if k else set()
            overlap = len(ref & (texts[0] | texts[1])) / max(1, len(ref))
            xy = self.visual[i-1, j-1]
            xz, yz = (self.visual[[i-1,j-1], k-1] if k else (0., 0.))
            rows.append([support[edge], entropy(support[edge]),
                         self.fast.index(i)/3, self.fast.index(j)/3,
                         positions[0]/3, positions[1]/3, float(bool(k)),
                         self.order.index(k)/3 if k else -1, overlap,
                         *[min(len(t), 50)/50 for t in texts], len(observations)/3,
                         np.mean(observations) if observations else .5,
                         max(observations)-min(observations) if observations else 0.,
                         float(a in self.used), gap, remaining/2, self.config.cost(a),
                         self.initial_support[edge], entropy(self.initial_support[edge]),
                         xy, xz, yz, min(xz, yz), abs(xz-yz)])
        return np.asarray(rows, dtype=np.float32)


def heuristic(state, remaining, allowed):
    features = state.features(remaining)
    # Prefer a plain pair initially; use a relevant third panel to break a later disagreement.
    def priority(a):
        f = features[a]
        return (f[1], -f[11], f[8] + f[23] if state.used else -f[6], -abs(f[4] - f[5]), -a)
    return max(allowed, key=priority)


def run(fast, ocr, query, config, mode="heuristic", budget=2, policy=None, seed=42):
    if budget not in (0, 1, 2):
        raise ValueError("Adaptive budgets are 0, 1 or 2")
    started = perf_counter()
    state = State(fast, ocr, config)
    initial = state.order
    trace = []
    rng = random.Random(seed)
    available = list(range(STOP))
    planned = []
    if mode in ("fixed", "policy-fixed"):
        for _ in range(budget):
            if mode == "policy-fixed":
                # Track only the precommitted actions. Reveal no answers or score updates.
                state.used = set(planned)
                a = policy.choose(state, budget-len(planned))
                if a == STOP:
                    break
            else:
                a = heuristic(state, budget, [q for q in available if q not in planned])
            planned.append(a)
        state.used = set()
    if mode == "six":
        planned = [a for a in available if ACTIONS[a][2] == 0]
        budget = len(planned)
    for step in range(budget):
        allowed = [a for a in available if a not in state.used]
        if mode == "fast":
            break
        if mode in ("fixed", "policy-fixed", "six"):
            if step == len(planned):
                break
            action = planned[step]
        elif mode == "random":
            action = rng.choice(allowed)
        elif mode == "heuristic":
            action = heuristic(state, budget-step, allowed)
        elif mode == "policy":
            action = policy.choose(state, budget-step)
        else:
            raise ValueError(mode)
        if action == STOP:
            break
        before = state.order
        response = query(action)
        state.update(action, response)
        trace.append({"action": action, "panels": ACTIONS[action], "before": before,
                      "after": state.order, **response})
    return {"fast": initial, "order": state.order, "fast_valid": fast["valid"],
            "fast_pair_probs": state.initial_support.tolist(),
            "final_pair_probs": (posterior(state.scores) @ DIRECTIONS).tolist(),
            "trace": trace, "queries": len(trace), "early_stop": len(trace) < budget,
            "cost": sum(config.cost(row["action"]) for row in trace),
            "vlm_seconds": fast["seconds"] + sum(row["seconds"] for row in trace),
            "tokens": fast["tokens"] + sum(row["tokens"] for row in trace),
            "scheduler_wall_seconds": perf_counter() - started}
