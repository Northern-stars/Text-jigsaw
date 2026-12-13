"""Measurement on blind predictions and development-only search diagnostics."""
from copy import copy
import numpy as np
from .core import STOP, loss
from .policy import state_for


def summarize(rows, refs):
    if not rows or len({r["puzzle_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique, nonempty predictions")
    correct = pair = position = edges = fast_ok = fixed = broken = 0
    for row in rows:
        gt = refs[row["puzzle_id"]]
        order = tuple(row["order"])
        pair += 1 - loss(order, gt)
        correct += order == gt
        position += sum(a == b for a, b in zip(order, gt))/4
        edges += len(set(zip(order, order[1:])) & set(zip(gt, gt[1:])))/3
        initial = tuple(row["fast"]) == gt
        fast_ok += initial
        fixed += not initial and order == gt
        broken += initial and order != gt
    n = len(rows)
    return {"puzzles": n, "exact_match": correct/n, "pairwise_accuracy": pair/n,
            "position_accuracy": position/n, "directed_adjacency_f1": edges/n,
            "wrong_to_right": fixed, "fast_wrong": n-fast_ok, "right_to_wrong": broken,
            "fast_correct": fast_ok, "early_stop_rate": np.mean([r["early_stop"] for r in rows]),
            "mean_queries": np.mean([r["queries"] for r in rows]),
            "fast_valid_rate": np.mean([r["fast_valid"] for r in rows]),
            "mean_tokens": np.mean([r["tokens"] for r in rows]),
            "mean_seconds": np.mean([r["seconds"] for r in rows]),
            "p95_seconds": np.percentile([r["seconds"] for r in rows], 95)}


def oracle(row, gt, config):
    initial = state_for(row, config)
    best = [0., 0.]
    initial_loss = config.risk(initial.order, gt)
    for a in range(STOP):
        one = copy(initial)
        one.update(a, row["queries"][a])
        gain = initial_loss - config.risk(one.order, gt) - config.cost_weight*config.cost(a)
        best[0] = max(best[0], gain)
        best[1] = max(best[1], gain)
        for b in range(STOP):
            if a != b:
                two = copy(one)
                two.update(b, row["queries"][b])
                gain = initial_loss - config.risk(two.order, gt) - config.cost_weight*(config.cost(a)+config.cost(b))
                best[1] = max(best[1], gain)
    return best


def random_oracle(rows, refs, config, trials, seed):
    """Remove directional information but preserve confidence magnitudes and query costs."""
    if trials < 1:
        raise ValueError("Expected positive trial count")
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(trials):
        for row in rows:
            queries = [dict(q, log_odds=float(rng.choice([-1,1]))*q["log_odds"])
                       if q["log_odds"] is not None else q for q in row["queries"]]
            gains.append(oracle(dict(row, queries=queries), refs[row["puzzle_id"]], config))
    one, two = np.mean(gains, axis=0)
    return {"trials": trials, "one_step_net_gain": one, "two_step_net_gain": two}
