"""Frozen evolutionary-search implementation used in the FoCAST comparison."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from .core import H, TARGET_TOL, FrozenCaseModel, baseline_q

POP_SIZE = 64
TOURNAMENT_SIZE = 2
CROSSOVER_PROB = 0.90
ETA_C = 15.0
MUTATION_PROB = 1.0 / H
ETA_M = 20.0
ELITE_COUNT = 2
DEFAULT_GA_SEEDS = (1, 2, 3, 4, 5)

def rank_key(valid: bool, J: float, final_y: float, target: float) -> tuple:
    if valid:
        return (0, float(J), -float(final_y))
    return (1, float(max(0.0, target - final_y)), float(J))


def order_population(vals: dict[str, np.ndarray], target: float) -> np.ndarray:
    valid = vals["final_y"] >= target - TARGET_TOL
    idx = list(range(len(valid)))
    idx.sort(
        key=lambda i: rank_key(
            bool(valid[i]),
            float(vals["J"][i]),
            float(vals["final_y"][i]),
            target,
        )
    )
    return np.asarray(idx, dtype=int)


def evaluate_population(cm: FrozenCaseModel, q: np.ndarray) -> dict[str, np.ndarray]:
    return cm.evaluate_batch_np(np.asarray(q, dtype=float))


def best_record(q: np.ndarray, vals: dict[str, np.ndarray], target: float) -> dict[str, Any]:
    order = order_population(vals, target)
    i = int(order[0])
    valid = bool(vals["final_y"][i] >= target - TARGET_TOL)
    return {
        "q": np.asarray(q[i], dtype=float),
        "J": float(vals["J"][i]),
        "lint": float(vals["lint"][i]),
        "lsmooth": float(vals["lsmooth"][i]),
        "z": np.asarray(vals["z"][i], dtype=float),
        "final_y": float(vals["final_y"][i]),
        "valid": valid,
        "shortfall": float(max(0.0, target - vals["final_y"][i])),
    }


def better(a: dict[str, Any] | None, b: dict[str, Any], target: float) -> dict[str, Any]:
    if a is None:
        return b
    ka = rank_key(bool(a["valid"]), float(a["J"]), float(a["final_y"]), target)
    kb = rank_key(bool(b["valid"]), float(b["J"]), float(b["final_y"]), target)
    return b if kb < ka else a


def tournament_parent(
    pop: np.ndarray,
    vals: dict[str, np.ndarray],
    target: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(pop)
    replace = n < TOURNAMENT_SIZE
    cand = rng.choice(n, size=TOURNAMENT_SIZE, replace=replace)
    winner = min(
        cand,
        key=lambda i: rank_key(
            bool(vals["final_y"][i] >= target - TARGET_TOL),
            float(vals["J"][i]),
            float(vals["final_y"][i]),
            target,
        ),
    )
    return pop[int(winner)].copy()


def sbx_pair(
    p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > CROSSOVER_PROB:
        return c1, c2

    for j in range(H):
        if rng.random() > 0.5:
            continue
        x1, x2 = float(p1[j]), float(p2[j])
        if abs(x1 - x2) <= 1e-14:
            continue
        if x1 > x2:
            x1, x2 = x2, x1

        rand = rng.random()

        beta = 1.0 + (2.0 * (x1 - 0.0) / (x2 - x1))
        alpha = 2.0 - beta ** (-(ETA_C + 1.0))
        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (ETA_C + 1.0))
        else:
            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (ETA_C + 1.0))
        child1 = 0.5 * ((x1 + x2) - betaq * (x2 - x1))

        beta = 1.0 + (2.0 * (1.0 - x2) / (x2 - x1))
        alpha = 2.0 - beta ** (-(ETA_C + 1.0))
        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (ETA_C + 1.0))
        else:
            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (ETA_C + 1.0))
        child2 = 0.5 * ((x1 + x2) + betaq * (x2 - x1))

        child1 = float(np.clip(child1, 0.0, 1.0))
        child2 = float(np.clip(child2, 0.0, 1.0))
        if rng.random() <= 0.5:
            c1[j], c2[j] = child2, child1
        else:
            c1[j], c2[j] = child1, child2

    return c1, c2


def polynomial_mutation(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = x.copy()
    for j in range(H):
        if rng.random() > MUTATION_PROB:
            continue
        val = float(y[j])
        delta1 = val
        delta2 = 1.0 - val
        rand = rng.random()
        mut_pow = 1.0 / (ETA_M + 1.0)

        if rand <= 0.5:
            xy = 1.0 - delta1
            val2 = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (ETA_M + 1.0))
            deltaq = val2 ** mut_pow - 1.0
        else:
            xy = 1.0 - delta2
            val2 = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (ETA_M + 1.0))
            deltaq = 1.0 - val2 ** mut_pow

        y[j] = np.clip(val + deltaq, 0.0, 1.0)
    return y


def make_initial_population(cm: FrozenCaseModel, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        raise ValueError("GA budget must be positive")
    q = rng.random((n, H))
    q[0] = baseline_q(cm.z_prev)
    return q


def make_offspring(
    pop: np.ndarray,
    vals: dict[str, np.ndarray],
    target: float,
    n_children: int,
    rng: np.random.Generator,
) -> np.ndarray:
    kids = []
    while len(kids) < n_children:
        p1 = tournament_parent(pop, vals, target, rng)
        p2 = tournament_parent(pop, vals, target, rng)
        c1, c2 = sbx_pair(p1, p2, rng)
        kids.append(polynomial_mutation(c1, rng))
        if len(kids) < n_children:
            kids.append(polynomial_mutation(c2, rng))
    return np.asarray(kids, dtype=float)


def concat_vals(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}


def subset_vals(vals: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in vals.items()}


def run_ga(
    cm: FrozenCaseModel,
    target: float,
    eval_budget: int,
    ga_seed: int,
    *,
    pop_size: int = POP_SIZE,
) -> dict[str, Any]:
    """Run one GA replicate using exactly eval_budget forward evaluations."""
    budget = int(eval_budget)
    if budget < 1:
        raise ValueError(f"Invalid evaluation budget: {budget}")

    rng = np.random.default_rng(int(ga_seed))
    t0 = time.perf_counter()
    e0 = cm.eval_count

    n0 = min(pop_size, budget)
    pop = make_initial_population(cm, n0, rng)
    vals = evaluate_population(cm, pop)
    used = n0
    best = best_record(pop, vals, target)
    generations = 0

    while used < budget:
        generations += 1
        n_children = min(max(1, pop_size - min(ELITE_COUNT, len(pop))), budget - used)
        children = make_offspring(pop, vals, target, n_children, rng)
        child_vals = evaluate_population(cm, children)
        used += n_children

        child_best = best_record(children, child_vals, target)
        best = better(best, child_best, target)

        combined_pop = np.vstack([pop, children])
        combined_vals = concat_vals(vals, child_vals)
        order = order_population(combined_vals, target)
        keep = order[: min(pop_size, len(order))]
        pop = combined_pop[keep]
        vals = subset_vals(combined_vals, keep)

    actual = int(cm.eval_count - e0)
    if actual != budget:
        raise RuntimeError(f"GA evaluation accounting mismatch: expected {budget}, got {actual}")

    return {
        **best,
        "ga_seed": int(ga_seed),
        "eval_budget": budget,
        "n_forward_evals": actual,
        "n_generations": int(generations),
        "population_size": int(pop_size),
        "wall_seconds": float(time.perf_counter() - t0),
    }
