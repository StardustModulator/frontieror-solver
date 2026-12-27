"""Generator for fischetti1998 (Orienteering Problem), mimicking the benchmark's "Class III random" instances.

Reproduces the benchmark recipe (verified on tiny_instance and large_instance_1/2, which give the same nu_TSP_approx
and t0): symmetric travel times uniform in [1, 100], made metric with Floyd-Warshall; prizes uniform in [1, 100]
(depot prize 0); nu_TSP = floor(0.95 * nearest-neighbour tour length from the depot + 0.5); t0 = ceil(alpha * nu_TSP).
"""

from __future__ import annotations

import math

import numpy as np

SIZE_N = {"tiny": 25, "small": 100, "medium": 250, "large": 500}
ALPHAS = (0.2, 0.4, 0.5, 0.6, 0.8)


def _nn_tour_length(D: np.ndarray) -> int:
    n = D.shape[0]
    unvisited = np.ones(n, dtype=bool)
    unvisited[0] = False
    cur, total = 0, 0
    for _ in range(n - 1):
        row = np.where(unvisited, D[cur], np.iinfo(np.int64).max)
        nxt = int(np.argmin(row))  # ties -> smallest index (as in the benchmark)
        total += int(D[cur, nxt])
        unvisited[nxt] = False
        cur = nxt
    return total + int(D[cur, 0])


DEV_AXES = {"alpha": ALPHAS}


def generate(seed: int, size: str = "medium", *, development=None) -> dict:
    if size not in SIZE_N:
        raise ValueError(f"size must be one of {tuple(SIZE_N)}")
    rng = np.random.default_rng(seed)
    n = SIZE_N[size]
    alpha = float(ALPHAS[int(rng.integers(len(ALPHAS)))])
    if development:
        alpha = development.get("alpha", alpha)
    # random symmetric times in [1, 100], then shortest paths (triangle inequality)
    A = rng.integers(1, 101, size=(n, n)).astype(np.int64)
    A = np.triu(A, 1)
    A = A + A.T
    D = A.copy()
    for k in range(n):
        np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :], out=D)
    np.fill_diagonal(D, 0)
    prizes = rng.integers(1, 101, size=n)
    prizes[0] = 0
    nu = int(math.floor(0.95 * _nn_tour_length(D) + 0.5))
    t0 = int(math.ceil(alpha * nu))
    travel = {}
    for i in range(n):
        row = D[i]
        for j in range(i + 1, n):
            travel[f"({i + 1},{j + 1})"] = int(row[j])
    return {
        "problem": "Orienteering Problem (OP)",
        "source": "Fischetti, Salazar Gonzalez, Toth (1998) - Class III random instances",
        "n": n,
        "alpha": alpha,
        "depot": 1,
        "t0": t0,
        "nu_TSP_approx": nu,
        "seed_used": int(seed),
        "iteration_used": 0,
        "prizes": {str(i + 1): int(prizes[i]) for i in range(n)},
        "travel_times": travel,
        "notes": {
            "node_indexing": "1-based (depot is node 1)",
            "travel_times_format": "symmetric, keyed as (i,j) with i<j",
            "triangularization": "Floyd-Warshall shortest-path applied to enforce triangle inequality",
            "prize_range": "[1, 100] for non-depot nodes, 0 for depot",
            "travel_time_initial_range": "[1, 100] uniform random integers before triangularization",
            "nu_TSP_formula": "floor(0.95 * UB_TSP + 0.5) where UB_TSP is nearest-neighbor tour length",
            "t0_formula": "ceil(alpha * nu_TSP)",
        },
    }
