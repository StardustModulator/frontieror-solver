"""p-median / uncapacitated facility location flavour. Instance: {n, p, coords, demand[n], dist[n][n] (int),
objective: minimize}. Solution: {objective_value, medians: [p node ids], assign: [median of node i]}."""

from __future__ import annotations

import random

from forlab.generators._common import dist_matrix, n_for, points


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n = n_for(size, 300, 8)
    pts = points(rng, n)
    return {"name": f"pmedian_s{seed}_{size}", "n": n, "p": max(2, n // 20), "coords": pts,
            "demand": [rng.randint(1, 10) for _ in range(n)], "dist": dist_matrix(pts), "objective": "minimize"}


def evaluate(inst, sol):
    med, asg, v = sol.get("medians", []), sol.get("assign", []), []
    if len(set(med)) != inst["p"] or any(not (0 <= k < inst["n"]) for k in med):
        v.append("need exactly p distinct medians")
    if len(asg) != inst["n"] or any(a not in med for a in asg):
        v.append("every node must be assigned to a median")
        return False, None, v
    obj = sum(inst["demand"][i] * inst["dist"][i][asg[i]] for i in range(inst["n"]))
    if obj != sol.get("objective_value"):
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    n, p, d, w = inst["n"], inst["p"], inst["dist"], inst["demand"]
    med: list[int] = []
    best = [10**12] * n
    for _ in range(p):  # greedy add
        k = min((k for k in range(n) if k not in med),
                key=lambda k: sum(w[i] * min(best[i], d[i][k]) for i in range(n)))
        med.append(k)
        best = [min(best[i], d[i][k]) for i in range(n)]
    asg = [min(med, key=lambda k: d[i][k]) for i in range(n)]
    return {"objective_value": sum(w[i] * d[i][asg[i]] for i in range(n)), "medians": med, "assign": asg}
