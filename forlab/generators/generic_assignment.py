"""Generalized assignment problem (GAP). Instance: {agents m, jobs n, cost[m][n], resource[m][n], capacity[m],
objective: minimize}. Solution: {objective_value, assignment: [agent of job j]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n = n_for(size, 200, 6)
    m = max(2, n // 10)
    res = [[rng.randint(5, 25) for _ in range(n)] for _ in range(m)]
    cost = [[rng.randint(10, 50) for _ in range(n)] for _ in range(m)]
    cap = [int(1.2 * sum(res[i]) / m) for i in range(m)]
    return {"name": f"gap_s{seed}_{size}", "m": m, "n": n, "cost": cost, "resource": res, "capacity": cap,
            "objective": "minimize"}


def evaluate(inst, sol):
    a, v = sol.get("assignment", []), []
    if len(a) != inst["n"] or any(not (0 <= i < inst["m"]) for i in a):
        return False, None, ["assignment must give an agent for every job"]
    for i in range(inst["m"]):
        if sum(inst["resource"][i][j] for j in range(inst["n"]) if a[j] == i) > inst["capacity"][i]:
            v.append(f"agent {i} over capacity")
    obj = sum(inst["cost"][a[j]][j] for j in range(inst["n"]))
    if obj != sol.get("objective_value"):
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    m, n = inst["m"], inst["n"]
    load = [0] * m
    a = [None] * n
    order = sorted(range(n), key=lambda j: -max(inst["resource"][i][j] for i in range(m)))
    for j in order:
        cands = sorted(range(m), key=lambda i: inst["cost"][i][j] + 0.5 * inst["resource"][i][j])
        for i in cands:
            if load[i] + inst["resource"][i][j] <= inst["capacity"][i]:
                a[j] = i
                load[i] += inst["resource"][i][j]
                break
        else:
            i = min(range(m), key=lambda i: load[i])
            a[j] = i
            load[i] += inst["resource"][i][j]
    return {"objective_value": sum(inst["cost"][a[j]][j] for j in range(n)), "assignment": a}
