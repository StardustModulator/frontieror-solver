"""0-1 multidimensional knapsack. Instance: {n, m, profits[n], weights[m][n], capacities[m], objective: maximize}.
Solution: {objective_value, selected: [item indices]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n, m = n_for(size, 500), max(1, n_for(size, 10, 1))
    w = [[rng.randint(1, 100) for _ in range(n)] for _ in range(m)]
    p = [int(sum(w[k][j] for k in range(m)) / m + rng.randint(0, 50)) for j in range(n)]
    cap = [int(0.5 * sum(row)) for row in w]
    return {"name": f"knapsack_s{seed}_{size}", "n": n, "m": m, "profits": p, "weights": w, "capacities": cap,
            "objective": "maximize"}


def evaluate(inst: dict, sol: dict):
    sel = sol.get("selected", [])
    v = []
    if len(set(sel)) != len(sel) or any(not (0 <= j < inst["n"]) for j in sel):
        v.append("bad item indices")
        return False, None, v
    for k in range(inst["m"]):
        load = sum(inst["weights"][k][j] for j in sel)
        if load > inst["capacities"][k]:
            v.append(f"capacity {k}: {load} > {inst['capacities'][k]}")
    obj = sum(inst["profits"][j] for j in sel)
    if abs(obj - sol.get("objective_value", float("nan"))) > 1e-6:
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst: dict) -> dict:
    n, m = inst["n"], inst["m"]
    ratio = sorted(range(n), key=lambda j: -inst["profits"][j] / (1 + sum(inst["weights"][k][j] / inst["capacities"][k] for k in range(m))))
    load, sel = [0] * m, []
    for j in ratio:
        if all(load[k] + inst["weights"][k][j] <= inst["capacities"][k] for k in range(m)):
            sel.append(j)
            for k in range(m):
                load[k] += inst["weights"][k][j]
    return {"objective_value": sum(inst["profits"][j] for j in sel), "selected": sorted(sel)}
