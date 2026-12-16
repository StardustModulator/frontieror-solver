"""Bin packing. Instance: {n, capacity, sizes[n], objective: minimize}. Solution: {objective_value (= bins used),
bins: [[item indices], ...]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n, cap = n_for(size, 1000), 1000
    return {"name": f"binpacking_s{seed}_{size}", "n": n, "capacity": cap,
            "sizes": [rng.randint(cap // 20, cap // 2) for _ in range(n)], "objective": "minimize"}


def evaluate(inst, sol):
    bins, v = sol.get("bins", []), []
    items = sorted(j for b in bins for j in b)
    if items != list(range(inst["n"])):
        v.append("each item must be in exactly one bin")
    for i, b in enumerate(bins):
        if sum(inst["sizes"][j] for j in b if 0 <= j < inst["n"]) > inst["capacity"]:
            v.append(f"bin {i} over capacity")
    obj = sum(1 for b in bins if b)
    if obj != sol.get("objective_value"):
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    order = sorted(range(inst["n"]), key=lambda j: -inst["sizes"][j])
    bins, loads = [], []
    for j in order:  # first fit decreasing
        for i, ld in enumerate(loads):
            if ld + inst["sizes"][j] <= inst["capacity"]:
                bins[i].append(j)
                loads[i] += inst["sizes"][j]
                break
        else:
            bins.append([j])
            loads.append(inst["sizes"][j])
    return {"objective_value": len(bins), "bins": bins}
