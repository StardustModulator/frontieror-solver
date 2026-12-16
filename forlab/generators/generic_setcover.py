"""Weighted set cover. Instance: {n_elements, sets: [{cost, elements[]}], objective: minimize}. Every element is
covered by at least one set. Solution: {objective_value, chosen: [set indices]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    ne = n_for(size, 400, 6)
    ns = ne * 3
    sets = []
    for _ in range(ns):
        k = rng.randint(2, max(3, ne // 20))
        el = sorted(rng.sample(range(ne), min(k, ne)))
        sets.append({"cost": rng.randint(1, 20) + len(el), "elements": el})
    covered = {e for s in sets for e in s["elements"]}
    for e in range(ne):
        if e not in covered:
            sets.append({"cost": 25, "elements": [e]})
    return {"name": f"setcover_s{seed}_{size}", "n_elements": ne, "sets": sets, "objective": "minimize"}


def evaluate(inst, sol):
    ch, v = sol.get("chosen", []), []
    if any(not (0 <= s < len(inst["sets"])) for s in ch) or len(set(ch)) != len(ch):
        return False, None, ["bad set indices"]
    cov = {e for s in ch for e in inst["sets"][s]["elements"]}
    if len(cov) != inst["n_elements"]:
        v.append(f"{inst['n_elements'] - len(cov)} elements uncovered")
    obj = sum(inst["sets"][s]["cost"] for s in ch)
    if obj != sol.get("objective_value"):
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    unc = set(range(inst["n_elements"]))
    ch = []
    while unc:
        s = min((s for s in range(len(inst["sets"])) if unc & set(inst["sets"][s]["elements"])),
                key=lambda s: inst["sets"][s]["cost"] / len(unc & set(inst["sets"][s]["elements"])))
        ch.append(s)
        unc -= set(inst["sets"][s]["elements"])
    # drop redundant sets
    for s in sorted(ch, key=lambda s: -inst["sets"][s]["cost"]):
        rest = [t for t in ch if t != s]
        if len({e for t in rest for e in inst["sets"][t]["elements"]}) == inst["n_elements"]:
            ch = rest
    return {"objective_value": sum(inst["sets"][s]["cost"] for s in ch), "chosen": sorted(ch)}
