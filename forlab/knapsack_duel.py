"""Offline practice: greedy knapsack vs price-guided fills, with a replayable upper bound. Prints JSON.

Bound: for integer prices p >= 0 and scale S, no feasible selection earns more than
floor((sum_k p[k] * capacity[k] + sum_j max(0, S * profit[j] - sum_k p[k] * weight[k][j])) / S).
"""

from __future__ import annotations

import argparse
import json
import sys

from forlab.generators import SIZES, generic_knapsack

SCALE = 10_000


def upper_bound(inst, prices, scale=SCALE):
    """(certified bound, scaled dual value, capacity left per constraint by the items worth their price)."""
    if min(prices) < 0:
        raise ValueError("prices must be non-negative")
    value, room = sum(p * c for p, c in zip(prices, inst["capacities"])), list(inst["capacities"])
    for profit, *weights in zip(inst["profits"], *inst["weights"]):
        reduced = scale * profit - sum(p * w for p, w in zip(prices, weights))
        if reduced > 0:
            value += reduced
            room = [r - w for r, w in zip(room, weights)]
    return value // scale, value, room


def fill(inst, prices) -> dict:
    """Adds every item that still fits, highest profit per priced weight first; ties keep the lowest index."""
    items, room, chosen = list(zip(*inst["weights"])), list(inst["capacities"]), []
    density = [profit / max(1, sum(p * w for p, w in zip(prices, ws))) for profit, ws in zip(inst["profits"], items)]
    for j in sorted(range(inst["n"]), key=lambda j: -density[j]):
        if all(w <= r for w, r in zip(items[j], room)):
            chosen.append(j)
            room = [r - w for r, w in zip(room, items[j])]
    return {"objective_value": sum(inst["profits"][j] for j in chosen), "selected": sorted(chosen)}


def search(inst, start, iterations=300):
    """(best selection, best bound, its prices) over projected subgradient steps; `start` is kept unless beaten."""
    best, prices, lowest = start, [0] * inst["m"], None
    best_prices, step, stale = prices, 2048, 0  # step is in 1/1024ths of the distance to the best profit
    for _ in range(iterations):
        _, value, room = upper_bound(inst, prices)
        if lowest is None or value < lowest:
            lowest, best_prices, stale = value, prices, 0
        elif (stale := stale + 1) == 15:
            step, stale = step // 2, 0
        best = max(best, fill(inst, prices), key=lambda s: s["objective_value"])  # ties keep the earlier one
        slope = [0 if p == 0 and r > 0 else r for p, r in zip(prices, room)]
        norm, distance = sum(g * g for g in slope), value - best["objective_value"] * SCALE
        if not norm or not step or lowest // SCALE <= best["objective_value"]:
            break
        prices = [max(0, p - step * distance * g // (1024 * norm)) for p, g in zip(prices, slope)]
    return best, lowest // SCALE, best_prices


def duel(inst) -> dict:
    """Both selections and the bound; ValueError if a selection is invalid, got worse, or beats the bound."""
    base = generic_knapsack.baseline(inst)
    best, bound, prices = search(inst, base)
    for label, sol in (("baseline", base), ("candidate", best)):
        ok, _, violations = generic_knapsack.evaluate(inst, sol)
        if not ok:
            raise ValueError(f"{inst['name']}: {label} is invalid: {violations}")
    old, new = base["objective_value"], best["objective_value"]
    if not old <= new <= bound:
        raise ValueError(f"{inst['name']}: candidate {new} is worse than baseline {old} or beats the bound {bound}")
    return {
        "baseline": base,
        "candidate": best,
        "status": "proven_optimal" if new == bound else "feasible",
        "gain": new - old,
        "bound": bound,
        "scale": SCALE,
        "prices": prices,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="forlab knapsack-duel", description=__doc__.splitlines()[0])
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 0")
    a = p.parse_args(argv)
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    try:
        rows = [{"seed": s, **duel(generic_knapsack.generate(s, a.size))} for s in range(a.seeds)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    summary = {f"{side}_profit": sum(r[side]["objective_value"] for r in rows) for side in ("baseline", "candidate")}
    summary |= {"bound": sum(r["bound"] for r in rows), "proven_optimal": sum(r["status"] != "feasible" for r in rows)}
    note = "generated practice instances, not a competition score"
    print(json.dumps({"note": note, "size": a.size, "summary": summary, "results": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
