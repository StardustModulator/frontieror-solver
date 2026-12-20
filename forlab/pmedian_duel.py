"""Offline practice: greedy p-median baseline vs best-improvement one-for-one swaps on it. Prints JSON."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys

from forlab.generators import SIZES, generic_pmedian


def best_swap(inst, medians):
    """(gain, opened site, closed site) of the swap that cuts the cost most, or None if no swap cuts it.

    O(n^2): a candidate's gain is what it saves with every median kept, shared by all swaps that open it, minus the
    penalty of the closed median, whose sites move to the candidate or to their second nearest median.
    Ties go to the lowest opened id, then the lowest closed id.
    """
    sites = []  # (weight, distances, nearest median, its distance, second nearest distance)
    for w, row in zip(inst["demand"], inst["dist"]):
        (d1, owner), (d2, _) = heapq.nsmallest(2, [(row[m], m) for m in medians] + [(math.inf, -1)])
        sites.append((w, row, owner, d1, d2))
    best = None
    for new in sorted(set(range(inst["n"])) - set(medians)):
        shared, penalty = 0, dict.fromkeys(medians, 0)
        for w, row, owner, d1, d2 in sites:
            d = row[new]
            if d < d1:
                shared += w * (d1 - d)
            else:
                penalty[owner] += w * (min(d, d2) - d1)
        loss, old = min((loss, m) for m, loss in penalty.items())
        if shared - loss > (best[0] if best else 0):
            best = shared - loss, new, old
    return best


def _assigned(inst, medians):
    """Full solution with every site at its nearest median; ties go to the first listed, as in the baseline."""
    assign = [min(medians, key=row.__getitem__) for row in inst["dist"]]
    cost = sum(w * row[m] for w, row, m in zip(inst["demand"], inst["dist"], assign))
    return {"objective_value": cost, "medians": medians, "assign": assign}


def improve(inst, start):
    """Applies best swaps to `start` until none helps. Returns (solution, number of swaps)."""
    medians, swaps = list(start["medians"]), 0
    while move := best_swap(inst, medians):
        _, new, old = move
        medians[medians.index(old)] = new
        swaps += 1
    return _assigned(inst, medians), swaps


def checked(inst, sol, label):
    """Recomputed cost; ValueError unless `sol` is valid, in exact integers, and as cheap as a fresh assignment."""
    medians = sol["medians"]
    if any(type(x) is not int for x in (sol["objective_value"], *medians, *sol["assign"])):
        raise ValueError(f"{inst['name']}: {label} has non-integer values")
    if len(medians) != inst["p"]:  # evaluate only counts distinct medians
        raise ValueError(f"{inst['name']}: {label} lists {len(medians)} medians, not {inst['p']}")
    if any(not 0 <= m < inst["n"] for m in medians):  # evaluate would index with them
        raise ValueError(f"{inst['name']}: {label} has a median out of range")
    ok, cost, violations = generic_pmedian.evaluate(inst, sol)
    if not ok:
        raise ValueError(f"{inst['name']}: {label} is invalid: {violations}")
    if cost != (nearest := _assigned(inst, medians)["objective_value"]):
        raise ValueError(f"{inst['name']}: {label} costs {cost}, but nearest medians give {nearest}")
    return cost


def duel(inst) -> dict:
    base = generic_pmedian.baseline(inst)
    old = checked(inst, base, "baseline")
    sol, swaps = improve(inst, base)
    new = checked(inst, sol, "improved")
    if new > old:
        raise ValueError(f"{inst['name']}: improved cost {new} is worse than baseline {old}")
    return {"instance": inst["name"], "baseline": base, "improved": sol, "swaps": swaps}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.pmedian_duel", description=__doc__)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seed", type=int, default=1, help="first seed")
    p.add_argument("--n", type=int, default=5, help="number of consecutive seeds")
    a = p.parse_args(argv)
    if a.n < 1:
        p.error("--n must be at least 1")
    try:
        rows = [{"seed": s, **duel(generic_pmedian.generate(s, a.size))} for s in range(a.seed, a.seed + a.n)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    totals = {f"{side}_cost": sum(r[side]["objective_value"] for r in rows) for side in ("baseline", "improved")}
    totals["swaps"] = sum(r["swaps"] for r in rows)
    note = "generated practice instances, not a competition score"
    print(json.dumps({"note": note, "size": a.size, "totals": totals, "results": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
