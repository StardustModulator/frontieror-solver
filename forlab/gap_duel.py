"""Offline practice: greedy generalized assignment vs price-guided search, with a replayable lower bound. Prints JSON.

Bound: for integer prices p >= 0 and scale S, every feasible assignment costs at least
ceil((sum_j min_i(S * cost[i][j] + p[i] * resource[i][j]) - sum_i p[i] * capacity[i]) / S).
"""

from __future__ import annotations

import argparse
import json
import sys

from forlab.generators import SIZES, generic_assignment

SCALE = 10_000


def lower_bound(inst, prices, scale=SCALE):
    """(certified bound, scaled Lagrangian value, unused capacity per agent in the relaxed solution)."""
    value, room = -sum(p * c for p, c in zip(prices, inst["capacity"])), list(inst["capacity"])
    for j in range(inst["n"]):
        best, i = min((scale * inst["cost"][i][j] + prices[i] * inst["resource"][i][j], i) for i in range(inst["m"]))
        value += best
        room[i] -= inst["resource"][i][j]
    return -(-value // scale), value, room


def tune_prices(inst, target, iterations=300):
    """Best prices found by integer subgradient steps towards `target`, a cost used only to size the steps."""
    prices = best = [0] * inst["m"]
    best_value, step, stale = None, 2048, 0  # step is in 1/1024ths of the distance to the target
    for _ in range(iterations):
        _, value, room = lower_bound(inst, prices)
        if best_value is None or value > best_value:
            best, best_value, stale = prices, value, 0
        elif (stale := stale + 1) == 15:
            step, stale = step // 2, 0
        slope = [0 if p == 0 and r > 0 else -r for p, r in zip(prices, room)]
        norm, distance = sum(g * g for g in slope), target * SCALE - value
        if not norm or not step or distance <= 0:
            break
        prices = [max(0, p + step * distance * g // (1024 * norm)) for p, g in zip(prices, slope)]
    return best


def regret_assign(inst, prices):
    """Places the job that loses most by missing its best priced agent first; None if some job no longer fits."""
    room, left, a = list(inst["capacity"]), set(range(inst["n"])), [None] * inst["n"]
    priced = [sorted((SCALE * inst["cost"][i][j] + prices[i] * inst["resource"][i][j], i) for i in range(inst["m"]))
              for j in range(inst["n"])]
    while left:
        pick = None
        for j in left:
            fits = [(c, i) for c, i in priced[j] if inst["resource"][i][j] <= room[i]][:2]
            if not fits:
                return None
            key = (len(fits) == 1, fits[-1][0] - fits[0][0], -j)
            if pick is None or key > pick[0]:
                pick = key, j, fits[0][1]
        _, j, i = pick
        a[j] = i
        room[i] -= inst["resource"][i][j]
        left.remove(j)
    return a


def improve(inst, start):
    """Cuts the cost of a feasible assignment until no job shift, or shift that ejects one job elsewhere, helps."""
    cost, res, a, room = inst["cost"], inst["resource"], list(start), list(inst["capacity"])
    jobs = range(inst["n"])
    for j in jobs:
        room[a[j]] -= res[a[j]][j]
    cheap = [sorted(range(inst["m"]), key=lambda i: cost[i][j]) for j in jobs]

    def move(j, i):
        room[a[j]] += res[a[j]][j]
        room[i] -= res[i][j]
        a[j] = i

    def step(j):
        s = a[j]
        for t in cheap[j]:
            if cost[t][j] >= cost[s][j]:
                break
            if res[t][j] <= room[t]:
                move(j, t)
                return True
        for k in jobs:
            t = a[k]
            if t == s or res[t][j] > room[t] + res[t][k]:
                continue
            for i in cheap[k]:
                if cost[t][j] + cost[i][k] >= cost[s][j] + cost[t][k]:
                    break
                if i != t and res[i][k] <= room[i] + (res[s][j] if i == s else 0):
                    move(k, i)
                    move(j, t)
                    return True
        return False

    while any([step(j) for j in jobs]):
        pass
    return a


def check(inst, sol) -> dict:
    """Assignment with its validity and recomputed cost; an invalid one has no cost."""
    a = sol["assignment"]
    if any(type(i) is not int for i in a):  # evaluate would accept floats and bools, or crash on None
        ok, cost, violations = False, None, ["assignment has non-integer agents"]
    else:
        ok, cost, violations = generic_assignment.evaluate(inst, sol)
    return {"valid": ok, "cost": cost if ok else None, "assignment": a, "violations": violations}


def duel(inst) -> dict:
    def solve(a):
        a = improve(inst, a)
        return check(inst, {"assignment": a, "objective_value": sum(inst["cost"][i][j] for j, i in enumerate(a))})

    base = check(inst, generic_assignment.baseline(inst))
    found = [base, solve(base["assignment"])] if base["valid"] else []
    target = min((s["cost"] for s in found), default=sum(map(max, zip(*inst["cost"]))))
    prices = tune_prices(inst, target)
    for percent in (0, 50, 80, 90, 100, 110, 125, 150, 200):
        if a := regret_assign(inst, [p * percent // 100 for p in prices]):
            found.append(solve(a))
    best, bound = min(found, key=lambda s: s["cost"], default=None), lower_bound(inst, prices)[0]
    if any(not s["valid"] or s["cost"] < bound for s in found):
        raise ValueError(f"{inst['name']}: search result is invalid or beats the lower bound {bound}")
    status = "no_solution_found" if best is None else "proven_optimal" if best["cost"] == bound else "feasible"
    return {
        "instance": inst["name"], "status": status, "baseline": base, "challenger": best,
        "bound": bound, "scale": SCALE, "prices": prices,
        "saving": base["cost"] - best["cost"] if base["valid"] else None,
        "gap_percent": round(100 * (best["cost"] - bound) / best["cost"], 3) if best and best["cost"] else None,
    }


def summarize(rows) -> dict:
    """Costs and savings cover only instances where the baseline is valid too."""
    both, solved = [r for r in rows if r["baseline"]["valid"]], [r for r in rows if r["challenger"]]
    old, new = (sum(r[side]["cost"] for r in both) for side in ("baseline", "challenger"))
    cost, bound = sum(r["challenger"]["cost"] for r in solved), sum(r["bound"] for r in solved)
    return {
        "instances": len(rows), "baseline_valid": len(both), "challenger_valid": len(solved), "compared": len(both),
        "baseline_cost": old, "challenger_cost": new, "saving_percent": round(100 * (old - new) / old, 3) if old else None,
        "proven_optimal": sum(r["status"] == "proven_optimal" for r in rows),
        "total_gap_percent": round(100 * (cost - bound) / cost, 3) if cost else None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.gap_duel", description=__doc__.splitlines()[0])
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 0")
    a = p.parse_args(argv)
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    try:
        rows = [{"seed": s, **duel(generic_assignment.generate(s, a.size))} for s in range(a.seeds)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    note = "generated practice instances, not a competition score"
    print(json.dumps({"note": note, "size": a.size, "summary": summarize(rows), "results": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
