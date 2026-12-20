"""Offline practice: `generic_vrptw.baseline` vs deterministic inter-route local search on it. Prints JSON."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations

from forlab.generators import SIZES, generic_vrptw
from forlab.generators.generic_cvrp import route_cost


def _swaps(d, a, b):
    """Yield (distance change, new a, new b) for swapping segments of 0, 1, 2 or all remaining stops. An empty segment
    makes it a relocation, two full tails a tail exchange. Order inside a segment is kept."""

    def segments(r):
        return [(i, j) for i in range(len(r) + 1) for j in sorted({i, i + 1, i + 2, len(r)}) if j <= len(r)]

    def link(prev, seg, nxt):  # segment-internal distance is left out: it moves along unchanged
        return d[prev][seg[0]] + d[seg[-1]][nxt] if seg else d[prev][nxt]

    ends_b = [(b[:k], b[k:m], b[m:]) for k, m in segments(b)]
    for i, j in segments(a):
        head, seg, tail = a[:i], a[i:j], a[j:]
        p, n = head[-1] if head else 0, tail[0] if tail else 0
        for head_b, seg_b, tail_b in ends_b:
            q, m = head_b[-1] if head_b else 0, tail_b[0] if tail_b else 0
            delta = link(p, seg_b, n) + link(q, seg, m) - link(p, seg, n) - link(q, seg_b, m)
            yield delta, (head, seg_b, tail), (head_b, seg, tail_b)


def improve(inst, routes, max_moves=1000):
    """Apply the best strictly shorter feasible swap, at most `max_moves` times. `routes` must be feasible. Both changed
    routes are re-timed in full, so waiting, service, later deadlines and the depot return all count."""

    def fits(r):
        return sum(inst["demand"][c] for c in r) <= inst["capacity"] and generic_vrptw._times_ok(inst, r)

    routes = [list(r) for r in routes if r]
    for _ in range(max_moves):
        best, move = -1e-9, None
        for x, y in combinations(range(len(routes)), 2):
            for delta, a, b in _swaps(inst["dist"], routes[x], routes[y]):
                if delta < best and fits(a := sum(a, [])) and fits(b := sum(b, [])):
                    best, move = delta, (x, a, y, b)
        if move is None:
            break
        x, a, y, b = move
        routes[x], routes[y] = a, b
        routes = [r for r in routes if r]
    return {"objective_value": sum(route_cost(inst["dist"], r) for r in routes), "routes": routes}


def _side(inst, sol):
    ok, obj, violations = generic_vrptw.evaluate(inst, sol)
    return {"feasible": ok, "objective": obj if ok else None, "routes": sol["routes"], "violations": violations}


def duel(inst) -> dict:
    base = _side(inst, generic_vrptw.baseline(inst))
    if not base["feasible"]:
        why = {"feasible": False, "objective": None, "routes": None, "violations": ["baseline is infeasible"]}
        return {"instance": inst["name"], "baseline": base, "improved": why, "improvement_pct": None}
    new = _side(inst, improve(inst, base["routes"]))
    gain = round(100 * (1 - new["objective"] / base["objective"]), 2) if new["feasible"] and base["objective"] else None
    return {"instance": inst["name"], "baseline": base, "improved": new, "improvement_pct": gain}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.vrptw_duel", description=__doc__)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seed", type=int, default=1, help="first seed")
    p.add_argument("--n", type=int, default=5, help="number of consecutive seeds")
    a = p.parse_args(argv)
    if a.n < 1:
        p.error("--n must be at least 1")
    rows = [{"seed": s, **duel(generic_vrptw.generate(s, a.size))} for s in range(a.seed, a.seed + a.n)]
    note = "generated practice instances, not a competition score"
    print(json.dumps({"note": note, "size": a.size, "results": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
