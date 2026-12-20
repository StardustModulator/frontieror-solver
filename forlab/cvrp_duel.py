"""Offline practice: greedy CVRP baseline vs `generic_cvrp.improved` on generated instances. Prints JSON."""

from __future__ import annotations

import argparse
import json
import sys

from forlab.generators import SIZES, generic_cvrp


def _side(inst, sol, why):
    if sol is None:
        return {"feasible": False, "objective": None, "routes": None, "violations": [why]}
    ok, obj, violations = generic_cvrp.evaluate(inst, sol)
    return {"feasible": ok, "objective": obj, "routes": sol["routes"], "violations": violations}


def duel(inst) -> dict:
    big = generic_cvrp.oversized(inst)
    why = f"demand over vehicle capacity: customers {big}" if big else "no feasible solution found"
    base = _side(inst, None if big else generic_cvrp.baseline(inst), why)
    new = _side(inst, generic_cvrp.improved(inst), why)
    both = base["feasible"] and new["feasible"] and base["objective"]
    gain = round(100 * (1 - new["objective"] / base["objective"]), 2) if both else None
    return {"instance": inst["name"], "baseline": base, "improved": new, "improvement_pct": gain}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.cvrp_duel", description=__doc__)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seed", type=int, default=1, help="first seed")
    p.add_argument("--n", type=int, default=5, help="number of consecutive seeds")
    a = p.parse_args(argv)
    if a.n < 1:
        p.error("--n must be at least 1")
    rows = [{"seed": s, **duel(generic_cvrp.generate(s, a.size))} for s in range(a.seed, a.seed + a.n)]
    print(
        json.dumps({"note": "generated practice instances, not a competition score", "size": a.size, "results": rows})
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
