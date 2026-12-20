"""Offline practice: `generic_jobshop.baseline` vs deterministic critical path local search on it. Prints JSON."""

from __future__ import annotations

import argparse
import json
import sys

from forlab.generators import SIZES, generic_jobshop


def _checked(inst, sol, label):
    """Makespan recomputed by `evaluate`; ValueError unless the schedule is feasible with integer starts."""
    if any(type(s) is not int for row in sol["starts"] for s in row):  # NaN would slip through evaluate's comparisons
        raise ValueError(f"{inst['name']}: {label} has non-integer starts")
    ok, makespan, violations = generic_jobshop.evaluate(inst, sol)
    if not ok:
        raise ValueError(f"{inst['name']}: {label} is infeasible: {violations}")
    return makespan


def duel(inst) -> dict:
    base = _checked(inst, generic_jobshop.baseline(inst), "baseline")
    sol = generic_jobshop.improve(inst)
    new = _checked(inst, sol, "optimized")
    if new > base:
        raise ValueError(f"{inst['name']}: optimized makespan {new} is worse than baseline {base}")
    return {
        "instance": inst["name"],
        "baseline_makespan": base,
        "optimized_makespan": new,
        "optimized_starts": sol["starts"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.jobshop_duel", description=__doc__)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 1")
    a = p.parse_args(argv)
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    try:
        rows = [{"seed": s, **duel(generic_jobshop.generate(s, a.size))} for s in range(1, a.seeds + 1)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    note = "generated practice instances, not a competition score"
    print(json.dumps({"note": note, "size": a.size, "results": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
