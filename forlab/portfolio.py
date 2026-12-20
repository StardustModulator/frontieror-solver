"""Which of two saved bench reports should supply each problem's solver? Offline; prints JSON.

    python -m forlab.portfolio results/baselines.json results/agent.json --factor 1.1

One report is chosen per problem, for all its instances: highest projected private mean (see forlab.stress), then
highest nominal mean, then the first input.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from forlab.stress import StressedProblem, stress

LABEL = "private proxy, in-sample, projected from saved runs: not measured"
CAVEAT = (
    "The choice is made and scored on the same instances, so the mixed score is optimistic: its projection "
    "can never be below either report's. Bench the chosen solvers together on held-out instances before relying on it, and check that each "
    "may be submitted (docs/RULES.md)."
)
SIDES = ("first", "second")


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)  # exact sum: row order cannot decide a tie


def _scores(problem: StressedProblem) -> dict[str, float]:
    private = [i for i in problem.instances if not i.public]
    return {"nominal": _mean(i.score_before for i in private), "projected": _mean(i.score for i in private)}


def _check_pair(first: dict, second: dict) -> None:
    """Both reports, already validated by stress(), must cover the same cases under the same conditions."""
    if first["meta"]["time_limit_s"] != second["meta"]["time_limit_s"]:
        raise ValueError("the time limit differs between the reports")
    a, b = ({(r["problem"], r["instance"]): r for r in rep["results"]} for rep in (first, second))
    if unpaired := sorted(a.keys() ^ b.keys()):
        raise ValueError("only in one report: " + ", ".join(map("/".join, unpaired)))
    for key, row in a.items():
        name, refs = "/".join(key), (row.get("reference"), b[key].get("reference"))
        if not all(type(x) in (int, float) and abs(x) <= sys.float_info.max for x in refs):
            raise ValueError(f"{name}: reference must be a finite number in both reports")
        if refs[0] != refs[1]:
            raise ValueError(f"{name}: references differ ({refs[0]} vs {refs[1]})")
        if row["public"] != b[key]["public"]:
            raise ValueError(f"{name}: public flags differ")


def select(first: dict, second: dict, factor: float) -> dict:
    stressed = [stress(first, factor), stress(second, factor)]
    _check_pair(first, second)
    problems = {}
    for slug in sorted(stressed[0].problems):
        a, b = (_scores(s.problems[slug]) for s in stressed)
        decided_by = next((k for k in ("projected", "nominal") if a[k] != b[k]), None)
        choice = "second" if decided_by and b[decided_by] > a[decided_by] else "first"
        problems[slug] = {"choice": choice, "decided_by": decided_by or "input order", "first": a, "second": b}
    picks = {side: [p[side] for p in problems.values()] for side in SIDES}
    picks["mixed"] = [p[p["choice"]] for p in problems.values()]
    jobs = [r["meta"].get("jobs") for r in (first, second)]
    warnings = (
        []
        if jobs[0] == jobs[1]
        else [f"bench job counts differ ({jobs[0]} vs {jobs[1]}): CPU contention may bias runtimes and scores"]
    )
    return {
        "label": LABEL,
        "caveat": CAVEAT,
        "warnings": warnings,
        "factor": factor,
        "time_limit_s": stressed[0].time_limit_s,
        "problems": problems,
        "aggregate": {
            name: {k: _mean(s[k] for s in scores) for k in ("nominal", "projected")} for name, scores in picks.items()
        },
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m forlab.portfolio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for side in SIDES:
        p.add_argument(side, type=Path, help="JSON report written by `forlab bench`")
    p.add_argument("--factor", type=float, default=1.1, help="runtime multiplier, >= 1 (default 1.1)")
    a = p.parse_args(argv)
    try:
        result = select(json.loads(a.first.read_text()), json.loads(a.second.read_text()), a.factor)
    except (OSError, ValueError) as e:
        print(f"portfolio failed: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"reports": {"first": str(a.first), "second": str(a.second)}, **result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
