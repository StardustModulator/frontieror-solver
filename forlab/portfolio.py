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
HOLDOUT_LABEL = "private proxy, leave-one-private-instance-out, projected from saved runs: not measured"
HOLDOUT_CAVEAT = (
    "This backtests the selection rule on a proxy from saved runs; it is not fresh benchmark evidence. Folds share "
    "most of their instances and the solvers may have been tuned on all of them. full_data chooses and scores on the "
    "same instances, so it is optimistic."
)
SIDES = ("first", "second")


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)  # exact sum: row order cannot decide a tie


def _scores(problem: StressedProblem, hide: str | None = None) -> dict[str, float]:
    private = [i for i in problem.instances if not i.public and i.instance != hide]
    return {"nominal": _mean(i.score_before for i in private), "projected": _mean(i.score for i in private)}


def _choose(pair: list[StressedProblem], hide: str | None = None) -> dict:
    """Pick one report for a problem. The private instance `hide` cannot influence the choice."""
    a, b = (_scores(p, hide) for p in pair)
    decided_by = next((k for k in ("projected", "nominal") if a[k] != b[k]), None)
    choice = "second" if decided_by and b[decided_by] > a[decided_by] else "first"
    return {"choice": choice, "decided_by": decided_by or "input order", "first": a, "second": b}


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
    problems = {slug: _choose([s.problems[slug] for s in stressed]) for slug in sorted(stressed[0].problems)}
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


def holdout(first: dict, second: dict, factor: float) -> dict:
    """Backtest select(): hide each private instance in turn, choose on the rest, score only the hidden one."""
    full = select(first, second, factor)  # validates both reports and their pairing
    stressed = [stress(r, factor) for r in (first, second)]
    problems = {}
    for slug, chosen in full["problems"].items():
        pair = [s.problems[slug] for s in stressed]
        held = {side: {i.instance: i.score for i in p.instances if not i.public} for side, p in zip(SIDES, pair)}
        if len(held["first"]) < 2:
            raise ValueError(f"{slug}: holdout needs at least two private instances")
        folds = []
        for name in sorted(held["first"]):
            pick = _choose(pair, hide=name)
            folds.append(
                {
                    "id": f"{slug}/{name}",
                    "choice": pick["choice"],
                    "decided_by": pick["decided_by"],
                    "held_out_score": held[pick["choice"]][name],
                    "flipped": pick["choice"] != chosen["choice"],
                }
            )
        fixed = {side: chosen[side]["projected"] for side in SIDES}
        problems[slug] = {
            "full_data_choice": chosen["choice"],
            "flips": sum(f["flipped"] for f in folds),
            "scores": {
                "holdout": _mean(f["held_out_score"] for f in folds),
                "full_data": fixed[chosen["choice"]],
                **fixed,
            },
            "folds": folds,
        }
    return {
        "label": HOLDOUT_LABEL,
        "caveat": HOLDOUT_CAVEAT,
        **{k: full[k] for k in ("warnings", "factor", "time_limit_s")},
        "problems": problems,
        "flips": sum(p["flips"] for p in problems.values()),
        "aggregate": {
            name: _mean(p["scores"][name] for p in problems.values()) for name in ("holdout", "full_data", *SIDES)
        },
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m forlab.portfolio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for side in SIDES:
        p.add_argument(side, type=Path, help="JSON report written by `forlab bench`")
    p.add_argument("--factor", type=float, default=1.1, help="runtime multiplier, >= 1 (default 1.1)")
    p.add_argument("--holdout", action="store_true", help="backtest the choice, leaving one private instance out")
    a = p.parse_args(argv)
    try:
        result = (holdout if a.holdout else select)(
            json.loads(a.first.read_text()), json.loads(a.second.read_text()), a.factor
        )
    except (OSError, ValueError) as e:
        print(f"portfolio failed: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"reports": {"first": str(a.first), "second": str(a.second)}, **result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
