"""What would a slower machine cost? Replays a saved bench report offline; no solver is run.

    python -m forlab.stress results/agent.json --factor 1.1

Every recorded runtime is multiplied by the factor. A run that reaches the time limit becomes a timeout (score 0),
and a failed public instance makes the site skip the problem's private instances (docs/refs/docs_main_scoring.md).
The score is the private proxy: the mean over a problem's non-public instances, then over problems. Every problem in
the report therefore needs at least one public and one private instance, and every instance needs a score.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from forlab.scoring import CAP, mean

CAVEAT = ("Projection, not a measurement: it scales wall time and keeps the recorded objectives. Solvers that stop on "
          "their own clock may finish in time on a slower machine, with a worse solution, so their timeouts here can be "
          "overstated and their quality loss is not shown.")


@dataclass
class StressedInstance:
    instance: str
    public: bool
    runtime_s: float  # recorded
    projected_s: float
    status_before: str
    score_before: float
    status: str
    score: float


@dataclass
class EarliestTimeout:
    factor: float  # time limit / recorded runtime; below 1 if the recorded run was already over the limit
    instance: str


@dataclass
class StressedProblem:
    instances: list[StressedInstance]
    failed_public: str | None  # the public instance that zeroes the private ones after the slowdown
    earliest_timeout: EarliestTimeout | None  # None: no feasible run with a positive runtime

    @property
    def before(self) -> float:
        return mean(i.score_before for i in self.instances if not i.public)

    @property
    def after(self) -> float:
        return mean(i.score for i in self.instances if not i.public)

    @property
    def loss(self) -> float:
        return self.before - self.after

    def newly(self, status: str) -> int:
        return sum(i.status == status != i.status_before for i in self.instances)


@dataclass
class StressResult:
    factor: float
    time_limit_s: float
    problems: dict[str, StressedProblem]

    @property
    def before(self) -> float:
        return mean(p.before for p in self.problems.values())

    @property
    def after(self) -> float:
        return mean(p.after for p in self.problems.values())


def _is_number(value, high: float = sys.float_info.max) -> bool:
    """A finite number in [0, high]. bool is an int subclass, so it is excluded by exact type."""
    return type(value) in (int, float) and 0 <= value <= high


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("every result must be an object")
    if not all(isinstance(row.get(k), str) and row[k] for k in ("problem", "instance", "status")):
        raise ValueError("every result needs a problem, an instance and a status")
    name = f"{row['problem']}/{row['instance']}"
    if not isinstance(row.get("public"), bool):
        raise ValueError(f"{name}: public must be true or false")
    if not _is_number(row.get("runtime_s")):
        raise ValueError(f"{name}: runtime_s must be a finite number >= 0")
    if row.get("score") is None:
        raise ValueError(f"{name}: score is missing or null")
    if row["status"] == "feasible":
        if not _is_number(row["score"], CAP):
            raise ValueError(f"{name}: score must be between 0 and {CAP:g}")
    elif not _is_number(row["score"], 0):
        raise ValueError(f"{name}: status {row['status']} must have score 0")


def _project(row: dict, factor: float) -> float:
    projected = float(row["runtime_s"]) * float(factor)
    if not math.isfinite(projected):
        raise ValueError(f"{row['problem']}/{row['instance']}: projected runtime is not finite")
    return projected


def _apply_public_rule(public: dict[str, bool], outcomes: dict[str, tuple[str, float]]):
    """Skip and zero the private instances if a public one failed. Returns the outcomes and the failed instance."""
    failed = next((n for n, (status, _) in outcomes.items() if public[n] and status != "feasible"), None)
    if failed is None:
        return outcomes, None
    return {n: o if public[n] else ("skipped", 0.0) for n, o in outcomes.items()}, failed


def _earliest_timeout(rows: list[dict], limit: float) -> EarliestTimeout | None:
    """The slowest feasible run as recorded, public or private: the first one a growing factor pushes to the limit."""
    runs = [r for r in rows if r["status"] == "feasible" and r["runtime_s"] > 0]
    if not runs:
        return None
    slowest = max(runs, key=lambda r: r["runtime_s"])
    return EarliestTimeout(limit / slowest["runtime_s"], slowest["instance"])


def _stress_problem(rows: list[dict], factor: float, limit: float) -> StressedProblem:
    public = {r["instance"]: r["public"] for r in rows}
    projected = {r["instance"]: _project(r, factor) for r in rows}
    recorded = {r["instance"]: (r["status"], r["score"]) for r in rows}
    slowed = {n: ("timeout", 0.0) if o[0] == "feasible" and projected[n] >= limit else o for n, o in recorded.items()}
    before, _ = _apply_public_rule(public, recorded)
    after, failed = _apply_public_rule(public, slowed)
    return StressedProblem([
        StressedInstance(n, public[n], r["runtime_s"], projected[n], *before[n], *after[n])
        for r in rows for n in [r["instance"]]], failed, _earliest_timeout(rows, limit))


def stress(report: dict, factor: float) -> StressResult:
    """Project a `forlab bench` JSON report onto a machine `factor` times slower."""
    if not _is_number(factor) or factor < 1:
        raise ValueError("factor must be a finite number >= 1")
    if not isinstance(report, dict) or not isinstance(report.get("meta"), dict):
        raise ValueError("expected a `forlab bench` JSON report with meta and results")
    limit = report["meta"].get("time_limit_s")
    if not _is_number(limit) or limit == 0:
        raise ValueError("meta.time_limit_s must be a finite number > 0")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the report has no results")
    by_problem: dict[str, list[dict]] = {}
    seen = set()
    for row in rows:
        _check_row(row)
        key = (row["problem"], row["instance"])
        if key in seen:
            raise ValueError(f"duplicate result {key[0]}/{key[1]}")
        seen.add(key)
        by_problem.setdefault(row["problem"], []).append(row)
    for slug, problem_rows in by_problem.items():
        for public, kind in ((True, "public"), (False, "private")):
            if not any(r["public"] is public for r in problem_rows):
                raise ValueError(f"{slug}: needs at least one {kind} instance")
    return StressResult(factor, limit, {s: _stress_problem(rs, factor, limit) for s, rs in by_problem.items()})


def markdown_report(result: StressResult) -> str:
    lines = [f"# Runtime slowdown x{result.factor:g} (time limit {result.time_limit_s:g} s)", "", CAVEAT, "",
             "## Private proxy score", "",
             "| problem | before | after | loss | new timeouts | new skips | failed public instance |",
             "|---|---:|---:|---:|---:|---:|---|"]
    totals: Counter[str] = Counter()
    changed = []
    earliest = []
    for slug, p in result.problems.items():
        new = {s: p.newly(s) for s in ("timeout", "skipped")}
        totals.update(new)
        lines.append(f"| {slug} | {p.before:.4f} | {p.after:.4f} | {p.loss:.4f} | {new['timeout']} | "
                     f"{new['skipped']} | {p.failed_public or '-'} |")
        first = p.earliest_timeout
        earliest.append(f"| {slug} | {first.factor:.4f} | {first.instance} |" if first else f"| {slug} | - | - |")
        for i in p.instances:
            if i.status == i.status_before:
                continue
            why = f"skipped: public instance {p.failed_public} failed" if i.status == "skipped" else i.status
            lost = "public, not scored" if i.public else f"{i.score_before - i.score:.4f}"
            changed.append(f"| {slug} | {i.instance} | {i.runtime_s:.1f} | {i.projected_s:.1f} | {why} | {lost} |")
    lines += [f"| **overall** | {result.before:.4f} | {result.after:.4f} | "
              f"{result.before - result.after:.4f} | {totals['timeout']} | {totals['skipped']} | |",
              "", "## Earliest timeout", "",
              "The slowdown factor (time limit / recorded runtime) at which each problem's first feasible run, "
              "public or private, reaches the limit. It does not depend on the factor above.", "",
              "| problem | factor | instance |", "|---|---:|---|", *earliest,
              "", "## Instances that newly fail", ""]
    if changed:
        lines += ["| problem | instance | recorded s | projected s | result | score lost |",
                  "|---|---|---:|---:|---|---:|", *changed]
    else:
        lines.append("None.")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.stress", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", type=Path, help="JSON report written by `forlab bench`")
    p.add_argument("--factor", type=float, default=1.1, help="runtime multiplier, >= 1 (default 1.1)")
    a = p.parse_args(argv)
    try:
        result = stress(json.loads(a.report.read_text()), a.factor)
    except (OSError, ValueError) as e:
        print(f"stress failed: {e}", file=sys.stderr)
        return 2
    print(markdown_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
