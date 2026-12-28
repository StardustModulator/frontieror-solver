"""Private, post-selection measurements. No results from here enter the search."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import median

from forlab.evaluate import InstanceEval
from forlab.sandbox import exclusive_evaluations
from forlab.scoring import normalize_direction


@dataclass(frozen=True)
class Policy:
    repeats: int = field(default=2, init=False)
    near_limit: float = 0.90
    regression: float = 0.01
    always: bool = False
    speed_statistic: str = field(default="median_paired_cut_or_minimum_after_timeout", init=False)

    def freeze(self, directory: Path) -> None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        (directory / "policy.json").write_text(json.dumps(asdict(self), indent=2))


def unstable(history: list[dict], winner: dict, *, near_limit: float = Policy.near_limit) -> bool:
    """A repeated development observation of the same code disagreed."""
    seen = {}
    for entry in history:
        if not winner.get("solve_py_sha256") or entry.get("solve_py_sha256") != winner["solve_py_sha256"]:
            continue
        for row in entry.get("eval") or []:
            key = row["instance"]
            value = row.get("status"), row.get("objective"), row.get("time_share", 0) >= near_limit
            if seen.setdefault(key, value) != value:
                return True
    return False


def _signals(candidate, incumbent, direction, policy, variable):
    rows = [candidate] + ([incumbent] if incumbent else [])
    reasons = []
    if policy.always or variable:
        reasons.append("variability")
    if any(r.status == "timeout" for r in rows):
        reasons.append("timeout")
    if any(r.status == "feasible" and r.time_share >= policy.near_limit for r in rows):
        reasons.append("near_limit")
    if incumbent and candidate.status == incumbent.status == "feasible":
        a, b = candidate.objective, incumbent.objective
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
            scale = max(abs(a), abs(b)) or 1.0
            loss = (a / scale - b / scale) * (1 if normalize_direction(direction) == "min" else -1)
            if loss >= policy.regression - 1e-12:
                reasons.append("raw_regression")
    return reasons


def _cohort_key(row):
    return row.problem, row.instance, row.reference, row.reference_status


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_measurement(row):
    return (all(_finite(v) and v >= 0 for v in (row.runtime_s, row.time_share, row.peak_rss_mb))
            and row.time_share <= 1 and (row.score is None or _finite(row.score))
            and (row.reference is None or _finite(row.reference))
            and (row.status != "feasible" or ((_finite(row.objective) if row.objective is not None
                                              else _finite(row.score))
                                             and (row.reference is None or row.score is not None))))


def _sample(row):
    values = {"status": row.status}
    for name in ("objective", "score", "runtime_s", "time_share", "peak_rss_mb"):
        value = getattr(row, name)
        values[name] = value if _finite(value) else None
    return values


def _representative(rows, direction, challenger):
    """Keep an observed objective and its timing. Compare speed separately across paired passes."""
    # Only an incumbent can establish a baseline after an initial timeout.
    recovered = not challenger and rows[0].status == "timeout"
    feasible = rows[1:] if recovered else rows[:]
    if len(feasible) < 2 or any(r.status != "feasible" for r in feasible):
        return None
    if not all(map(_valid_measurement, rows)):
        return None
    sign = 1 if normalize_direction(direction) == "min" else -1
    # Score-only feasible rows (no recorded objective) rank by score, where higher is always better.
    feasible.sort(key=lambda r: (sign * r.objective if _finite(r.objective) else -r.score, r.time_share))
    selected = feasible[0 if recovered else 1]
    # Max RSS is a hard constraint even if it occurred on a different repetition.
    return replace(selected, peak_rss_mb=max(r.peak_rss_mb for r in rows))


def _paired_cut(left, right):
    """Compare like-for-like timings, including only passes completed by both sides."""
    cuts = [b.time_share - a.time_share for a, b in zip(left, right, strict=True)
            if a.status == b.status == "feasible"]
    # After one censored pass both fresh comparisons must support a speed win.
    return min(cuts) if len(cuts) == 2 else median(cuts)


def confirm(instances, candidate: list[InstanceEval], incumbent: list[InstanceEval] | None,
            direction: str, policy: Policy, replay, directory: Path, *, variable: bool = False):
    """Run two fresh, alternating, uncached passes per flagged row in a single exclusive window."""
    cases = {i.name: i for i in instances}
    left, right = list(candidate), list(incumbent or [])
    if (len(left) != len(cases) or len(cases) != len(instances) or {r.instance for r in left} != set(cases)
            or any(r.public for r in left + right)
            or (incumbent is not None and list(map(_cohort_key, left)) != list(map(_cohort_key, right)))):
        raise ValueError("Incomplete confirmation cohort")
    summary = {"passed": True, "affected": 0, "timeouts": 0, "disagreements": 0}
    cuts = []
    for index, row in enumerate(left):
        other = right[index] if right else None
        valid = _valid_measurement(row) and (other is None or _valid_measurement(other))
        reasons = _signals(row, other, direction, policy, variable) if valid else ["invalid_measurement"]
        if not reasons:
            if other and row.status == other.status == "feasible":
                cuts.append(other.time_share - row.time_share)
            continue
        summary["affected"] += 1
        samples = {"candidate": [row]}
        if other:
            samples["incumbent"] = [other]
        path = directory / f"row-{index:04d}.json"
        evidence = {"signals": reasons, "attempts": [], "passed": False}

        def record(side, result, evidence=evidence, path=path):
            evidence["attempts"].append({"side": side, **_sample(result)})
            summary["timeouts"] += int(result.status == "timeout")
            path.write_text(json.dumps(evidence, indent=2))

        for side, results in samples.items():
            record(side, results[0])
        if not valid:
            summary["passed"] = False
            continue
        with exclusive_evaluations():
            for n in range(policy.repeats):
                for side in (list(samples) if n % 2 == 0 else list(reversed(samples))):
                    try:
                        fresh, = replay(side, cases[row.instance])
                        if fresh.public or _cohort_key(fresh) != _cohort_key(row):
                            valid = False  # Keep the actual status even on an unusable observation.
                    except Exception as exc:
                        valid = False
                        status = "timeout" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "start_error"
                        fresh = replace(row, status=status, objective=None, score=None,
                                        runtime_s=0, time_share=1, peak_rss_mb=0)
                    samples[side].append(fresh)
                    record(side, fresh)
        confirmed = {}
        for k, v in samples.items():
            if (v[0].status not in ("feasible", "timeout") and all(r.status == v[0].status for r in v)
                    and all(map(_valid_measurement, v))):
                # A repeated, consistent failure (for example infeasible) is not a timing dispute.
                confirmed[k] = v[0]
            else:
                confirmed[k] = _representative(v, direction, k == "candidate")
        valid = valid and all(r is not None for r in confirmed.values())
        summary["disagreements"] += int(any(len({(r.status, r.objective) for r in v}) > 1
                                               for v in samples.values()))
        if valid:
            left[index] = confirmed["candidate"]
            if other:
                right[index] = confirmed["incumbent"]
                cut = _paired_cut(samples["candidate"], samples["incumbent"])
                evidence["paired_time_share_cut"] = cut
                cuts.append(cut)
        else:
            summary["passed"] = False
        evidence["passed"] = valid
        path.write_text(json.dumps(evidence, indent=2))
    if summary["passed"] and summary["affected"] and cuts:
        # One vote per comparable case regardless of the number of fresh passes.
        summary["paired_time_share_cut"] = math.fsum(cuts) / len(cuts)
    return left, right, summary
