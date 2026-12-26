"""Frozen offline reference (R_ref) and dual-bound (B_dual) yardstick for unseen problems.

Provides official FrontierOR ratio scoring against frozen references so evolution on unseen
problems never relies solely on relative feasible rate, plus an early-stop / pivot signal
when primal quality and time_share are saturated or stalled.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from forlab import paths
from forlab.evaluate import InstanceEval, evaluate_instance
from forlab.problems import Instance, Problem
from forlab.sandbox import run_checker
from forlab.scoring import CAP, instance_score, normalize_direction


@dataclass(frozen=True)
class ReferenceEntry:
    instance: str
    objective: float
    dual_bound: float | None = None
    source: str = "published"  # published | baseline | witness | incumbent
    runtime_s: float = 0.0


def load_references(path: Path, *, strict: bool = False) -> dict[str, ReferenceEntry]:
    if not strict and not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Expected a mapping of instance names to reference entries")
    out: dict[str, ReferenceEntry] = {}
    for name, item in raw.items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid reference entry for {name}")
        obj = item.get("objective")
        if obj is None or not math.isfinite(float(obj)):
            if strict:
                raise ValueError(f"Expected a finite reference objective for {name}")
            continue
        dual = item.get("dual_bound")
        dual_val = float(dual) if dual is not None and math.isfinite(float(dual)) else None
        out[name] = ReferenceEntry(
            instance=name,
            objective=float(obj),
            dual_bound=dual_val,
            source=str(item.get("source", "override" if strict else "frozen")),
            runtime_s=float(item.get("runtime_s", 0.0)),
        )
    return out


def save_references(path: Path, refs: dict[str, ReferenceEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: asdict(entry) for name, entry in sorted(refs.items())}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _witness_reference(
    problem: Problem,
    inst: Instance,
    witness_source: str,
    checker: Path | None,
    timeout: int,
) -> ReferenceEntry | None:
    from forlab.agent import synthesis

    t0 = time.monotonic()
    try:
        data = json.loads(inst.path.read_text(encoding="utf-8"))
        solution = synthesis._trial(witness_source, data, "module.witness(data)", timeout)
        if not isinstance(solution, dict):
            return None
        obj = solution.get("objective_value")
        chk = checker if checker is not None else problem.checker
        if chk and chk.is_file():
            with tempfile.TemporaryDirectory(prefix="forlab-ref-witness-") as tmp:
                sol_path = Path(tmp) / "witness.json"
                sol_path.write_text(json.dumps(solution, allow_nan=False), encoding="utf-8")
                verdict = run_checker(chk, inst.path, sol_path, timeout=timeout)
                if not verdict.feasible:
                    return None
                if verdict.objective is not None and math.isfinite(verdict.objective):
                    obj = verdict.objective
        if obj is None or not math.isfinite(float(obj)):
            return None
        return ReferenceEntry(
            instance=inst.name,
            objective=float(obj),
            dual_bound=None,
            source="witness",
            runtime_s=round(time.monotonic() - t0, 3),
        )
    except Exception:
        return None


def compute_or_load_references(
    problem: Problem,
    instances: list[Instance],
    *,
    cache_path: Path | None = None,
    time_limit_s: int = 30,
    witness_source: str | None = None,
    baseline_dir: Path | None = None,
    checker: Path | None = None,
) -> dict[str, ReferenceEntry]:
    """Compute or load frozen R_ref (+ optional B_dual) per instance before evolution starts."""
    refs = load_references(cache_path) if cache_path is not None else {}
    resolved_baseline = baseline_dir
    if resolved_baseline is None:
        candidate_base = paths.BASELINES / problem.slug
        if (candidate_base / "solve.py").is_file():
            resolved_baseline = candidate_base

    changed = False
    for inst in instances:
        if inst.name in refs:
            continue
        if inst.reference is not None and math.isfinite(inst.reference):
            refs[inst.name] = ReferenceEntry(
                instance=inst.name,
                objective=float(inst.reference),
                dual_bound=None,
                source=inst.reference_status or "published",
                runtime_s=0.0,
            )
            changed = True
            continue
        if resolved_baseline is not None and (resolved_baseline / "solve.py").is_file():
            limit = min(int(time_limit_s), int(inst.time_limit_s or problem.time_limit_s))
            ev = evaluate_instance(
                resolved_baseline,
                problem,
                inst,
                max(5, limit),
                inst.public,
                checker=checker,
            )
            if ev.status == "feasible" and ev.objective is not None and math.isfinite(ev.objective):
                refs[inst.name] = ReferenceEntry(
                    instance=inst.name,
                    objective=float(ev.objective),
                    dual_bound=None,
                    source="baseline",
                    runtime_s=round(ev.runtime_s, 3),
                )
                changed = True
                continue
        if witness_source:
            entry = _witness_reference(problem, inst, witness_source, checker, timeout=min(10, max(5, time_limit_s)))
            if entry is not None:
                refs[inst.name] = entry
                changed = True

    if cache_path is not None and (changed or not cache_path.is_file()):
        save_references(cache_path, refs)
    return refs


def can_override(instance: Instance | InstanceEval) -> bool:
    """Only offline yardsticks may be replaced. Keep published benchmark objectives fixed."""
    return instance.reference is None or (instance.reference_status or "").startswith(("frozen_", "baseline"))


def score_against_references(
    rows: list[InstanceEval],
    refs: dict[str, ReferenceEntry],
    direction: str,
) -> list[InstanceEval]:
    """Apply frozen references, preserving any published benchmark scores."""
    out: list[InstanceEval] = []
    for row in rows:
        if row.instance not in refs or not can_override(row):
            out.append(row)
            continue
        ref = refs[row.instance]
        if row.status == "feasible" and row.objective is not None and math.isfinite(row.objective):
            sc = instance_score(row.objective, ref.objective, direction)
        else:
            sc = 0.0
        out.append(replace(row, reference=ref.objective, reference_status=f"frozen_{ref.source}", score=sc))
    return out


def reference_diagnostics(rows: list[InstanceEval]) -> dict:
    """Measure saturation separately for witnesses so published results cannot mask a weak yardstick."""
    scored = [r for r in rows if r.reference is not None and r.score is not None]
    capped = [r.instance for r in scored if r.score == CAP]
    witnesses = [r for r in scored if (r.reference_status or "").startswith("frozen_witness")]
    pinned = sum(r.score == CAP for r in witnesses)
    reasons = []
    if witnesses and pinned >= len(witnesses) / 2:
        reasons.append(f"{pinned}/{len(witnesses)} witness rows pinned at {CAP} cap")
    zero = sum(r.reference == 0 for r in witnesses)
    if zero:
        reasons.append(f"zero witness objective on {zero} rows")
    if witnesses:
        # A synthesized witness is a feasibility certificate, not a competitive yardstick
        # (e.g. stocksim2026's "order nothing" witness), even when no row is pinned at the cap.
        reasons.append(f"witness yardstick on {len(witnesses)} rows; replace with a long-budget or dual reference")
    return {
        "weak_reference": bool(reasons), "reasons": reasons,
        "scored_rows": len(scored), "capped_rows": len(capped),
        "capped_fraction": len(capped) / len(scored) if scored else 0.0,
        "reference_sources": dict(Counter(r.reference_status or "published" for r in scored)),
        "capped_instances": capped, "witness_instances": [r.instance for r in witnesses],
    }


def compute_dual_gap(objective: float | None, dual_bound: float | None, direction: str) -> float | None:
    """Relative optimality gap against a dual bound B_dual."""
    if objective is None or dual_bound is None:
        return None
    if not (math.isfinite(objective) and math.isfinite(dual_bound)):
        return None
    d = normalize_direction(direction)
    denom = max(1e-9, abs(dual_bound))
    gap = (objective - dual_bound) / denom if d == "min" else (dual_bound - objective) / denom
    return max(0.0, gap)


def should_early_stop(
    generation_history: list[dict],
    *,
    dual_gap: float | None = None,
    mean_time_share: float | None = None,
    dual_gap_tol: float = 0.001,
    time_share_target: float = 0.25,
    min_score_lift: float = 0.0005,
    min_time_share_cut: float = 0.05,
) -> tuple[bool, str | None]:
    """Signal early stop / compute reallocation when saturated or stalled for 2 consecutive generations.

    Each entry in generation_history should have numeric 'best_score' and 'best_time_share'.
    """
    if (
        dual_gap is not None
        and mean_time_share is not None
        and dual_gap <= dual_gap_tol
        and mean_time_share <= time_share_target
    ):
        return True, "dual_gap_and_time_share_saturated"

    if len(generation_history) >= 3:
        g0, g1, g2 = generation_history[-3], generation_history[-2], generation_history[-1]
        lift_1 = float(g1["best_score"]) - float(g0["best_score"])
        lift_2 = float(g2["best_score"]) - float(g1["best_score"])
        cut_1 = float(g0["best_time_share"]) - float(g1["best_time_share"])
        cut_2 = float(g1["best_time_share"]) - float(g2["best_time_share"])
        if (
            lift_1 < min_score_lift
            and lift_2 < min_score_lift
            and cut_1 < min_time_share_cut
            and cut_2 < min_time_share_cut
        ):
            return True, "stalled_two_generations"

    return False, None
