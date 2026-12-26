"""The official instance score (docs/refs/docs_main_scoring.md, "Instance score").

| Objective and reference                       | Minimize                | Maximize                |
| Both positive                                 | reference / objective   | objective / reference   |
| Both negative                                 | objective / reference   | reference / objective   |
| On opposite sides of 0, or the reference is 0 | 2 if better, 0 if worse | 2 if better, 0 if worse |

Equal values score 1 (including both 0). Scores are capped at 2. Infeasible -> 0.
"""

from __future__ import annotations

import math

CAP = 2.0


def normalize_direction(direction: str) -> str:
    d = str(direction).strip().lower()
    if d.startswith("min"):
        return "min"
    if d.startswith("max"):
        return "max"
    raise ValueError(f"unknown objective direction: {direction!r}")


def instance_score(objective: float | None, reference: float | None, direction: str) -> float:
    """Score of a feasible solution with `objective` against `reference`. Returns 0 for a missing objective."""
    if objective is None or reference is None:
        return 0.0
    objective, reference = float(objective), float(reference)
    if not (math.isfinite(objective) and math.isfinite(reference)):
        return 0.0
    d = normalize_direction(direction)
    if objective == reference:
        return 1.0
    better = objective < reference if d == "min" else objective > reference
    if reference == 0 or objective == 0 or (objective > 0) != (reference > 0):
        # Opposite sides of 0, or the reference (or objective) is 0. With objective == 0 and reference != 0
        # the ratio is 0 or infinite, which is exactly "0 if worse, 2 if better" after capping.
        return CAP if better else 0.0
    if objective > 0:  # both positive
        ratio = reference / objective if d == "min" else objective / reference
    else:  # both negative
        ratio = objective / reference if d == "min" else reference / objective
    return max(0.0, min(CAP, ratio))


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def score_relative(objective: float | None, best_feasible: float | None, direction: str) -> float:
    """Use the incumbent as the reference, with ties and new incumbents worth one."""
    return min(1.0, instance_score(objective, best_feasible, direction))


def rank_candidates_pairwise(candidate_objectives: dict[str, dict[str, float | None]],
                             direction: str) -> dict[str, float]:
    """Average over the same instance union for every candidate. Missing or infeasible runs earn zero."""
    best = min if normalize_direction(direction) == "min" else max
    incumbents: dict[str, float | None] = {}
    for objectives in candidate_objectives.values():
        for name, value in objectives.items():
            current = incumbents.setdefault(name, None)
            if value is not None and math.isfinite(value):
                incumbents[name] = value if current is None else best(value, current)
    return {
        candidate: mean(score_relative(objectives.get(name), ref, direction) for name, ref in incumbents.items())
        for candidate, objectives in candidate_objectives.items()
    }
