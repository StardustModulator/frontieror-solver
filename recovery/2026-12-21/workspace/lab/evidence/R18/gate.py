"""Pure, fail-closed score-eligibility gate for checker results."""

import json
import math

DIAG = ("violations", "violated_constraints", "violation_magnitudes")
ALLOWED = {"feasible", "computed_objective_value", *DIAG}


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _const(name):
    raise ValueError(f"non-finite constant {name}")


def _load(data, what):
    if not isinstance(data, bytes):
        raise ValueError(f"{what} is not bytes")
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_const)
    if not isinstance(obj, dict):
        raise ValueError(f"{what} is not a JSON object")
    return obj


def _finite(v):
    return type(v) in (int, float) and math.isfinite(v)  # type() check excludes bool


def decide(rc, solution_bytes, result_bytes):
    """Return (eligible, score or None, reason, diagnostics). Never raises on bad data."""
    diag = {}

    def reject(reason):
        return False, None, reason, diag

    if type(rc) is not int or rc != 0:
        return reject(f"checker exit status {rc!r}, need exactly 0")
    try:
        sol = _load(solution_bytes, "solution")
        res = _load(result_bytes, "result")
        diag.update({k: res[k] for k in DIAG if k in res})
        if res.get("feasible") is not True:
            return reject(f"feasible is {res.get('feasible', '<missing>')!r}, need true")
        if extra := set(res) - ALLOWED:
            return reject(f"unexpected result keys {sorted(extra)}")
        for k in DIAG:
            if type(res.get(k)) is not list or res[k]:
                return reject(f"{k} must be present and an empty list")
        if not _finite(sol.get("objective_value")):
            return reject("objective_value missing or not a finite number")
        score = res.get("computed_objective_value", sol["objective_value"])
        if not _finite(score):
            return reject("computed_objective_value not a finite number")
    except (ValueError, OverflowError, RecursionError) as exc:
        return reject(f"malformed input: {exc}")
    return True, score, "feasible with clean diagnostics", diag
