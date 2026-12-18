# guard.py
"""Wrap trusted baseline card: MATCH PASS requires explicit empty violations."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "R14" / "card.py"
_spec = importlib.util.spec_from_file_location("trusted_baseline", _PATH)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

load = _base.load

R_MISSING = "violations_missing"
R_MALFORMED = "violations_malformed"
R_NONEMPTY = "violations_nonempty"


def _violation_reason(meta):
    rows = meta.get("eval") if isinstance(meta, dict) else None
    if not isinstance(rows, list):
        return R_MALFORMED
    for row in rows:
        if not isinstance(row, dict):
            return R_MALFORMED
        if "violations" not in row:
            return R_MISSING
        v = row["violations"]
        if type(v) is not list:
            return R_MALFORMED
        if v:
            return R_NONEMPTY
    return None


def card(label, blob, meta, cfg):
    out = _base.card(label, blob, meta, cfg)
    if out.get("source_status") != "MATCH" or out.get("eval_status") != "PASS":
        return out
    reason = _violation_reason(meta)
    if reason is None:
        return out
    return {**out, "eval_status": "FAIL", "candidate_mean": None, "reason": reason}
