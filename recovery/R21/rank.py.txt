"""Rank accepted evaluation rows by remaining deficit; pure, no I/O."""

import math

CUTOFF = 0.999999
TOL = 1e-12


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} not numeric: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{label} not finite: {value!r}")
    return float(value)


def rank(records, load_problem, scorer):
    """Map name -> eval rows to counts and priorities; any defect raises ValueError."""
    counts = dict.fromkeys(("rows", "null", "incumbent", "cutoff", "ranked"), 0)
    priorities = []
    for name, rows in records.items():
        problem = load_problem(name)
        if problem.direction not in {"min", "max"}:
            raise ValueError(f"{name}: bad direction {problem.direction!r}")
        for row in rows:
            counts["rows"] += 1
            inst = row["instance"]
            if not isinstance(inst, str):
                raise ValueError(f"{name}: instance id not string: {inst!r}")
            if row["score"] is None:
                counts["null"] += 1
                continue
            tag = f"{name}/{inst}"
            obj, ref, score = (
                _finite(row[k], f"{tag} {k}") for k in ("objective", "reference", "score")
            )
            local = problem.instance(inst)
            status = local.reference_status
            if status not in {"optimal", "incumbent"} or row["reference_status"] != status:
                raise ValueError(f"{tag}: reference status mismatch")
            if ref != _finite(local.reference, f"{tag} local reference"):
                raise ValueError(f"{tag}: reference mismatch")
            expected = _finite(scorer(obj, ref, problem.direction), f"{tag} recomputed")
            if abs(expected - score) > TOL:
                raise ValueError(f"{tag}: stale score {score!r} != {expected!r}")
            score = expected
            if status == "incumbent":
                counts["incumbent"] += 1
            elif score >= CUTOFF:
                counts["cutoff"] += 1
            else:
                counts["ranked"] += 1
                priorities.append(
                    {
                        "name": name,
                        "instance": inst,
                        "objective": obj,
                        "reference": ref,
                        "score": score,
                        "deficit": 1 - score,
                    }
                )
    priorities.sort(key=lambda p: (-p["deficit"], p["name"], p["instance"]))
    return {"counts": counts, "priorities": priorities}
