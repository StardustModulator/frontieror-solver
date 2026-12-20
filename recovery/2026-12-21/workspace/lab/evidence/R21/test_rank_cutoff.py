import os
import runpy
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
rank = runpy.run_path(os.path.join(HERE, "rank.py"))["rank"]

CUTOFF = 0.999999

records = {
    # Boundary: true score == cutoff exactly, saved score 5e-13 lower (passes 1e-12 check).
    "toy_at_cutoff": [
        {
            "instance": "inst_a",
            "objective": CUTOFF,
            "reference": 1.0,
            "score": CUTOFF - 5e-13,
            "reference_status": "optimal",
        }
    ],
    # Positive control: genuinely just below cutoff.
    "toy_below_cutoff": [
        {
            "instance": "inst_b",
            "objective": 0.999998,
            "reference": 1.0,
            "score": 0.999998,
            "reference_status": "optimal",
        }
    ],
}


def load_problem(name):
    return SimpleNamespace(
        direction="max",
        instance=lambda _id: SimpleNamespace(reference=1.0, reference_status="optimal"),
    )


def scorer(obj, ref, direction):
    return obj / ref


def names(priorities):
    out = set()
    for p in priorities:
        if isinstance(p, str):
            out.add(p)
        elif isinstance(p, dict):
            out.add(p.get("name", p.get("problem", repr(p))))
        elif isinstance(p, (tuple, list)) and p:
            out.add(p[0])
        else:
            out.add(repr(p))
    return out


assert abs(CUTOFF - (CUTOFF - 5e-13)) <= 1e-12  # sanity: saved score passes validation

result = rank(records, load_problem, scorer)
ranked = names(result["priorities"])
blob = repr(result["priorities"])

assert "toy_below_cutoff" in ranked or "toy_below_cutoff" in blob, result
assert "toy_at_cutoff" not in ranked and "toy_at_cutoff" not in blob, result
print("ok")
