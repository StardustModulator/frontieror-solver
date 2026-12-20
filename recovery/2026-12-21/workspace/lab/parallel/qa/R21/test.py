"""Regression test: a duplicate evaluation must not silently mask a priority row.

Usage: python3 -IB test.py MODULE.py PRIORITIES.json [reverse]
  default: highest-priority row is replaced by a copy of the lower row
  reverse: lower-priority row is replaced by a copy of the higher row
Exit codes: 0 = duplicate rejected with ValueError (test passes)
            1 = duplicate silently accepted (regression reproduced)
            2 = setup/control failure (inconclusive)
"""

import copy
import json
import math
import runpy
import sys
from types import MappingProxyType, SimpleNamespace

FIELDS = ("name", "instance", "objective", "reference", "score", "deficit")
NUMERIC = FIELDS[2:]


def inconclusive(msg):
    print("INCONCLUSIVE:", msg)
    sys.exit(2)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_pair(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data.get("priorities") if isinstance(data, dict) else None
    if not isinstance(rows, list) or len(rows) != 2:
        inconclusive("argv[2] must hold exactly two priorities rows")
    for r in rows:
        if not isinstance(r, dict) or any(k not in r for k in FIELDS):
            inconclusive("each row needs fields %s" % (FIELDS,))
        if not (isinstance(r["name"], str) and isinstance(r["instance"], str)):
            inconclusive("name and instance must be strings")
        if not all(is_num(r[k]) for k in NUMERIC):
            inconclusive("numeric fields must be finite numbers")
        if r["objective"] <= 0 or r["reference"] <= 0:
            inconclusive("objective and reference must be positive")
        if not close(r["score"], r["reference"] / r["objective"]):
            inconclusive("score != reference/objective for %r" % r["instance"])
        if not close(r["deficit"], 1 - r["score"]):
            inconclusive("deficit != 1-score for %r" % r["instance"])
    hi, lo = rows
    if hi["name"] != lo["name"] or hi["instance"] == lo["instance"]:
        inconclusive("rows must share a problem and have distinct instances")
    if not hi["deficit"] > lo["deficit"]:
        inconclusive("rows must be in strictly descending deficit order")
    return tuple(MappingProxyType(dict(r)) for r in rows)


def make_env(pair):
    lookup = MappingProxyType(
        {(r["name"], r["instance"]): (float(r["reference"]), "optimal") for r in pair}
    )

    def load_problem(name):
        if not any(k[0] == name for k in lookup):
            raise KeyError(name)

        def instance(iid):
            ref, status = lookup[(name, iid)]
            return SimpleNamespace(reference=ref, reference_status=status)

        return SimpleNamespace(direction="min", instance=instance)

    def scorer(obj, ref, direction):
        if direction != "min":
            raise ValueError("unexpected direction %r" % (direction,))
        return ref / obj

    return load_problem, scorer


def record(r):
    return {
        "instance": r["instance"],
        "objective": float(r["objective"]),
        "reference": float(r["reference"]),
        "score": float(r["score"]),
        "reference_status": "optimal",
    }


def main(argv):
    if len(argv) not in (3, 4) or (len(argv) == 4 and argv[3] != "reverse"):
        inconclusive("usage: test.py MODULE.py PRIORITIES.json [reverse]")
    reverse = len(argv) == 4
    rank = runpy.run_path(argv[1]).get("rank")
    if not callable(rank):
        inconclusive("module does not export callable rank")
    hi, lo = load_pair(argv[2])
    name = hi["name"]
    load_problem, scorer = make_env((hi, lo))
    expected = [(r["name"], r["instance"]) for r in (hi, lo)]

    # Control: unchanged clean pair must reproduce the full original pair in order.
    try:
        out = rank({name: [record(hi), record(lo)]}, load_problem, scorer)
        prio = list(out["priorities"])
        got = [(p["name"], p["instance"]) for p in prio]
    except Exception as exc:  # control must not fail
        inconclusive("control raised %s: %s" % (type(exc).__name__, exc))
    if got != expected:
        inconclusive("control order/identities %r != %r" % (got, expected))
    for p, r in zip(prio, (hi, lo)):
        if not all(is_num(p[k]) and close(p[k], r[k]) for k in NUMERIC):
            inconclusive("control values differ for %r" % r["instance"])
    print("control ok:", got)

    # Mutation: same row count, one row replaced by a copy of the other.
    keep = hi if reverse else lo
    mutated = {name: [record(keep), copy.deepcopy(record(keep))]}
    mode = "reverse (lower -> copy of higher)" if reverse else "default (higher -> copy of lower)"
    try:
        out = rank(mutated, load_problem, scorer)
    except ValueError as exc:
        print("PASS [%s]: duplicate rejected with ValueError: %s" % (mode, exc))
        return 0
    except Exception as exc:
        inconclusive("mutation raised %s, expected ValueError" % type(exc).__name__)

    try:
        ids = [(p.get("name"), p.get("instance")) for p in out["priorities"]]
        counts = out.get("counts", {})
    except Exception as exc:
        inconclusive("mutated output unreadable: %s" % exc)
    print("mode:", mode)
    print("observed identities:", ids)
    print("unique identities:", len(set(ids)))
    print("counts.rows:", counts.get("rows"), "counts.ranked:", counts.get("ranked"))
    print("missing originals:", [e for e in expected if e not in ids])
    print("FAIL: duplicate evaluation silently accepted")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
