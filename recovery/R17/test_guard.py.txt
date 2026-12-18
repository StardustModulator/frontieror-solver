# test_guard.py
"""Usage: python -I test_guard.py ADAPTER ROOT SMALL PREFIX GEN LABEL [LABEL ...]"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

MISSING = object()
MALFORMED = "violations_malformed"
CHALLENGES = [
    ([{"rule": "synthetic_breach"}], "violations_nonempty"),
    (MISSING, "violations_missing"),
    (None, MALFORMED),
    ({}, MALFORMED),
    (False, MALFORMED),
    (0, MALFORMED),
    ("", MALFORMED),
]


def load_module(path):
    spec = importlib.util.spec_from_file_location("guard_ut", Path(path).resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_clean(rows):
    scores = [r.get("score") for r in rows]
    return (
        len(rows) == 8
        and sum(map(is_num, scores)) == 6
        and scores.count(None) == 2
        and all(r.get("status") == "feasible" for r in rows)
        and all(type(r.get("violations")) is list and not r["violations"] for r in rows)
    )


def main(argv):
    if len(argv) < 6:
        print(__doc__, file=sys.stderr)
        return 2
    adapter, root, small, prefix, gen, *labels = argv
    guard = load_module(adapter)
    cfg = (small, prefix, gen)
    means, errors = {}, 0
    tally = {k: {"pass": 0, "fail": 0} for k in ("scored", "unscored")}
    for label in labels:
        lab, blob, meta = guard.load(root, label)
        snap = copy.deepcopy(meta)
        rows = meta["eval"]
        nums = [r["score"] for r in rows if is_num(r.get("score"))]
        out = guard.card(lab, blob, meta, cfg)
        want = f"{sum(nums) / len(nums):.4f}" if nums else None
        ok = (
            is_clean(rows)
            and out["source_status"] == "MATCH"
            and out["eval_status"] == "PASS"
            and out["candidate_mean"] == want
        )
        means[label] = out["candidate_mean"] if ok else None
        errors += not ok
        for i, row in enumerate(rows):
            kind = "scored" if is_num(row.get("score")) else "unscored"
            for value, reason in CHALLENGES:
                bad = copy.deepcopy(meta)
                if value is MISSING:
                    del bad["eval"][i]["violations"]
                else:
                    bad["eval"][i]["violations"] = value
                before = copy.deepcopy(bad)
                got = guard.card(lab, blob, bad, cfg)
                passed = (
                    got["source_status"] == "MATCH"
                    and got["eval_status"] == "FAIL"
                    and got["candidate_mean"] is None
                    and got["reason"] == reason
                    and bad == before
                )
                tally[kind]["pass" if passed else "fail"] += 1
                errors += not passed
        errors += meta != snap
    print(json.dumps({"means": means, **tally}, separators=(",", ":")))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
