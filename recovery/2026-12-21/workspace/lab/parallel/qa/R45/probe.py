"""Synthetic probe: fresh vs shared deepcopy memo across yields of one mutable dict.

Usage: python probe.py CHECKER FUNC HOOK SAVED_JSON SECTION BATCHES LIVE DISTINCT SHARED
"""

import copy
import json
import runpy
import sys
from unittest import mock

MISSING = object()


def walk_ids(obj, seen):
    if isinstance(obj, (dict, list)) and id(obj) not in seen:
        seen.add(id(obj))
        for child in obj.values() if isinstance(obj, dict) else obj:
            walk_ids(child, seen)
    return seen


def canon(obj):
    return json.dumps(obj, sort_keys=True)


def make_hook(shared, state):
    def hook(_unused_path, recorder):
        def drive(groups, loader, scorer):
            batch = {}
            for group, stream in groups.items():
                memo, rows = {}, []
                for item in stream:
                    rows.append(copy.deepcopy(item, memo if shared else {}))
                    state["live"][group] = item
                batch[group] = rows
            state["batches"].append(batch)
            return recorder(batch, loader, scorer)

        return drive

    return hook


def run_mode(fn, hook_name, shared):
    state = {"batches": [], "live": {}, "exit": MISSING}
    with mock.patch.dict(fn.__globals__, {hook_name: make_hook(shared, state)}):
        try:
            fn(None)
        except SystemExit as exc:
            state["exit"] = exc.code
    rows = [row for batch in state["batches"] for rs in batch.values() for row in rs]
    per_row = [walk_ids(row, set()) for row in rows]
    union = set().union(*per_row)
    live_ids = set()
    for value in state["live"].values():
        walk_ids(value, live_ids)
    state["rows"] = [canon(row) for row in rows]
    state["distinct"] = len(union)
    state["shared"] = len(union & live_ids)
    state["aliased"] = sum(map(len, per_row)) - len(union)
    state["values"] = len(set(state["rows"]))
    return state


def summary(name, s):
    kind = "none" if s["exit"] is MISSING else type(s["exit"]).__name__
    print(
        f"{name}: batches={len(s['batches'])} rows={len(s['rows'])} "
        f"distinct={s['distinct']} shared={s['shared']} aliased={s['aliased']} "
        f"values={s['values']} exit={kind}"
    )


def main(argv):
    if len(argv) != 9:
        print("usage: probe.py CHECKER FUNC HOOK SAVED SECTION BATCHES LIVE DISTINCT SHARED")
        return 2
    path, func, hook, saved_path, section, k_bat, k_live, k_dist, k_shr = argv
    try:
        with open(saved_path, encoding="utf-8") as handle:
            saved = json.load(handle)[section]
        expected = {key: saved[key] for key in (k_bat, k_live, k_dist, k_shr)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"RESULT FAIL:saved-json ({type(exc).__name__})")
        return 1
    fn = runpy.run_path(path, run_name="__probe_checker__").get(func)
    if not callable(fn):
        print("RESULT FAIL:checker-function")
        return 1
    before = fn.__globals__.get(hook, MISSING)
    faulty = run_mode(fn, hook, shared=True)
    clean = run_mode(fn, hook, shared=False)
    summary("faulty", faulty)
    summary("clean", clean)
    code = faulty["exit"]
    (live_row,) = clean["live"].values()  # ValueError unless exactly one group
    measured = {
        k_bat: clean["batches"],
        k_live: live_row,
        k_dist: clean["distinct"],
        k_shr: clean["shared"],
    }
    checks = [
        ("hook-not-restored", fn.__globals__.get(hook, MISSING) is before),
        (
            "faulty and clean each have exactly 3 rows",
            all(len(case["rows"]) == 3 for case in (faulty, clean)),
        ),
        ("faulty-not-rejected", isinstance(code, str) and code.startswith("FAIL:")),
        ("faulty-reason-no-batch", isinstance(code, str) and "batch" in code),
        ("clean-rejected", clean["exit"] is MISSING),
        ("clean-not-3-values", clean["values"] == 3),
        ("clean-aliases", clean["aliased"] == 0 and clean["shared"] == 0),
        ("faulty-not-1-value", faulty["values"] == 1),
        ("faulty-not-frozen", set(faulty["rows"]) == set(clean["rows"][:1])),
        ("live-differs", canon(faulty["live"]) == canon(clean["live"])),
    ]
    for key in expected:
        checks.append((f"saved-mismatch:{key}", canon(measured[key]) == canon(expected[key])))
    failed = [name for name, ok in checks if not ok]
    print(f"checks={len(checks)} failed={len(failed)}")
    print("RESULT " + ("PASS" if not failed else "FAIL:" + failed[0]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
