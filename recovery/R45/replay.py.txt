"""Stdlib regression replay for an abstract synthetic stream rank adapter."""

import collections
import importlib
import json
import runpy
import sys
from unittest import mock

ORIG_RUN_PATH = runpy.run_path  # kept before any patching


def need(ok, msg):
    if not ok:
        raise SystemExit(f"FAIL: {msg}")


def never(*args, **kwargs):
    raise SystemExit("FAIL: substitute-delegate path called loader/scorer")


def isolated(adapter, delegate):
    """Load a fresh ADAPTER whose one import-time run_path returns {'rank': delegate}."""
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        return {"rank": delegate}

    with mock.patch.object(runpy, "run_path", fake):
        rank = ORIG_RUN_PATH(adapter)["rank"]
    need(len(calls) == 1 and runpy.run_path is ORIG_RUN_PATH, f"import run_path calls {calls}")
    return rank


def test_old_check_rows_sink(adapter, check_rows):
    """Old fixture patches loader too late for a sink; real delegate may load another stage."""
    calls, rows, err = [], [], None

    def sink(groups, loader, scorer):
        calls.append(groups)
        for stream in groups.values():
            rows.extend(stream)
        return {}

    try:
        check_rows(isolated(adapter, sink))
    except AssertionError as exc:
        err = exc
    need(type(err) is AssertionError and err.args == ({},), f"check_rows raised {err!r}")
    need(len(calls) == 1 and len(rows) == 3, f"sink calls={len(calls)} rows={len(rows)}")


def test_direct_recorder(adapter):
    row, batches = {"k": 0, "m": [[0], [0, 0]]}, []
    originals = {id(row), id(row["m"]), id(row["m"][0]), id(row["m"][1])}

    def stream():  # same dict and nested lists across three yields, mutated after each
        for i in (1, 2, 3):
            yield row
            row["k"] = i
            row["m"][0][0] = i
            row["m"][1].append(i)

    def recorder(groups, loader, scorer):
        batches.append({g: list(s) for g, s in groups.items()})  # list, not deepcopy
        return {}

    isolated(adapter, recorder)({"g": stream()}, never, never)
    want = [{"k": 0, "m": [[0], [0, 0]]}, {"k": 1, "m": [[1], [0, 0, 1]]}]
    want.append({"k": 2, "m": [[2], [0, 0, 1, 2]]})
    need(batches == [{"g": want}], f"want one exact batch, got {batches!r}")
    need(row["k"] == 3, "stream not drained through the post-yield mutation")
    seen = [id(o) for r in batches[0]["g"] for o in (r, r["m"], r["m"][0], r["m"][1])]
    need(len(set(seen)) == 12 and not set(seen) & originals, "recorded objects shared/aliased")
    need(runpy.run_path is ORIG_RUN_PATH, "loader not restored after the call")


def counted(real, counts, tag):
    def rank(*args, **kwargs):
        try:
            out = real(*args, **kwargs)
        except ValueError:
            counts[tag, "error"] += 1
            raise
        counts[tag, "ok"] += 1
        return out

    return rank


def main(argv):
    if sys.flags.optimize or not __debug__:
        sys.exit("refusing optimized mode: -O/-OO strips the suite's assertions")
    if len(argv) != 12:
        sys.exit("usage: replay.py SUITE ADAPTER ROOT PKG VALIDATOR A B C EXPECTED LABEL ID1 ID2")
    suite_p, adapter_p, root, pkg, validator_p, a, b, c, expected_p, label, id1, id2 = argv
    suite = ORIG_RUN_PATH(suite_p)
    test_old_check_rows_sink(adapter_p, suite["check_rows"])
    test_direct_recorder(adapter_p)
    real = ORIG_RUN_PATH(adapter_p)["rank"]  # unpatched: binds the real delegate
    sys.path.insert(0, root)
    mods = (importlib.import_module(f"{pkg}.{m}") for m in ("paths", "problems", "scoring"))
    paths, problems, scoring = mods
    validator, data = ORIG_RUN_PATH(validator_p), {}
    for g in paths.TESTING_SLUGS:
        item = validator["load"](paths.ALGORITHMS, g)
        card = validator["card"](*item, (a, b, c))
        status = (card["source_status"], card["eval_status"])
        need(status == ("MATCH", "PASS"), f"{g}: card status {status}")
        data[g] = item[2]["eval"]
    with open(expected_p, encoding="utf-8") as fh:
        expected = json.load(fh)
    need(len(data) == 6, f"want 6 groups, got {len(data)}")
    need(expected.get("recomputed") == 36, f"recomputed {expected.get('recomputed')!r}")
    prio = expected.get("priorities")
    need(isinstance(prio, list) and all(isinstance(p, dict) for p in prio), "priorities shape")
    pairs = [(p.get("name"), str(p.get("instance"))) for p in prio]
    need(pairs == [(label, id1), (label, id2)], f"priorities {pairs}")
    counts = collections.Counter()  # stdout is not captured; suite prints pass through
    suite["check_duplicates"](counted(real, counts, "dup"), data)
    suite["check_modes"](counted(real, counts, "mode"), data, problems, scoring, expected)
    need(counts["dup", "error"] == 8, f"rejected duplicates {counts['dup', 'error']}, want 8")
    need(counts["mode", "ok"] == 4, f"successful mode calls {counts['mode', 'ok']}, want 4")
    print("replay: all checks passed")


if __name__ == "__main__":
    main(sys.argv[1:])
