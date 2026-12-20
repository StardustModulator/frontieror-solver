#!/usr/bin/env python3
"""Probe: exact-string uniqueness gate vs. a reused mutable row buffer."""

import contextlib
import json
import runpy
import sys
from unittest import mock


def load_pair(path, key):
    with open(path, encoding="utf-8") as fh:
        pairs = json.load(fh)[key]
    ok = (
        isinstance(pairs, list)
        and len(pairs) == 2
        and all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p)
            for p in pairs
        )
    )
    if not ok or pairs[0][0] != pairs[1][0] or pairs[0][1] == pairs[1][1]:
        sys.exit("need exactly two same-group pairs with distinct string ids")
    return pairs[0][0], [pairs[0][1], pairs[1][1]]


def stream(ids, mode, idkey, yielded):
    buf = {}
    for rid in ids:
        buf[idkey] = rid
        if mode == "reused":
            row = buf
        else:
            row = dict(buf) if mode == "copy" else {idkey: rid}
        yielded.append(row[idkey])  # recorded at yield time
        yield row


def run_case(fn, fn_name, group, ids, mode, idkey):
    t = {
        "yielded": [],
        "delegate": [],
        "calls": [],
        "loads": [],
        "callbacks": [],
        "error": None,
    }

    def make_cb(name):
        def cb(*_a, **_k):
            t["callbacks"].append(name)
            raise AssertionError(name + " invoked")

        return cb

    cb1, cb2 = make_cb("callback1"), make_cb("callback2")

    def spy(streams, arg1, arg2):
        t["calls"].append((arg1 is cb1, arg2 is cb2))
        for rows in streams.values():
            t["delegate"].extend(row[idkey] for row in rows)

    def fake_run_path(path, *_a, **_k):
        t["loads"].append(path)
        return {fn_name: spy}

    data = {group: stream(ids, mode, idkey, t["yielded"])}
    gl = getattr(fn, "__globals__", {})
    rebind = gl.get("run_path") is runpy.run_path
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch("runpy.run_path", fake_run_path))
        if rebind:
            stack.enter_context(mock.patch.dict(gl, run_path=fake_run_path))
        try:
            fn(data, cb1, cb2)
        except ValueError as exc:
            t["error"] = str(exc)
    return t


def check(label, t, ids, expect_ok):
    bad = [f"{label}: callbacks ran {t['callbacks']}"] if t["callbacks"] else []
    if not expect_ok:
        if t["error"] is None or t["calls"]:
            bad.append(f"{label}: duplicate not rejected before delegate")
    elif t["error"] is not None:
        bad.append(f"{label}: correct unique stream rejected")
    elif (t["delegate"], t["calls"], len(t["loads"])) != (ids, [(True, True)], 1):
        bad.append(
            f"{label}: delegate saw {t['delegate']} calls="
            f"{t['calls']} loads={len(t['loads'])}, want {ids}"
        )
    return bad


def main(argv):
    if len(argv) not in (6, 7) or argv[6:] not in ([], ["reverse"]):
        sys.exit("usage: probe.py GATE DATA KEY FUNC IDKEY [reverse]")
    gate, data, key, fn_name, idkey = argv[1:6]
    group, ids = load_pair(data, key)
    fn = runpy.run_path(gate)[fn_name]  # load gate BEFORE patching
    if not callable(fn):
        sys.exit(f"{fn_name} is not callable")
    failures = []
    for order in [ids, ids[::-1]] if argv[6:] else [ids]:
        for label, mode, case_ids, ok in [
            ("fresh", "fresh", order, True),
            ("true-duplicate", "fresh", [order[0]] * 2, False),
            ("copy-at-yield", "copy", order, True),
            ("reused-buffer", "reused", order, True),
        ]:
            t = run_case(fn, fn_name, group, case_ids, mode, idkey)
            print(
                f"{label} order={order}: yielded={t['yielded']} "
                f"delegate={t['delegate']} calls={len(t['calls'])} "
                f"callbacks={t['callbacks']} error={t['error']!r}"
            )
            failures += check(label, t, case_ids, ok)
    for failure in failures:
        print("FAIL:", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
