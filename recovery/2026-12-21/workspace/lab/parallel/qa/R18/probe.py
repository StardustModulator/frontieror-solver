#!/usr/bin/env python3
# probe.py SOURCE SHA256 FUNC RECORD FLAG VALUE COMPUTED  (stdlib only, read-only)
import hashlib
import json
import math
import os
import runpy
import stat
import sys


def die(msg):
    print(f"ERROR {msg}")
    sys.exit(2)


def num(x):
    return type(x) in (int, float) and math.isfinite(x)


def main():
    if len(sys.argv) != 8:
        die("usage: probe.py SOURCE SHA256 FUNC RECORD FLAG VALUE COMPUTED")
    src, digest, func, rec, flag, value, computed = sys.argv[1:]
    for p in (src, rec):
        if not stat.S_ISREG(os.lstat(p).st_mode):
            die(f"not a regular non-symlink file: {p}")
    with open(src, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != digest.lower():
            die("sha256 mismatch")
    with open(rec, "rb") as f:
        record = json.load(f)
    n, arrays = record["observed"][0][2], record["early_direct_replay"]
    if (
        not num(n)
        or not isinstance(arrays, dict)
        or len(arrays) != 3
        or not all(isinstance(v, list) and v for v in arrays.values())
    ):
        die("record shape invalid")
    if len({flag, computed, *arrays}) != 5:
        die("field names collide")
    sys.dont_write_bytecode = True
    fn = runpy.run_path(src)[func]
    sol = json.dumps({value: n}).encode()
    clean = {flag: True, **{k: [] for k in arrays}, computed: n}
    cases = [
        ("clean", 0, clean, True),
        ("flag_false_full_diag", 0, {**clean, flag: False, **arrays}, False),
        ("flag_int_1", 0, {**clean, flag: 1}, False),
    ]
    cases += [(f"{k}_as_object", 0, {**clean, k: {}}, False) for k in arrays]
    cases += [
        ("computed_true", 0, {**clean, computed: True}, False),
        ("rc_False", False, clean, False),
    ]
    fails = 0
    for name, rc, res, want in cases:
        try:
            el, score, reason, diag = fn(rc, sol, json.dumps(res).encode())
            ok = type(el) is bool and el is want and isinstance(reason, str) and isinstance(diag, dict)
            ok = ok and (num(score) and score == n if want else score is None)
            if name == "flag_false_full_diag":
                ok = ok and all(diag.get(k) == v for k, v in arrays.items())
            got = f"{el!r}/{score!r}"
        except Exception as e:
            ok, got = False, f"raised {type(e).__name__}"
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name:<22} rc={rc!r:<5} want={want!r:<5} got={got}")
    print(f"SUMMARY {len(cases) - fails}/{len(cases)} pass, {fails} fail")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
