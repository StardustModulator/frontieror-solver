"""Usage: python3 -IB test_gate.py red|green LEGACY_PATH SHA256 FUNCTION SOL_A RES_A SOL_B RES_B CONSTRAINT"""

import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

DUMMY = {n: Path(f"/nonexistent/{n}") for n in ("program", "input", "solution", "result")}
DIAG = ("violations", "violated_constraints", "violation_magnitudes")


def cases(sa, ra, sb, rb):
    a, b, dump = json.loads(ra), json.loads(rb), lambda d: json.dumps(d).encode()
    score = a.get("computed_objective_value", json.loads(sa)["objective_value"])
    no = (False, None, False)
    yield "A clean", 0, sa, ra, (True, score, False)
    yield "B infeasible", 0, sb, rb, (False, None, True)
    yield "A exit 9", 9, sa, ra, no
    yield "A feasible text 'false'", 0, sa, dump(a | {"feasible": "false"}), no
    yield "B flag flipped true", 0, sb, dump(b | {"feasible": True}), (False, None, True)
    for k in DIAG:
        yield f"A injected {k}", 0, sa, dump(a | {k: b[k]}), no
    yield "A omits violations", 0, sa, dump({k: v for k, v in a.items() if k != "violations"}), no
    yield "A duplicate feasible", 0, sa, b'{"feasible": false, ' + ra.strip()[1:], no


def red(legacy, digest, func, want):
    if hashlib.sha256(legacy.read_bytes()).hexdigest() != digest.strip().lower():
        sys.exit(f"refusing to load {legacy}: SHA256 mismatch")
    state, calls = {}, []

    def fake_run(*a, **k):
        calls.append(a)
        return SimpleNamespace(returncode=state["rc"], stdout="", stderr="")

    def no_launch(*a, **k):
        raise AssertionError("real process launch attempted")

    mock.patch("subprocess.run", fake_run).start()
    mock.patch("subprocess.Popen", no_launch).start()
    fn = runpy.run_path(str(legacy))[func]

    def check(rc, sol, res):
        state.update({"rc": rc, DUMMY["solution"]: sol.decode(), DUMMY["result"]: res.decode()})
        calls.clear()
        with mock.patch.object(Path, "read_text", lambda self, *a, **k: state[self]):
            r = fn(DUMMY["program"], DUMMY["input"], DUMMY["solution"], result_path=DUMMY["result"])
        assert len(calls) == 1, f"subprocess.run called {len(calls)} times, expected 1"
        kept = any(f"({want})" in str(v) for v in r.violations)
        reason = "; ".join(map(str, r.violations)) or "legacy: no violations"
        return bool(r.feasible), (r.objective if r.feasible else None), reason, kept

    return check


def green(want, b_msgs):
    decide = runpy.run_path(str(Path(__file__).resolve().with_name("gate.py")))["decide"]

    def check(rc, sol, res):
        ok, score, reason, d = decide(rc, sol, res)
        ids = d.get("violated_constraints")
        kept = isinstance(ids, list) and want in map(str, ids) and d.get("violations") == b_msgs
        return ok, score, reason, kept

    return check


def main(argv):
    if len(argv) != 10 or argv[1] not in ("red", "green"):
        sys.exit(__doc__)
    mode, legacy, digest, func, *fixtures, want = argv[1:]
    sa, ra, sb, rb = (Path(p).read_bytes() for p in fixtures)
    if mode == "red":
        check = red(Path(legacy), digest, func, want)
    else:
        check = green(want, json.loads(rb)["violations"])
    total = bad = 0
    for name, rc, sol, res, (e_ok, e_score, need) in cases(sa, ra, sb, rb):
        try:
            ok, score, reason, kept = check(rc, sol, res)
            hit = ok == e_ok and score == e_score and (kept or not need)
        except Exception as exc:  # any crash is a mismatch: no decision was produced
            ok = score = kept = None
            reason, hit = f"raised {exc!r}", False
        total, bad = total + 1, bad + (not hit)
        print(
            f"[{'PASS' if hit else 'FAIL'}] {name}\n"
            f"    expected eligible={e_ok} score={e_score} constraint={'kept' if need else 'n/a'}\n"
            f"    observed eligible={ok} score={score} constraint_kept={kept} reason={reason!r}"
        )
    print(f"{mode}: {total - bad}/{total} matched, {bad} mismatched, 0 skipped")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
