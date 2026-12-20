"""Read-only shortlist for cordeau2006/tiny_instance; pair x.json with x.check.json."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "repos/frontieror-solver/data/benchmark/tasks/cordeau2006"
CHECKER = "2b177d20faa563eec61abe23a069a8fd5b0b5af72459fca17e1ee5390f338d94"
INSTANCE = "3e9d4ea8891848e9d987e3c402814820d6b603b3d7c586a6a3c37cb60c470b62"
DIAGNOSTICS = ("violated_constraints", "violations", "violation_magnitudes")


class Block(ValueError):
    pass


def snapshot(path, label):
    if path.is_symlink() or not path.is_file():
        raise Block(f"missing or unsafe {label}")
    before = path.stat()
    data = path.read_bytes()
    after = path.stat()
    if (before.st_ino, before.st_ctime_ns) != (after.st_ino, after.st_ctime_ns):
        raise Block(f"unstable {label}")
    return data, after.st_mtime_ns


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Block("duplicate key")
    return obj


def finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise Block("nonfinite number")
    return value


def parse(raw):
    try:
        obj = json.loads(
            raw.decode("utf-8"), object_pairs_hook=unique, parse_float=finite, parse_constant=finite
        )
    except (ValueError, RecursionError) as exc:
        raise Block("invalid JSON") from exc
    if not isinstance(obj, dict):
        raise Block("expected an object")
    return obj


def pinned(name, expected):
    data, _ = snapshot(TASK / name, name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise Block("checker or instance changed")
    return data


def replay(raw):
    # Run only the reviewed, digest-pinned checker. Its file interface is in memory:
    # no re-opening the solution by name, no cached result, no on-disk result writes.
    source = pinned("feasibility_check.py", CHECKER)
    inputs = {"instance": pinned("instance/tiny_instance.json", INSTANCE), "solution": raw}

    def stream(name, mode):
        if mode == "r" and name in inputs:
            return io.StringIO(inputs[name].decode("utf-8"))
        if mode == "w" and name == "output":
            return io.StringIO()
        raise Block("unexpected checker I/O")

    scope = {"__name__": "offline_checker", "open": stream, "print": lambda *args: None}
    try:
        exec(compile(source, "feasibility_check.py", "exec"), scope)
        return scope["check_feasibility"]("instance", "solution", "output")
    except Exception as exc:
        raise Block("checker replay failed") from exc


def assess(raw, verdict, changed, checked):
    if checked < changed:
        raise Block("stale verdict")
    saved = parse(verdict)
    if set(saved) != {"feasible", *DIAGNOSTICS} or type(saved["feasible"]) is not bool:
        raise Block("invalid verdict")
    if any(not isinstance(saved[key], list) for key in DIAGNOSTICS):
        raise Block("invalid diagnostics")
    if saved["feasible"] and any(saved[key] for key in DIAGNOSTICS):
        raise Block("conflicting verdict")
    objective = parse(raw).get("objective_value")
    if type(objective) not in (float, int) or not math.isfinite(objective):
        raise Block("invalid objective")
    fresh = replay(raw)
    if fresh != saved or fresh["feasible"] is not saved["feasible"]:
        raise Block("checker replay disagrees")
    if fresh["feasible"] is not True:
        raise Block(f"infeasible: {fresh['violated_constraints']}")
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "objective": objective,
        "replayed_feasible": True,
    }


def shortlist(paths):
    ranked, blocked = [], []
    for path in paths:
        try:
            raw, changed = snapshot(path, "solution")
            verdict, checked = snapshot(path.with_suffix(".check.json"), "verdict")
            row = assess(raw, verdict, changed, checked)
            ranked.append({"path": str(path), **row})
        except Block as exc:
            blocked.append({"path": str(path), "reason": str(exc)})
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            blocked.append({"path": str(path), "reason": "invalid input"})
    ranked.sort(key=lambda row: (row["objective"], row["sha256"], row["path"]))
    return {"ranked": ranked, "blocked": blocked}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("solutions", type=Path, nargs="+")
    report = shortlist(cli.parse_args().solutions)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(bool(report["blocked"])))
