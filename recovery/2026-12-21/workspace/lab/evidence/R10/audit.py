"""Compare collected bytes with local generation records, not authorship."""

import hashlib
import json
import re
import stat
from pathlib import Path

REPO = Path(__file__).absolute().parents[3] / "repos/frontieror-solver"
PIN = "597ff2e6f9c7f6a5311657343994b494f5c3153898d387b91a7f74c276af8f05"
TASKS = {
    "barnhart2000",
    "bodur2017",
    "cordeau2006",
    "fischetti1998",
    "hoffman1993",
    "nagy2015",
}


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def compare(files, raw, slug=None):
    if raw is None:
        return ["missing-record"]
    try:
        doc = json.loads(raw, object_pairs_hook=unique)
        expected = doc["files"]
        if not isinstance(expected, dict) or "solve.py" not in expected:
            return ["invalid-record"]
        for digest in [doc["solve_py_sha256"], *expected.values()]:
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                return ["invalid-record"]
        if doc["solve_py_sha256"] != expected["solve.py"]:
            return ["solve-conflict"]
        if slug is not None:
            if doc.get("workflow") != "forlab.agent.loop":
                return ["workflow-mismatch"]
            origin = doc.get("selected_from")
            if not isinstance(origin, str) or origin.split("/")[-2:] != [
                "algorithms",
                slug,
            ]:
                return ["wrong-folder"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return ["invalid-record"]
    issues = []
    for name in sorted(files.keys() | expected.keys()):
        if name not in files:
            issues.append(f"missing:{name}")
        elif name not in expected:
            issues.append(f"extra:{name}")
        elif hashlib.sha256(files[name]).hexdigest() != expected[name]:
            issues.append(f"changed:{name}")
    return issues


def regular(path):
    info = path.lstat()
    if (
        path.resolve(strict=True) != path
        or not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size > 1_048_576
    ):
        raise ValueError("unsafe input")
    return path.read_bytes()


def collector():
    # Execute only the reviewed, pinned pack module, never an algorithm.
    path = REPO / "forlab/pack.py"
    code = regular(path)
    if hashlib.sha256(code).hexdigest() != PIN:
        raise ValueError("collector changed")
    ns = {"__name__": "reviewed_pack"}
    exec(compile(code, str(path), "exec"), ns)
    return ns["collect"]


def audit():
    root = REPO / "algorithms"
    matched, blocked = {}, {}
    report = {"matched": matched, "blocked": blocked}
    try:
        if root.resolve(strict=True) != root:
            raise ValueError("unexpected root")
        collect = collector()
        groups = collect(root)
    except (OSError, ValueError, RuntimeError):
        blocked["@collection"] = ["collector-or-layout-error"]
        return report
    for slug in sorted(TASKS | groups.keys()):
        if slug not in TASKS:
            blocked[slug] = ["unexpected-folder"]
            continue
        if slug not in groups:
            blocked[slug] = ["missing-folder"]
            continue
        folder = root / slug
        try:
            paths = {p.relative_to(folder).as_posix(): p for p in groups[slug]}
            # The reviewed practice set is source-only. Do not open arbitrary extras.
            if paths.keys() - {"solve.py"}:
                blocked[slug] = [
                    f"extra:{p}" for p in sorted(paths.keys() - {"solve.py"})
                ]
                continue
            files = {name: regular(p) for name, p in paths.items()}
            try:
                raw = regular(folder / "provenance.json")
            except FileNotFoundError:
                raw = None
            issues = compare(files, raw, slug)
        except (OSError, RuntimeError, ValueError):
            issues = ["unsafe-or-unreadable"]
        if issues:
            blocked[slug] = issues
        else:
            matched[slug] = {
                name: hashlib.sha256(data).hexdigest() for name, data in files.items()
            }
    return report


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, indent=2))
    raise SystemExit(2 if result["blocked"] else 0)
