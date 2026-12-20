"""Offline QA only: isolate the reviewed R10 comparator; never load solver code."""

import ast
import hashlib
import json
import os
import re
import stat
import unittest
from pathlib import Path

LAB = Path(__file__).absolute().parents[3]
EVIDENCE = LAB / "evidence/R10"
ROOT = LAB.parent / "repos/frontieror-solver/algorithms"
PIN = "54854b6b0de84decd199d7cd57640623d396be47827e70eb63f333dbb6142ef2"


def read(path):
    if os.path.lexists(LAB / "HOLD"):
        raise SystemExit("HOLD")
    for part in reversed((path, *path.parents)):
        if part.is_symlink():
            raise ValueError("symlink")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 1048576:
        raise ValueError("unexpected input")
    return path.read_bytes()


def comparator():
    source = read(EVIDENCE / "audit.py")
    if hashlib.sha256(source).hexdigest() != PIN:
        raise ValueError("review required")
    defs = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in {"unique", "compare"}
    ]
    scope = dict(json=json, re=re, hashlib=hashlib)
    exec(compile(ast.Module(body=defs, type_ignores=[]), "audit.py", "exec"), scope)
    return scope["compare"]


class Provenance(unittest.TestCase):
    def test_one_problem_per_record(self):
        compare = comparator()
        rows = re.findall(
            rb"^\| ([a-z]+[0-9]+) \| (\d+) \| ([0-9a-f]{64}) \|$",
            read(EVIDENCE / "RESULT.md"),
            re.M,
        )
        self.assertEqual(len(rows), 6)
        records = {}
        for name, size, digest in rows:
            slug = name.decode()
            self.assertNotIn(slug, records)
            payload = read(ROOT / slug / "solve.py")
            raw = read(ROOT / slug / "provenance.json")
            self.assertEqual(len(payload), int(size))
            self.assertEqual(hashlib.sha256(payload).hexdigest(), digest.decode())
            files = {"solve.py": payload}
            self.assertEqual(compare(files, raw, slug), [])
            doc = json.loads(raw)
            self.assertEqual({r["problem"] for r in doc["eval"]}, {slug})
            records[slug] = files, doc
            print(slug, "clean", len(doc["eval"]), "linked rows")

        target, donor = "cordeau2006", "nagy2015"
        files, doc = records[target]
        clean = json.dumps(doc).encode()
        self.assertEqual(compare(files, clean, target), [])
        twin = {"solve.py": files["solve.py"], "a/data.csv": files["solve.py"]}
        twin_doc = dict(doc, files={k: doc["solve_py_sha256"] for k in twin})
        twin_raw = json.dumps(twin_doc).encode()
        self.assertEqual(compare(twin, twin_raw, target), [])
        twin["b/data.csv"] = twin.pop("a/data.csv")
        moved = compare(twin, twin_raw, target)
        print("same bytes, moved path:", moved)
        self.assertEqual(moved, ["missing:a/data.csv", "extra:b/data.csv"])

        mixed = dict(doc, eval=records[donor][1]["eval"])
        raw = json.dumps(mixed).encode()
        self.assertEqual({k for k in doc if json.loads(raw)[k] != doc[k]}, {"eval"})
        self.assertEqual({r["problem"] for r in mixed["eval"]}, {donor})
        issues = compare(files, raw, target)
        print(target, "with", len(mixed["eval"]), donor, "rows:", issues)
        self.assertTrue(issues, "accepted evaluations exclusively for another problem")


if __name__ == "__main__":
    unittest.main()
