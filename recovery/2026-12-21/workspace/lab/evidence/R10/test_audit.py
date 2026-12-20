"""Run with python3 -IB lab/evidence/R10/test_audit.py -v. No disk fixtures."""

import json
import runpy
import unittest
from pathlib import Path

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[2] / "repos/frontieror-solver/algorithms"
SLUG = "cordeau2006"
SCRIPT = HERE / "audit.py"


class Integrity(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "no read-only byte comparison yet")
        self.api = runpy.run_path(str(SCRIPT))
        self.check = self.api["compare"]
        folder = ROOT / SLUG
        self.source = (folder / "solve.py").read_bytes()
        self.files = {"solve.py": self.source}
        self.record = (folder / "provenance.json").read_bytes()
        self.doc = json.loads(self.record)

    def test_missing_record(self):
        self.assertEqual(self.check(self.files, None), ["missing-record"])

    def test_unrecorded_helper(self):
        self.files["lib/helper.py"] = self.source
        self.assertEqual(self.check(self.files, self.record), ["extra:lib/helper.py"])

    def test_missing_payload(self):
        self.assertEqual(self.check({}, self.record), ["missing:solve.py"])

    def test_digest_disagreement(self):
        self.doc["solve_py_sha256"] = "0" * 64
        self.assertEqual(
            self.check(self.files, json.dumps(self.doc)), ["solve-conflict"]
        )

    def test_duplicate_json_key(self):
        double = b'{"files":{},' + self.record[1:]
        self.assertEqual(self.check(self.files, double), ["invalid-record"])

    def test_invalid_record(self):
        for raw in (b"{", b"[]", b"null", b"{}", b"\xff"):
            with self.subTest(raw=raw):
                self.assertEqual(self.check(self.files, raw), ["invalid-record"])

    def test_missing_solve_hash(self):
        del self.doc["solve_py_sha256"]
        self.assertEqual(
            self.check(self.files, json.dumps(self.doc)), ["invalid-record"]
        )

    def test_changed_helper(self):
        self.doc["files"]["lib/a.py"] = self.doc["solve_py_sha256"]
        self.files["lib/a.py"] = self.source[:-1]
        self.assertEqual(
            self.check(self.files, json.dumps(self.doc)), ["changed:lib/a.py"]
        )

    def test_real_control_and_one_bit_change(self):
        self.assertEqual(self.check(self.files, self.record), [])
        self.files["solve.py"] = bytes([self.source[0] ^ 1]) + self.source[1:]
        self.assertEqual(self.check(self.files, self.record), ["changed:solve.py"])

    def test_wrong_problem_even_if_record_and_source_move_together(self):
        self.assertEqual(
            self.check(self.files, self.record, "nagy2015"), ["wrong-folder"]
        )

    def test_not_generation_record(self):
        self.doc.pop("workflow")
        self.assertEqual(
            self.check(self.files, json.dumps(self.doc), SLUG), ["workflow-mismatch"]
        )

    def test_real_collector(self):
        self.assertIn("audit", self.api.keys(), "collector not wired")
        report = self.api["audit"]()
        tasks = ROOT.parent / "data/benchmark/tasks"
        self.assertEqual(
            sorted(report["matched"]), sorted(p.name for p in tasks.iterdir())
        )
        self.assertEqual(report["blocked"], {})
        for files in report["matched"].values():
            self.assertEqual(list(files), ["solve.py"])
        self.assertEqual(
            report["matched"][SLUG]["solve.py"], self.doc["solve_py_sha256"]
        )


if __name__ == "__main__":
    unittest.main()
