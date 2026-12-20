"""Perturb only in memory. Run through unittest discovery with -ISB."""

import hashlib
import json
import unittest
from pathlib import Path

from preflight import Block, assess, shortlist

E = Path(__file__).resolve().parent.parent / "E" / "run-hm0b45gc"
GOOD = (E / "control.json").read_bytes()
BAD = (E / "early.json").read_bytes()
YES = (E / "control.check.json").read_bytes()
NO = (E / "early.check.json").read_bytes()


class Binding(unittest.TestCase):
    def test_newer_positive_copied_onto_early(self):
        with self.assertRaisesRegex(Block, "replay"):
            assess(BAD, YES, 1, 2)

    def test_stale_positive(self):
        with self.assertRaisesRegex(Block, "stale"):
            assess(GOOD, YES, 2, 1)

    def test_missing_sidecar(self):
        # A real JSON file with no .check.check.json sibling.
        report = shortlist([E / "control.check.json"])
        self.assertEqual(report["ranked"], [])
        self.assertIn("missing", report["blocked"][0]["reason"])

    def test_negative_cannot_be_overruled(self):
        with self.assertRaises(Block):
            assess(GOOD, NO, 1, 2)

    def test_conflict_in_each_diagnostic(self):
        for key in ("violated_constraints", "violations", "violation_magnitudes"):
            with self.subTest(key=key), self.assertRaises(Block):
                conflict = {**json.loads(YES), key: json.loads(NO)[key]}
                assess(GOOD, json.dumps(conflict).encode(), 1, 2)

    def test_untrusted_verdict_shape(self):
        for wrong in (b'"true"', b"1", b"null", b"NaN", b"{}"):
            with self.subTest(wrong=wrong), self.assertRaises(Block):
                assess(GOOD, YES.replace(b"true", wrong), 1, 2)

    def test_malformed_or_ambiguous(self):
        for verdict in (
            b"",
            YES[:-1],
            b"[]",
            b'{"feasible":true}',
            b'{"feasible":false,' + YES[1:],
            b'{"status":"infeasible",' + YES[1:],
            YES + NO,
        ):
            with self.subTest(verdict=verdict[:20]), self.assertRaises(Block):
                assess(GOOD, verdict, 1, 2)

    def test_changed_bytes_new_replay(self):
        raw = GOOD + b"\n"
        row = assess(raw, YES, 2, 2)
        self.assertEqual(row["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertTrue(row["replayed_feasible"] is True)

    def test_invalid_solution(self):
        for raw in (
            GOOD.replace(b"89.883841", b"1e999"),
            GOOD.replace(b"89.883841", b"NaN"),
            GOOD.replace(b"313.1849434640531", b"true"),
            b'{"routes":{},' + GOOD[1:],
            b'{"objective_value":0}',
        ):
            with self.subTest(raw=raw[:40]), self.assertRaises(Block):
                assess(raw, YES, 1, 2)
