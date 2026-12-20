"""Regression: a successful checker process is not a successful schedule."""

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent / "E" / "run-hm0b45gc"
CONTROL = E / "control.json"
EARLY = E / "early.json"


class Pair(unittest.TestCase):
    def test_real_pair(self):
        # Reproduce the unsafe filter on the historical successful exits.
        scores = [json.loads(p.read_bytes())["objective_value"] for p in (EARLY, CONTROL)]
        self.assertEqual(scores, [313.1849434640531] * 2)
        self.assertEqual((E / "commands.log").read_text().splitlines().count("exit=0"), 3)
        self.assertEqual(json.loads((E / "early.check.json").read_bytes())["violated_constraints"], [11])
        cli = HERE / "preflight.py"
        self.assertTrue(cli.exists(), "Missing preflight: objective and exit admit both")
        run = subprocess.run(
            [sys.executable, "-ISB", cli, EARLY, CONTROL],
            capture_output=True,
            check=False,
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(len(report["ranked"]), 1)
        winner = report["ranked"][0]
        self.assertEqual(winner["path"], str(CONTROL))
        self.assertEqual(winner["objective"], scores[1])
        digest = hashlib.sha256(CONTROL.read_bytes()).hexdigest()
        self.assertEqual(winner["sha256"], digest)
        self.assertEqual(report["blocked"], [{"path": str(EARLY), "reason": "infeasible: [11]"}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
