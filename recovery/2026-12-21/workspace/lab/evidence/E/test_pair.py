"""Regression: a depot-window failure must not hide behind the same distance."""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "repos/frontieror-solver/data/benchmark/tasks/cordeau2006"


class DepotWindow(unittest.TestCase):
    def test_control_vs_early_departure(self):
        runner = HERE / "pair.py"
        self.assertTrue(runner.is_file(), "Missing paired solver/checker replay")
        run = subprocess.run(
            [sys.executable, "-ISB", str(runner)],
            cwd=HERE,
            text=True,
            capture_output=True,
            timeout=35,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        folder = HERE / run.stdout.strip()
        print((folder / "commands.log").read_text(), end="")
        data = json.loads((TASK / "instance/tiny_instance.json").read_text())
        nodes = {node["node_id"]: node for node in data["nodes"]}
        points = {k: (v["x"], v["y"]) for k, v in nodes.items()}
        good = json.loads((folder / "control.json").read_text())
        bad = json.loads((folder / "early.json").read_text())
        control = json.loads((folder / "control.check.json").read_text())
        early = json.loads((folder / "early.check.json").read_text())
        self.assertIs(control["feasible"], True)
        self.assertEqual(control["violations"], [])
        routes = list(good["routes"].values())
        self.assertEqual(len(routes), data["num_vehicles"])
        self.assertCountEqual(
            [stop for r in routes for stop in r[1:-1]],
            range(1, 2 * data["num_users"] + 1),
        )
        distance = math.fsum(
            math.dist(points[a], points[b]) for r in routes for a, b in zip(r, r[1:])
        )
        self.assertAlmostEqual(distance, good["objective_value"], places=8)
        print(f"Independent distance: {distance:.9f}")
        self.assertIs(early["feasible"], False)
        self.assertEqual(early["violated_constraints"], [11])
        self.assertEqual(len(early["violations"]), 1)
        self.assertIn("Vehicle 0 origin depot", early["violations"][0])
        self.assertEqual(
            bad["service_times"]["depot_start_0"], nodes[0]["earliest_time"] - 1
        )
        bad["service_times"]["depot_start_0"] = good["service_times"]["depot_start_0"]
        self.assertEqual(bad, good, "Only one time field may change")


if __name__ == "__main__":
    unittest.main(verbosity=2)
