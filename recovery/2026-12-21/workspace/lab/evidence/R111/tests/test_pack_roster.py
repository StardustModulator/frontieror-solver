"""Offline roster tests for `forlab.cli pack`; run from the directory containing forlab."""

import json
import os
import subprocess
import sys
import unittest
import uuid
import zipfile
from pathlib import Path

NAMES = ["cordeau2006", "fischetti1998", "barnhart2000", "hoffman1993", "bodur2017", "nagy2015"]


def body(name):
    return f"# inert placeholder: {name}\n".encode()


def roster_of(names):
    return [
        {
            "slug": name,
            "name": f"Problem {name}",
            "category": "routing",
            "formulation_type": "combinatorial",
            "objective": "minimize",
        }
        for name in names
    ]


class PackRosterTests(unittest.TestCase):
    def run_pack(self, folders, slugs=None, roster=None, without_solver=()):
        """Build a fresh case and run the CLI. A str roster is written verbatim; a list is encoded as JSON."""
        root = Path(os.environ["TMPDIR"])
        self.assertTrue(root.is_absolute(), "TMPDIR must be absolute")
        base = root / f"roster-{uuid.uuid4().hex}"
        source, out = base / "input", base / "out"
        source.mkdir(parents=True)
        out.mkdir()
        for name in folders:
            (source / name).mkdir()
            if name not in without_solver:
                (source / name / "solve.py").write_bytes(body(name))

        command = [sys.executable, "-B", "-S", "-m", "forlab.cli", "pack", str(source)]
        command += ["-o", str(out / "bundle.zip")]
        if slugs is not None:
            command += ["--slugs", *slugs]
        if roster is not None:
            path = base / "roster.json"
            path.write_text(roster if isinstance(roster, str) else json.dumps(roster), encoding="utf-8")
            command += ["--roster", str(path)]

        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=30, check=False
        )
        evidence = {
            "test": self._testMethodName,
            "exit": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "out": sorted(p.name for p in out.iterdir()),
        }
        print(json.dumps(evidence, separators=(",", ":")), flush=True)
        return result, out

    def assert_packed(self, run, names):
        result, out = run
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([p.name for p in out.iterdir()], ["bundle.zip"])
        with zipfile.ZipFile(out / "bundle.zip") as archive:
            members = sorted((info.filename, archive.read(info)) for info in archive.infolist())
        self.assertEqual(members, sorted((f"{name}/solve.py", body(name)) for name in names))
        report = json.loads(result.stdout)
        self.assertEqual(report["verify"], "ok")
        self.assertEqual(report["entries"], len(names))
        self.assertEqual(report["problems"], sorted(names))

    def assert_rejected(self, run, *messages):
        result, out = run
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("unrecognized arguments", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        for message in messages:
            self.assertIn(message, result.stderr)
        self.assertEqual(list(out.iterdir()), [])

    def test_01_five_of_six_without_roster_succeeds(self):
        self.assert_packed(self.run_pack(NAMES, slugs=NAMES[:5]), NAMES[:5])

    def test_02_five_of_six_explicit_rejected(self):
        run = self.run_pack(NAMES, slugs=NAMES[:5], roster=roster_of(NAMES))
        self.assert_rejected(run, "roster mismatch: missing=['nagy2015'], unexpected=[]")

    def test_03_equal_count_stale_substitution_rejected(self):
        run = self.run_pack([*NAMES, "stale7"], slugs=[*NAMES[:5], "stale7"], roster=roster_of(NAMES))
        self.assert_rejected(run, "roster mismatch: missing=['nagy2015'], unexpected=['stale7']")

    def test_04_discovery_missing_one_rejected(self):
        run = self.run_pack(NAMES[:5], roster=roster_of(NAMES))
        self.assert_rejected(run, "roster mismatch: missing=['nagy2015'], unexpected=[]")

    def test_05_bad_rosters_rejected(self):
        cases = {
            "empty array": ([], "roster: expected a nonempty array"),
            "malformed JSON": ('[{"slug": "cordeau2006"', "roster: invalid UTF-8 JSON"),
            "non-object entry": (["cordeau2006"], "roster entry 0: expected an object"),
            "invalid slug": ([{"slug": "../cordeau2006"}], "roster entry 0: invalid slug '../cordeau2006'"),
            "duplicate slug": (roster_of([*NAMES, "cordeau2006"]), "roster entry 6: duplicate slug 'cordeau2006'"),
            "repeated key": (
                '[{"slug": "cordeau2006", "slug": "fischetti1998"}]',
                "roster: duplicate object key 'slug'",
            ),
        }
        for label, (roster, message) in cases.items():
            with self.subTest(label):
                self.assert_rejected(self.run_pack(NAMES, slugs=NAMES, roster=roster), message)

    def test_06_missing_solver_still_rejected(self):
        run = self.run_pack(NAMES, slugs=NAMES, roster=roster_of(NAMES), without_solver=["nagy2015"])
        self.assert_rejected(run, "nagy2015", "solve.py")

    def test_07_reordered_exact_match_succeeds(self):
        self.assert_packed(self.run_pack(NAMES, slugs=NAMES[::-1], roster=roster_of(NAMES)), NAMES)

    def test_08_discovered_two_name_roster_succeeds(self):
        self.assert_packed(self.run_pack(NAMES[:2], roster=roster_of(NAMES[:2])), NAMES[:2])


if __name__ == "__main__":
    unittest.main()
