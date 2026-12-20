"""Test the replay boundary, never compile a checker or open a repository."""

import hashlib
import os
import runpy
import unittest
from pathlib import Path

LAB = Path(__file__).absolute().parents[3]
FOLDER = LAB / "evidence/R5"
SOURCE = FOLDER / "preflight.py"
PAIR = FOLDER / "test_pair.py"
SOURCE_PIN = "093316bb43796b85cce734b8c2f4b614616a5368f2dd9155729c022b834acec9"
PAIR_PIN = "90c404823340debbb02ae4ae2dd98cdad758fb03e46ed768f5bdbb9d49956034"


def guard():
    if os.path.lexists(LAB / "HOLD"):
        raise SystemExit("HOLD")
    for path in (SOURCE, PAIR):
        if path.resolve(strict=True) != path or not path.is_file():
            raise SystemExit("unsafe fixture")


class BeforeCompile(Exception):
    pass


class PinTest(unittest.TestCase):
    def test_replay_stops_on_either_changed_input(self):
        guard()
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SOURCE_PIN)
        replay = runpy.run_path(str(SOURCE))["replay"]
        scope = replay.__globals__
        checker = "feasibility_check.py"
        instance = "instance/tiny_instance.json"
        # Substitute two actual R5 files at the byte boundary, not checker results.
        fixtures = {checker: SOURCE, instance: PAIR}
        snapshot = scope["snapshot"]
        seen = []

        def read_fixture(path, label):
            guard()
            self.assertEqual(path, scope["TASK"] / label)
            data, timestamp = snapshot(fixtures[label], label)
            seen.append(label)
            return (data + b" " if label == changed else data), timestamp

        def stop(source, filename, mode):
            self.assertEqual((source, filename, mode), (SOURCE.read_bytes(), checker, "exec"))
            raise BeforeCompile

        scope.update(snapshot=read_fixture, compile=stop)
        original = scope["CHECKER"], scope["INSTANCE"]
        control = SOURCE_PIN, PAIR_PIN
        cases = (
            ("original checker pin, wrong source", original, None, [checker], False),
            ("matching fixture pins", control, None, [checker, instance], True),
            ("checker +1 byte", control, checker, [checker], False),
            ("instance +1 byte", control, instance, [checker, instance], False),
        )
        for name, pins, changed, expected, reaches_compile in cases:
            with self.subTest(case=name):
                scope["CHECKER"], scope["INSTANCE"] = pins
                seen.clear()
                with self.assertRaises(scope["Block"]) as caught:
                    replay(b"")  # Solution stays opaque before the compile boundary.
                error = caught.exception
                self.assertEqual(seen, expected)
                reached = isinstance(error.__cause__, BeforeCompile)
                self.assertEqual(reached, reaches_compile)
                if not reaches_compile:
                    self.assertEqual(str(error), "checker or instance changed")
                print(
                    f"{name}: reads={len(seen)}, compile_boundary={reached}, "
                    f"result={'stopped by QA' if reached else error}"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
