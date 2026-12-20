"""CLI regression tests for pack selection handling."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

NAMES = ("cordeau2006", "fischetti1998", "barnhart2000", "hoffman1993", "bodur2017", "nagy2015")
MISSING = "ghost99"
BUNDLE = "bundle.zip"
DIAGNOSTIC_LIMIT = 400


def solve_bytes(name: str) -> bytes:
    """Return inert source bytes unique to one fixture."""
    return f"# inert fixture {name}\n".encode("ascii")


class PackSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        # The fixture tree is deliberately left in place after each test.
        self.root = Path(tempfile.mkdtemp(prefix="pack-case-", dir=os.environ["TMPDIR"]))
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()
        self.bundle = self.output_dir / BUNDLE
        for name in NAMES:
            folder = self.input_dir / name
            folder.mkdir()
            with (folder / "solve.py").open("xb") as handle:
                handle.write(solve_bytes(name))
            with (folder / "provenance.json").open("xb") as handle:
                handle.write(json.dumps({"fixture": name}).encode("ascii"))

    def redact(self, text: str) -> str:
        """Hide absolute paths and bound the length of diagnostic text."""
        for prefix in (str(self.root.resolve()), str(self.root)):
            text = text.replace(prefix, "<root>")
        text = re.sub(r"(?<![\w.>])/[^\s\"':,]+", "<path>", text)
        return text[:DIAGNOSTIC_LIMIT]

    def output_files(self) -> list[str]:
        return sorted(path.relative_to(self.output_dir).as_posix() for path in self.output_dir.rglob("*"))

    def read_members(self) -> list[tuple[str, bytes]] | None:
        """Return members in name order, or None if there is no readable archive."""
        if self.bundle.is_symlink() or not self.bundle.is_file():
            return None
        try:
            with zipfile.ZipFile(self.bundle) as archive:
                return sorted((info.filename, archive.read(info)) for info in archive.infolist())
        except (OSError, RuntimeError, zipfile.BadZipFile):
            return None

    def run_pack(
        self, case: str, slugs: list[str] | None
    ) -> tuple[subprocess.CompletedProcess[str], list[tuple[str, bytes]] | None]:
        command = [sys.executable, "-B", "-S", "-m", "forlab.cli", "pack"]
        command += [str(self.input_dir), "-o", str(self.bundle)]
        if slugs is not None:
            command += ["--slugs", *slugs]
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        members = self.read_members()
        diagnostic = {
            "case": case,
            "returncode": result.returncode,
            "stderr": self.redact(result.stderr),
            "members": None if members is None else [self.redact(name) for name, _ in members],
        }
        # Printed before any assertion, so unexpected successes are visible too.
        print(json.dumps(diagnostic), flush=True)
        return result, members

    def assert_rejected(self, case: str, slugs: list[str], *expected: str) -> None:
        result, _ = self.run_pack(case, slugs)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        for text in expected:
            self.assertIn(text, result.stderr.lower())
        self.assertEqual(self.output_files(), [])

    def assert_packed(self, case: str, slugs: list[str] | None, selected: list[str]) -> None:
        result, members = self.run_pack(case, slugs)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout)
        self.assertEqual(report["verify"], "ok")
        self.assertEqual(report["problems"], sorted(selected))
        self.assertEqual(report["entries"], len(selected))
        self.assertEqual(members, [(f"{name}/solve.py", solve_bytes(name)) for name in sorted(selected)])
        self.assertEqual(self.output_files(), [BUNDLE])

    def test_adjacent_repeat_rejected(self) -> None:
        self.assert_rejected("adjacent-repeat", [*NAMES[:-1], "bodur2017"], "duplicate", "bodur2017")

    def test_separated_repeat_rejected(self) -> None:
        self.assert_rejected("separated-repeat", [*NAMES[:-1], "cordeau2006"], "duplicate", "cordeau2006")

    def test_explicit_empty_rejected(self) -> None:
        self.assert_rejected("explicit-empty", [], "empty")

    def test_missing_folder_rejected(self) -> None:
        self.assert_rejected("missing-folder", [*NAMES[:-1], MISSING], MISSING)

    def test_option_omitted_packs_all(self) -> None:
        self.assert_packed("option-omitted", None, list(NAMES))

    def test_six_unique_packed(self) -> None:
        # Reversed input also checks that the reported list is sorted.
        self.assert_packed("six-unique", list(reversed(NAMES)), list(NAMES))

    def test_one_requested_packed(self) -> None:
        self.assert_packed("one-requested", ["barnhart2000"], ["barnhart2000"])


if __name__ == "__main__":
    unittest.main()
