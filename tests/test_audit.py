import hashlib
import json
import os
import stat
import warnings
import zipfile

import pytest

from forlab.cli import main

GOOD = {
    "aaa2000/solve.py": "import helper\n",
    "aaa2000/helper.py": "X = 1\n",
    "aaa2000/notes.txt": "hi",
    "bbb2001/solve.py": "print(1)\n",
}
SLUGS = ("aaa2000", "bbb2001")


def _zip(path, files, compression=zipfile.ZIP_DEFLATED):
    """files: dict or (name | ZipInfo, data) pairs, so a test can repeat a name."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns when a test writes a duplicate name
        with zipfile.ZipFile(path, "w", compression=compression) as z:
            for name, data in files.items() if isinstance(files, dict) else files:
                z.writestr(name, data)
    return path


@pytest.fixture
def audit(tmp_path, capsys):
    def run(files=None, *, path=None, slugs=SLUGS):
        path = path or _zip(tmp_path / "s.zip", files)
        rc = main(["audit-zip", str(path), "--expected", *slugs])
        report = json.loads(capsys.readouterr().out)
        assert report["passed"] is (rc == 0) is (report["problems"] == [])
        return report

    return run


def _find(report, file, text):
    hits = [p for p in report["problems"] if p["file"] == file and text in p["error"]]
    assert hits, report["problems"]
    return hits[0]


def test_good_archive_reports_hash_and_counts(audit, tmp_path):
    report = audit(GOOD)
    assert report["passed"] is True
    assert report["sha256"] == hashlib.sha256((tmp_path / "s.zip").read_bytes()).hexdigest()
    assert report["bytes"] == (tmp_path / "s.zip").stat().st_size
    assert report["python_files"] == {"aaa2000": 2, "bbb2001": 1}


def test_code_is_compiled_but_never_executed_or_extracted(audit, tmp_path):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').close()\nraise RuntimeError('executed')\n"
    assert audit(GOOD | {"aaa2000/solve.py": code})["passed"] is True
    assert [p.name for p in tmp_path.iterdir()] == ["s.zip"]


@pytest.mark.parametrize(
    "data, line",
    [
        (b"x = 1\ndef broken(:\n", 2),
        (b"x = 1\ny = 2\nz = '\xff'\n", 3),
        (b"\xff\n", 1),
        (b"# -*- coding: ascii -*-\nx = 1\ny = '\xc3\xa9'\n", 3),
        (b"#!/usr/bin/env python\n# -*- coding: no-such-codec -*-\n", 2),
        (b"x = 1\ny = '\0'\n", 2),
    ],
)
def test_broken_helper_reports_file_and_line(audit, data, line):
    report = audit(GOOD | {"aaa2000/helper.py": data})
    assert _find(report, "aaa2000/helper.py", "does not compile")["line"] == line


def test_declared_non_utf8_encoding_is_valid(audit):
    assert audit(GOOD | {"aaa2000/helper.py": b"# coding: latin-1\nx = '\xe9'\n"})["passed"] is True


def test_source_is_not_compiled_with_the_auditors_future_flags(audit):
    # Valid on its own, but a SyntaxError under an inherited 'from __future__ import annotations'.
    assert audit(GOOD | {"aaa2000/helper.py": "def f(x: (y := 1)): pass\n"})["passed"] is True


def test_exact_slug_coverage(audit):
    report = audit(GOOD, slugs=("aaa2000", "ccc2002"))
    _find(report, "ccc2002/solve.py", "missing")
    _find(report, "bbb2001/solve.py", "unexpected")
    assert report["python_files"] == {"aaa2000": 2, "ccc2002": 0}


def test_folder_without_solve_and_top_level_file(audit):
    report = audit({"aaa2000/solve.py": "", "bbb2001/helper.py": "", "solve.py": ""})
    _find(report, "bbb2001/solve.py", "missing")
    _find(report, "solve.py", "unexpected")


def test_duplicate_name(audit):
    _find(audit([*GOOD.items(), ("aaa2000/solve.py", "x = 2\n")]), "aaa2000/solve.py", "duplicate")


@pytest.mark.parametrize("name", ["/aaa2000/x.py", "aaa2000/../x.py", "aaa2000\\x.py", "aaa2000//x.py", "aaa2000/./x"])
def test_unsafe_name(audit, name):
    _find(audit(GOOD | {name: ""}), name, "unsafe")


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFDIR])
def test_nonregular_member(audit, kind):
    info = zipfile.ZipInfo("aaa2000/link.py")
    info.external_attr = (kind | 0o644) << 16
    _find(audit([*GOOD.items(), (info, "helper.py")]), "aaa2000/link.py", "not a regular file")


def test_directory_entry_is_allowed(audit):
    info = zipfile.ZipInfo("aaa2000/")
    info.external_attr = (stat.S_IFDIR | 0o755) << 16
    assert audit([(info, ""), *GOOD.items()])["passed"] is True


def test_corrupt_non_python_member_fails_crc(audit, tmp_path):
    path = _zip(tmp_path / "s.zip", GOOD | {"aaa2000/notes.txt": "UNIQUE"}, zipfile.ZIP_STORED)
    path.write_bytes(path.read_bytes().replace(b"UNIQUE", b"unique"))
    _find(audit(path=path), "aaa2000/notes.txt", "CRC")


def test_unsupported_compression(audit, tmp_path):
    path = _zip(tmp_path / "s.zip", GOOD, zipfile.ZIP_LZMA)
    _find(audit(path=path), "aaa2000/solve.py", "compression")


@pytest.mark.parametrize("data", [b"", b"not a zip", "truncated"])
def test_malformed_archive(audit, tmp_path, data):
    path = _zip(tmp_path / "s.zip", GOOD)
    data = path.read_bytes()[:-30] if data == "truncated" else data
    path.write_bytes(data)
    report = audit(path=path)
    _find(report, None, "unreadable ZIP")
    assert report["sha256"] == hashlib.sha256(data).hexdigest()


def test_missing_and_nonregular_archive_path(audit, tmp_path):
    os.mkfifo(tmp_path / "fifo")  # must not block waiting for a writer
    for path in (tmp_path / "absent.zip", tmp_path, tmp_path / "fifo"):
        report = audit(path=path)
        _find(report, None, "cannot read archive")
        assert report["sha256"] is None


def test_archive_size_limit(audit, tmp_path):
    path = tmp_path / "big.zip"
    path.write_bytes(b"0" * (4 * 1024 * 1024 + 1))
    report = audit(path=path)
    _find(report, None, "archive exceeds")
    assert report["sha256"] is None


@pytest.mark.parametrize("limit, text", [("MAX_ENTRIES", "entries"), ("MAX_UNPACKED", "unpacked")])
def test_member_limits(audit, monkeypatch, limit, text):
    monkeypatch.setattr(f"forlab.audit.{limit}", 3)
    _find(audit(GOOD), None, text)
