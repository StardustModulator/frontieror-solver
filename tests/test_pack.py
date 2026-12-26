import os
import zipfile

import pytest

from forlab.cli import main
from forlab.pack import PackError, pack, verify


def _round(tmp_path, slugs=("aaa2000", "bbb2001")):
    r = tmp_path / "round"
    for s in slugs:
        (r / s).mkdir(parents=True)
        (r / s / "solve.py").write_text("print(1)\n")
        (r / s / "helper.py").write_text("X = 1\n")
        (r / s / "provenance.json").write_text("{}")
        (r / s / "__pycache__").mkdir()
        (r / s / "__pycache__" / "x.pyc").write_bytes(b"0")
    return r


def test_pack_layout(tmp_path):
    r = _round(tmp_path)
    info = pack(r, tmp_path / "s.zip", slugs=["aaa2000", "bbb2001"])
    with zipfile.ZipFile(tmp_path / "s.zip") as z:
        names = sorted(z.namelist())
    assert names == ["aaa2000/helper.py", "aaa2000/solve.py", "bbb2001/helper.py", "bbb2001/solve.py"]
    assert info["bytes"] <= 4 * 1024 * 1024
    assert verify(tmp_path / "s.zip", ["aaa2000", "bbb2001"]) == []
    assert "no folder for ccc2002 (scores 0)" in verify(tmp_path / "s.zip", ["ccc2002"])


def test_missing_slug(tmp_path):
    with pytest.raises(PackError):
        pack(_round(tmp_path), tmp_path / "s.zip", slugs=["aaa2000", "zzz1999"])


def test_symlink_refused(tmp_path):
    r = _round(tmp_path)
    os.symlink(r / "aaa2000" / "helper.py", r / "aaa2000" / "link.py")
    with pytest.raises(PackError, match="symbolic"):
        pack(r, tmp_path / "s.zip")


def test_hardlink_refused(tmp_path):
    r = _round(tmp_path)
    os.link(r / "aaa2000" / "helper.py", r / "aaa2000" / "hard.py")
    with pytest.raises(PackError, match="hard link"):
        pack(r, tmp_path / "s.zip")


def test_missing_solve(tmp_path):
    r = _round(tmp_path)
    (r / "aaa2000" / "solve.py").unlink()
    with pytest.raises(PackError, match="solve.py"):
        pack(r, tmp_path / "s.zip")


def test_too_large(tmp_path):
    r = _round(tmp_path)
    (r / "aaa2000" / "blob.bin").write_bytes(os.urandom(5 * 1024 * 1024))
    with pytest.raises(PackError, match="4 MB"):
        pack(r, tmp_path / "s.zip")
    assert not (tmp_path / "s.zip").exists()


def test_pack_audits_selected_folders_before_writing(tmp_path):
    root = _round(tmp_path)
    (root / "aaa2000/helper.py").write_text("import subprocess")
    output = tmp_path / "s.zip"
    with pytest.raises(ValueError, match="aaa2000/helper.py.*subprocess"):
        pack(root, output)
    assert not output.exists() and not (tmp_path / "s.zip.tmp").exists()
    assert pack(root, output, slugs=["bbb2001"])["problems"] == ["bbb2001"]


def test_cli_audits_finished_zip(tmp_path, monkeypatch, capsys):
    def changed_archive(root, output, slugs):
        info = pack(root, output, slugs)
        with zipfile.ZipFile(output, "a") as z:
            z.writestr("aaa2000/extra.py", "import socket")
        return info

    monkeypatch.setattr("forlab.pack.pack", changed_archive)
    assert main(["pack", str(_round(tmp_path)), "-o", str(tmp_path / "s.zip")]) == 2
    assert "socket" in capsys.readouterr().out
