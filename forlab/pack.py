"""Build a Main-track submission archive (docs/refs/docs_main_submission-format.md, "The archive").

Layout: one folder per problem slug at the top level, each with its own solve.py; folders stand alone.
Checks: <= 4 MB, no symlinks/hard links, no absolute or '..' paths, <= 10,000 entries, <= 256 MB unpacked.
"""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

MAX_ARCHIVE_BYTES = 4 * 1024 * 1024
MAX_ENTRIES = 10_000
MAX_UNPACKED = 256 * 1024 * 1024
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")
SKIP_NAMES = {"__pycache__", ".DS_Store", "__MACOSX", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


class PackError(ValueError):
    pass


def collect(round_dir: Path, slugs: list[str] | None = None, include_provenance: bool = False) -> dict[str, list[Path]]:
    round_dir = Path(round_dir)
    folders = sorted(p for p in round_dir.iterdir() if p.is_dir() and p.name not in SKIP_NAMES and not p.name.startswith("."))
    if slugs:
        if any(not SLUG_RE.fullmatch(s) for s in slugs):
            raise PackError("unsafe problem slug")
        missing = [s for s in slugs if not (round_dir / s).is_dir()]
        if missing:
            raise PackError(f"no algorithm folder for: {', '.join(missing)} (a problem without a folder scores 0)")
        folders = [round_dir / s for s in slugs]
    out: dict[str, list[Path]] = {}
    for f in folders:
        if not SLUG_RE.fullmatch(f.name):
            raise PackError(f"folder name {f.name!r} does not look like a problem slug")
        if f.is_symlink():
            raise PackError(f"{f} is a symbolic link")
        if not (f / "solve.py").is_file():
            raise PackError(f"{f.name}/solve.py missing")
        files = []
        for p in sorted(f.rglob("*")):
            rel = p.relative_to(f)
            if any(part in SKIP_NAMES for part in rel.parts) or p.suffix in SKIP_SUFFIXES:
                continue
            if p.name == "provenance.json" and not include_provenance:
                continue
            if p.is_symlink():
                raise PackError(f"symbolic link not allowed: {p}")
            if p.is_dir():
                continue
            if os.stat(p).st_nlink > 1:
                raise PackError(f"hard link not allowed: {p}")
            files.append(p)
        out[f.name] = files
    if not out:
        raise PackError(f"no problem folders in {round_dir}")
    return out


def pack(round_dir: Path, output: Path, slugs: list[str] | None = None, include_provenance: bool = False) -> dict:
    # audit uses collect() and the pack limits.
    from forlab.audit import audit_dir, audit_summary

    round_dir, output = Path(round_dir), Path(output)
    groups = collect(round_dir, slugs, include_provenance)
    report = audit_dir(round_dir, list(groups))
    if not report["passed"]:
        raise PackError(audit_summary(report))
    n, unpacked = 0, 0
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for slug, files in groups.items():
            for p in files:
                arc = f"{slug}/{p.relative_to(round_dir / slug).as_posix()}"
                if arc.startswith("/") or ".." in arc.split("/") or "\\" in arc:
                    raise PackError(f"unsafe path {arc}")
                z.write(p, arc)
                n += 1
                unpacked += p.stat().st_size
    size = tmp.stat().st_size
    if n > MAX_ENTRIES:
        tmp.unlink()
        raise PackError(f"{n} entries > {MAX_ENTRIES}")
    if unpacked > MAX_UNPACKED:
        tmp.unlink()
        raise PackError(f"{unpacked} bytes unpacked > 256 MB")
    if size > MAX_ARCHIVE_BYTES:
        tmp.unlink()
        raise PackError(f"archive is {size} bytes > 4 MB")
    tmp.replace(output)
    return {"output": str(output), "bytes": size, "entries": n, "unpacked_bytes": unpacked, "problems": sorted(groups)}


def verify(archive: Path, expected_slugs: list[str] | None = None) -> list[str]:
    """Re-read an archive and return a list of problems with it (empty = OK)."""
    problems = []
    archive = Path(archive)
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        problems.append("archive > 4 MB")
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) > MAX_ENTRIES:
            problems.append("too many entries")
        tops = set()
        for i in infos:
            name = i.filename
            if name.startswith("/") or ".." in name.split("/") or "\\" in name:
                problems.append(f"unsafe path {name}")
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                problems.append(f"symlink {name}")
            tops.add(name.split("/")[0])
        for t in tops:
            if f"{t}/solve.py" not in z.namelist():
                problems.append(f"{t}/solve.py missing")
        for s in expected_slugs or []:
            if s not in tops:
                problems.append(f"no folder for {s} (scores 0)")
    return problems
