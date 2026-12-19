"""Offline preflight of a trusted, locally produced submission ZIP: nothing is extracted to disk or executed."""

from __future__ import annotations

import hashlib
import io
import stat
import tokenize
import warnings
import zipfile
from pathlib import Path

from forlab.pack import MAX_ARCHIVE_BYTES, MAX_ENTRIES, MAX_UNPACKED

CHUNK = 1 << 16


def _error_line(data: bytes, exc: Exception) -> int:
    """1-based line of a compile error; compile() gives no usable line for encoding errors and null bytes."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        data.decode(encoding)
    except UnicodeDecodeError as e:
        return data.count(b"\n", 0, e.start) + 1
    except (SyntaxError, LookupError, UnicodeError):  # bad coding cookie, or invalid UTF-8 in the first two lines
        for number, line in enumerate(data.split(b"\n", 2)[:2], 1):
            try:
                line.decode("utf-8")
            except UnicodeDecodeError:
                return number
            if b"coding" in line:
                return number
        return 1
    if b"\0" in data:
        return data.count(b"\n", 0, data.index(b"\0")) + 1
    return getattr(exc, "lineno", None) or 1


def _compile_problem(name: str, data: bytes) -> dict | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(data, name, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        reason = getattr(e, "msg", None) or str(e) or type(e).__name__
        return {"file": name, "line": _error_line(data, e), "error": f"does not compile: {reason}"}
    return None


def _read_member(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """Read to the end in bounded chunks (this checks the CRC); only Python source is kept in memory."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"unsupported compression method {info.compress_type}")
    kept, size = [], 0
    with z.open(info) as f:
        while chunk := f.read(CHUNK):
            size += len(chunk)
            if info.filename.endswith(".py"):
                kept.append(chunk)
    if size != info.file_size:
        raise ValueError(f"read {size} bytes, header says {info.file_size}")
    return b"".join(kept)


def _audit_members(z: zipfile.ZipFile, counts: dict[str, int], add) -> None:
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES:
        return add(None, f"{len(infos)} entries exceeds the limit of {MAX_ENTRIES}")
    unpacked = sum(i.file_size for i in infos)
    if unpacked > MAX_UNPACKED:
        return add(None, f"{unpacked} unpacked bytes exceeds the limit of {MAX_UNPACKED}")
    seen, files = set(), set()
    for info in infos:
        name = info.filename
        path = name.removesuffix("/")
        if path in seen:
            add(name, "duplicate name")
        seen.add(path)
        if "\\" in name or info.orig_filename != name or {"", ".", ".."} & set(path.split("/")):
            add(name, "unsafe path")
        elif "/" not in name or name.split("/")[0] not in counts:
            add(name, "unexpected: not inside an expected problem folder")
        kind = stat.S_IFMT(info.external_attr >> 16)
        regular = not info.is_dir() and kind in (0, stat.S_IFREG)
        if not regular and not (info.is_dir() and kind in (0, stat.S_IFDIR)):
            add(name, "not a regular file")
        try:
            data = _read_member(z, info)
        except Exception as e:  # damaged input raises many types (zlib, struct, ...); all must become a problem
            add(name, f"unreadable member: {type(e).__name__}: {e}")
            data = None
        if not regular:
            continue
        files.add(name)
        if name.endswith(".py"):
            if name.split("/")[0] in counts:
                counts[name.split("/")[0]] += 1
            if data is not None and (problem := _compile_problem(name, data)):
                add(**problem)
    for slug in counts:
        if f"{slug}/solve.py" not in files:
            add(f"{slug}/solve.py", "missing (the problem scores 0)")


def audit_zip(archive: Path, expected: list[str]) -> dict:
    """Audit one in-memory snapshot, so the reported SHA256 is of exactly the bytes that were checked."""
    archive = Path(archive)
    counts = dict.fromkeys(expected, 0)
    problems: list[dict] = []
    report = {
        "archive": str(archive),
        "sha256": None,
        "bytes": None,
        "python_files": counts,
        "problems": problems,
        "passed": False,
    }

    def add(file, error, line=None):
        problems.append({"file": file, "line": line, "error": error})

    try:
        if not archive.is_file():
            raise OSError("not an existing regular file")
        with archive.open("rb") as f:
            data = f.read(MAX_ARCHIVE_BYTES + 1)
    except (OSError, ValueError) as e:
        add(None, f"cannot read archive: {e}")
        return report
    if len(data) > MAX_ARCHIVE_BYTES:
        add(None, f"archive exceeds the limit of {MAX_ARCHIVE_BYTES} bytes (not hashed)")
        return report
    report.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _audit_members(z, counts, add)
    except Exception as e:  # fail closed, still as JSON
        add(None, f"unreadable ZIP: {type(e).__name__}: {e}")
    report["passed"] = not problems
    return report
