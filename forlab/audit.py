"""Offline preflight of local submission sources and ZIPs. Nothing is extracted to disk or executed."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import stat
import tokenize
import warnings
import zipfile
from collections.abc import Mapping
from pathlib import Path

from forlab.pack import MAX_ARCHIVE_BYTES, MAX_ENTRIES, MAX_UNPACKED, SLUG_RE, collect

CHUNK = 1 << 16
MAX_RECORD_BYTES = 4 * 1024 * 1024
COMMERCIAL_SOLVERS = {"gurobipy", "cplex", "docplex", "xpress", "mosek", "hexaly"}
NETWORK_MODULES = {"socket", "requests", "urllib", "http.client", "httpx", "aiohttp"}
CLI_FLAGS = ("--problem", "--instance", "--output", "--time-limit")
PROVENANCE_NOTE = (
    "Only checks that the packed bytes are consistent with trusted local provenance.json records; "
    "it does not prove authorship, official compliance or feasibility."
)
ProvenanceRoot = Path | Mapping[str, Path]


def _unsafe_path(path: str) -> bool:
    return "\\" in path or bool({"", ".", ".."} & set(path.split("/")))


def _unique_keys(pairs: list[tuple]) -> dict:
    if len(out := dict(pairs)) != len(pairs):
        raise KeyError
    return out


def _read_record(root: Path, slug: str) -> dict[str, str]:
    """{relative path: SHA256} from one read of <root>/<slug>/provenance.json, following no symlink at or below root.

    Errors never quote the record: it also holds private metadata.
    """
    flags, fds = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, []
    try:
        fds.append(os.open(root, flags | os.O_DIRECTORY))
        fds.append(os.open(slug, flags | os.O_DIRECTORY, dir_fd=fds[-1]))
        fds.append(os.open("provenance.json", flags, dir_fd=fds[-1]))
        if not stat.S_ISREG(os.fstat(fds[-1]).st_mode):
            raise ValueError("not a regular file")
        with os.fdopen(fds.pop(), "rb") as f:
            data = f.read(MAX_RECORD_BYTES + 1)
    except OSError as e:
        raise ValueError(e.strerror) from None
    finally:
        for fd in fds:
            os.close(fd)
    if len(data) > MAX_RECORD_BYTES:
        raise ValueError(f"exceeds the limit of {MAX_RECORD_BYTES} bytes")
    try:
        record = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except KeyError:
        raise ValueError("repeated key") from None
    except (ValueError, RecursionError):
        raise ValueError("not valid UTF-8 JSON") from None
    if not isinstance(record, dict):
        raise ValueError("not a JSON object")
    if record.get("workflow") != "forlab.agent.loop":
        raise ValueError("workflow is not forlab.agent.loop")
    files = record.get("files")
    if not isinstance(files, dict) or "solve.py" not in files:
        raise ValueError("files is not a mapping that includes solve.py")
    if any(_unsafe_path(name) for name in files):
        raise ValueError("files has an unsafe path")
    if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in files.values()):
        raise ValueError("files has a value that is not a lowercase SHA256")
    if record.get("solve_py_sha256") != files["solve.py"]:
        raise ValueError("inconsistent: solve_py_sha256 differs from the files entry for solve.py")
    return files


def _load_records(
    root: ProvenanceRoot, expected: list[str], stage1_manual: frozenset[str], add
) -> dict[str, dict[str, str] | None]:
    """Each slug's record, or None for an invalid record or explicit Stage 1 exception."""
    if len(set(expected)) != len(expected):
        add(None, "repeated expected slug")
    records = dict.fromkeys(expected)
    for slug in records:
        if not SLUG_RE.fullmatch(slug):
            add(None, f"unsafe expected slug {slug!r}")
            continue
        if slug in stage1_manual:
            continue
        folder = root.get(slug) if isinstance(root, Mapping) else root
        if folder is None:
            add(f"{slug}/provenance.json", "missing provenance root")
            continue
        try:
            records[slug] = _read_record(folder, slug)
        except ValueError as e:
            add(f"{slug}/provenance.json", f"cannot use provenance record: {e}")
    return records


def _compare(members: dict[str, str | None], records: dict, matched: dict[str, int], add) -> None:
    """members: every archive name with its SHA256, or None if that name already has a problem or is a directory."""
    for slug, files in records.items():
        if files is None:
            continue
        recorded = {f"{slug}/{name}": digest for name, digest in files.items()}
        for name, digest in recorded.items():
            if name not in members:
                add(name, "missing: listed in the provenance record")
            elif members[name] == digest:
                matched[slug] += 1
            elif members[name] is not None:
                add(name, "SHA256 differs from the provenance record")
        for name in members:
            if not name.startswith(f"{slug}/") or name in recorded:
                continue
            if not (name.endswith("/") and any(r.startswith(name) for r in recorded)):
                add(name, "extra: not listed in the provenance record")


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


def _compile_error(name: str, data: str | bytes, exc: Exception) -> dict:
    line = _error_line(data, exc) if isinstance(data, bytes) else getattr(exc, "lineno", None) or 1
    reason = getattr(exc, "msg", None) or str(exc) or type(exc).__name__
    return {"file": name, "line": line, "error": f"does not compile: {reason}"}


def _imports(node: ast.Import | ast.ImportFrom) -> list[str]:
    """Absolute package names, distinguishing http.client from unrelated http modules."""
    if isinstance(node, ast.ImportFrom):
        if node.level or not node.module:
            return []
        if node.module == "http":
            return ["http.client"] if any(a.name == "client" for a in node.names) else []
        names = [node.module]
    else:
        names = [a.name for a in node.names]
    return ["http.client" if name.split(".")[:2] == ["http", "client"] else name.partition(".")[0] for name in names]


def audit_solve_ast(source: str | bytes, label: str = "solve.py") -> list[dict]:
    """Check one entry point without executing it. Bytes preserve Python's encoding-cookie semantics."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source, filename=label)
            # Parsing alone accepts some invalid programs, e.g. a return outside a function.
            compile(tree, label, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return [_compile_error(label, source, exc)]

    problems = []

    def add(line: int | None, error: str) -> None:
        problems.append({"file": label, "line": line, "error": error})

    imports: dict[str, int] = {}
    flags = set()
    # Exempt at most two simple statements, e.g. "import helper" or "print(1)", unless they use a CLI.
    simple = (ast.Import, ast.ImportFrom, ast.Assign, ast.Expr, ast.Raise, ast.Pass)
    check_cli = len(tree.body) > 2 or any(not isinstance(stmt, simple) for stmt in tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for module in _imports(node):
                imports[module] = min(node.lineno, imports.get(module, node.lineno))
                if module in COMMERCIAL_SOLVERS or module in NETWORK_MODULES:
                    kind = "commercial solver" if module in COMMERCIAL_SOLVERS else "network"
                    add(node.lineno, f"blocked {kind} import: {module}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            prefix = b"/workspace/" if isinstance(node.value, bytes) else "/workspace/"
            if prefix in node.value:
                add(node.lineno, "hardcoded /workspace/ path")
            if node.value in CLI_FLAGS:
                flags.add(node.value)
        elif isinstance(node, ast.Attribute) and node.attr in ("argv", "add_argument", "parse_args"):
            check_cli = True

    if "highspy" in imports and "ortools" in imports:
        add(
            max(imports["highspy"], imports["ortools"]),
            "highspy and ortools cannot be imported together in the sandbox",
        )
    if check_cli or flags or "argparse" in imports:
        missing = [flag for flag in CLI_FLAGS if flag not in flags]
        if missing:
            add(None, "missing required CLI flags: " + ", ".join(missing))
    return problems


def _python_problems(name: str, data: bytes) -> list[dict]:
    if name.rpartition("/")[2] == "solve.py":
        return audit_solve_ast(data, name)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(data, name, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        return [_compile_error(name, data, e)]
    return []


def audit_dir(directory: Path, expected: list[str] | None = None) -> dict:
    """Check Python sources in one solver or a packable round directory, before building a ZIP."""
    root = Path(directory).absolute()
    problems, counts = [], {}
    try:
        if expected is None and (root / "solve.py").is_file():
            root, expected = root.parent, [root.name]
        if expected and any(not SLUG_RE.fullmatch(slug) for slug in expected):
            raise ValueError("unsafe expected slug")
        for slug, files in collect(root, expected).items():
            counts[slug] = 0
            for path in files:
                if path.suffix != ".py":
                    continue
                name = path.relative_to(root).as_posix()
                if not path.is_file():
                    problems.append({"file": name, "line": None, "error": "not a regular file"})
                    continue
                counts[slug] += 1
                problems.extend(_python_problems(name, path.read_bytes()))
    except (OSError, ValueError) as exc:
        problems.append({"file": None, "line": None, "error": str(exc)})
    return {"directory": str(directory), "python_files": counts, "problems": problems, "passed": not problems}


def _read_member(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[bytes, str]:
    """(source, SHA256), read to the end in bounded chunks (this checks the CRC); only Python source is kept."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"unsupported compression method {info.compress_type}")
    kept, size, digest = [], 0, hashlib.sha256()
    with z.open(info) as f:
        while chunk := f.read(CHUNK):
            size += len(chunk)
            digest.update(chunk)
            if info.filename.endswith(".py"):
                kept.append(chunk)
    if size != info.file_size:
        raise ValueError(f"read {size} bytes, header says {info.file_size}")
    return b"".join(kept), digest.hexdigest()


def _audit_members(z: zipfile.ZipFile, counts: dict[str, int], add) -> dict[str, str | None] | None:
    """Every name with its SHA256 (None: see _compare), or None if the archive is over a limit and was not read."""
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES:
        return add(None, f"{len(infos)} entries exceeds the limit of {MAX_ENTRIES}")
    unpacked = sum(i.file_size for i in infos)
    if unpacked > MAX_UNPACKED:
        return add(None, f"{unpacked} unpacked bytes exceeds the limit of {MAX_UNPACKED}")
    seen, files, members = set(), set(), {}
    for info in infos:
        name = info.filename
        path = name.removesuffix("/")
        if duplicate := path in seen:
            add(name, "duplicate name")
        seen.add(path)
        if info.orig_filename != name or _unsafe_path(path):
            add(name, "unsafe path")
        elif "/" not in name or name.split("/")[0] not in counts:
            add(name, "unexpected: not inside an expected problem folder")
        kind = stat.S_IFMT(info.external_attr >> 16)
        regular = not info.is_dir() and kind in (0, stat.S_IFREG)
        if not regular and not (info.is_dir() and kind in (0, stat.S_IFDIR)):
            add(name, "not a regular file")
        try:
            data, digest = _read_member(z, info)
        except Exception as e:  # damaged input raises many types (zlib, struct, ...); all must become a problem
            add(name, f"unreadable member: {type(e).__name__}: {e}")
            data = digest = None
        members[name] = digest if regular and not duplicate else None
        if not regular:
            continue
        files.add(name)
        if name.endswith(".py"):
            if name.split("/")[0] in counts:
                counts[name.split("/")[0]] += 1
            if data is not None:
                for problem in _python_problems(name, data):
                    add(**problem)
    for slug in counts:
        if f"{slug}/solve.py" not in files:
            add(f"{slug}/solve.py", "missing (the problem scores 0)")
    return members


def audit_zip(
    archive: Path,
    expected: list[str],
    provenance_root: ProvenanceRoot | None = None,
    *,
    stage1_manual: frozenset[str] = frozenset(),
) -> dict:
    """Audit one in-memory snapshot, so the reported SHA256 is of exactly the bytes that were checked.

    With provenance_root, compare every member with <provenance_root>/<slug>/provenance.json.
    A blend can supply a root per slug. Only explicitly listed Stage 1 manual selections skip provenance.
    """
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

    records, matched = {}, dict.fromkeys(expected, 0)
    if provenance_root is not None:
        records = _load_records(provenance_root, expected, stage1_manual, add)
        recorded = {slug: None if files is None else len(files) for slug, files in records.items()}
        report["provenance"] = {"recorded_files": recorded, "matched_files": matched, "note": PROVENANCE_NOTE}
        if stage1_manual or isinstance(provenance_root, Mapping):
            report["provenance"]["stage1_manual"] = sorted(stage1_manual)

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
            members = _audit_members(z, counts, add)
        if members is not None:
            _compare(members, records, matched, add)
    except Exception as e:  # fail closed, still as JSON
        add(None, f"unreadable ZIP: {type(e).__name__}: {e}")
    report["passed"] = not problems
    return report
