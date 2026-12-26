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
BLOCKED_FUNCTIONS = {
    "os": {"system", "popen"},
    "importlib": {"import_module"},
    "builtins": {"__import__"},
}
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
    return _python_problems(label, source, entrypoint=True)


def audit_watchdog(source: str | bytes) -> dict:
    """Find a started daemon Thread whose target calls os._exit, without executing solver code."""
    missing = {"passed": False, "line": None, "error": "missing started daemon thread watchdog calling os._exit"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return missing

    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                aliases[name.asname or name.name] = name.name
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for name in node.names:
                aliases[name.asname or name.name] = f"{node.module}.{name.name}"

    def qualified(expr):
        if isinstance(expr, ast.Name):
            return aliases.get(expr.id)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            return f"{aliases.get(expr.value.id)}.{expr.attr}"
        return None

    def local_nodes(scope):
        # Do not attribute an exit in a nested worker to its enclosing function.
        stack = list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            yield node
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                stack.extend(ast.iter_child_nodes(node))

    def exits(fn):
        return any(isinstance(n, ast.Call) and qualified(n.func) == "os._exit" for n in local_nodes(fn))

    def daemon(expr):
        return isinstance(expr, ast.Constant) and expr.value is True

    def target_of(call):
        positional = call.args[1] if len(call.args) > 1 else None
        return next((kw.value for kw in call.keywords if kw.arg == "target"), positional)

    # A thread inside a multiprocessing worker can only terminate that child.
    workers = set()
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and (qualified(call.func) == "multiprocessing.Process"
                                          or isinstance(call.func, ast.Attribute) and call.func.attr == "Process"):
            if isinstance(target := target_of(call), ast.Name):
                workers.add(target.id)

    def thread_daemon(call, targets):
        """None for unrelated objects, otherwise the daemon flag of an exit-capable thread."""
        if not isinstance(call, ast.Call) or qualified(call.func) != "threading.Thread":
            return None
        target = target_of(call)
        if (isinstance(target, ast.Name) and targets.get(target.id)
                or isinstance(target, ast.Lambda) and exits(target)
                or qualified(target) == "os._exit"):
            return any(kw.arg == "daemon" and daemon(kw.value) for kw in call.keywords)
        return None

    scopes = [tree, *(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)))]
    global_targets = {n.name: exits(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    for scope in scopes:
        if isinstance(scope, ast.FunctionDef) and scope.name in workers:
            continue
        nodes = list(local_nodes(scope))
        targets = global_targets | {n.name: exits(n) for n in nodes if isinstance(n, ast.FunctionDef)}
        threads = {}
        events = (n for n in nodes if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Call)))
        for node in sorted(events, key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "start":
                    obj = node.func.value
                    started = threads.get(obj.id) if isinstance(obj, ast.Name) else thread_daemon(obj, targets)
                    if started:
                        return {"passed": True, "line": node.lineno, "error": None}
            else:
                for lhs in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(lhs, ast.Name):
                        threads[lhs.id] = thread_daemon(node.value, targets)
                    elif isinstance(lhs, ast.Attribute) and lhs.attr == "daemon" and isinstance(lhs.value, ast.Name):
                        if threads.get(lhs.value.id) is not None:
                            threads[lhs.value.id] = daemon(node.value)
    return missing


def _blocked_reference(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Catch references to a blocked function, including assignments and literal getattr lookups."""
    match node:
        case ast.Name(id="__import__", ctx=ast.Load()):
            return "__import__"
        case ast.Attribute(value=ast.Name(id=base), attr=attr):
            pass
        case ast.Call(func=ast.Name(id="getattr"), args=[ast.Name(id=base), ast.Constant(value=str() as attr), *_]):
            pass
        case ast.Subscript(value=ast.Name(id="__builtins__"), slice=ast.Constant(value="__import__")):
            return "__import__"
        case _:
            return None
    module = aliases.get(base, base)
    if attr == "__import__" or attr in BLOCKED_FUNCTIONS.get(module, ()):
        return f"{module}.{attr}"
    return None


def _static_strings(node: ast.AST, env: dict[str, set[str]]) -> set[str]:
    """Strings an expression can evaluate to, when they are fixed by literals (bounded)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(env.get(node.id, ()))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _static_strings(node.left, env), _static_strings(node.right, env)
        if left and right and len(left) * len(right) <= 64:
            return {a + b for a in left for b in right}
    if isinstance(node, ast.JoinedStr):
        options = {""}
        for part in node.values:
            piece = part.value if isinstance(part, ast.FormattedValue) else part
            strings = _static_strings(piece, env)
            if not strings or len(options) * len(strings) > 64:
                return set()
            options = {a + b for a in options for b in strings}
        return options
    return set()


def _constructed_flags(tree: ast.AST) -> set[str]:
    """CLI flags assembled from literals, e.g. '--' + key in a loop over ('problem', ...), or f'--{key}'."""
    found: set[str] = set()

    def visit(node: ast.AST, env: dict[str, set[str]]) -> None:
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List, ast.Set)):
            values = {e.value for e in node.iter.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            inner = {**env, node.target.id: values} if values else env
            for child in [*node.body, *node.orelse]:
                visit(child, inner)
            if isinstance(node.iter, ast.AST):
                visit(node.iter, env)
            return
        if isinstance(node, (ast.BinOp, ast.JoinedStr)):
            found.update(_static_strings(node, env) & set(CLI_FLAGS))
        for child in ast.iter_child_nodes(node):
            visit(child, env)

    visit(tree, {})
    return found


def _python_problems(
    name: str, data: str | bytes, solver_imports: dict[str, str] | None = None, *, entrypoint: bool = False
) -> list[dict]:
    """Check one source file, sharing incompatible import locations only within its problem."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(data, filename=name)
            # Parsing alone accepts some invalid programs, e.g. a return outside a function.
            compile(tree, name, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return [_compile_error(name, data, exc)]

    problems = []

    def add(line: int | None, error: str) -> None:
        problems.append({"file": name, "line": line, "error": error})

    imports: dict[str, int] = {}
    # Find aliases even when the import is below a function definition that uses it.
    aliases = {
        alias.asname: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.asname and alias.name in BLOCKED_FUNCTIONS
    }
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
                elif module == "subprocess":
                    add(node.lineno, "blocked subprocess import")
            if isinstance(node, ast.ImportFrom) and not node.level and node.module in BLOCKED_FUNCTIONS:
                for alias in node.names:
                    if alias.name == "*" and node.module in ("os", "importlib"):
                        add(node.lineno, f"blocked dynamic execution: wildcard import from {node.module}")
                    elif alias.name in BLOCKED_FUNCTIONS[node.module]:
                        add(node.lineno, f"blocked dynamic execution: {node.module}.{alias.name}")
        elif blocked := _blocked_reference(node, aliases):
            add(node.lineno, f"blocked dynamic execution: {blocked}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            prefix = b"/workspace/" if isinstance(node.value, bytes) else "/workspace/"
            if prefix in node.value:
                add(node.lineno, "hardcoded /workspace/ path")
            if node.value in CLI_FLAGS:
                flags.add(node.value)
        if isinstance(node, ast.Attribute) and node.attr in ("argv", "add_argument", "parse_args"):
            check_cli = True

    if solver_imports is None:
        solver_imports = {}
    for module in sorted(imports.keys() & {"highspy", "ortools"}, key=imports.get):
        if module in solver_imports:
            continue
        solver_imports[module] = name
        if len(solver_imports) == 2:
            first_module, first = next(iter(solver_imports.items()))
            detail = f" ({first_module} imported in {first})" if first != name else ""
            add(imports[module], "highspy and ortools cannot be imported together in the sandbox" + detail)
    flags |= _constructed_flags(tree)
    if (entrypoint or name.rpartition("/")[2] == "solve.py") and (check_cli or flags or "argparse" in imports):
        missing = [flag for flag in CLI_FLAGS if flag not in flags]
        if missing:
            add(None, "missing required CLI flags: " + ", ".join(missing))
    return problems


def audit_summary(report: dict) -> str:
    """Format a bounded list of diagnostics for pack and submit failures."""
    errors = report["problems"]
    details = []
    for problem in errors[:5]:
        location = problem["file"] or "archive"
        if problem["line"] is not None:
            location += f":{problem['line']}"
        details.append(f"{location}: {problem['error']}")
    if len(errors) > len(details):
        details.append(f"{len(errors) - len(details)} more")
    return "audit failed: " + "; ".join(details)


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
            solver_imports = {}
            for path in files:
                if not path.name.endswith(".py"):
                    continue
                name = path.relative_to(root).as_posix()
                if not path.is_file():
                    problems.append({"file": name, "line": None, "error": "not a regular file"})
                    continue
                counts[slug] += 1
                problems.extend(_python_problems(name, path.read_bytes(), solver_imports))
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


def _audit_members(
    z: zipfile.ZipFile, counts: dict[str, int], add, watchdog_warnings: list[dict],
) -> dict[str, str | None] | None:
    """Every name with its SHA256 (None: see _compare), or None if the archive is over a limit and was not read."""
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES:
        return add(None, f"{len(infos)} entries exceeds the limit of {MAX_ENTRIES}")
    unpacked = sum(i.file_size for i in infos)
    if unpacked > MAX_UNPACKED:
        return add(None, f"{unpacked} unpacked bytes exceeds the limit of {MAX_UNPACKED}")
    seen, files, members = set(), set(), {}
    solver_imports = {}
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
            slug = name.partition("/")[0]
            if slug in counts:
                counts[slug] += 1
            if data is not None:
                for problem in _python_problems(name, data, solver_imports.setdefault(slug, {})):
                    add(**problem)
                if name == f"{slug}/solve.py":
                    finding = audit_watchdog(data)
                    if not finding["passed"]:
                        watchdog_warnings.append({"file": name, "line": None, "error": finding["error"]})
    for slug in counts:
        if f"{slug}/solve.py" not in files:
            add(f"{slug}/solve.py", "missing (the problem scores 0)")
    return members


def audit_zip(
    archive: Path,
    expected: list[str] | None = None,
    provenance_root: ProvenanceRoot | None = None,
    *,
    stage1_manual: frozenset[str] = frozenset(),
    require_watchdog: bool = False,
) -> dict:
    """Audit one in-memory snapshot, so the reported SHA256 is of exactly the bytes that were checked.

    Without an expected list, infer the slugs from this ZIP for offline submission preflight.
    With provenance_root, compare every member with <provenance_root>/<slug>/provenance.json.
    A blend can supply a root per slug. Only explicitly listed Stage 1 manual selections skip provenance.
    """
    archive = Path(archive)
    counts = dict.fromkeys(expected or [], 0)
    problems: list[dict] = []
    report = {
        "archive": str(archive),
        "sha256": None,
        "bytes": None,
        "python_files": counts,
        "watchdog_warnings": [],
        "problems": problems,
        "passed": False,
    }

    def add(file, error, line=None):
        problems.append({"file": file, "line": line, "error": error})

    records, matched = {}, counts.copy()
    if provenance_root is not None:
        if expected is None:
            add(None, "expected slugs are required for provenance checks")
            return report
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
            if expected is None:
                for info in z.infolist():
                    slug, sep, _ = info.filename.partition("/")
                    if sep and SLUG_RE.fullmatch(slug):
                        counts[slug] = 0
                if not counts:
                    add(None, "no problem folders in archive")
            members = _audit_members(z, counts, add, report["watchdog_warnings"])
        if require_watchdog:
            problems.extend(report["watchdog_warnings"])
        if members is not None:
            _compare(members, records, matched, add)
    except Exception as e:  # fail closed, still as JSON
        add(None, f"unreadable ZIP: {type(e).__name__}: {e}")
    report["passed"] = not problems
    return report
