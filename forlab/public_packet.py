"""Public starter index validation and the checker files allowed into a workspace."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def public_visibility(item) -> bool:
    """A missing flag uses the starter's public default. Explicit flags must agree."""
    missing = object()
    get = item.get if isinstance(item, dict) else lambda key, default: getattr(item, key, default)
    flags = [flag for key in ("public", "is_public") if (flag := get(key, missing)) is not missing]
    if any(type(flag) is not bool for flag in flags) or len(set(flags)) > 1:
        raise ValueError("Invalid or contradictory instance visibility")
    return flags[0] if flags else True


def validate_index(rows: list) -> list[dict]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty public index")
    names, files = set(), set()
    for row in rows:
        if not isinstance(row, dict) or not public_visibility(row):
            raise ValueError("Expected public index entries")
        name, filename = row.get("name"), row.get("file")
        if (not all(isinstance(s, str) and _NAME.fullmatch(s) for s in (name, filename))
                or name in names or filename in files or filename in {"index.json", "refs.json"}
                or not filename.endswith(".json")):
            raise ValueError("Expected safe, unique public names and JSON files")
        limit = row.get("time_limit_s")
        if type(limit) is not int or limit <= 0:
            raise ValueError("Expected positive integer time_limit_s for every instance")
        names.add(name)
        files.add(filename)
    return rows


def public_index(folder: Path) -> list[dict]:
    instances = folder / "instances"
    index = instances / "index.json"
    if folder.is_symlink() or instances.is_symlink() or index.is_symlink() or not index.is_file():
        raise ValueError("Expected a regular public index")
    rows = validate_index(json.loads(index.read_text()))
    for row in rows:
        source = instances / row["file"]
        if source.is_symlink() or not source.is_file():
            raise ValueError("Expected a regular public input")
    return rows


def _excluded(name: str) -> bool:
    name = name.lower()
    return (name.startswith((".", "gurobi_solution")) or name.endswith(".pyc")
            or name in {"__pycache__", "gurobi_code.py", "solution_logger.py"})


def declared_files(folder: Path) -> list[Path]:
    manifest = folder / "public_checker_files.json"
    if manifest.is_symlink():
        raise ValueError("Unexpected manifest link")
    if not manifest.is_file():
        return []
    names = json.loads(manifest.read_text())
    if not isinstance(names, list):
        raise ValueError("Expected a list of public dependencies")
    files = [manifest]
    for name in names:
        rel = Path(name) if isinstance(name, str) else Path()
        if (not rel.parts or rel.is_absolute() or rel.as_posix() != name or "\\" in name
                or rel.parts[0] in {"solution", "checker"}
                or any(p in {"instance", "instances"} for p in rel.parts) or rel.match("*_instance*.json")
                or any(_excluded(p) for p in rel.parts)):
            raise ValueError("Invalid public dependency")
        path = folder
        for part in rel.parts:
            path /= part
            if path.is_symlink():
                raise ValueError("Unexpected dependency link")
        if not path.is_file() or path in files:
            raise ValueError("Invalid public dependency")
        files.append(path)
    return files


def checker_files(checker: Path, *, archive: bool = False, filter_links: bool = False) -> list[Path]:
    """Dedicated public checker trees can include data. Never crawl a mixed packet root."""
    root = checker.parent
    if root.is_symlink() or checker.is_symlink() or _excluded(checker.name) or not checker.is_file():
        raise ValueError("Expected a regular public checker")
    files = set()

    def visit(parent: Path, recursive: bool):
        for path in parent.iterdir():
            if _excluded(path.name) or (not recursive and path.suffix != ".py"):
                continue
            if path.is_symlink():
                if filter_links:
                    continue
                raise ValueError("Unexpected checker link")
            if recursive and (path.name in {"instance", "instances"} or path.match("*_instance*.json")):
                raise ValueError("Ambiguous public checker archive contains an instance layout")
            if recursive and path.is_dir():
                visit(path, True)
            elif path.is_file():
                files.add(path)

    # A checker may carry its own problem.json. Instance directories mark a mixed packet
    # even when the problem slug is "checker". Never recurse into such directories.
    mixed = (any((root / name).exists() for name in ("instances", "instance"))
             or any(root.glob("*_instance*.json")))
    dedicated = archive or (root.name == "checker" and (root.parent / "instances/index.json").is_file())
    if dedicated and mixed:
        raise ValueError("Ambiguous public checker archive contains an instance layout")
    if (archive or root.name == "checker") and not mixed:
        visit(root, True)
    else:
        visit(root, False)
        files.update(declared_files(root))
    files.add(checker)
    return sorted(files)


def stage_checker(source: Path, target: Path, *, filter_links: bool = False) -> None:
    archive = source.is_dir()
    checker = source / "feasibility_check.py" if archive else source
    for path in checker_files(checker, archive=archive, filter_links=filter_links):
        dest = target / path.relative_to(checker.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    if checker.name != "feasibility_check.py":
        shutil.copyfile(checker, target / "feasibility_check.py")
