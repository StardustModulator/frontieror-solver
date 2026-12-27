"""Opt-in recovery for indexed public packets. No private inputs or raw events in the ledger."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from forlab import paths
from forlab.agent.synthesis import PUBLIC_SAMPLE_PATHS
from forlab.problems import _instance_files
from forlab.public_packet import checker_files, declared_files, public_index

COMPLETE = ("ok", "kept_incumbent")


def digest(value) -> str:
    data = json.dumps(value, sort_keys=True, allow_nan=False, default=str).encode()
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular checkpoint input")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def workflow_digest() -> str:
    root = paths.ROOT
    files = [root / name for name in ("pyproject.toml", "uv.lock") if (root / name).is_file()]
    for folder in ("forlab", "starter_plugin/agent"):
        files.extend(p for p in (root / folder).rglob("*") if p.suffix in (".py", ".md"))
    return digest([sys.version, {str(p.relative_to(root)): file_digest(p) for p in files}])


def _public_dependencies(folder: Path, known: list[Path]) -> list[Path]:
    """Only inspect explicitly declared extra public files. Never crawl unknown siblings."""
    extra = declared_files(folder)
    parents = {folder}
    for path in extra:
        parents.update(folder / p for p in path.relative_to(folder).parents)
    # Check directory entries only. Undeclared sidecars must never be opened or silently ignored.
    parents.add(folder / "instances")
    if (folder / "solution").is_dir():
        parents.add(folder / "solution")
    allowed = set(known + extra) | parents | {folder / "checker"}
    for parent in parents:
        for child in parent.iterdir():
            if child.is_symlink() or (child.name != "__pycache__" and child not in allowed):
                raise ValueError("Undeclared public dependency in round packet")
    return extra


def _packet_files(folder: Path) -> list[Path]:
    """Require an explicit public manifest. Reject unindexed instance files before hashing."""
    instances = folder / "instances"
    index = instances / "index.json"
    if any((folder / name).is_symlink() for name in ("instances", "instance", "checker", "solution")):
        raise ValueError("Unexpected packet link")
    files = [folder / "problem.json", index]
    public = {row["file"] for row in public_index(folder)}
    if {instances / name for name in public} != set(_instance_files(folder)):
        raise ValueError("Recovery requires an exclusively public packet")
    files.extend(instances / name for name in public)
    for name in ("problem_description.txt", "instance_schema.json", "solution_schema.json", "solution_json_schema.json",
                 *PUBLIC_SAMPLE_PATHS):
        if (folder / name).is_file():
            files.append(folder / name)
    direct = folder / "feasibility_check.py"
    if direct.is_file():
        files.extend(checker_files(direct))
    files.extend(_public_dependencies(folder, files))
    nested = folder / "checker"
    if nested.exists():
        files.extend(checker_files(nested / "feasibility_check.py"))
    return sorted(set(files))


def packet_state(folder: Path) -> tuple[str, dict]:
    """Persist only content identity. Within one dispatch also detect write-and-revert changes."""
    paths = {str(p.relative_to(folder)): p for p in _packet_files(folder)}
    stamps = {}
    for name, path in paths.items():
        st = path.stat(follow_symlinks=False)
        stamps[name] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return digest({name: file_digest(p) for name, p in paths.items()}), stamps


def packet_digest(folder: Path) -> str:
    return packet_state(folder)[0]


@contextmanager
def install_evidence(staged: Path, dest: Path, include_ood: bool):
    """Restore previous replay files on any failure before the ledger commits."""
    with ExitStack() as rollback:
        names = ["results.json"]
        if include_ood:
            names.append("ood_results.json")
        for name in names:
            fresh, current = staged / name, dest / name
            if not fresh.is_file() or fresh.is_symlink() or current.is_symlink():
                raise ValueError("Expected regular replay evidence")
            if current.exists():
                if not current.is_file():
                    raise ValueError("Invalid prior evidence")
                prior = staged / f"previous-{uuid4().hex}"
                current.rename(prior)
                rollback.callback(prior.rename, current)
            fresh.rename(current)
            rollback.callback(current.rename, fresh)
        yield
        rollback.pop_all()


@contextmanager
def install_checked(proposal: Path, winner: Path):
    """Swap a workflow-produced directory and undo the swap on a checkpoint exception.

    The single round writer must stage on the winner filesystem. Preserve previous
    versions outside the winner tree, including if a process dies during a rename.
    """
    if proposal.is_symlink() or not proposal.is_dir() or winner.is_symlink():
        raise ValueError("Expected regular winner directories")
    winner.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    if winner.exists():
        if not winner.is_dir():
            raise ValueError("Expected a winner directory")
        backups = winner.parent.parent / f".{winner.parent.name}-round-backups"
        if backups.is_symlink():
            raise ValueError("Unexpected backup link")
        backups.mkdir(exist_ok=True)
        previous = backups / f"{winner.name}-{uuid4().hex}"
        winner.rename(previous)
    try:
        proposal.rename(winner)
        try:
            yield
        except BaseException:
            winner.rename(proposal)
            raise
    except BaseException:
        if previous is not None:
            previous.rename(winner)
        raise


def snapshot_packet(folder: Path, target: Path, original: tuple[str, dict]) -> tuple[str, dict]:
    """Copy only the validated public allowlist, with no links back to the mutable packet."""
    for name in original[1]:
        src, dst = folder / name, target / name
        if src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Public packet changed during staging")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst.chmod(0o444)
    staged = packet_state(target)
    if staged[0] != original[0] or packet_state(folder) != original:
        raise ValueError("Public packet changed during staging")
    return staged


def atomic_json(path: Path, data: dict | list) -> str:
    """Publish the exact serialized bytes and return their digest for later installation checks."""
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    checksum = hashlib.sha256(payload).hexdigest()
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return checksum


def _attempt_index(directory: Path) -> dict:
    """The inventory lives outside the charge directory so losing one cannot erase both."""
    path = directory.with_suffix(".index.json")
    if path.is_symlink() or directory.is_symlink():
        raise ValueError("Unexpected accounting link")
    saved = json.loads(path.read_text())
    entries = saved["entries"]
    if not isinstance(entries, dict) or not entries or saved["checksum"] != digest(entries):
        raise ValueError("Invalid attempt inventory")
    return entries


def _save_index(directory: Path, entries: dict) -> None:
    atomic_json(directory.with_suffix(".index.json"), {"entries": entries, "checksum": digest(entries)})


def begin_attempt(directory: Path) -> Path:
    """Reserve a unique charge before dispatch. A hard interruption leaves an unknown duration."""
    try:
        entries = _attempt_index(directory)
    except FileNotFoundError:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("Missing attempt inventory") from None
        entries = {}
    directory.parent.mkdir(parents=True, exist_ok=True)
    attempt_id = uuid4().hex
    path = directory / f"{attempt_id}.json"
    entries[attempt_id] = None
    _save_index(directory, entries)
    directory.mkdir(exist_ok=True)
    atomic_json(path, {"state": "started", "attempt_id": attempt_id})
    return path


def finish_attempt(path: Path, state: str, elapsed: float) -> None:
    entries = _attempt_index(path.parent)
    entry = {"state": state, "worker_s": elapsed, "attempt_id": path.stem}
    atomic_json(path, entry)
    entries[path.stem] = digest(entry)
    _save_index(path.parent, entries)


def _read_charge(path: Path, entries: dict) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing attempt record")
    entry = json.loads(path.read_text())
    duration = entry["worker_s"]
    if (entry["attempt_id"] != path.stem or digest(entry) != entries[path.stem]
            or entry["state"] not in ("complete", "failed", "interrupted")
            or type(duration) not in (float, int) or not math.isfinite(duration) or duration < 0):
        raise ValueError("Invalid attempt record")
    return entry


def contradicts_completion(directory: Path, attempt_id: str) -> bool:
    """A verified failure invalidates a cache hit. Missing charges still block adaptation."""
    if (not isinstance(attempt_id, str) or len(attempt_id) != 32
            or any(c not in "0123456789abcdef" for c in attempt_id)):
        return True
    try:
        entry = _read_charge(directory / f"{attempt_id}.json", _attempt_index(directory))
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return False
    return entry["state"] != "complete"


def attempt_totals(directory: Path, required: str | None = None) -> dict:
    seconds, unknown, known = 0.0, 0, 0
    try:
        entries = _attempt_index(directory)
        paths = {path.stem: path for path in directory.iterdir() if path.suffix == ".json"}
    except (OSError, KeyError, TypeError, ValueError):
        return {"campaign_worker_s": None, "unresolved_attempts": 1}
    ids = set(paths) | set(entries)
    if required:
        ids.add(required)
    for attempt_id in ids:
        try:
            entry = _read_charge(paths[attempt_id], entries)
            seconds += entry["worker_s"]
            known += 1
            if required == attempt_id and entry["state"] != "complete":
                unknown += 1
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            unknown += 1
    return {"campaign_worker_s": round(seconds, 6) if known else None, "unresolved_attempts": unknown}


def read_completed(path: Path, identity: str, artifacts: str | None) -> dict | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        saved = json.loads(path.read_text())
        row = saved["row"]
        if (saved["identity"] == identity and saved["artifacts"] == artifacts
                and saved["checksum"] == digest([identity, artifacts, row])
                and row["status"] in COMPLETE and not row.get("error") and row.get("ood_feasible") is not False):
            return row
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def checkpoint(path: Path, identity: str, artifacts: str | None, row: dict) -> None:
    if row["status"] in COMPLETE and not row.get("error") and row.get("ood_feasible") is not False:
        atomic_json(path, dict(identity=identity, artifacts=artifacts, row=row,
                               checksum=digest([identity, artifacts, row])))
