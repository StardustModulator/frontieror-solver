"""Benchmark and live round packets on disk, including starter-kit downloads."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from forlab import paths
from forlab.scoring import normalize_direction


@dataclass(frozen=True)
class Instance:
    name: str  # e.g. tiny_instance, large_instance_3, or a generated name
    path: Path
    reference: float | None = None
    reference_status: str | None = None  # optimal / incumbent / baseline / None
    is_public: bool = False
    time_limit_s: int | None = None

    @property
    def public(self) -> bool:
        return self.is_public or self.name == "tiny_instance"


@dataclass
class Problem:
    slug: str
    root: Path
    direction: str
    time_limit_s: int = 60
    instances: list[Instance] = field(default_factory=list)
    formulation_type: str | None = None

    @property
    def checker(self) -> Path:
        direct = self.root / "feasibility_check.py"
        nested = self.root / "checker" / direct.name
        return nested if not direct.is_file() and nested.is_file() else direct

    def text(self, name: str) -> str:
        p = self.root / name
        if p.is_file():
            return p.read_text()
        # The starter kit stores the statement and schemas inline in problem.json.
        key = "description" if name == "problem_description.txt" else p.stem
        value = _read_json(self.root / "problem.json").get(key) or ""
        return value if isinstance(value, str) else json.dumps(value)

    def instance(self, name: str) -> Instance:
        for inst in self.instances:
            if inst.name == name or inst.path.stem == name:
                return inst
        raise KeyError(f"{self.slug}: no instance {name!r}; have {[i.name for i in self.instances]}")


def _solution_name(instance_name: str) -> str:
    m = re.fullmatch(r"large_instance_(\d+)", instance_name)
    if m:
        return f"large_solution_{m.group(1)}"
    if instance_name == "tiny_instance":
        return "tiny_solution"
    return instance_name.replace("instance", "solution")


def _csv_key(instance_name: str) -> str:
    m = re.fullmatch(r"large_instance_(\d+)", instance_name)
    return f"large_{m.group(1)}" if m else ("tiny" if instance_name == "tiny_instance" else instance_name)


@cache
def _meta() -> dict[str, dict]:
    p = paths.METADATA / "paper_meta_info.json"
    if not p.exists():
        return {}
    return {m["paper_id"]: m for m in json.loads(p.read_text())}


@cache
def _csv_refs() -> dict[tuple[str, str], tuple[float, str]]:
    p = paths.METADATA / "gurobi_references.csv"
    out: dict[tuple[str, str], tuple[float, str]] = {}
    if not p.exists():
        return out
    with p.open() as f:
        for row in csv.DictReader(f):
            try:
                out[(row["task_id"], row["instance"])] = (float(row["objective_value"]), row["status"])
            except (ValueError, KeyError):
                continue
    return out


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _instance_files(root: Path) -> list[Path]:
    files = [p for folder in ("instance", "instances") for p in (root / folder).glob("*.json")
             if p.name not in {"index.json", "refs.json"}]
    files.extend(root.glob("*_instance*.json"))
    return sorted(files, key=_instance_sort_key)


def _benchmark(root: Path) -> bool:
    # A live round can reuse a paper slug with different instances and objectives.
    return root.parent in (paths.TASKS, paths.FETCHED)


def _direction(meta: dict) -> str | None:
    for key in ("direction", "objective", "optimization_direction", "objective_sense"):
        if key in meta:
            try:
                return normalize_direction(meta[key])
            except ValueError:
                continue
    return None


def direction_of(slug: str, root: Path | None = None) -> str:
    root = root or paths.TASKS / slug
    packet = _read_json(root / "problem.json")
    for meta in (packet, _read_json(root / "metadata.json"), _read_json(root / "paper_meta_info.json"),
                 _meta().get(slug, {}) if _benchmark(root) else {}):
        if isinstance(meta, list):
            meta = next((row for row in meta if row.get("paper_id") == slug), {})
        if direction := _direction(meta):
            return direction

    statement = root / "problem_description.txt"
    description = statement.read_text() if statement.is_file() else packet.get("description") or ""
    # Prefer an explicit optimization verb over bounds such as "maximum capacity".
    match = re.search(r"\b(min|max)imi[sz](?:e[ds]?|ing|ation)\b", description, re.I)
    if not match:
        match = re.search(r"\b(?:objective|direction)\s*[:=]\s*(min|max)\b", description, re.I)
    if not match:
        match = re.search(r"\b(?:find|achieve|seek|obtain)\s+(?:(?:the|a)\s+)?(min|max)imum\b", description, re.I)
    if match:
        return match[1].lower()
    for path in _instance_files(root):
        try:
            data = _read_json(path)
        except ValueError:
            continue
        if isinstance(data, dict) and (direction := _direction(data)):
            return direction
    return "min"


def load_problem(slug: str, tasks_dir: Path | None = None) -> Problem:
    root = (tasks_dir or paths.TASKS) / slug
    if not root.exists() and tasks_dir is None:
        root = paths.FETCHED / slug
    if not root.exists():
        raise FileNotFoundError(f"no task folder {root}; run `forlab fetch {slug}`")
    packet = _read_json(root / "problem.json")
    formulation_type = packet.get("formulation_type") if isinstance(packet, dict) else None
    if isinstance(formulation_type, str):
        formulation_type = formulation_type.strip() or None
    else:
        formulation_type = None
    problem = Problem(slug=slug, root=root, direction=direction_of(slug, root), formulation_type=formulation_type)
    refs = _csv_refs() if _benchmark(root) else {}
    # Starter-kit index entries are public examples. Other files may be local private stand-ins.
    raw_index = _read_json(root / "instances" / "index.json")
    index = {row["file"]: row for row in raw_index} if isinstance(raw_index, list) else {}
    inst_limits: list[int] = []
    insts = []
    for p in _instance_files(root):
        row = index.get(p.name, {}) if p.parent.name == "instances" else {}
        name = row.get("name", p.stem)
        public = name == "tiny_instance" or row.get("is_public", bool(row))
        raw_limit = row.get("time_limit_s")
        inst_limit = int(raw_limit) if raw_limit is not None and int(raw_limit) > 0 else None
        if inst_limit is not None:
            inst_limits.append(inst_limit)
        ref, status = None, None
        sol = root / "gurobi_solution" / f"{_solution_name(name)}.json"
        if sol.exists():
            try:
                value = float(json.loads(sol.read_text())["objective_value"])
                ref = value if math.isfinite(value) else None
            except (ValueError, TypeError, KeyError, OverflowError):
                ref = None
        csv_ref = refs.get((slug, _csv_key(name)))
        if csv_ref:
            status = csv_ref[1]
            if ref is None:
                ref = csv_ref[0]
        insts.append(Instance(name=name, path=p, reference=ref, reference_status=status, is_public=public,
                              time_limit_s=inst_limit))
    if inst_limits:
        problem.time_limit_s = max(inst_limits)
    problem.instances = insts
    return problem


def _instance_sort_key(p: Path):
    m = re.search(r"(\d+)$", p.stem)
    return (0 if p.stem.startswith("tiny") else 1, int(m.group(1)) if m else 0, p.stem)


def available_slugs(tasks_dir: Path | None = None) -> list[str]:
    dirs = [tasks_dir] if tasks_dir else [paths.TASKS, paths.FETCHED]
    return sorted({p.name for d in dirs if d.exists() for p in d.iterdir()
                   if p.is_dir() and ((p / "problem.json").is_file() or (p / "feasibility_check.py").is_file()
                                      or _instance_files(p))})


def generated_instances(slug: str, gen_dir: Path | None = None) -> list[Instance]:
    """Held-out instances made by forlab.generators (data/generated/<slug>/*.json, optional refs.json)."""
    d = (gen_dir or paths.GENERATED) / slug
    if not d.exists():
        return []
    refs = {}
    if (d / "refs.json").exists():
        refs = json.loads((d / "refs.json").read_text())
    out = []
    for p in sorted(d.glob("*.json")):
        if p.name == "refs.json":
            continue
        r = refs.get(p.stem)
        out.append(Instance(name=f"gen:{p.stem}", path=p, reference=r, reference_status="baseline" if r is not None else None))
    return out
