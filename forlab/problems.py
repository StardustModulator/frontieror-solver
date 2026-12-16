"""Benchmark problems on disk: instances, references, direction, checker."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from forlab import paths


@dataclass(frozen=True)
class Instance:
    name: str  # e.g. tiny_instance, large_instance_3, or a generated name
    path: Path
    reference: float | None = None
    reference_status: str | None = None  # optimal / incumbent / baseline / None


@dataclass
class Problem:
    slug: str
    root: Path
    direction: str
    time_limit_s: int = 60
    instances: list[Instance] = field(default_factory=list)

    @property
    def checker(self) -> Path:
        return self.root / "feasibility_check.py"

    def text(self, name: str) -> str:
        p = self.root / name
        return p.read_text() if p.exists() else ""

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


def direction_of(slug: str, root: Path | None = None) -> str:
    meta = _meta().get(slug)
    if meta and meta.get("direction"):
        return "min" if str(meta["direction"]).lower().startswith("min") else "max"
    # Fall back to the instance's own "objective" field.
    root = root or paths.TASKS / slug
    for p in sorted((root / "instance").glob("*.json")):
        try:
            obj = str(json.loads(p.read_text()).get("objective", "")).lower()
        except Exception:
            continue
        if obj.startswith("max"):
            return "max"
        if obj.startswith("min"):
            return "min"
    raise ValueError(f"cannot determine direction for {slug}")


def load_problem(slug: str, tasks_dir: Path | None = None) -> Problem:
    root = (tasks_dir or paths.TASKS) / slug
    if not root.exists() and tasks_dir is None:
        root = paths.FETCHED / slug
    if not root.exists():
        raise FileNotFoundError(f"no task folder {root}; run `forlab fetch {slug}`")
    problem = Problem(slug=slug, root=root, direction=direction_of(slug, root))
    refs = _csv_refs()
    insts = []
    for p in sorted((root / "instance").glob("*.json"), key=_instance_sort_key):
        name = p.stem
        ref, status = None, None
        sol = root / "gurobi_solution" / f"{_solution_name(name)}.json"
        if sol.exists():
            try:
                ref = float(json.loads(sol.read_text())["objective_value"])
            except Exception:
                ref = None
        csv_ref = refs.get((slug, _csv_key(name)))
        if csv_ref:
            status = csv_ref[1]
            if ref is None:
                ref = csv_ref[0]
        insts.append(Instance(name=name, path=p, reference=ref, reference_status=status))
    problem.instances = insts
    return problem


def _instance_sort_key(p: Path):
    m = re.search(r"(\d+)$", p.stem)
    return (0 if p.stem.startswith("tiny") else 1, int(m.group(1)) if m else 0, p.stem)


def available_slugs(tasks_dir: Path | None = None) -> list[str]:
    dirs = [tasks_dir] if tasks_dir else [paths.TASKS, paths.FETCHED]
    return sorted({p.name for d in dirs if d.exists() for p in d.iterdir() if (p / "feasibility_check.py").exists()})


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
        out.append(Instance(name=f"gen:{p.stem}", path=p, reference=r, reference_status="baseline" if r else None))
    return out
