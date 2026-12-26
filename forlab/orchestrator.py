"""Run independent problem pipelines in parallel and report their local results."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from forlab import paths
from forlab.api import redact
from forlab.evaluate import CpuSlots, evaluate_problem, summarize
from forlab.problems import Instance, Problem, load_problem
from forlab.scoring import normalize_direction

Solver = Callable[[Path, Path], dict | float | None]


def _downloaded_problem(folder: Path) -> Problem:
    """Read the starter kit layout written by api.pull_round. All instances are public."""
    meta = json.loads((folder / "problem.json").read_text())
    index = json.loads((folder / "instances" / "index.json").read_text())
    if meta["slug"] != folder.name or not index:
        raise ValueError("Problem slug mismatch or no public instances")
    instances = []
    for item in index:
        if Path(item["file"]).name != item["file"] or Path(item["name"]).name != item["name"]:
            raise ValueError("Invalid instance path")
        instances.append(Instance(item["name"], folder / "instances" / item["file"]))
    limits = {int(item["time_limit_s"]) for item in index}
    if len(limits) != 1 or min(limits) <= 0:
        raise ValueError("Expected one positive time limit for this problem")
    return Problem(folder.name, folder / "checker", normalize_direction(meta["objective"]), limits.pop(), instances)


def _evaluate(folder: Path, output: Path, algo_root: Path | None, time_limit: int | None, slots: CpuSlots) -> dict:
    slug = folder.name
    algo = (algo_root or paths.ALGORITHMS) / slug
    public = None
    if (folder / "problem.json").is_file():
        problem = _downloaded_problem(folder)
        public = [inst.name for inst in problem.instances]
    elif (folder / "solve.py").is_file() and not (folder / "instance").is_dir():
        # A pack-style round of algorithms can also be evaluated against the local benchmarks.
        problem = load_problem(slug)
        if algo_root is None:
            algo = folder
    else:
        problem = load_problem(slug, tasks_dir=folder.parent)
    if not problem.instances:
        raise ValueError("No instances found")
    if not problem.checker.is_file():
        raise ValueError("No published feasibility checker")
    if not (algo / "solve.py").is_file():
        raise FileNotFoundError(f"Missing {algo / 'solve.py'}")
    results = evaluate_problem(algo, problem, time_limit=time_limit, public=public, jobs=1, slots=slots)
    rows = [r.to_dict() for r in results]
    for row in rows:
        row["message"] = redact(row["message"])
        row["violations"] = [redact(v) for v in row["violations"]]
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    stats = summarize(results)["problems"][slug]
    return {"status": "ok" if stats["all_feasible"] else "failed", "score": stats["mean_score"]}


def run_round(
    round_dir: Path | str,
    out_dir: Path | str,
    workers: int = 3,
    solver_fn: Solver | None = None,
    *,
    algo_root: Path | str | None = None,
    time_limit: int | None = None,
) -> dict:
    """Run each problem directory once and return the contents of round_summary.json.

    By default evaluate algorithms/<slug>/solve.py against downloaded or benchmark
    problems. A custom solver_fn(problem_dir, problem_out_dir) can run an agent
    instead. Return a score, None (unscored), or a dict with optional status
    ("ok" on success), score and error. Exceptions affect only that problem.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    if time_limit is not None and time_limit < 1:
        raise ValueError("time limit must be positive")
    start = time.monotonic()
    root, output = Path(round_dir).resolve(), Path(out_dir).resolve()
    if root == output:
        raise ValueError("Use a separate output directory")
    folders = sorted(
        p
        for p in root.iterdir()
        if p.is_dir()
        and not p.is_symlink()
        and not p.name.startswith(".")
        and p.name != "__pycache__"
        and p != output
        and p not in output.parents
    )
    output.mkdir(parents=True, exist_ok=True)
    if solver_fn is None:
        solver_fn = partial(
            _evaluate,
            algo_root=Path(algo_root) if algo_root is not None else None,
            time_limit=time_limit,
            slots=CpuSlots(workers),
        )

    def one(folder: Path) -> dict:
        t0 = time.monotonic()
        try:
            dest = output / folder.name
            dest.mkdir(exist_ok=True)
            result = solver_fn(folder, dest)
            if not isinstance(result, dict):
                result = {"score": result}
            score = result.get("score")
            if score is not None and (type(score) not in (float, int) or not math.isfinite(score)):
                raise ValueError("Invalid problem score")
            status = result.get("status", "error" if result.get("error") else "ok")
            row = {"status": redact(str(status)), "score": score}
            if result.get("error"):
                row["error"] = redact(str(result["error"]))
        except (Exception, SystemExit) as exc:
            row = {"status": "error", "score": None, "error": redact(f"{type(exc).__name__}: {exc}")}
        row["runtime_s"] = round(time.monotonic() - t0, 6)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        problems = {p.name: row for p, row in zip(folders, pool.map(one, folders))}
    passed = sum(row["status"] == "ok" for row in problems.values())
    summary = {
        "workers": workers,
        "wall_s": round(time.monotonic() - start, 6),
        "num_problems": len(problems),
        "passed_problems": passed,
        "failed_problems": len(problems) - passed,
        "problems": problems,
    }
    (output / "round_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
