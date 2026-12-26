"""Run independent problem pipelines in parallel and report their local results."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from forlab import paths
from forlab.agent import loop, synthesis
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
    limits: list[int] = []
    for item in index:
        if Path(item["file"]).name != item["file"] or Path(item["name"]).name != item["name"]:
            raise ValueError("Invalid instance path")
        inst_limit = int(item["time_limit_s"])
        if inst_limit <= 0:
            raise ValueError("Expected positive time_limit_s for every instance")
        limits.append(inst_limit)
        instances.append(
            Instance(item["name"], folder / "instances" / item["file"], is_public=True, time_limit_s=inst_limit)
        )
    formulation = meta.get("formulation_type")
    if isinstance(formulation, str):
        formulation = formulation.strip() or None
    else:
        formulation = None
    return Problem(
        folder.name, folder, normalize_direction(meta["objective"]), max(limits), instances,
        formulation_type=formulation,
    )


def _evaluate(
    folder: Path, output: Path, algo_root: Path | None, time_limit: int | None, slots: CpuSlots,
    agent_config: loop.AgentConfig | None, include_ood: bool = False,
) -> dict:
    slug = folder.name
    algo = (algo_root or paths.ALGORITHMS) / slug
    if (folder / "problem.json").is_file():
        problem = _downloaded_problem(folder)
    elif agent_config is None and (folder / "solve.py").is_file() and not (folder / "instance").is_dir():
        # A pack-style round of algorithms can also be evaluated against the local benchmarks.
        problem = load_problem(slug)
        if algo_root is None:
            algo = folder
    else:
        problem = load_problem(slug, tasks_dir=folder.parent)
    if not problem.instances:
        raise ValueError("No instances found")
    checker = problem.checker
    agent_held_out_score = None
    agent_ood_ok = None
    kept_incumbent = False
    if agent_config is not None:
        cfg = replace(
            agent_config,
            time_limit=time_limit if time_limit is not None else agent_config.time_limit,
        )
        result = loop.run_agent(slug, cfg)
        if not result.get("best"):
            blocked = result.get("blocked_candidate") or {}
            failed_gates = blocked.get("failed_gates") or (result.get("promotion_gates") or {}).get("failed_gates") or []
            incumbent = (cfg.out_root or paths.ALGORITHMS) / slug / "solve.py"
            if not incumbent.is_file() and algo_root:
                incumbent = algo_root / slug / "solve.py"
            if "incumbent_improvement" in failed_gates and incumbent.is_file():
                algo = incumbent.parent
                kept_incumbent = True
            else:
                raise ValueError(f"Agent produced no algorithm ({result.get('stopped') or 'no candidate'})")
        else:
            kept_incumbent = False
            algo = Path(result["best"]["path"])
        gates = (result.get("promotion_gates") or {}).get("gates", {})
        if result.get("best"):
            agent_held_out_score = result["best"].get("held_out_score")
        elif kept_incumbent:
            comparison = gates.get("incumbent_improvement", {})
            if comparison.get("paired"):
                agent_held_out_score = comparison["incumbent_score"]
                score_source = "paired_incumbent"
            else:
                agent_held_out_score, _ = loop._load_incumbent_metrics(algo.parent, slug)
                score_source = "incumbent_provenance"
        if "ood_zero_tolerance" in gates:
            agent_ood_ok = bool(gates["ood_zero_tolerance"]["passed"])
        if not checker.is_file() and result.get("workdir"):
            # Reuse the checker tested by this agent, including any synthesized decision model.
            checker = Path(result["workdir"]) / "self_checker.py"
    if not (algo / "solve.py").is_file():
        raise FileNotFoundError(f"Missing {algo / 'solve.py'}")
    if not checker.is_file():
        checker = synthesis.synthesize_self_checker(problem, output)
    results = evaluate_problem(algo, problem, time_limit=time_limit, jobs=1, slots=slots, checker=checker)
    rows = [r.to_dict() for r in results]
    for row in rows:
        row["message"] = redact(row["message"])
        row["violations"] = [redact(v) for v in row["violations"]]
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    stats = summarize(results)["problems"][slug]
    ood_feasible = agent_ood_ok
    if include_ood and stats["all_feasible"]:
        try:
            suite = synthesis.synthesize_ood_suite(problem, output / "ood_suite", backend=None, seed=42)
            if suite.held_out:
                ood_res = evaluate_problem(
                    algo, problem, suite.held_out, time_limit=time_limit, jobs=1, slots=slots,
                    skip_after_public_failure=False, checker=checker,
                )
                ood_rows = [r.to_dict() for r in ood_res]
                for row in ood_rows:
                    row["message"] = redact(row["message"])
                    row["violations"] = [redact(v) for v in row["violations"]]
                (output / "ood_results.json").write_text(json.dumps(ood_rows, indent=2) + "\n")
                ood_feasible = all(r.status == "feasible" for r in ood_res)
        except Exception as exc:
            ood_feasible = False
            (output / "ood_error.txt").write_text(redact(str(exc)) + "\n")
    ok = stats["all_feasible"] and (ood_feasible is not False)
    if kept_incumbent and ok:
        status = "kept_incumbent"
    else:
        status = "ok" if ok else "failed"
    out = {"status": status, "score": stats["mean_score"]}
    if ood_feasible is not None:
        out["ood_feasible"] = ood_feasible
    if agent_held_out_score is not None:
        out["held_out_score"] = agent_held_out_score
        if kept_incumbent:
            out["held_out_score_source"] = score_source
    return out


def run_round(
    round_dir: Path | str,
    out_dir: Path | str,
    workers: int = 3,
    solver_fn: Solver | None = None,
    *,
    algo_root: Path | str | None = None,
    time_limit: int | None = None,
    solve: bool = False,
    agent_config: loop.AgentConfig | None = None,
    backend: str | None = None,
    evolutionary: bool | None = None,
    iterations: int | None = None,
    codex_model: str | None = None,
    codex_effort: str | None = None,
    population_size: int | None = None,
    held_out: int | None = None,
    agent_timeout_s: int | None = None,
    include_ood: bool = False,
    out_root: Path | str | None = None,
) -> dict:
    """Run each problem directory once and return the contents of round_summary.json.

    By default evaluate algorithms/<slug>/solve.py against downloaded or benchmark
    problems. With solve=True, each worker runs an agent on the round packet
    and evaluates its winner. The round supplies the task root and time limits.
    Generated solvers default to out_dir/algorithms. A custom solver_fn(problem_dir,
    problem_out_dir) may return a score, None (unscored), or a dict with optional status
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
    cfg = None
    destinations = [output]
    if solve:
        if solver_fn is not None:
            raise ValueError("solve and a custom solver_fn cannot be used together")
        base = agent_config or loop.AgentConfig(jobs=1)
        cfg = replace(
            base,
            tasks_dir=root,
            backend=backend if backend is not None else base.backend,
            evolutionary=evolutionary if evolutionary is not None else base.evolutionary,
            iterations=iterations if iterations is not None else base.iterations,
            codex_model=codex_model if codex_model is not None else base.codex_model,
            codex_effort=codex_effort if codex_effort is not None else base.codex_effort,
            population_size=population_size if population_size is not None else base.population_size,
            held_out=held_out if held_out is not None else base.held_out,
            agent_timeout_s=agent_timeout_s if agent_timeout_s is not None else base.agent_timeout_s,
            out_root=Path(out_root or base.out_root or output / "algorithms").resolve(),
            runs_root=base.runs_root or output / "agent",
        )
        if cfg.iterations < 1:
            raise ValueError("iterations must be positive")
        if cfg.out_root == root:
            raise ValueError("Use a separate algorithm output directory")
        destinations.extend([cfg.out_root, cfg.runs_root.resolve()])
    folders = sorted(
        p
        for p in root.iterdir()
        if p.is_dir()
        and not p.is_symlink()
        and not p.name.startswith(".")
        and p.name != "__pycache__"
        and not any(dest.is_relative_to(p) for dest in destinations)
    )
    output.mkdir(parents=True, exist_ok=True)
    if solver_fn is None:
        solver_fn = partial(
            _evaluate,
            algo_root=Path(algo_root) if algo_root is not None else None,
            time_limit=time_limit,
            slots=CpuSlots(workers),
            agent_config=cfg,
            include_ood=include_ood,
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
            if "ood_feasible" in result:
                row["ood_feasible"] = result["ood_feasible"]
            if "held_out_score" in result:
                row["held_out_score"] = result["held_out_score"]
            if "held_out_score_source" in result:
                row["held_out_score_source"] = result["held_out_score_source"]
            if result.get("error"):
                row["error"] = redact(str(result["error"]))
        except (Exception, SystemExit) as exc:
            row = {"status": "error", "score": None, "error": redact(f"{type(exc).__name__}: {exc}")}
        row["runtime_s"] = round(time.monotonic() - t0, 6)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        problems = {p.name: row for p, row in zip(folders, pool.map(one, folders))}
    passed = sum(row["status"] in ("ok", "kept_incumbent") for row in problems.values())
    summary = {
        "workers": workers,
        "wall_s": round(time.monotonic() - start, 6),
        "num_problems": len(problems),
        "passed_problems": passed,
        "failed_problems": len(problems) - passed,
        "problems": problems,
    }
    if cfg is not None:
        summary["out_root"] = str(cfg.out_root)
    (output / "round_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
