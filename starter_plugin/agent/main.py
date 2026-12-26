"""FrontierOR starter adapter for the v2 engine. Install forlab alongside the starter.

Use entry = "agent:find_algorithm" and backend = "codex" or "failover". The
engine owns synthesis, the dev/held-out split, search and final evaluation.
Only the audited winner is handed to the starter's save hook.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from forlab.agent import loop
from forlab.agent.synthesis import SynthesisError
from forlab.pack import SLUG_RE


def _excluded(path: Path) -> bool:
    name = path.name.lower()
    return (path.is_symlink() or name in {"gurobi_code.py", "solution_logger.py", "__pycache__"}
            or any(part.lower().startswith("gurobi_solution") for part in path.parts))


def _public_packet(problem, root: Path) -> int:
    """Stage a fresh public packet without exposing the original task directory."""
    folder = root / "instances"
    folder.mkdir(parents=True)
    meta = {key: getattr(problem, key, "") for key in (
        "objective", "description", "instance_schema", "solution_schema", "solution_json_schema")}
    (root / "problem.json").write_text(json.dumps(meta))
    index = []
    for inst in problem.instances:
        # Starter instances are public by definition. Also support explicitly marked local packets.
        if not getattr(inst, "public", getattr(inst, "is_public", True)):
            continue
        src = Path(inst.path)
        if _excluded(src):
            continue
        name = getattr(inst, "name", src.stem)
        target = folder / src.name
        if target.exists() or src.name == "index.json" or name != Path(name).name or name in {"", ".."}:
            raise ValueError(f"invalid public instance name {name!r}")
        shutil.copyfile(src, target)
        index.append({"name": name, "file": src.name, "time_limit_s": int(getattr(inst, "time_limit_s", None) or 60)})
    if not index:
        raise ValueError("the starter provided no public instances")
    (folder / "index.json").write_text(json.dumps(index))

    if problem.checker is not None:
        src = Path(problem.checker)
        if _excluded(src):
            raise ValueError("expected a published checker")
        directory = src if src.is_dir() else src.parent
        checker = root / "checker"
        checker.mkdir()
        # A starter checker archive can contain local models and other non-Python assets.
        # A standalone checker beside a benchmark packet shares its folder with private files.
        if src.is_dir() or directory.name == "checker":
            shutil.copytree(directory, checker, dirs_exist_ok=True,
                            ignore=lambda base, names: [n for n in names if _excluded(Path(base) / n)])
        else:
            for file in directory.glob("*.py"):
                if file.is_file() and not _excluded(file):
                    shutil.copyfile(file, checker / file.name)
        if src.is_file() and src.name != "feasibility_check.py":
            shutil.copyfile(src, checker / "feasibility_check.py")
        if not (checker / "feasibility_check.py").is_file():
            raise ValueError("missing published feasibility_check.py")
    return min(row["time_limit_s"] for row in index)


def _config(settings: dict, tasks: Path, runs: Path, limit: int) -> loop.AgentConfig:
    cfg = loop.AgentConfig(tasks_dir=tasks, runs_root=runs / "agent", out_root=runs / "winners",
                           backend=settings.get("backend", "failover"), evolutionary=settings.get("evolutionary", True),
                           time_limit=int(settings.get("time_limit", limit)),
                           agent_timeout_s=int(settings.get("agent_timeout_s", settings.get("timeout_s", 2400))))
    for key in ("jobs", "held_out", "held_out_size", "quick_limit", "max_budget_usd", "min_mem_mb", "split_seed",
                "iterations", "population_size", "formulation"):
        if key in settings:
            setattr(cfg, key, settings[key])
    if "paradigms" in settings:
        cfg.paradigms = tuple(settings["paradigms"])
    if "iterations" not in settings and "max_attempts" in settings:
        # Legacy max_attempts counts solver calls. A generation can issue multiple calls.
        attempts = int(settings["max_attempts"])
        if attempts < 1 or cfg.population_size < 1:
            raise ValueError("max_attempts and population_size must be positive")
        if cfg.evolutionary:
            cfg.population_size = min(cfg.population_size, attempts)
        cfg.iterations = attempts // cfg.population_size if cfg.evolutionary else attempts
    model = settings.get("model", "")
    if cfg.backend == "claude" or model.startswith("claude-"):
        cfg.model = model or cfg.model
        cfg.effort = settings.get("effort", cfg.effort)
    else:
        cfg.codex_model = model.removeprefix("openai/") or cfg.codex_model
        cfg.codex_effort = settings.get("effort", cfg.codex_effort)
    cfg.codex_model = settings.get("codex_model", cfg.codex_model)
    cfg.codex_effort = settings.get("codex_effort", cfg.codex_effort)
    cfg.model = settings.get("claude_model", cfg.model)
    cfg.effort = settings.get("claude_effort", cfg.effort)
    return cfg


def find_algorithm(problem, tools, settings: dict) -> None:
    if not SLUG_RE.fullmatch(problem.slug):
        raise ValueError(f"unsafe problem slug {problem.slug!r}")
    with tempfile.TemporaryDirectory(prefix="forlab-starter-") as temp:
        tasks = Path(temp)
        limit = _public_packet(problem, tasks / problem.slug)
        cfg = _config(settings, tasks, Path(tools.runs_dir), limit)
        tools.log(f"Running v2 search with {cfg.backend}")
        try:
            result = loop.run_agent(problem.slug, cfg, backend=cfg.build_backend(problem.slug))
        except SynthesisError as exc:
            tools.log(f"Synthesis failed. Leaving the previous algorithm in place. {exc}")
            return

    best = result.get("best")
    if not best:
        tools.log(f"No algorithm produced ({result.get('stopped') or 'no candidate'})")
        return
    winner = Path(best["path"])
    saved = tools.save((winner / "solve.py").read_text(), add_data_loader=False)
    if saved:
        # Some audited solvers use sibling modules. Keep private provenance in runs/.
        shutil.copytree(winner, Path(saved).parent, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("solve.py", "provenance.json"))
    tools.log(best.get("summary", "Saved v2 winner"))
