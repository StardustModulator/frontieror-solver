"""The agent loop: for one problem, Claude Code writes candidate/solve.py, the harness evaluates it, results are fed
back, repeat for N iterations; the best candidate is saved to algorithms/<slug>/ with provenance.json.

Selection key: (all instances feasible, mean score over scored instances, lower mean time share).
Humans never edit algorithms/*: the only writer of those files is save_algorithm() below.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from forlab import paths
from forlab.agent import prompts
from forlab.agent.backends import Backend, make_backend
from forlab.evaluate import DEFAULT_PUBLIC, evaluate_problem
from forlab.problems import Instance, load_problem
from forlab.scoring import mean

MIN_MEM_AVAILABLE_MB = 5000
HERE = Path(__file__).resolve().parent


@dataclass
class AgentConfig:
    backend: str = "claude"
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    iterations: int = 3
    time_limit: int = 60
    eval_instances: list[str] | None = None  # benchmark instance names used for feedback (None = all)
    held_out: int = 2  # generated held-out instances per iteration
    held_out_size: str = "large"
    seed_from: str | None = None  # optional folder with a solve.py the agent may start from
    max_budget_usd: float | None = None
    jobs: int = 2
    agent_timeout_s: int = 2400
    out_root: Path | None = None  # where algorithms/<slug> goes (default repo algorithms/)
    runs_root: Path | None = None
    min_mem_mb: int = MIN_MEM_AVAILABLE_MB
    quick_limit: int = 20


def mem_available_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 1 << 30


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def prepare_workdir(slug: str, cfg: AgentConfig, workdir: Path) -> list[Instance]:
    problem = load_problem(slug)
    (workdir / "problem").mkdir(parents=True, exist_ok=True)
    for name in ("problem_description.txt", "instance_schema.json", "solution_schema.json", "feasibility_check.py"):
        src = problem.root / name
        if src.exists():
            shutil.copyfile(src, workdir / "problem" / name)
    # Helper modules a checker imports (never the Gurobi model or the formulation: those stay private).
    for src in problem.root.glob("*.py"):
        if src.name not in ("gurobi_code.py", "feasibility_check.py", "solution_logger.py"):
            shutil.copyfile(src, workdir / "problem" / src.name)
    (workdir / "instances").mkdir(exist_ok=True)
    public = [i for i in problem.instances if i.name in DEFAULT_PUBLIC]
    for inst in public:
        shutil.copyfile(inst.path, workdir / "instances" / inst.path.name)
    (workdir / "notes").mkdir(exist_ok=True)
    for n in (HERE / "notes").glob("*.md"):
        shutil.copyfile(n, workdir / "notes" / n.name)
    shutil.copyfile(HERE / "quicktest.py", workdir / "quicktest.py")
    (workdir / "SLUG").write_text(slug + "\n")
    (workdir / "candidate").mkdir(exist_ok=True)
    if cfg.seed_from:
        src = Path(cfg.seed_from) / "solve.py"
        if src.exists():
            (workdir / "seed").mkdir(exist_ok=True)
            shutil.copyfile(src, workdir / "seed" / "solve.py")
    return public


def _write_practice_instances(slug: str, cfg: AgentConfig, workdir: Path) -> None:
    """Generated large instances the agent may test on itself (seeds disjoint from the held-out eval seeds)."""
    try:
        from forlab.generators import make
    except Exception:
        return
    d = workdir / "practice"
    if d.exists():
        return
    d.mkdir(exist_ok=True)
    for seed in (900001, 900002):
        try:
            inst = make(slug, seed, cfg.held_out_size)
        except Exception:
            return
        (d / f"practice_s{seed}.json").write_text(json.dumps(inst))


def held_out_instances(slug: str, cfg: AgentConfig, workdir: Path, iteration: int) -> list[Instance]:
    """Fresh generated instances each iteration (different seeds), so the agent cannot overfit them."""
    if cfg.held_out <= 0:
        return []
    try:
        from forlab.generators import make
    except Exception:
        return []
    out = []
    d = workdir / "heldout"
    d.mkdir(exist_ok=True)
    _write_practice_instances(slug, cfg, workdir)
    for k in range(cfg.held_out):
        seed = 1000 * iteration + k
        try:
            inst = make(slug, seed, cfg.held_out_size)
        except Exception:
            return out
        p = d / f"gen_s{seed}.json"
        p.write_text(json.dumps(inst))
        out.append(Instance(name=f"gen:s{seed}", path=p))
    return out


def candidate_key(results) -> tuple:
    all_ok = all(r.status == "feasible" for r in results)
    scored = [r.score for r in results if r.score is not None]
    n_feasible = sum(r.status == "feasible" for r in results)
    return (all_ok, n_feasible, round(mean(scored), 6) if scored else 0.0, -mean(r.time_share for r in results))


def summary_text(results) -> str:
    scored = [r.score for r in results if r.score is not None]
    feas = sum(r.status == "feasible" for r in results)
    return (f"{feas}/{len(results)} feasible, mean score {mean(scored):.4f} over {len(scored)} scored instances, "
            f"mean time share {mean(r.time_share for r in results):.3f}")


def save_algorithm(slug: str, src_dir: Path, out_root: Path, provenance: dict) -> Path:
    """The only code path that writes algorithms/<slug>/."""
    dest = out_root / slug
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src_dir, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    provenance = {**provenance, "solve_py_sha256": sha256_file(dest / "solve.py"),
                  "files": {p.relative_to(dest).as_posix(): sha256_file(p) for p in sorted(dest.rglob("*")) if p.is_file()}}
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    return dest


def run_agent(slug: str, cfg: AgentConfig, backend: Backend | None = None) -> dict:
    mem = mem_available_mb()
    if mem < cfg.min_mem_mb:
        return {"slug": slug, "stopped": "low_memory", "mem_available_mb": mem, "best": None}
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    workdir = (cfg.runs_root or paths.RUNS / "agent") / slug / stamp
    workdir.mkdir(parents=True, exist_ok=True)
    public = prepare_workdir(slug, cfg, workdir)
    problem = load_problem(slug)
    bench_insts = problem.instances if cfg.eval_instances is None else [problem.instance(n) for n in cfg.eval_instances]
    backend = backend or make_backend(cfg.backend, slug, cfg.model, cfg.effort, cfg.agent_timeout_s, cfg.max_budget_usd)

    sizes = ", ".join(f"{i.name} {i.path.stat().st_size // 1024} KB" for i in problem.instances)
    seed_note = ("- `seed/solve.py`: an earlier algorithm from this workflow you may start from and improve\n"
                 if (workdir / "seed" / "solve.py").exists() else "")
    task = prompts.TASK.format(
        slug=slug, sizes=sizes, quick_limit=cfg.quick_limit, seed_note=seed_note, time_limit=cfg.time_limit,
        packages=prompts.PACKAGES, direction=problem.direction, description=problem.text("problem_description.txt"),
        instance_schema=problem.text("instance_schema.json"), solution_schema=problem.text("solution_schema.json"))

    history: list[dict] = []
    best: dict | None = None
    session_id = None
    prompt = task
    stopped = None
    total_cost = 0.0
    for it in range(1, cfg.iterations + 1):
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        (workdir / f"prompt-{it}.md").write_text(prompt)
        t0 = time.time()
        res = backend.run(prompt, workdir, session_id=session_id, log_path=workdir / f"agent-{it}.log")
        agent_s = time.time() - t0
        total_cost += res.cost_usd or 0.0
        entry = {"iteration": it, "prompt_sha256": prompt_hash, "agent_ok": res.ok, "agent_seconds": round(agent_s, 1),
                 "cost_usd": res.cost_usd, "reply": res.text[-2000:], "error": res.error}
        if res.usage_limited:
            entry["stopped"] = stopped = "usage_limit"
            history.append(entry)
            break  # no retry loops
        if res.session_id:
            session_id = res.session_id
        cand = workdir / "candidate" / "solve.py"
        if not cand.exists():
            entry["eval"] = None
            history.append(entry)
            if not res.ok:
                stopped = "backend_error"
                break
            prompt = "There is no candidate/solve.py yet. Write it now, following the task above."
            continue
        snap = workdir / f"iter-{it}"
        shutil.copytree(workdir / "candidate", snap, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        insts = bench_insts + held_out_instances(slug, cfg, workdir, it)
        results = evaluate_problem(snap, problem, insts, time_limit=cfg.time_limit, public=[i.name for i in public],
                                   jobs=cfg.jobs, skip_after_public_failure=False)
        key = candidate_key(results)
        entry["eval"] = [r.to_dict() for r in results]
        entry["summary"] = summary_text(results)
        entry["key"] = key
        entry["solve_py_sha256"] = sha256_file(snap / "solve.py")
        history.append(entry)
        if best is None or key > best["key"]:
            best = {"iteration": it, "key": key, "dir": snap, "summary": entry["summary"], "prompt_sha256": prompt_hash,
                    "eval": entry["eval"]}
        prompt = prompts.FEEDBACK.format(time_limit=cfg.time_limit, table=prompts.format_table(results),
                                         summary=entry["summary"], best_iter=best["iteration"],
                                         best_summary=best["summary"], advice=prompts.advice_for(results, cfg.time_limit))
        (workdir / "history.json").write_text(json.dumps(history, indent=2, default=str))

    (workdir / "history.json").write_text(json.dumps(history, indent=2, default=str))
    out = {"slug": slug, "workdir": str(workdir), "iterations_run": len(history), "stopped": stopped,
           "total_cost_usd": round(total_cost, 4), "best": None}
    if best:
        prov = {
            "workflow": "forlab.agent.loop", "workflow_git_commit": git_commit(), "backend": backend.name,
            "model": getattr(backend, "model", None), "effort": getattr(backend, "effort", None),
            "iteration": best["iteration"], "iterations_run": len(history), "prompt_sha256": best["prompt_sha256"],
            "session_id": session_id, "timestamp": dt.datetime.now(dt.UTC).isoformat(), "config": _cfg_dict(cfg),
            "eval_summary": best["summary"], "eval": best["eval"], "run_dir": str(workdir),
            "human_edits": "none (algorithms/* is written only by forlab.agent.loop.save_algorithm)",
        }
        dest = save_algorithm(slug, best["dir"], cfg.out_root or paths.ALGORITHMS, prov)
        out["best"] = {"iteration": best["iteration"], "summary": best["summary"], "path": str(dest)}
    return out


def _cfg_dict(cfg: AgentConfig) -> dict:
    d = asdict(cfg)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
