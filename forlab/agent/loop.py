"""Linear and island-based solver search. Only development results inform model calls.

Freeze the split once, then evaluate every snapshot on the held-out set after search ends.
Only save_algorithm() writes algorithms/<slug>/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from forlab import generators, paths
from forlab.agent import prompts, synthesis
from forlab.agent.backends import (
    CLAUDE_EFFORT,
    CLAUDE_MODEL,
    CODEX_EFFORT,
    CODEX_MODEL,
    Backend,
    BackendResult,
    MockBackend,
    make_backend,
)
from forlab.agent.evolution import PARADIGMS, CandidateRecord, EvolutionaryArchive, Paradigm
from forlab.agent.synthesis import assert_no_leakage, split_dev_held_out, synthesize_generator, synthesize_self_checker
from forlab.evaluate import InstanceEval, evaluate_problem
from forlab.problems import Instance, Problem, load_problem
from forlab.scoring import mean, rank_candidates_pairwise

MIN_MEM_AVAILABLE_MB = 5000
HERE = Path(__file__).resolve().parent


@dataclass
class AgentConfig:
    backend: str = "claude"
    model: str = CLAUDE_MODEL
    effort: str = CLAUDE_EFFORT
    iterations: int = 3
    time_limit: int = 60
    eval_instances: list[str] | None = None  # benchmark pool before the split (None = all)
    held_out: int = 2  # extra generated holdouts per run
    held_out_size: str = "large"
    seed_from: str | None = None  # optional folder with a solve.py the agent may start from
    max_budget_usd: float | None = None
    jobs: int = 2
    agent_timeout_s: int = 2400
    out_root: Path | None = None  # where algorithms/<slug> goes (default repo algorithms/)
    runs_root: Path | None = None
    min_mem_mb: int = MIN_MEM_AVAILABLE_MB
    quick_limit: int = 20
    codex_model: str = CODEX_MODEL
    codex_effort: str = CODEX_EFFORT
    evolutionary: bool = False
    paradigms: tuple[Paradigm, ...] = PARADIGMS
    population_size: int = 3  # candidates per generation across all active islands

    def build_backend(self, slug: str) -> Backend:
        return make_backend(
            self.backend, slug, model=self.model if self.backend == "claude" else self.codex_model,
            reasoning_effort=self.codex_effort, claude_model=self.model, claude_effort=self.effort,
            timeout_s=self.agent_timeout_s, max_budget_usd=self.max_budget_usd,
        )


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


def prepare_workdir(slug: str, cfg: AgentConfig, workdir: Path, problem: Problem | None = None) -> list[Instance]:
    problem = problem or load_problem(slug)
    (workdir / "problem").mkdir(parents=True, exist_ok=True)
    for name in ("problem_description.txt", "instance_schema.json", "solution_schema.json"):
        (workdir / "problem" / name).write_text(problem.text(name))
    # Helper modules a checker imports (never the Gurobi model or the formulation: those stay private).
    if problem.checker.is_file():
        for src in problem.checker.parent.glob("*.py"):
            if src.name not in ("gurobi_code.py", "solution_logger.py"):
                shutil.copyfile(src, workdir / "problem" / src.name)
    (workdir / "instances").mkdir(exist_ok=True)
    public = [i for i in problem.instances if i.public]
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


class _UsageLimit(Exception):
    """Stop synthesis immediately, before its normal offline fallback can start another call."""


@dataclass
class _CheckedBackend(Backend):
    """Apply the same prompt guard and cost accounting to synthesis and solver calls."""

    provider: Backend
    held_out_names: list[str]
    total_cost: float = 0.0

    def run(self, prompt: str, workdir: Path, *, solver: bool = False, **kwargs) -> BackendResult:
        assert_no_leakage(prompt, self.held_out_names)
        result = self.provider.run(prompt, workdir, **kwargs)
        self.total_cost += result.cost_usd or 0.0
        if result.usage_limited and not solver:
            raise _UsageLimit
        return result


@dataclass(frozen=True)
class _StressCase:
    seed: int
    size: str

    @property
    def name(self) -> str:
        return f"gen_s{self.seed}_{self.size}"


def _stress_plan(slug: str, cfg: AgentConfig) -> tuple[list[_StressCase], list[_StressCase]]:
    """Partition generated seeds separately so they never change the benchmark split."""
    builtin = slug in generators.KINDS
    if builtin and not cfg.held_out:
        return [], []
    seeds = [str(1000 + i) for i in range(cfg.held_out + (2 if builtin else 1))]
    train, test = split_dev_held_out(seeds, held_out_fraction=0, min_held_out=cfg.held_out)
    if builtin:
        practice = [_StressCase(int(s), cfg.held_out_size) for s in train]
    else:
        practice = [_StressCase(int(train[0]), size) for size in ("medium", "large")]
    frozen = [_StressCase(int(s), cfg.held_out_size if builtin else "large") for s in test]
    return practice, frozen


def _generate(problem: Problem, backend: Backend | None, workdir: Path, private: Path,
              practice: list[_StressCase], frozen: list[_StressCase]) -> tuple[list[Instance], list[Instance]]:
    """Use the two validated examples for practice and run additional seeds in the synthesis harness."""
    module = None
    if problem.slug not in generators.KINDS:
        module = synthesize_generator(problem, private / "synthesis", backend=backend, seed=practice[0].seed)

    dev, held = [], []
    reserved = set()
    for case in frozen + practice:
        if module is None:
            data = generators.make(problem.slug, case.seed, case.size)
        elif case in practice:
            example = module.parent / f"{problem.slug}_s{case.seed}_{case.size}.json"
            data = json.loads(example.read_text())
        else:
            data = synthesis._trial(module.read_text(), asdict(case), "module.generate(**data)", 10)
        text = json.dumps(data, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(text.encode()).digest()
        if case in practice:
            # A synthesized generator can ignore its seed. Never publish a duplicate of a frozen input.
            if digest in reserved:
                continue
            folder, group = workdir / "practice", dev
        else:
            reserved.add(digest)
            folder, group = private / "heldout", held
        folder.mkdir(exist_ok=True)
        path = folder / f"{case.name}.json"
        path.write_text(text)
        group.append(Instance(case.name, path))
    return dev, held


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
        # Keep the entire previous submission, including its provenance, outside the new algorithm.
        previous = Path(provenance.get("run_dir", src_dir.parent)) / f"previous-{slug}-{time.time_ns()}"
        shutil.move(dest, previous)
    shutil.copytree(src_dir, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    provenance = {**provenance, "solve_py_sha256": sha256_file(dest / "solve.py"),
                  "files": {p.relative_to(dest).as_posix(): sha256_file(p) for p in sorted(dest.rglob("*")) if p.is_file()}}
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    return dest


def _cfg_dict(cfg: AgentConfig) -> dict:
    d = asdict(cfg)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


def _rescore(rows_by_id: dict[str, list[InstanceEval]], direction: str) -> None:
    """Rebase every unreferenced column, including older parents, on its best feasible incumbent."""
    columns: dict[str, dict[str, InstanceEval]] = {}
    for cid, rows in rows_by_id.items():
        for row in rows:
            if row.reference is None:
                columns.setdefault(row.instance, {})[cid] = row
    for name, column in columns.items():
        # Pairwise ranking uses score_relative. One column at a time gives the per-row scores
        # needed by feedback and lets us combine them with official scores on mixed packets.
        ranks = rank_candidates_pairwise({
            cid: {name: row.objective if row.status == "feasible" else None} for cid, row in column.items()
        }, direction)
        for cid, row in column.items():
            row.score = ranks[cid]


@dataclass
class _Candidate:
    snapshot: Path
    entry: dict
    dev: list[InstanceEval]
    held: list[InstanceEval] = field(default_factory=list)

    @property
    def public_ok(self) -> bool:
        return all(row.status == "feasible" for row in self.dev if row.public)

    def update(self) -> None:
        # Public examples gate the result. Only use them for scoring in a public-only smoke test.
        development = [r for r in self.dev if not r.public] or self.dev
        dev_score = mean(r.score for r in development) if self.public_ok else 0.0
        held_score = None
        key = (self.public_ok, *candidate_key(development))
        if self.held:
            # After the public gate, maximize the frozen mean (failures already score zero).
            # Break ties on held-out feasibility and time, without mixing in development scores.
            held_score = mean(r.score for r in self.held) if self.public_ok else 0.0
            key = (self.public_ok, held_score, sum(r.status == "feasible" for r in self.held),
                   -mean(r.time_share for r in self.held))
        self.entry.update(
            dev_score=dev_score, held_out_score=held_score,
            eval=[r.to_dict() for r in self.dev + self.held], key=key,
            summary=("Held-out " + summary_text(self.held)) if self.held else summary_text(self.dev),
        )

    def record(self, time_limit: int) -> CandidateRecord:
        return CandidateRecord(
            id=self.snapshot.name, generation=self.entry["generation"], paradigm=self.entry["paradigm"],
            solver_path=self.snapshot.resolve() / "solve.py", dev_score=self.entry["dev_score"],
            held_out_score=self.entry["held_out_score"], parent_ids=self.entry["parent_ids"],
            feasible_rate=mean(r.status == "feasible" for r in self.dev),
            max_wall_ratio=max((r.runtime_s / time_limit for r in self.dev), default=0.0),
            bottleneck_summary=EvolutionaryArchive.summarize_bottlenecks(self.dev, time_limit),
            backend_name=self.entry["backend"], metadata={"solve_py_sha256": self.entry["solve_py_sha256"]},
        )


def _refresh(candidates: list[_Candidate], cfg: AgentConfig, workdir: Path) -> EvolutionaryArchive:
    # Records are immutable. Rebuild from the current scores so stale incumbents cannot remain elites.
    archive = EvolutionaryArchive()
    for candidate in candidates:
        candidate.update()
        if cfg.evolutionary:
            archive.add_candidate(candidate.record(cfg.time_limit))
    if cfg.evolutionary:
        (workdir / "archive.json").write_text(json.dumps(archive.to_dict(), indent=2) + "\n")
    return archive


def _task(problem: Problem, cfg: AgentConfig, workdir: Path, public: list[Instance]) -> str:
    sizes = ", ".join(f"{i.name} {i.path.stat().st_size // 1024} KB" for i in public)
    seed_note = ("- `seed/solve.py`: an earlier algorithm from this workflow you may start from and improve\n"
                 if (workdir / "seed" / "solve.py").exists() else "")
    return prompts.TASK.format(
        slug=problem.slug, sizes=sizes, quick_limit=cfg.quick_limit, seed_note=seed_note, time_limit=cfg.time_limit,
        packages=prompts.PACKAGES, direction=problem.direction, description=problem.text("problem_description.txt"),
        instance_schema=problem.text("instance_schema.json"), solution_schema=problem.text("solution_schema.json"))


def _feedback(candidate: _Candidate, best: _Candidate, cfg: AgentConfig) -> str:
    # The legacy preamble describes rotating holdouts. Only development data is available during search.
    template = "Development evaluation ({time_limit} s per instance)\n\n{table}" + prompts.FEEDBACK.partition("{table}")[2]
    return template.format(
        time_limit=cfg.time_limit, table=prompts.format_table(candidate.dev), summary=candidate.entry["summary"],
        best_iter=best.entry["iteration"], best_summary=best.entry["summary"],
        advice=prompts.advice_for(candidate.dev, cfg.time_limit))


def _search(cfg: AgentConfig, backend: _CheckedBackend, workdir: Path, task: str, direction: str,
            evaluate, dev: list[Instance]) -> tuple[list[dict], list[_Candidate], str | None]:
    history: list[dict] = []
    candidates: list[_Candidate] = []
    dev_rows: dict[str, list[InstanceEval]] = {}
    stopped = None
    archive = EvolutionaryArchive()
    session_id = None
    prompt = task
    population = cfg.population_size if cfg.evolutionary else 1
    for it in range(1, cfg.iterations * population + 1):
        generation = (it - 1) // population + 1
        entry = {"iteration": it, "generation": generation, "dev_score": None, "held_out_score": None}
        if cfg.evolutionary:
            # Steady-state evolution: sparse islands can import elites immediately.
            paradigm = cfg.paradigms[(it - 1) % len(cfg.paradigms)]
            parents = archive.select_parents(paradigm, k=2 if it % 2 else 1, cross_island=True)
            reflection = "No development results yet."
            if parents:
                rows = dev_rows[parents[0].id]
                reflection = prompts.format_table(rows) + "\n" + prompts.advice_for(rows, cfg.time_limit)
            prompt = prompts.build_evolution_prompt(parents, reflection, paradigm, base_prompt=task)
            entry.update(paradigm=paradigm, parent_ids=[p.id for p in parents])
            # Start from the selected elite, never from an unrelated island's last edit or session.
            if parents:
                shutil.copytree(Path(parents[0].solver_path).parent, workdir / "candidate", dirs_exist_ok=True)
            session_id = None

        (workdir / f"prompt-{it}.md").write_text(prompt)
        t0 = time.monotonic()
        res = backend.run(prompt, workdir, solver=True, session_id=session_id, log_path=workdir / f"agent-{it}.log")
        session_id = res.session_id or session_id
        entry.update(
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), agent_ok=res.ok,
            agent_seconds=round(time.monotonic() - t0, 1), cost_usd=res.cost_usd,
            reply=res.text[-2000:], error=res.error, session_id=session_id, backend=backend.provider.name,
            model=getattr(backend.provider, "model", None), effort=getattr(backend.provider, "effort", None), eval=None,
        )
        history.append(entry)
        if res.usage_limited:
            entry["stopped"] = stopped = "usage_limit"
            break
        folder = workdir / "candidate"
        if not res.ok:
            # A failed call may leave the previous solver or a pre-populated parent in place.
            entry["stopped"] = stopped = "backend_error"
            break
        if not (folder / "solve.py").is_file():
            prompt = "There is no candidate/solve.py yet. Write it now, following the task above."
            continue

        snap = workdir / f"iter-{it}"
        if cfg.evolutionary:
            folder.rename(snap)
            folder.mkdir()
        else:
            shutil.copytree(folder, snap, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        entry["solve_py_sha256"] = sha256_file(snap / "solve.py")
        candidate = _Candidate(snap, entry, evaluate(snap, dev))
        candidates.append(candidate)
        dev_rows[snap.name] = candidate.dev
        _rescore(dev_rows, direction)
        archive = _refresh(candidates, cfg, workdir)
        (workdir / "history.json").write_text(json.dumps(history, indent=2))
        if not cfg.evolutionary:
            best = max(candidates, key=lambda c: c.entry["key"])
            prompt = _feedback(candidate, best, cfg)
    return history, candidates, stopped


def run_agent(slug: str, cfg: AgentConfig, backend: Backend | None = None) -> dict:
    mem = mem_available_mb()
    if mem < cfg.min_mem_mb:
        return {"slug": slug, "stopped": "low_memory", "mem_available_mb": mem, "best": None}
    if cfg.held_out < 0:
        raise ValueError("held_out must be nonnegative")
    if cfg.evolutionary and (cfg.population_size < 1 or not cfg.paradigms or set(cfg.paradigms) - set(PARADIGMS)):
        raise ValueError("evolutionary search needs a positive population_size and valid paradigms")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    workdir = (cfg.runs_root or paths.RUNS / "agent") / slug / stamp
    workdir.mkdir(parents=True)
    problem = load_problem(slug)
    examples = prepare_workdir(slug, cfg, workdir, problem)
    provider = backend or cfg.build_backend(slug)
    selected = problem.instances if cfg.eval_instances is None else [problem.instance(n) for n in cfg.eval_instances]
    public = [i for i in selected if i.public]
    dev, held = split_dev_held_out(selected)
    practice, frozen = _stress_plan(slug, cfg)
    names = [i.name for i in selected + practice + frozen]
    if len(names) != len(set(names)):
        raise ValueError("generated and benchmark instance names must be distinct")
    checked = _CheckedBackend(provider, [i.name for i in held + frozen])
    # MockBackend only produces solve.py. Synthesis has its own deterministic offline implementations.
    synth_backend = None if isinstance(provider, MockBackend) else checked
    with tempfile.TemporaryDirectory(prefix="forlab-frozen-") as tmp:
        private = Path(tmp)
        try:
            extra_dev, extra_held = _generate(problem, synth_backend, workdir, private, practice, frozen)
            dev.extend(extra_dev)
            held.extend(extra_held)
            checker = problem.checker
            if not checker.is_file():
                checker = synthesize_self_checker(problem, private, backend=synth_backend)
                shutil.copyfile(checker, workdir / "problem" / "feasibility_check.py")
        except _UsageLimit:
            history, candidates, stopped = [], [], "usage_limit"
        else:
            def evaluate(snapshot: Path, instances: list[Instance]) -> list[InstanceEval]:
                return evaluate_problem(snapshot, problem, instances, time_limit=cfg.time_limit,
                                        public=[i.name for i in public], jobs=cfg.jobs,
                                        skip_after_public_failure=False, checker=checker)

            task = _task(problem, cfg, workdir, examples)
            history, candidates, stopped = _search(cfg, checked, workdir, task, problem.direction, evaluate, public + dev)

            # No more backend calls. Only now evaluate and publish frozen cases and their scores.
            if held:
                for candidate in candidates:
                    candidate.held = evaluate(candidate.snapshot, held)
                _rescore({c.snapshot.name: c.held for c in candidates}, problem.direction)
        shutil.copytree(private, workdir, dirs_exist_ok=True)

    _refresh(candidates, cfg, workdir)
    split = {"public_instances": [i.name for i in public], "dev_instances": [i.name for i in dev],
             "held_out_instances": [i.name for i in held]}
    for entry in history:
        entry.update(split)
    (workdir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    out = {"slug": slug, "workdir": str(workdir), "iterations_run": len(history), "stopped": stopped,
           "total_cost_usd": round(checked.total_cost, 4), "best": None}
    if candidates:
        best = max(candidates, key=lambda c: c.entry["key"])
        winner = best.entry
        prov = {
            "workflow": "forlab.agent.loop", "workflow_git_commit": git_commit(), "iterations_run": len(history),
            "timestamp": dt.datetime.now(dt.UTC).isoformat(), "config": _cfg_dict(cfg), "run_dir": str(workdir),
            "eval_summary": winner["summary"], **split,
            "human_edits": "none (algorithms/* is written only by forlab.agent.loop.save_algorithm)",
        }
        for key in ("backend", "model", "effort", "iteration", "prompt_sha256", "session_id", "eval",
                    "dev_score", "held_out_score", "paradigm", "generation", "parent_ids"):
            if key in winner:
                prov[key] = winner[key]
        dest = save_algorithm(slug, best.snapshot, cfg.out_root or paths.ALGORITHMS, prov)
        out["best"] = {"iteration": winner["iteration"], "summary": winner["summary"], "path": str(dest),
                       "dev_score": winner["dev_score"], "held_out_score": winner["held_out_score"]}
    return out
