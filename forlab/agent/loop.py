"""Linear and island-based solver search. Only development results inform model calls.

Freeze the split once, then compare the dev winner and incumbent on held-out cases after search ends.
Only save_algorithm() writes algorithms/<slug>/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import py_compile
import random
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path

from forlab import generators, paths
from forlab.agent import confirmation, difficulty, prompts, reference, regimes, synthesis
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
from forlab.agent.evolution import PARADIGMS, CandidateRecord, EvolutionaryArchive, Paradigm, dev_rank
from forlab.agent.quicktest import MAX_QUICK_SECONDS, quick_limit
from forlab.agent.synthesis import assert_no_leakage, split_dev_held_out, synthesize_generator, synthesize_self_checker
from forlab.audit import audit_dir, audit_watchdog
from forlab.evaluate import (
    InstanceEval,
    deadline_profile,
    evaluate_problem,
    private_evaluation,
    restore_private_details,
)
from forlab.pack import SKIP_NAMES, SKIP_SUFFIXES, SLUG_RE, collect
from forlab.problems import Instance, Problem, load_problem
from forlab.public_packet import stage_checker
from forlab.sandbox import run_checker
from forlab.scoring import mean, normalize_direction, rank_candidates_pairwise

MIN_MEM_AVAILABLE_MB = 5000
HERE = Path(__file__).resolve().parent


@dataclass
class AgentConfig:
    backend: str = "codex"
    model: str = CLAUDE_MODEL
    effort: str = CLAUDE_EFFORT
    iterations: int = 3
    time_limit: int | None = None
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
    quick_limit: int = MAX_QUICK_SECONDS
    codex_model: str = CODEX_MODEL
    codex_effort: str = CODEX_EFFORT
    evolutionary: bool = False
    paradigms: tuple[Paradigm, ...] = PARADIGMS
    population_size: int = 3  # candidates per generation across all active islands
    tasks_dir: Path | None = None
    formulation: str | None = None  # technique note to include in evolutionary prompts
    bypass_sandbox: bool = False
    split_seed: int = 42  # seed for the dev/held-out split; change it between repeated runs on one problem
    enforce_promotion_gates: bool = True
    ood_fallback: bool = True
    use_frozen_references: bool = True
    max_rss_mb: float = 3200.0
    max_generalization_gap: float = 0.05
    min_score_lift: float = 1e-4
    min_time_share_cut: float = 0.05
    warm_start: bool = True
    allow_unavailable_ood: bool = False
    reference_override: Path | None = None
    require_watchdog: bool = True
    # Recoverable rounds compare against the live incumbent while writing to a private proposal directory.
    incumbent_root: Path | None = None
    confirm_all: bool = False
    partner_from: str | None = None
    guidance_file: Path | None = None

    def build_backend(self, slug: str) -> Backend:
        if self.backend == "mock":
            return MockBackend(slug, initialize_session=not self.evolutionary)
        return make_backend(
            self.backend, slug, model=self.model if self.backend == "claude" else self.codex_model,
            reasoning_effort=self.codex_effort, claude_model=self.model, claude_effort=self.effort,
            timeout_s=self.agent_timeout_s, max_budget_usd=self.max_budget_usd, bypass_sandbox=self.bypass_sandbox,
        )


def mem_available_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                _, amount, unit = line.split()
                if unit == "kB":
                    return max(int(amount) // 1024, 0)
    except (OSError, ValueError):
        pass
    return 0


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def prepare_workdir(slug: str, cfg: AgentConfig, workdir: Path, problem: Problem | None = None) -> list[Instance]:
    problem = problem or load_problem(slug, tasks_dir=cfg.tasks_dir)
    (workdir / "problem").mkdir(parents=True, exist_ok=True)
    for name in ("problem_description.txt", "instance_schema.json", "solution_schema.json"):
        (workdir / "problem" / name).write_text(problem.text(name))
    # Helper modules a checker imports (never the Gurobi model or the formulation: those stay private).
    if problem.checker.is_file():
        stage_checker(problem.checker, workdir / "problem")
    (workdir / "instances").mkdir(exist_ok=True)
    public = [i for i in problem.instances if i.public]
    for inst in public:
        shutil.copyfile(inst.path, workdir / "instances" / inst.path.name)
    (workdir / "notes").mkdir(exist_ok=True)
    for n in (HERE / "notes").glob("*.md"):
        shutil.copyfile(n, workdir / "notes" / n.name)
    shutil.copyfile(HERE / "quicktest.py", workdir / "quicktest.py")
    (workdir / "QUICK_LIMIT").write_text(str(quick_limit(min(cfg.quick_limit, cfg.time_limit or problem.time_limit_s))))
    (workdir / "SLUG").write_text(slug + "\n")
    (workdir / "candidate").mkdir(exist_ok=True)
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


# Disjoint from practice, structural variants, and the old shuffled pool.
_HELD_SEEDS = range(1_000_000_000, 2_000_000_000)
_HELD_ATTEMPTS = 16


def _stress_plan(slug: str, cfg: AgentConfig) -> tuple[list[_StressCase], list[_StressCase]]:
    """Draw independent, reproducible seed streams without changing the benchmark split."""
    builtin = slug in generators.KINDS
    if builtin and not cfg.held_out:
        return [], []
    train = random.Random(f"practice/{slug}/{cfg.split_seed}").sample(range(10_000_000, 50_000_000), 2)
    test = random.Random(f"held/{slug}/{cfg.split_seed}").sample(_HELD_SEEDS, cfg.held_out)
    if builtin:
        practice = [_StressCase(s, cfg.held_out_size) for s in train]
    else:
        practice = [_StressCase(train[0], size) for size in ("medium", "large")]
    frozen = [_StressCase(s, cfg.held_out_size if builtin else "large") for s in test]
    return practice, frozen


def _case_digest(path: Path) -> bytes:
    return synthesis._digest(json.loads(path.read_bytes()))


def _previous_case_digests(runs_root: Path, slug: str) -> tuple[set[bytes], set[bytes]]:
    """Read only same-problem case hashes. Legacy runs predate the private index."""
    practice, held = set(), set()
    private = runs_root / ".evaluation-private" / slug
    indexed = set()
    try:
        for record in private.glob("*/case-digests.json"):
            data = json.loads(record.read_bytes())
            for key, target in (("practice", practice), ("held", held)):
                if not isinstance(data[key], list):
                    raise ValueError
                for value in data[key]:
                    digest = bytes.fromhex(value)
                    if len(digest) != hashlib.sha256().digest_size:
                        raise ValueError
                    target.add(digest)
            indexed.add(record.parent.name)
        for run in (runs_root / slug).glob("*"):
            if run.name not in indexed:
                practice.update(_case_digest(p) for p in (run / "practice").glob("*.json") if not p.is_symlink())
        for run in private.glob("*"):
            if run.name not in indexed:
                # Direct captures and the agent's per-solver measurement directories.
                for pattern in ("case-*/work/in/instance.json", "*/case-*/work/in/instance.json"):
                    held.update(_case_digest(p) for p in run.glob(pattern))
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        raise ValueError("Cannot verify prior case history for this problem") from None
    return practice, held


def _save_case_digests(evidence: Path, dev: list[Instance], held: list[Instance]) -> None:
    # No paths, identifiers or payloads. Index even cases that don't reach the checker.
    data = {key: sorted({_case_digest(i.path).hex() for i in cases})
            for key, cases in (("practice", dev), ("held", held))}
    (evidence / "case-digests.json").write_text(json.dumps(data))


def _benchmark_split(selected: list[Instance], split_seed: int, prior_held: set[bytes]):
    """Keep the fixed benchmark draw, withholding any previously private rows from feedback."""
    dev, held = split_dev_held_out(selected, seed=split_seed)
    digests = {i.name: _case_digest(i.path) for i in selected}
    private = prior_held | {digests[i.name] for i in held}
    withheld = {i.name for i in dev if digests[i.name] in private}
    dev = [i for i in dev if i.name not in withheld]
    return dev, held, sorted(withheld), private.union(digests.values())


def _generate(problem: Problem, backend: Backend | None, workdir: Path, private: Path,
              practice: list[_StressCase], frozen: list[_StressCase],
              generated_digests: set[bytes] | None = None, *,
              previous_digests: set[bytes] | None = None) -> tuple[list[Instance], list[Instance]]:
    """Use the two validated examples for practice and run additional seeds in the synthesis harness."""
    module = None
    if problem.slug not in generators.KINDS:
        module = synthesize_generator(problem, private / "synthesis", backend=backend, seed=practice[0].seed)
        synthesis_artifacts = private / "artifacts" / "synthesis"
        synthesis_artifacts.mkdir()
        shutil.copyfile(module, synthesis_artifacts / module.name)

    dev, held = [], []
    reserved = generated_digests if generated_digests is not None else set()
    previous = previous_digests or set()
    used = {c.seed for c in practice + frozen}
    source = module.read_text() if module else None

    def write(case, data, folder, group):
        folder.mkdir(exist_ok=True)
        path = folder / f"{case.name}.json"
        path.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
        group.append(Instance(case.name, path))

    for planned in frozen:
        retries = random.Random(f"retry/{problem.slug}/{planned.seed}")
        for attempt in range(_HELD_ATTEMPTS):
            case = planned
            if attempt:
                case = replace(planned, seed=retries.choice(_HELD_SEEDS))
                if case.seed in used:
                    continue
                used.add(case.seed)
            data = (generators.make(problem.slug, case.seed, case.size) if module is None
                    else synthesis._call_generate(source, case.seed, case.size, 10))
            digest = synthesis._digest(data)
            if digest in previous or digest in reserved:
                continue
            reserved.add(digest)
            write(case, data, private / "heldout", held)
            break
        else:
            # Do not let the optional synthesis fallback silently shrink the requested holdout.
            raise ValueError("Unable to generate distinct held-out content within the retry budget")

    for case in practice:
        if module is None:
            data = generators.make(problem.slug, case.seed, case.size)
        else:
            example = module.parent / f"{problem.slug}_s{case.seed}_{case.size}.json"
            data = json.loads(example.read_text())
        digest = synthesis._digest(data)
        if digest in reserved:
            continue  # A seed-independent generator must never expose a frozen input.
        reserved.add(digest)
        if module is not None:
            shutil.copyfile(example, synthesis_artifacts / example.name)
        write(case, data, workdir / "practice", dev)
    return dev, held


def _check_solver_links(src: Path) -> None:
    if src.is_symlink() or any(p.is_symlink() for p in src.rglob("*")):
        raise ValueError("symbolic link in solver directory")


def _copy_solver(src: Path, dest: Path) -> None:
    """Copy only standalone files. Never follow an agent-created link out of the workspace."""
    _check_solver_links(src)
    ignore = shutil.ignore_patterns(*SKIP_NAMES, *("*" + suffix for suffix in SKIP_SUFFIXES), "provenance.json")
    shutil.copytree(src, dest, ignore=ignore, symlinks=True)


def save_algorithm(slug: str, src_dir: Path, out_root: Path, provenance: dict, *, backup_root: Path | None = None) -> Path:
    """Install exactly the audited snapshot, leaving the current submission intact on audit failure."""
    if not SLUG_RE.fullmatch(slug):
        raise ValueError(f"unsafe problem slug {slug!r}")
    dest = out_root / slug
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".forlab-stage-", dir=out_root) as tmp:
        staged = Path(tmp) / slug
        _copy_solver(src_dir, staged)
        report = audit_dir(staged)
        if not report["passed"]:
            raise ValueError(f"algorithm audit failed: {report['problems']}")
        files = {p.relative_to(staged).as_posix(): sha256_file(p) for p in sorted(staged.rglob("*")) if p.is_file()}
        provenance = {**provenance, "solve_py_sha256": files["solve.py"], "files": files}
        (staged / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
        if dest.exists():
            # An earlier provenance record can include private evaluations. Keep it out of agent runs.
            folder = Path(provenance.get("run_dir", src_dir.parent))
            if backup_root is not None and (dest / "provenance.json").exists():
                folder = backup_root
                folder.mkdir(parents=True, exist_ok=True)
            previous = folder / f"previous-{slug}-{time.time_ns()}"
            shutil.move(dest, previous)
        staged.rename(dest)
    return dest



MAX_SOLVER_BYTES = 4 * 1024 * 1024
WATCHDOG_UPGRADE_TOLERANCE = 1e-5  # paired held-out score a watchdog upgrade may trail by


def _load_incumbent_metrics(out_root: Path, slug: str) -> tuple[float | None, float | None]:
    """Historical scores for display only. They may describe a completely different suite."""
    prov_path = out_root / slug / "provenance.json"
    if not prov_path.is_file():
        return None, None
    try:
        data = json.loads(prov_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    score = data.get("held_out_score")
    if score is None:
        score = data.get("dev_score")
    if score is not None:
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = None
    eval_rows = data.get("eval")
    if score is None and isinstance(eval_rows, list):
        private = [
            float(r["score"]) for r in eval_rows
            if isinstance(r, dict) and not r.get("public") and r.get("score") is not None
        ]
        scored = private or [
            float(r["score"]) for r in eval_rows
            if isinstance(r, dict) and r.get("score") is not None
        ]
        if scored:
            score = mean(scored)
    ts = None
    if isinstance(eval_rows, list) and eval_rows:
        shares = [float(r["time_share"]) for r in eval_rows if isinstance(r, dict) and r.get("time_share") is not None]
        if shares:
            ts = mean(shares)
    return score, ts


def held_suite_sha256(held: list[Instance], split_seed: int) -> str:
    files = sorted((i.name, sha256_file(i.path)) for i in held)
    return hashlib.sha256(json.dumps([split_seed, files]).encode()).hexdigest()


def _package_sha256(folder: Path) -> str:
    files = collect(folder.parent, [folder.name])[folder.name]
    manifest = {p.relative_to(folder).as_posix(): sha256_file(p) for p in files}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _paired_rows(pair: dict, candidate: list[InstanceEval]) -> list[InstanceEval]:
    """Check exact membership and scoring references before using fresh or cached rows."""
    try:
        rows = [InstanceEval(**r) for r in pair["rows"]]
        by_name = {r.instance: r for r in rows}
        if len(rows) != len(by_name) or len(rows) != len(candidate):
            return []
        ordered = [by_name[c.instance] for c in candidate]
        for r, c in zip(ordered, candidate, strict=True):
            if (r.problem != c.problem or r.public or c.public or r.reference != c.reference
                    or r.reference_status != c.reference_status
                    or r.status in {"start_error", "checker_error", "skipped"}
                    or not 0 <= r.time_share <= 1 or (r.reference is not None and not math.isfinite(r.score))):
                return []
        return ordered
    except (KeyError, TypeError, ValueError):
        return []


def _paired_incumbent(incumbent: Path, runs_root: Path, held: list[Instance], candidate: list[InstanceEval],
                      suite_hash: str, limits: dict[str, int], checker: Path, direction: str, evaluate) -> dict | None:
    """Use the winner's evaluation closure only after search. Never put private results in a solver folder."""
    solver = incumbent / "solve.py"
    if not solver.is_file() or not held or sorted(limits) != sorted(r.instance for r in candidate):
        return None
    try:
        # Invalidate stale scores when a checker or a frozen reference changes on the same inputs.
        key = {
            "incumbent_sha256": sha256_file(solver), "held_suite_sha256": suite_hash,
            "package_sha256": _package_sha256(incumbent),
            "checker_helpers_sha256": reference.checker_helpers_sha256(checker),
            "time_limits": limits, "checker_sha256": sha256_file(checker), "direction": direction,
            "references": {r.instance: [r.reference, r.reference_status] for r in candidate},
        }
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        cache = runs_root / "paired-cache" / incumbent.name / f"{digest}.json"
        if cache.is_file():
            try:
                cached = json.loads(cache.read_text())
                if (isinstance(cached, dict) and all(cached.get(k) == v for k, v in key.items())
                        and _paired_rows(cached, candidate)
                        and all(r["status"] == "feasible" and r["runtime_s"] <= limits[r["instance"]]
                                for r in cached["rows"])):
                    return cached
            except (OSError, ValueError):
                pass
        pair = {**key, "rows": [r.to_dict() for r in evaluate(incumbent, held)]}
        if not _paired_rows(pair, candidate) or _package_sha256(incumbent) != key["package_sha256"]:
            return None
        if any(r["status"] != "feasible" for r in pair["rows"]):
            return pair  # Record the failure, but never replay a transient zero as a benchmark.
    except Exception as exc:
        warnings.warn(f"Paired incumbent evaluation unavailable: {exc}", stacklevel=2)
        return None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=cache.parent, delete=False) as tmp:
            json.dump(pair, tmp)
        Path(tmp.name).replace(cache)
    except OSError as exc:
        warnings.warn(f"Cannot cache paired evaluation: {exc}", stacklevel=2)
    return pair


def _raw_delta(candidate: InstanceEval, incumbent: InstanceEval, direction: str) -> float | None:
    """Positive means better. Scale each pair symmetrically, including zero and signed objectives."""
    c, i = candidate.objective, incumbent.objective
    if (candidate.status != "feasible" or incumbent.status != "feasible" or c is None or i is None
            or not math.isfinite(c) or not math.isfinite(i)):
        return None
    scale = max(abs(c), abs(i)) or 1.0
    delta = c / scale - i / scale
    return -delta if normalize_direction(direction) == "min" else delta


def _incumbent_improvement(solver: Path, held_rows: list[InstanceEval], held_score: float | None,
                           pair: dict | None, suite_hash: str | None, cfg: AgentConfig,
                           confirmed_time_cut: float | None = None) -> dict:
    candidate = [r for r in held_rows if not r.public]
    cand_ts = mean(r.time_share for r in candidate) if candidate else None
    detail = {
        "first_incumbent": not solver.is_file(), "paired": False, "held_suite_sha256": suite_hash,
        "candidate_score": held_score, "candidate_time_share": cand_ts,
    }
    if detail["first_incumbent"]:
        return {**detail, "passed": True}
    try:
        sha = sha256_file(solver)
    except OSError:
        sha = None
    detail["incumbent_sha256"] = sha
    rows = _paired_rows(pair, candidate) if pair else []
    if (not rows or held_score is None or not sha or pair.get("incumbent_sha256") != sha
            or not pair.get("held_suite_sha256") or (suite_hash and pair["held_suite_sha256"] != suite_hash)):
        return {**detail, "passed": False, "reason": "paired_incumbent_unavailable"}
    scores = _scores(rows)
    inc_score = scores.get("official", scores.get("unreferenced_feasible_rate"))
    inc_ts = mean(r.time_share for r in rows)
    delta, cut = held_score - inc_score, inc_ts - cand_ts
    pairs = list(zip(candidate, rows, strict=True))
    comparable = [(c, r) for c, r in pairs if r.status != "timeout"]
    timeouts = len(rows) - len(comparable)
    # Keep the official totals for reporting. Neither a timeout zero nor its synthetic
    # 100% time share may buy an improvement, including via the watchdog exception.
    direction = pair.get("direction")
    both_feasible = [(c, r) for c, r in comparable if c.status == r.status == "feasible"]
    raw = [_raw_delta(c, r, direction) for c, r in both_feasible] if direction else []
    raw_delta = mean(raw) if raw and None not in raw else None
    scored = [(c, r) for c, r in comparable if c.reference is not None]
    if scored:
        decision = mean(c.score - r.score for c, r in scored)
    else:
        decision = mean((c.status == "feasible") - (r.status == "feasible") for c, r in comparable)
    decision_cut = (confirmed_time_cut if confirmed_time_cut is not None
                    else mean(r.time_share - c.time_share for c, r in both_feasible))
    # Where official scores tie, recover the signal hidden by clipping or absent references.
    use_raw = abs(decision) < 1e-12 and raw_delta is not None
    if use_raw:
        decision = raw_delta
    eligible = bool(comparable) and all(c.status == "feasible" for c in candidate)
    passed = eligible and (decision >= cfg.min_score_lift - 1e-12 or (
        abs(decision) <= cfg.min_score_lift + 1e-12 and decision_cut >= cfg.min_time_share_cut - 1e-12
    ))
    counted = [(c, r) for c, r in pairs if c.reference is not None] or pairs
    timeout_lift = sum((c.score if c.reference is not None else float(c.status == "feasible"))
                       for c, r in counted if r.status == "timeout") / len(counted)
    return {
        **detail, "paired": True, "passed": passed, "held_suite_sha256": pair["held_suite_sha256"],
        "incumbent_score": inc_score, "score_delta": round(delta, 6),
        "incumbent_time_share": inc_ts, "time_share_reduction": round(cut, 4),
        "excluded_incumbent_timeouts": timeouts, "timeout_score_contribution": timeout_lift,
        "timeout_lift_share": timeout_lift / delta if delta > 0 else None,
        "raw_objective_delta": raw_delta, "decision_uses_raw": use_raw,
        "decision_delta": decision if eligible else None, "decision_time_share_reduction": decision_cut,
        "jointly_feasible_count": len(both_feasible),
        "paired_rows": [
            {"instance": c.instance, "candidate_score": c.score, "incumbent_score": r.score,
             "candidate_objective": c.objective, "incumbent_objective": r.objective,
             "candidate_time_share": c.time_share, "incumbent_time_share": r.time_share,
             "candidate_status": c.status, "incumbent_status": r.status}
            for c, r in zip(candidate, rows, strict=True)
        ],
    }



# Development-only scale ladder for wang2019_lmts. Ordinary large is fleet 20.
WANG_SCALE_LADDER = ((5, 100), (10, 200), (15, 300), (20, 400), (25, 500))
WANG_LARGE_STRESS = (("degenerate", 40), ("density_extreme", 40), ("tight_cliff", 40), ("numeric_scale", 40))


def _wang_development_stress(problem, workdir: Path, gen_source: str | None, witness_source: str | None,
                             checker: Path, reserved: set, previous: set, split_seed: int,
                             families: dict) -> list[Instance]:
    """Add genuine 5x-25x scale-ups and large stress regimes as development practice cases."""
    if problem.slug != "wang2019_lmts":
        return []
    fallback_path = Path(__file__).with_name("wang_dev_generator.py")

    def load(source):
        namespace: dict = {}
        try:
            exec(compile(source, "gen_instances.py", "exec"), namespace)
        except Exception:
            return None, None
        build = namespace.get("_build")
        if not callable(build):
            return None, None
        try:
            probe = build(1, "scale_up", 5)
        except Exception:
            return None, None
        if not isinstance(probe, dict) or "fleet_size" not in probe:
            return None, None
        return build, namespace.get("witness")

    build = witness = None
    if gen_source and "def _build(" in gen_source:
        build, witness = load(gen_source)
    if build is None and fallback_path.is_file():
        # The run's own generator may use a different _build signature.
        build, witness = load(fallback_path.read_text(encoding="utf-8"))
    if build is None:
        raise RuntimeError("Required wang2019_lmts large development cases are missing: no usable generator")
    folder = workdir / "practice"
    folder.mkdir(exist_ok=True)
    added: list[Instance] = []
    plan = [(f"dev_scaleup_{mult}x_fleet{fleet}", "scale_up", fleet, f"scale/{mult}x")
            for mult, fleet in WANG_SCALE_LADDER]
    plan += [(f"dev_large_{regime}_fleet{fleet}", regime, fleet, f"stress/{regime}_large")
             for regime, fleet in WANG_LARGE_STRESS]
    for index, (stem, regime, fleet, family) in enumerate(plan):
        for attempt in range(6):
            seed = 2026122900 + split_seed % 1000 + index * 10 + attempt
            try:
                data = build(seed, regime, fleet)
                digest = synthesis._digest(data)
                if digest in reserved or digest in previous:
                    continue
                text = json.dumps(data, sort_keys=True, allow_nan=False)
                if callable(witness):
                    with tempfile.TemporaryDirectory(prefix="wang-stress-") as tmp:
                        ip, sp = Path(tmp) / "i.json", Path(tmp) / "s.json"
                        ip.write_text(text)
                        sp.write_text(json.dumps(witness(data), allow_nan=False))
                        verdict = run_checker(checker, ip, sp, timeout=60)
                        if not verdict.feasible:
                            continue
            except Exception:
                continue
            path = folder / f"{stem}_s{seed}.json"
            if path.exists():
                continue
            path.write_text(text)
            reserved.add(digest)
            families[path.stem] = family
            added.append(Instance(path.stem, path))
            break
    missing = [stem for stem, _, _, _ in plan if not any(i.name.startswith(stem + "_s") for i in added)]
    if missing:
        raise RuntimeError("Required wang2019_lmts large development cases are missing: " + ", ".join(missing))
    return added


WANG_HELD_SCALE_LADDER = ((5, 100), (10, 200), (15, 300), (20, 400), (25, 500))


def _wang_heldout_scaleups(problem, private: Path, checker: Path, reserved: set, previous: set,
                           split_seed: int) -> list[Instance]:
    """Private fresh held-out scale-ups (5x-25x of ordinary large) for the final evaluation."""
    if problem.slug != "wang2019_lmts":
        return []
    source = Path(__file__).with_name("wang_dev_generator.py")
    namespace: dict = {}
    exec(compile(source.read_text(encoding="utf-8"), "wang_dev_generator.py", "exec"), namespace)
    build, witness = namespace["_build"], namespace.get("witness")
    folder = private / "heldout"
    folder.mkdir(exist_ok=True)
    added: list[Instance] = []
    for index, (mult, fleet) in enumerate(WANG_HELD_SCALE_LADDER):
        placed = False
        for attempt in range(8):
            seed = 2026124700 + split_seed % 1000 + index * 10 + attempt
            try:
                data = build(seed, "scale_up", fleet)
                digest = synthesis._digest(data)
                if digest in reserved or digest in previous:
                    continue
                text = json.dumps(data, sort_keys=True, allow_nan=False)
                if callable(witness):
                    with tempfile.TemporaryDirectory(prefix="wang-held-") as tmp:
                        ip, sp = Path(tmp) / "i.json", Path(tmp) / "s.json"
                        ip.write_text(text)
                        sp.write_text(json.dumps(witness(data), allow_nan=False))
                        if not run_checker(checker, ip, sp, timeout=60).feasible:
                            continue
            except Exception:
                continue
            path = folder / f"heldout_scaleup_{mult}x_fleet{fleet}_s{seed}.json"
            if path.exists():
                continue
            path.write_text(text)
            reserved.add(digest)
            added.append(Instance(path.stem, path))
            placed = True
            break
        if not placed:
            raise RuntimeError(f"Required wang2019_lmts held-out scale-up {mult}x could not be generated fresh")
    return added

def evaluate_promotion_gates(
    *,
    slug: str,
    snapshot: Path,
    out_root: Path,
    public_ok: bool,
    dev_rows: list[InstanceEval],
    held_rows: list[InstanceEval],
    dev_score: float,
    dev_scores: dict[str, float],
    held_score: float | None,
    held_scores: dict[str, float],
    cfg: AgentConfig,
    held_out_required: bool = True,
    ood_required: bool = False,
    unavailable_buckets: list[str] | None = None,
    allow_unavailable_ood: bool | None = None,
    paired_incumbent: dict | None = None,
    held_suite_sha256: str | None = None,
    confirmation_review: dict | None = None,
) -> dict:
    """Enforce the five promotion gates plus any predeclared confirmation veto.

    paired_incumbent supplies incumbent_sha256, held_suite_sha256 and serialized InstanceEval rows
    from the same holdout. A historical score alone can never authorize replacement.
    """
    all_rows = [*dev_rows, *held_rows]
    timeouts = sum(r.status == "timeout" for r in all_rows)
    max_rss = max((float(r.peak_rss_mb) for r in all_rows), default=0.0)
    g1_ok = bool(public_ok and max_rss < cfg.max_rss_mb)

    # Gate 2: dev failures count, but dev coverage cannot substitute for a missing holdout.
    def bucket_name(row: InstanceEval) -> str:
        return row.instance.removeprefix("ood_").rsplit("_", 2)[0]

    ood_buckets: dict[str, bool] = {}
    held_buckets = {bucket_name(r) for r in held_rows if r.instance.startswith("ood_")}
    dev_ood_failures = [r.instance for r in dev_rows if r.instance.startswith("ood_") and r.status != "feasible"]
    dev_failures = [r.instance for r in dev_rows if r.status != "feasible"]
    for r in all_rows:
        if r.instance.startswith("ood_"):
            bucket = bucket_name(r)
            ood_buckets[bucket] = ood_buckets.get(bucket, True) and r.status == "feasible"
    unavailable = list(unavailable_buckets or [])
    allow = cfg.allow_unavailable_ood if allow_unavailable_ood is None else allow_unavailable_ood
    waived = unavailable if ood_required and allow else []
    available_buckets = [b for b in synthesis.OOD_BUCKETS if b not in unavailable] if ood_required else []
    missing_buckets = [b for b in available_buckets if b not in held_buckets]
    held_all_feas = all(r.status == "feasible" for r in held_rows) if held_rows else not held_out_required
    held_positive = (held_score is not None and held_score > 0) if held_rows else not held_out_required
    g2_ok = (not timeouts and held_all_feas and held_positive and not dev_ood_failures and not dev_failures
             and not missing_buckets
             and not (ood_required and unavailable and not allow))

    # Gate 3: one-sided overfitting gap <= 0.05 when both dev and held-out are reference-scored.
    # A solver that scores better on held-out than on dev is not overfitting.
    ref_scored = ("official" in dev_scores) and ("official" in held_scores) and (held_score is not None)
    gap = max(0.0, float(dev_score) - float(held_score)) if ref_scored else None
    g3_ok = (gap <= cfg.max_generalization_gap + 1e-9) if gap is not None else True

    # Gate 4: compare only paired held-out measurements.
    incumbent_solver = out_root / slug / "solve.py"
    improvement = _incumbent_improvement(
        incumbent_solver, held_rows, held_score, paired_incumbent, held_suite_sha256, cfg,
        confirmed_time_cut=(confirmation_review or {}).get("paired_time_share_cut"))

    # Gate 5: compatible, bounded solver with a daemon watchdog unless explicitly waived.
    audit_report = audit_dir(snapshot)
    solver = snapshot / "solve.py"
    watchdog = audit_watchdog(solver.read_bytes() if solver.is_file() else b"")
    total_bytes = sum(p.stat().st_size for p in snapshot.rglob("*") if p.is_file())
    g5_ok = (audit_report["passed"] and total_bytes <= MAX_SOLVER_BYTES
             and (watchdog["passed"] or not cfg.require_watchdog))

    gates = {
        "public_and_rss": {"passed": g1_ok, "public_ok": public_ok, "max_rss_mb": round(max_rss, 1), "limit_mb": cfg.max_rss_mb},
        "ood_zero_tolerance": {
            "passed": g2_ok,
            "held_out_count": len(held_rows),
            "timeouts": timeouts,
            "all_feasible": not timeouts and held_all_feas and not dev_ood_failures,
            "dev_ood_failures": dev_ood_failures,
            "dev_failures": dev_failures,
            "waived_buckets": waived,
            "held_out_score": held_score,
            "ood_buckets": ood_buckets,
            "missing_buckets": missing_buckets,
            "unavailable_buckets": unavailable,
            "available_buckets": available_buckets,
            "held_out_required": held_out_required,
            "ood_required": ood_required,
        },
        "generalization_gap": {
            "passed": g3_ok,
            "reference_scored": ref_scored,
            "gap": round(gap, 6) if gap is not None else None,
            "limit": cfg.max_generalization_gap,
        },
        "incumbent_improvement": improvement,
        "audit_compat": {
            "passed": g5_ok,
            "watchdog": {**watchdog, "required": cfg.require_watchdog},
            "audit_passed": bool(audit_report["passed"]),
            "bytes": total_bytes,
            "limit_bytes": MAX_SOLVER_BYTES,
            "problems": audit_report.get("problems", []),
        },
    }
    # Gate 4 watchdog upgrade: an incumbent without a daemon os._exit watchdog can be replaced by a
    # candidate that has one and is not worse than the paired incumbent by more than 1e-5, provided
    # every other gate passes. Only a verified paired comparison can authorize this.
    if (not improvement["passed"] and improvement.get("paired") and incumbent_solver.is_file()
            and not improvement["excluded_incumbent_timeouts"]
            and g1_ok and g2_ok and g3_ok and g5_ok and watchdog["passed"]):
        try:
            incumbent_watchdog = audit_watchdog(incumbent_solver.read_bytes())
        except OSError:
            incumbent_watchdog = {"passed": True}
        delta = improvement["decision_delta"]
        if (not incumbent_watchdog["passed"] and delta is not None
                and delta >= -WATCHDOG_UPGRADE_TOLERANCE - 1e-12):
            improvement.update(passed=True, watchdog_upgrade=True,
                               incumbent_watchdog_passed=False,
                               watchdog_upgrade_tolerance=WATCHDOG_UPGRADE_TOLERANCE)
    if confirmation_review is not None:
        gates["confirmation"] = confirmation_review
    failed = [name for name, g in gates.items() if not g["passed"]]
    return {"passed": not failed, "failed_gates": failed, "gates": gates}


def _cfg_dict(cfg: AgentConfig, winner: dict) -> dict:
    d = asdict(cfg)
    d.update(backend=winner["provider"], model=winner["model"], effort=winner["effort"],
             requested_backend=cfg.backend)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


def _dev_scales(rows: list[InstanceEval]) -> dict[str, float | None]:
    """Prefer the observed magnitude, then a matched reference. Leave scale-free zeros pending."""
    return {r.instance: next((abs(x) for x in (r.objective if r.status == "feasible" else None, r.reference)
                              if x and math.isfinite(x)), None) for r in rows}


def _advance_scales(scales: dict[str, float | None], rows: list[InstanceEval], history: list) -> bool:
    """Freeze each scale once. Discard stall evidence across the first informative observation."""
    changed = False
    for name, scale in _dev_scales(rows).items():
        if name not in scales or (scales[name] is None and scale is not None):
            scales[name] = scale
            changed = True
    if changed:
        history.clear()
    return changed


def _rescore(rows_by_id: dict[str, list[InstanceEval]], direction: str,
             scales: dict[str, float | None] | None = None) -> dict[str, dict[str, float]]:
    """Stable per-row utility. A later extreme or sign change cannot move an earlier candidate."""
    baseline = next(iter(rows_by_id.values()), [])
    scales = dict(scales) if scales is not None else _dev_scales(baseline)
    if None in scales.values():
        for rows in rows_by_id.values():
            _advance_scales(scales, rows, [])
    expected = {r.instance: r.public for r in baseline}
    sign = 1 if normalize_direction(direction) == "max" else -1
    utilities = {}
    for cid, rows in rows_by_id.items():
        if len(rows) != len(expected) or {r.instance: r.public for r in rows} != expected:
            raise ValueError("Development comparisons require unique, matched rows")
        utilities[cid] = {}
        for r in rows:
            x, scale = r.objective, scales[r.instance]
            value = 0.0
            if r.status == "feasible" and x == 0:
                value = 0.5
            elif r.status == "feasible" and x is not None and math.isfinite(x):
                if scale is None or scale <= 0 or not math.isfinite(scale):
                    raise ValueError("Expected a positive finite development scale")
                # 0.5 + 0.5 * sign*x/(scale+abs(x)), without overflow or negative-tail cancellation.
                small = min(scale, abs(x)) / max(scale, abs(x))
                tail = (small if abs(x) > scale else 1.0) / (2 * (1 + small))
                value = 1 - tail if sign * x > 0 else tail
            utilities[cid][r.instance] = value
    return utilities


def _scores(rows: list[InstanceEval], pairwise: dict[str, float] | None = None) -> dict[str, float]:
    """Report each scale separately. A single held-out solver has no pairwise comparator."""
    scores = {}
    official = [r.score for r in rows if r.reference is not None and r.score is not None]
    if official:
        scores["official"] = mean(official)
    unreferenced = [r for r in rows if r.reference is None]
    if unreferenced:
        if pairwise is None:
            scores["unreferenced_feasible_rate"] = mean(r.status == "feasible" for r in unreferenced)
        else:
            scores["pairwise"] = mean(pairwise[r.instance] for r in unreferenced)
    return scores


def summary_text(results: list[InstanceEval], scores: dict[str, float]) -> str:
    feas = sum(r.status == "feasible" for r in results)
    metrics = [f"{name.replace('_', ' ')} {score:.4f}" for name, score in scores.items()]
    return ", ".join([f"{feas}/{len(results)} feasible", *metrics, f"mean time share {mean(r.time_share for r in results):.3f}"])


@dataclass
class _Candidate:
    snapshot: Path
    entry: dict
    dev: list[InstanceEval]
    pairwise: dict[str, float] = field(default_factory=dict)

    @property
    def public_ok(self) -> bool:
        return all(row.status == "feasible" for row in self.dev if row.public)

    def update(self, pairwise: dict[str, float], time_limit: int, *, utilities: dict[str, float],
               score_only: bool = False, panel=None) -> None:
        # Public examples gate the result. Only use them for scoring in a public-only smoke test.
        self.pairwise = {r.instance: pairwise[r.instance] for r in self.dev if r.reference is None}
        development = [r for r in self.dev if not r.public] or self.dev
        scores = _scores(development, self.pairwise)
        dev_score = scores.get("official", scores.get("pairwise", 0.0)) if self.public_ok else 0.0
        utility = mean(utilities[r.instance] for r in development) if self.public_ok else 0.0
        if panel and panel.identities:
            selection = panel.selection(self.dev, utilities)
            self.entry["development_selection"] = selection
            utility = selection["utility"] if self.public_ok else 0.0
        elif score_only and "official" in scores:
            # Some legacy evaluators supply only scores for referenced observations.
            utility = dev_score
        feasible_rate = mean(r.status == "feasible" for r in self.dev)
        # Successful rows carry the actual per-instance denominator, including mixed public limits.
        max_wall_ratio = max((r.time_share if r.status == "feasible" else r.runtime_s / time_limit
                              for r in self.dev), default=0.0)
        self.entry.update(
            dev_score=dev_score, dev_scores=scores,
            summary=summary_text(development, scores) + f", fixed-scale utility {utility:.6f}",
            feasible_rate=feasible_rate, max_wall_ratio=max_wall_ratio,
            dev_deadlines=deadline_profile(self.dev),
            dev_margin_fraction={r.instance: r.margin_fraction for r in self.dev},
            dev_utility=utility,
            raw_dev_score=mean(pairwise[r.instance] for r in development) if self.public_ok else 0.0,
            key=dev_rank(utility, self.public_ok, feasible_rate, max_wall_ratio, self.entry["iteration"]),
            eval=[{**r.to_dict(), "pairwise_score": self.pairwise.get(r.instance),
                   "raw_relative": pairwise[r.instance], "utility": utilities[r.instance]} for r in self.dev],
        )

    def record(self, time_limit: int, root: Path) -> CandidateRecord:
        return CandidateRecord(
            id=self.snapshot.name, generation=self.entry["generation"], paradigm=self.entry["paradigm"],
            solver_path=root.resolve() / self.snapshot.name / "solve.py", dev_score=self.entry["dev_score"],
            parent_ids=self.entry["parent_ids"], public_ok=self.public_ok, iteration=self.entry["iteration"],
            feasible_rate=self.entry["feasible_rate"], max_wall_ratio=self.entry["max_wall_ratio"],
            bottleneck_summary=EvolutionaryArchive.summarize_bottlenecks(self.dev, time_limit),
            backend_name=self.entry["backend"], metadata={"solve_py_sha256": self.entry["solve_py_sha256"],
                                                         "raw_dev_score": self.entry["raw_dev_score"],
                                                         "dev_utility": self.entry["dev_utility"]},
        )


def _write_archive(candidates: dict[str, _Candidate], cfg: AgentConfig, workdir: Path) -> EvolutionaryArchive:
    # Records are immutable. Rebuild from the current scores so stale incumbents cannot remain elites.
    archive = EvolutionaryArchive()
    for candidate in candidates.values():
        archive.add_candidate(candidate.record(cfg.time_limit, workdir))
    (workdir / "archive.json").write_text(json.dumps(archive.to_dict(), indent=2) + "\n")
    return archive


SEED_NOTE = "- `seed/solve.py`: the original incumbent for this run\n"


def _task(problem: Problem, cfg: AgentConfig, workdir: Path, public: list[Instance]) -> str:
    sizes = ", ".join(f"{i.name} {i.path.stat().st_size // 1024} KB" for i in public)
    seed_note = SEED_NOTE if (workdir / "seed" / "solve.py").exists() else ""
    if problem.slug == "nagy2015":
        seed_note += "- Read notes/route_portfolio.md for this pickup and delivery experiment.\n"
    task = prompts.TASK.format(
        slug=problem.slug, sizes=sizes, quick_limit=cfg.quick_limit, seed_note=seed_note, time_limit=cfg.time_limit,
        packages=prompts.PACKAGES, python=prompts.local_python(), direction=problem.direction, description=problem.text("problem_description.txt"),
        instance_schema=problem.text("instance_schema.json"), solution_schema=problem.text("solution_schema.json"))
    if cfg.guidance_file is not None:
        task += "\n\n## Additional development guidance\n" + cfg.guidance_file.read_text(encoding="utf-8")
    return task


def _feedback(candidate: _Candidate, best: _Candidate, cfg: AgentConfig) -> str:
    return prompts.FEEDBACK.format(
        time_limit=cfg.time_limit, quick_limit=cfg.quick_limit, table=prompts.format_table(candidate.dev, candidate.pairwise),
        summary=candidate.entry["summary"],
        best_iter=best.entry["iteration"], best_summary=best.entry["summary"],
        advice=prompts.advice_for(candidate.dev, cfg.time_limit))


def _stage_seed(workdir: Path, cfg: AgentConfig, held_names: list[str]) -> None:
    """Do not expose a contaminated seed via the filesystem, even for oversized seeds."""
    if not cfg.seed_from:
        return
    src = Path(cfg.seed_from)
    if src.is_symlink() or (src / "solve.py").is_symlink() or not (src / "solve.py").is_file():
        return
    identifiers = [name.encode() for name in held_names if name]
    files = {}
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if (any(part in SKIP_NAMES or part == "provenance.json" for part in rel.parts)
                or path.suffix in SKIP_SUFFIXES or path.is_symlink() or not path.is_file()):
            continue
        data = path.read_bytes()
        filename = os.fsencode(rel)
        if any(name in filename or name in data for name in identifiers):
            warnings.warn("Private identifier in seed. Starting without a seed.", stacklevel=2)
            return
        files[rel] = data
    for rel, data in files.items():
        target = workdir / "seed" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _stage_partner(src: Path, artifacts: Path, held_names: list[str]) -> Path:
    """Freeze the solver package without provenance or private identifiers."""
    if not (src / "solve.py").is_file():
        raise ValueError("partner_from must be a folder containing solve.py")
    snapshot = artifacts / "partner"
    _copy_solver(src, snapshot)
    identifiers = [name.encode() for name in held_names if name]
    for path in snapshot.rglob("*"):
        data = path.read_bytes() if path.is_file() else b""
        if any(name in path.name.encode() or name in data for name in identifiers):
            raise ValueError("Private identifier in partner solver")
    return snapshot


def _helper_hashes(snapshot: Path) -> dict[str, str]:
    # Two methods may use the same launcher. Ignore incidental non-code differences.
    return {path.relative_to(snapshot).as_posix(): sha256_file(path)
            for path in sorted(snapshot.rglob("*.py")) if path != snapshot / "solve.py" and path.is_file()}


def _python_hashes(folder: Path) -> tuple[str | None, dict[str, str]]:
    solver = folder / "solve.py"
    return (sha256_file(solver) if solver.is_file() else None, _helper_hashes(folder))


def _run_solver(backend, prompt, workdir, log_path, *, session_id=None, on_timeout):
    """Capture the starting code and handle a timeout while the actual edit is still available."""
    folder = workdir / "candidate"
    _check_solver_links(folder)
    start = _python_hashes(folder)
    result = backend.run(prompt, workdir, solver=True, session_id=session_id, log_path=log_path)
    if (on_timeout is not None and not result.ok and not result.usage_limited
            and "timed out" in (result.error or "").lower()):
        on_timeout(folder, result, start)
    return result


def _save_timeout(entry: dict, dest: Path, parents: list[Path], folder: Path, result: BackendResult,
                  start: tuple[str | None, dict[str, str]]) -> None:
    """Freeze the actual edit before its workspace goes away. Validate only the saved bytes."""
    dest.mkdir(parents=True)
    saved = dest / "candidate"
    digest, changed, reason = None, False, None
    try:
        _copy_solver(folder, saved)
    except ValueError:
        reason = "symlink"
    except (FileNotFoundError, NotADirectoryError):
        reason = "missing_candidate"
    except OSError:
        reason = "copy_error"
    else:
        code = _python_hashes(saved)
        digest, helpers = code
        changed = code != start and all(code != _python_hashes(parent) for parent in parents)
        if not digest:
            reason = "missing_solve_py"
        elif not changed:
            reason = "unchanged"
        else:
            # Never import the solver or leave bytecode in its package.
            try:
                with tempfile.TemporaryDirectory(prefix="forlab-compile-") as tmp:
                    for name in ("solve.py", *helpers):
                        py_compile.compile(str(saved / name), cfile=str(Path(tmp) / "check.pyc"), doraise=True)
            except (py_compile.PyCompileError, OSError, ValueError):
                reason = "compile_error"
    metadata = {"iteration": entry["iteration"], "error": result.error, "timestamp": dt.datetime.now(dt.UTC).isoformat(),
                "solve_py_sha256": digest, "changed": changed, "reason": reason}
    (dest / "timeout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    entry.update(agent_timeout=True, timed_out_candidate_evaluated=False, timeout_reason=reason)


def _reset_candidate(folder: Path, source: Path | None) -> None:
    """Replace the whole edit, including any unsafe links, without merging stale helpers."""
    with tempfile.TemporaryDirectory(prefix="forlab-discard-", dir=folder.parent) as tmp:
        if folder.is_symlink() or folder.exists():
            folder.rename(Path(tmp) / "candidate")
        if source is None:
            folder.mkdir()
        else:
            _copy_solver(source, folder)


def _seed_prompt(source: bytes) -> str:
    instruction = (
        "Start from this incumbent in `candidate/solve.py`. Keep it correct and improve score and/or reduce "
        "time share. Do not rewrite from scratch."
    )
    if len(source) <= 60_000:
        return f"{instruction}\n\nIncumbent source\n```python\n{source.decode(errors='replace')}\n```"
    return f"Copy `seed/solve.py` into `candidate/solve.py` before editing. {instruction}"


def _fresh_island(backend, prompt, workdir, log_path, *, sources=None, on_timeout=None):
    """Expose only practice material and explicitly selected immutable parent snapshots."""
    folders = ("problem", "instances", "practice", "notes")
    files = ("quicktest.py", "SLUG", "QUICK_LIMIT")
    # copytree's ignore callback covers descendants only. An earlier call can
    # also redirect a top-level input to an unrelated parent or history file.
    if any((workdir / name).is_symlink() for name in (*folders, *files, "candidate")):
        raise ValueError("symbolic link in island workspace")
    with tempfile.TemporaryDirectory(prefix="forlab-island-", dir=workdir.parent) as temporary:
        clean = Path(temporary)
        for name in folders:
            if (workdir / name).is_dir():
                shutil.copytree(workdir / name, clean / name, ignore=lambda root, entries: [
                    entry for entry in entries if (Path(root) / entry).is_symlink()])
        for name in files:
            if (workdir / name).is_file():
                shutil.copyfile(workdir / name, clean / name)
        if sources:
            for key, snapshot in sources.items():
                _copy_solver(snapshot, clean / key)
            _copy_solver(clean / next(iter(sources)), clean / "candidate")
        else:
            (clean / "candidate").mkdir()
        result = _run_solver(backend, prompt, clean, log_path, on_timeout=on_timeout)
        if result.ok and (clean / "candidate" / "solve.py").is_file():
            _copy_solver(clean / "candidate", clean / "export")
            shutil.copytree(clean / "export", workdir / "candidate", dirs_exist_ok=True)
        return result


def _search(cfg: AgentConfig, backend: _CheckedBackend, workdir: Path, artifacts: Path, task: str, direction: str,
            evaluate, dev: list[Instance], *, panel=None, bounds=None,
            run_dir: Path | None = None) -> tuple[list[dict], dict[str, _Candidate], str | None]:
    history: list[dict] = []
    candidates: dict[str, _Candidate] = {}
    stopped = None
    archive = EvolutionaryArchive()
    session_id = None
    prompt = task
    timeout_root = run_dir or artifacts
    if override := os.environ.get("FORLAB_TIMEOUT_SAVE_ROOT"):
        timeout_root = Path(override) / timeout_root.parent.name / timeout_root.name
    # Later calls may edit workdir/seed. Cooperating islands need the original package.
    seed = None
    if (workdir / "seed/solve.py").is_file():
        _copy_solver(workdir / "seed", artifacts / "seed")
        seed = (artifacts / "seed/solve.py").read_bytes()
    seed_digest = hashlib.sha256(seed).hexdigest() if seed is not None else None
    population = cfg.population_size if cfg.evolutionary else 1
    gen_summaries = []
    scales = {}

    def update_scores(candidate: _Candidate) -> bool:
        """Score every development snapshot on the same rows, including after escalation."""
        if panel:
            for name, target in panel.anchors.items():
                if target.objective:
                    scales[name] = abs(target.objective)
        if _advance_scales(scales, candidate.dev, gen_summaries):
            candidate.entry["dev_scales"] = scales.copy()
        utilities = _rescore({cid: c.dev for cid, c in candidates.items()}, direction, scales)
        # Keep legacy ratio-to-best diagnostics separate from ranking and stall detection.
        columns = {r.instance: {} for r in candidate.dev}
        for cid, c in candidates.items():
            for r in c.dev:
                columns[r.instance][cid] = {r.instance: r.objective if r.status == "feasible" else None}
        ratios = {name: rank_candidates_pairwise(col, direction) for name, col in columns.items()}
        score_only = not any(r.reference is not None and r.objective is not None and not r.public
                             for c in candidates.values() for r in c.dev)
        if not any(not r.public for r in candidate.dev):
            score_only = not any(r.objective is not None for c in candidates.values() for r in c.dev)
        for cid, c in candidates.items():
            c.update({name: values[cid] for name, values in ratios.items()}, cfg.time_limit,
                     utilities=utilities[cid], score_only=score_only, panel=panel)
            if panel:
                c.entry["paired_dev"] = panel.comparison(c.dev)
        return score_only

    if cfg.partner_from is not None:
        partner = _stage_partner(Path(cfg.partner_from), artifacts, backend.held_out_names)
        entry = {"iteration": 0, "generation": 0, "paradigm": PARADIGMS[0], "backend": "external",
                 "parent_ids": [], "solve_py_sha256": sha256_file(partner / "solve.py"),
                 "helper_sha256": _helper_hashes(partner)}
        candidates["partner"] = _Candidate(partner, entry, evaluate(partner, dev))
        update_scores(candidates["partner"])

    # Only generated children can become elites or supply the next generation.
    children: dict[str, _Candidate] = {}
    for it in range(1, cfg.iterations * population + 1):
        generation = (it - 1) // population + 1
        cooperation = None
        if cfg.evolutionary and panel:
            if it == 1 and cfg.partner_from is not None:
                cooperation = panel.complement(candidates, seed_digest)
            elif it == population + 1:
                cooperation = panel.complement(children, seed_digest)
        seeded = it == 1 and seed is not None and not cooperation
        fresh = cfg.evolutionary and generation == 1 and not seeded and not cooperation
        entry = {"iteration": it, "generation": generation, "dev_score": None, "held_out_score": None,
                 "warm_started": seeded, "seed_from": str(cfg.seed_from) if seeded else None,
                 "parent_ids": list(children)[-1:]}
        if cfg.evolutionary:
            # Reserve the first two independent formulations for exact and decomposed search by default.
            offset = 1 if seed is not None and population > 1 else 0
            paradigm = cfg.paradigms[(it - 1 - offset) % len(cfg.paradigms)]
            if cooperation:
                base_id, partner_id, opportunity = cooperation
                parents = [candidates[key].record(cfg.time_limit, workdir)
                           for key in (base_id, partner_id) if key != "seed"]
                entry["cooperative_opportunity"] = opportunity
            elif generation == 1:
                parents = []
            elif generation == 2 and archive.islands[paradigm].candidates:
                parents = archive.islands[paradigm].elites(1)
            else:
                parents = archive.select_parents(paradigm, k=2 if it % 2 else 1, cross_island=True)
            reflection = "No development results yet."
            if parents:
                parent = candidates[parents[-1 if cooperation else 0].id]
                reflection = prompts.format_table(parent.dev, parent.pairwise) + "\n" + prompts.advice_for(parent.dev, cfg.time_limit)
            # An incumbent predates the search. A first-feasible anchor belongs to a
            # sibling and must stay out of the other independent starting prompts.
            if panel and (parents or (panel.anchors and panel.first_feasible is None)):
                completed = (c.dev for c in candidates.values()) if parents else ()
                measured = panel.feedback(parent.dev if parents else (), bounds, archive=completed)
                if measured:
                    reflection = reflection + "\n" + measured if parents else measured
            base = task.replace(SEED_NOTE, "") if fresh else task
            prompt = prompts.build_evolution_prompt(parents, reflection, paradigm, formulation=cfg.formulation,
                                                    base_prompt=base, warm_start=seeded, cooperative=bool(cooperation))
            entry.update(paradigm=paradigm, parent_ids=[p.id for p in parents], fresh_start=fresh)
            # Start from the selected elite, never from an unrelated island's last edit or session.
            if cooperation:
                entry["parent_ids"] = [base_id, partner_id]
            elif parents:
                shutil.copytree(artifacts / parents[0].id, workdir / "candidate", dirs_exist_ok=True)
            session_id = None

        if seeded:
            shutil.copytree(artifacts / "seed", workdir / "candidate", dirs_exist_ok=True)
            prompt += "\n\n" + _seed_prompt(seed)

        # Diagnostics from the evaluation harness can contain local paths.
        prompt = prompt.replace(str(paths.ROOT.resolve()), "[repo]")
        (workdir / f"prompt-{it}.md").write_text(prompt)
        t0 = time.monotonic()
        log_path = workdir / f"agent-{it}.log"
        folder = workdir / "candidate"
        timeout_dir = timeout_root / "timeout-candidates" / f"iter-{it}"
        sources = {k: artifacts / k for k in entry["parent_ids"]}
        if seeded or (not cfg.evolutionary and seed is not None and not children):
            sources["seed"] = artifacts / "seed"
        save_timeout = partial(_save_timeout, entry, timeout_dir, list(sources.values()))
        if cooperation or (fresh and it > 1):
            res = _fresh_island(backend, prompt, workdir, log_path, sources=sources, on_timeout=save_timeout)
        else:
            res = _run_solver(backend, prompt, workdir, log_path, session_id=session_id, on_timeout=save_timeout)
        timed_out = entry.get("agent_timeout", False)
        session_id = None if timed_out else res.session_id or session_id
        entry.update(
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), agent_ok=res.ok,
            agent_seconds=round(time.monotonic() - t0, 1), cost_usd=res.cost_usd,
            reply=res.text[-2000:], error=res.error, session_id=session_id,
            backend=backend.provider.name, provider=getattr(backend.provider, "active_name", backend.provider.name),
            model=getattr(backend.provider, "model", None), effort=getattr(backend.provider, "effort", None), eval=None,
        )
        history.append(entry)
        if res.usage_limited:
            entry["stopped"] = stopped = "usage_limit"
            break
        if timed_out:
            if entry["timeout_reason"]:
                # Evolutionary calls select new parents each turn. Linear calls resume from the last valid input.
                previous = None if cfg.evolutionary else next(iter(sources.values()), None)
                _reset_candidate(folder, previous)
                prompt = task
                continue
            _reset_candidate(folder, timeout_dir / "candidate")
        elif not res.ok:
            # A failed call may leave the previous solver or a pre-populated parent in place.
            entry["stopped"] = stopped = "backend_error"
            break
        if not (folder / "solve.py").is_file():
            prompt = "There is no candidate/solve.py yet. Write it now, following the task above."
            continue

        # Keep the exact bytes evaluated on dev outside the writable agent workspace.
        snap = artifacts / f"iter-{it}"
        _copy_solver(folder, snap)
        if cfg.evolutionary:
            folder.rename(workdir / snap.name)
            folder.mkdir()
        entry["solve_py_sha256"] = sha256_file(snap / "solve.py")
        if panel and cfg.evolutionary and generation == 1:
            entry["helper_sha256"] = _helper_hashes(snap)
        inputs = {cid: seed_digest if cid == "seed" else candidates[cid].entry["solve_py_sha256"] for cid in sources}
        entry["input_sha256"] = inputs
        entry["identical_solve_py_inputs"] = [k for k, v in inputs.items() if v == entry["solve_py_sha256"]]
        candidate = _Candidate(snap, entry, evaluate(snap, dev))
        if timed_out:
            entry["timed_out_candidate_evaluated"] = True
        candidates[snap.name] = candidate
        flat = False
        if panel:
            panel.anchor_first(snap.name, candidate.dev)
            if it % population == 0:
                before = len(dev)
                spread = panel.escalate(dev, candidates, evaluate)
                entry["development_spread"] = spread
                if len(dev) != before:
                    gen_summaries.clear()
                flat = spread["saturated"] and panel.exhausted
        score_only = update_scores(candidate)
        children[snap.name] = candidate
        (workdir / "history.json").write_text(json.dumps(history, indent=2))
        if cfg.evolutionary:
            archive = _write_archive(children, cfg, workdir)
        else:
            best = max(children.values(), key=lambda c: c.entry["key"])
            prompt = _feedback(candidate, best, cfg)
            if timed_out:
                # Feedback normally assumes the previous session still has the original task.
                prompt = task + "\n\n" + prompt
        # Even unanimous children can trade wins with the frozen incumbent.
        if flat and not (cfg.evolutionary and it == population and cfg.iterations > 1
                         and panel.complement(children, seed_digest)):
            stopped = "development_saturated"
            break
        if it % population == 0:
            cur_best = max(children.values(), key=lambda c: c.entry["key"])
            cur_ts = mean(r.time_share for r in cur_best.dev) if cur_best.dev else 1.0
            gen_summaries.append({"best_score": cur_best.entry["dev_utility"], "best_time_share": cur_ts})
            if "official" in cur_best.entry.get("dev_scores", {}):
                # Local slope at |x| = scale is 1/8, divided by three within a panel tier.
                stop_now, reason = reference.should_early_stop(
                    gen_summaries, mean_time_share=cur_ts,
                    min_score_lift=0.0005 / 24 if panel else (0.0005 if score_only else 0.0005 / 8),
                )
            else:
                stop_now, reason = False, None
            if stop_now and it < cfg.iterations * population:
                entry["early_stop_reason"] = reason
                stopped = reason
                break
    return history, candidates, stopped


def _publish_run(workdir: Path, artifacts: Path, run_dir: Path) -> None:
    """Publish frozen solver snapshots and public/dev inputs and logs after the last backend call."""
    # A timeout may already have saved an edit here during search.
    shutil.copytree(artifacts, run_dir, dirs_exist_ok=True)
    for name in ("problem", "instances", "practice", "notes"):
        source = workdir / name
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, run_dir / name, ignore=lambda root, names: [
                n for n in names if (Path(root) / n).is_symlink() or n == "__pycache__"
            ])
    for pattern in ("SLUG", "QUICK_LIMIT", "quicktest.py", "prompt-*.md", "agent-*.log"):
        for source in workdir.glob(pattern):
            if source.is_file() and not source.is_symlink():
                shutil.copyfile(source, run_dir / source.name)


def run_agent(slug: str, cfg: AgentConfig, backend: Backend | None = None) -> dict:
    mem = mem_available_mb()
    if mem < cfg.min_mem_mb:
        return {"slug": slug, "stopped": "low_memory", "mem_available_mb": mem, "best": None}
    if cfg.held_out < 0:
        raise ValueError("held_out must be nonnegative")
    if cfg.evolutionary and (cfg.population_size < 1 or not cfg.paradigms or set(cfg.paradigms) - set(PARADIGMS)):
        raise ValueError("evolutionary search needs a positive population_size and valid paradigms")
    if not SLUG_RE.fullmatch(slug):
        raise ValueError(f"unsafe problem slug {slug!r}")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    runs_root = cfg.runs_root or paths.RUNS / "agent"
    run_dir = runs_root / slug / stamp
    evidence = runs_root / ".evaluation-private" / slug / stamp
    policy = confirmation.Policy(always=cfg.confirm_all)
    problem = load_problem(slug, tasks_dir=cfg.tasks_dir)
    requested_time_limit = cfg.time_limit
    effective_time_limit = cfg.time_limit if cfg.time_limit is not None else problem.time_limit_s
    effective_formulation = cfg.formulation or problem.formulation_type
    target_root = cfg.out_root or paths.ALGORITHMS
    incumbent_root = cfg.incumbent_root or target_root
    incumbent = incumbent_root / slug
    seed_from = cfg.seed_from
    if seed_from is None and cfg.warm_start and (incumbent / "solve.py").is_file():
        seed_from = str(incumbent)
    cfg = replace(cfg, time_limit=effective_time_limit, formulation=effective_formulation, seed_from=seed_from,
                  quick_limit=quick_limit(min(cfg.quick_limit, effective_time_limit)))
    overrides = reference.load_references(cfg.reference_override, strict=True) if cfg.reference_override else {}
    provider = backend or cfg.build_backend(slug)
    selected = problem.instances if cfg.eval_instances is None else [problem.instance(n) for n in cfg.eval_instances]
    public = [i for i in selected if i.public]
    prior_practice, prior_held = _previous_case_digests(runs_root, slug)
    previous = prior_practice | prior_held
    dev, held, withheld, generated_digests = _benchmark_split(selected, cfg.split_seed, prior_held)
    practice, frozen = _stress_plan(slug, cfg)
    names = [i.name for i in selected + practice + frozen]
    if len(names) != len(set(names)):
        raise ValueError("generated and benchmark instance names must be distinct")
    checked = _CheckedBackend(provider, withheld + [i.name for i in held + frozen])
    # MockBackend only produces solve.py. Synthesis has its own deterministic offline implementations.
    synth_backend = None if isinstance(provider, MockBackend) else checked
    temp_root = Path(tempfile.gettempdir()).resolve()
    if temp_root.is_relative_to(paths.ROOT.resolve()):
        temp_root = Path("/tmp")
    with (
        tempfile.TemporaryDirectory(prefix=f"forlab-work-{slug}-", dir=temp_root) as workspace,
        tempfile.TemporaryDirectory(prefix="forlab-frozen-", dir=temp_root) as tmp,
    ):
        workdir, private = Path(workspace), Path(tmp)
        artifacts = private / "artifacts"
        artifacts.mkdir()
        examples = prepare_workdir(slug, cfg, workdir, problem)
        synthesis_status: dict = {"mode": "builtin" if slug in generators.KINDS else "standard",
                                  "llm_succeeded": False, "error": None, "warnings": [], "buckets": {}}
        witness_source: str | None = None
        gen_source: str | None = None
        try:
            extra_dev, extra_held = [], []
            try:
                extra_dev, extra_held = _generate(problem, synth_backend, workdir, private, practice, frozen,
                                                  generated_digests, previous_digests=previous)
                synth_mod = private / "synthesis" / "gen_instances.py"
                if synth_mod.is_file():
                    src_txt = synth_mod.read_text(encoding="utf-8")
                    gen_source = src_txt
                    if "def witness(" in src_txt:
                        witness_source = src_txt
                        synthesis_status["llm_succeeded"] = True
                        synthesis_status["mode"] = "llm_witness"
            except synthesis.SynthesisError as exc:
                msg = f"Synthetic stress generation failed for {slug}: {exc}"
                warnings.warn(msg, stacklevel=2)
                synthesis_status["error"] = str(exc)
                synthesis_status["warnings"].append(msg)
                extra_dev, extra_held = [], []
            families = {case.name: "native" for case in extra_dev}
            coverage = regimes.augment(problem, practice, workdir, extra_dev, generated_digests,
                                       gen_source, witness_source)
            for case in extra_dev:
                families.setdefault(case.name, "regime")
            (artifacts / "development_coverage.json").write_text(json.dumps(coverage, indent=2))
            if coverage.get("missing_large") or coverage.get("missing_sizes") or coverage.get("declared") is False:
                synthesis_status["warnings"].append("Incomplete development coverage. See development_coverage.json")
            # Retries change the realized seeds. Guard the actual files before any more model calls.
            checked.held_out_names[:] = withheld + [i.name for i in held + extra_held]
            expanded_names = [i.name for i in selected + extra_dev + extra_held]
            if len(set(expanded_names)) != len(expanded_names):
                raise ValueError("Development variant name collision")
            # Always supplement with the 5-bucket adversarial OOD suite, including when
            # the ordinary generator succeeded and for all built-in problems.
            if cfg.ood_fallback:
                suite = synthesis.synthesize_ood_suite(
                    problem,
                    private / "ood_synthesis",
                    backend=None,
                    seed=cfg.split_seed,
                    dev_dir=workdir / "practice",
                    held_out_dir=private / "heldout",
                    gen_source=gen_source,
                    witness_source=witness_source,
                    reserved_digests=generated_digests,
                    previous_digests=previous,
                )
                known = {i.name for i in extra_dev + extra_held}
                for case in suite.dev:
                    for bucket in synthesis.OOD_BUCKETS:
                        if case.name in suite.buckets.get(bucket, ()):
                            families.setdefault(case.name, f"stress/{bucket}")
                extra_dev = extra_dev + [i for i in suite.dev if i.name not in known]
                extra_held = extra_held + [i for i in suite.held_out if i.name not in known]
                if suite.witness_source and witness_source is None:
                    witness_source = suite.witness_source
                synthesis_status.update(
                    mode=suite.mode if not synthesis_status.get("llm_succeeded") else synthesis_status["mode"],
                    llm_succeeded=bool(synthesis_status.get("llm_succeeded") or suite.llm_succeeded),
                    buckets=suite.buckets,
                    unavailable_buckets=list(suite.unavailable_buckets),
                    ood_dev_count=len(suite.dev),
                    ood_held_out_count=len(suite.held_out),
                )
                synthesis_status["warnings"].extend(suite.warnings)
                checked.held_out_names.extend(i.name for i in suite.held_out)
            dev.extend(extra_dev)
            held.extend(extra_held)
            checker = problem.checker
            if not checker.is_file():
                checker = synthesize_self_checker(problem, artifacts, backend=synth_backend)
                shutil.copyfile(checker, workdir / "problem" / "feasibility_check.py")
            dev.extend(_wang_development_stress(problem, workdir, gen_source, witness_source, checker,
                                                generated_digests, previous, cfg.split_seed, families))
            big_held = _wang_heldout_scaleups(problem, private, checker, generated_digests, previous, cfg.split_seed)
            held.extend(big_held)
            checked.held_out_names.extend(i.name for i in big_held)
            frozen_refs: dict[str, reference.ReferenceEntry] = {}
            pool = public + dev + held
            eligible = sum(i.name in overrides and reference.can_override(i) for i in pool)
            overrides = reference.matching_overrides(overrides, pool, checker)
            stale = eligible - len(overrides)
            if stale:
                warnings.warn(f"Ignoring {stale} stale or unbound reference overrides", stacklevel=2)
            if cfg.use_frozen_references and (not isinstance(provider, MockBackend) or witness_source is not None):
                unreferenced_pool = [i for i in dev + held if i.reference is None and i.name not in overrides]
                if unreferenced_pool:
                    frozen_refs = reference.compute_or_load_references(
                        problem,
                        unreferenced_pool,
                        cache_path=private / "references.json",
                        time_limit_s=min(30, cfg.time_limit),
                        witness_source=witness_source,
                        checker=checker,
                    )
            frozen_refs.update(overrides)
        except _UsageLimit:
            history, candidates, stopped = [], {}, "usage_limit"
            frozen_refs = {}
        else:
            panel = None

            def evaluate(snapshot: Path, instances: list[Instance], *, serial=False) -> list[InstanceEval]:
                practice_rows = [i for i in instances if not i.public] if panel and not serial else []
                if practice_rows:
                    panel.verify(practice_rows)
                bound = reference.matching_overrides(frozen_refs, instances, checker)
                if len(bound) != sum(i.name in frozen_refs for i in instances):
                    raise ValueError("Frozen reference inputs changed during search")
                rows = evaluate_problem(snapshot, problem, instances, time_limit=requested_time_limit,
                                        public=[i.name for i in public], jobs=1 if serial else cfg.jobs,
                                        skip_after_public_failure=False, checker=checker,
                                        **({"profile": True} if practice_rows else {}))
                if practice_rows:
                    panel.verify(practice_rows)
                if bound:
                    rows = reference.score_against_references(rows, bound, problem.direction)
                return rows

            _stage_seed(workdir, cfg, checked.held_out_names)
            task = _task(problem, cfg, workdir, examples)
            calibrate = (cfg.evolutionary and cfg.held_out_size == "large" and practice and public
                         and not isinstance(provider, MockBackend))
            events = []
            initial, offers = 0, iter(())
            if calibrate:
                large = {c.name for c in practice if c.size == "large"}
                large_examples = [i for i in extra_dev if i.name in large]
                # Expand after the original suites have been frozen. Never perturb their seeds or sizes.
                for case, family in difficulty.expand_large(
                        problem, checker, workdir, generated_digests, gen_source, witness_source, events,
                        large_examples, stress=cfg.ood_fallback):
                    if case.name in checked.held_out_names or case.name in families:
                        raise ValueError("Development expansion name collision")
                    families[case.name] = family
                    dev.append(case)
                initial, offers = difficulty.calibration_plan(
                    problem, checker, workdir, generated_digests, gen_source, events,
                    large_examples=large_examples)
            if calibrate or cfg.partner_from is not None:
                benchmark = None
                incumbent_digest = None
                comparison = incumbent
                if cfg.partner_from is not None and not (incumbent / "solve.py").is_file():
                    comparison = workdir / "seed"
                if (comparison / "solve.py").is_file():
                    fixed = private / "comparison"
                    _copy_solver(comparison, fixed)
                    # Require the exact measured package unless an explicit cooperation base was supplied.
                    seed_file = workdir / "seed/solve.py"
                    if seed_file.is_file() and (cfg.partner_from is not None
                                                or _package_sha256(fixed) == _package_sha256(seed_file.parent)):
                        public_rows = evaluate(fixed, public, serial=True)
                        if len(public_rows) == len(public) and all(r.status == "feasible" for r in public_rows):
                            incumbent_digest = sha256_file(seed_file)

                    def benchmark(cases):
                        return evaluate(fixed, cases, serial=True)
                panel = difficulty.Panel(checker, problem.direction, artifacts / "development_panel.json",
                                         offers, benchmark, events, families=families, incumbent_digest=incumbent_digest,
                                         seed_helpers=_helper_hashes(workdir / "seed"))
                panel.prepare(dev, initial=initial)
            search_cases = public + dev
            history, candidates, stopped = _search(cfg, checked, workdir, artifacts, task, problem.direction,
                                                   evaluate, search_cases, panel=panel, bounds=frozen_refs, run_dir=run_dir)
            dev = search_cases[len(public):]

        # A development donor is never eligible for confirmation, even if every model call failed.
        candidates = {key: c for key, c in candidates.items() if key.startswith("iter-")}
        best = max(candidates.values(), key=lambda c: c.entry["key"], default=None)
        _publish_run(workdir, artifacts, run_dir)
        if cfg.evolutionary:
            _write_archive(candidates, cfg, run_dir)
        split = {"public_instances": [i.name for i in public], "dev_instances": [i.name for i in dev]}
        for entry in history:
            entry.update(split)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        out = {"slug": slug, "workdir": str(run_dir), "iterations_run": len(history), "stopped": stopped,
               "total_cost_usd": round(checked.total_cost, 4), "synthesis_status": synthesis_status,
               "promoted": False, "best": None}
        if best is None:
            return out

        # Freeze selection before either solver sees the held-out suite.
        winner = best.entry
        # Predeclare the confirmation policy before either solver sees the held-out suite.
        policy.freeze(evidence)
        _save_case_digests(evidence, dev, held)
        suite_hash = held_suite_sha256(held, cfg.split_seed)
        calls = 0

        def measure(snapshot, instances):
            nonlocal calls
            calls += 1
            side = "candidate" if snapshot == best.snapshot else "incumbent"
            with private_evaluation(evidence / f"{calls:04d}-{side}"):
                return evaluate(snapshot, instances, serial=True)

        held_rows = measure(best.snapshot, held) if held else []
        limits = {i.name: requested_time_limit or i.time_limit_s or problem.time_limit_s for i in held}
        paired = _paired_incumbent(incumbent, runs_root, held, held_rows, suite_hash, limits, checker,
                                   problem.direction, measure)
        initial = _paired_rows(paired, held_rows) if paired else None
        held_rows, confirmed, review = confirmation.confirm(
            held, held_rows, initial, problem.direction, policy,
            lambda side, case: measure(best.snapshot if side == "candidate" else incumbent, [case]),
            evidence, variable=confirmation.unstable(history, winner, near_limit=policy.near_limit))
        if paired and confirmed:
            paired = {**paired, "rows": [r.to_dict() for r in confirmed]}
            if paired.get("package_sha256") != _package_sha256(incumbent):
                review.update(passed=False, changed_package=True)
        held_scores = _scores(held_rows)
        held_score = held_scores.get("official", held_scores.get("unreferenced_feasible_rate"))
        if held_rows and not best.public_ok:
            held_score = 0.0
        summary = "Dev " + winner["summary"]
        if held_rows:
            summary += " | Held-out " + summary_text(held_rows, held_scores)
        diagnostics = reference.reference_diagnostics(best.dev + held_rows)
        diagnostics["stale_override_count"] = stale
        if diagnostics["weak_reference"]:
            summary += " | WARNING: weak witness reference: " + ", ".join(diagnostics["reasons"])
        out["reference_diagnostics"] = diagnostics
        gate_verdicts = evaluate_promotion_gates(
            slug=slug,
            snapshot=best.snapshot,
            out_root=incumbent_root,
            public_ok=best.public_ok,
            dev_rows=best.dev,
            held_rows=held_rows,
            dev_score=float(winner["dev_score"]),
            dev_scores=winner.get("dev_scores", {}),
            held_score=held_score,
            held_scores=held_scores,
            cfg=cfg,
            held_out_required=not (cfg.held_out == 0 and not cfg.ood_fallback),
            ood_required=bool(cfg.ood_fallback),
            unavailable_buckets=list(synthesis_status.get("unavailable_buckets") or []),
            held_suite_sha256=suite_hash,
            paired_incumbent=paired,
            confirmation_review=review,
        )
        (run_dir / "promotion_gates.json").write_text(json.dumps(gate_verdicts, indent=2) + "\n")
        out["promotion_gates"] = gate_verdicts
        if (not review["passed"] or gate_verdicts["gates"]["ood_zero_tolerance"]["timeouts"]
                or (cfg.enforce_promotion_gates and not gate_verdicts["passed"])):
            out["blocked_candidate"] = {
                "iteration": winner["iteration"],
                "summary": summary,
                "dev_score": winner["dev_score"],
                "held_out_score": held_score,
                "failed_gates": gate_verdicts["failed_gates"],
            }
            return out

        seed_sha = next((c.entry["input_sha256"]["seed"] for c in candidates.values()
                         if "seed" in c.entry["input_sha256"]), None)
        prov = {
            "workflow": "forlab.agent.loop", "workflow_git_commit": git_commit(), "iterations_run": len(history),
            "timestamp": dt.datetime.now(dt.UTC).isoformat(), "config": _cfg_dict(cfg, winner), "run_dir": str(run_dir),
            "warm_started": history[0]["warm_started"], "seed_from": history[0]["seed_from"],
            "eval_summary": summary, **split, "held_out_instances": [i.name for i in held],
            "eval": winner["eval"] + [restore_private_details(r) for r in held_rows],
            "held_out_scores": held_scores, "held_out_score": held_score,
            "held_suite_sha256": suite_hash, "paired_incumbent_rows": paired["rows"] if paired else [],
            "reference_diagnostics": diagnostics,
            "reference_overrides": {name: asdict(ref) for name, ref in overrides.items()},
            "synthesis_status": synthesis_status,
            "unavailable_buckets": list(synthesis_status.get("unavailable_buckets") or []),
            "promotion_gates": gate_verdicts,
            "lineage": {
                "winner": best.snapshot.name,
                "seed_sha256": seed_sha,
                "seed_matches_winner": seed_sha == winner["solve_py_sha256"],
                "steps": {cid: {k: c.entry[k] for k in (
                    "backend", "provider", "model", "effort", "session_id", "prompt_sha256", "input_sha256",
                    "solve_py_sha256", "identical_solve_py_inputs",
                )} for cid, c in candidates.items()},
            },
        }
        for key in ("backend", "provider", "model", "effort", "iteration", "prompt_sha256", "session_id",
                    "dev_score", "dev_scores", "raw_dev_score", "dev_utility", "paradigm", "generation", "parent_ids"):
            if key in winner:
                prov[key] = winner[key]
        if os.environ.get("FORLAB_NO_PROMOTE") == "1":
            out["promotion_locked"] = True
            out["best"] = {"iteration": winner["iteration"], "summary": summary,
                           "dev_score": winner["dev_score"], "held_out_score": held_score}
            return out
        backup_root = runs_root.parent / f"{runs_root.name}-backups"
        dest = save_algorithm(slug, best.snapshot, target_root, prov, backup_root=backup_root)
        out["promoted"] = True
        out["best"] = {"iteration": winner["iteration"], "summary": summary, "path": str(dest),
                       "dev_score": winner["dev_score"], "held_out_score": held_score}
    return out
