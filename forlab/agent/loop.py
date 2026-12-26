"""Linear and island-based solver search. Only development results inform model calls.

Freeze the split once, then compare the dev winner and incumbent on held-out cases after search ends.
Only save_algorithm() writes algorithms/<slug>/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from forlab import generators, paths
from forlab.agent import prompts, reference, synthesis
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
from forlab.agent.synthesis import assert_no_leakage, split_dev_held_out, synthesize_generator, synthesize_self_checker
from forlab.audit import audit_dir, audit_watchdog
from forlab.evaluate import InstanceEval, evaluate_problem
from forlab.pack import SKIP_NAMES, SKIP_SUFFIXES, SLUG_RE
from forlab.problems import Instance, Problem, load_problem
from forlab.scoring import mean, rank_candidates_pairwise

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
    quick_limit: int = 20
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

    def build_backend(self, slug: str) -> Backend:
        return make_backend(
            self.backend, slug, model=self.model if self.backend == "claude" else self.codex_model,
            reasoning_effort=self.codex_effort, claude_model=self.model, claude_effort=self.effort,
            timeout_s=self.agent_timeout_s, max_budget_usd=self.max_budget_usd, bypass_sandbox=self.bypass_sandbox,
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
    problem = problem or load_problem(slug, tasks_dir=cfg.tasks_dir)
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
        if src.is_file():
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
    train, test = split_dev_held_out(seeds, held_out_fraction=0, min_held_out=cfg.held_out, seed=cfg.split_seed)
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
        synthesis_artifacts = private / "artifacts" / "synthesis"
        synthesis_artifacts.mkdir()
        shutil.copyfile(module, synthesis_artifacts / module.name)

    dev, held = [], []
    reserved = set()
    for case in frozen + practice:
        if module is None:
            data = generators.make(problem.slug, case.seed, case.size)
        elif case in practice:
            example = module.parent / f"{problem.slug}_s{case.seed}_{case.size}.json"
            data = json.loads(example.read_text())
        else:
            data = synthesis._call_generate(module.read_text(), case.seed, case.size, 10)
        text = json.dumps(data, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(text.encode()).digest()
        if case in practice:
            # A synthesized generator can ignore its seed. Never publish a duplicate of a frozen input.
            if digest in reserved:
                continue
            if module is not None:
                shutil.copyfile(example, synthesis_artifacts / example.name)
            folder, group = workdir / "practice", dev
        else:
            reserved.add(digest)
            folder, group = private / "heldout", held
        folder.mkdir(exist_ok=True)
        path = folder / f"{case.name}.json"
        path.write_text(text)
        group.append(Instance(case.name, path))
    return dev, held


def _copy_solver(src: Path, dest: Path) -> None:
    """Copy only standalone files. Never follow an agent-created link out of the workspace."""
    if src.is_symlink() or any(p.is_symlink() for p in src.rglob("*")):
        raise ValueError("symbolic link in solver directory")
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


def _paired_rows(pair: dict, candidate: list[InstanceEval]) -> list[InstanceEval]:
    """Check exact membership and scoring references before using fresh or cached rows."""
    try:
        rows = [InstanceEval(**r) for r in pair["rows"]]
        by_name = {r.instance: r for r in rows}
        if len(rows) != len(by_name) or len(rows) != len(candidate):
            return []
        ordered = [by_name[c.instance] for c in candidate]
        for r, c in zip(ordered, candidate, strict=True):
            if (r.public or c.public or r.reference != c.reference or r.reference_status != c.reference_status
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
            "time_limits": limits, "checker_sha256": sha256_file(checker), "direction": direction,
            "references": {r.instance: [r.reference, r.reference_status] for r in candidate},
        }
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        cache = runs_root / "paired-cache" / incumbent.name / f"{digest}.json"
        if cache.is_file():
            try:
                cached = json.loads(cache.read_text())
                if (isinstance(cached, dict) and all(cached.get(k) == v for k, v in key.items())
                        and _paired_rows(cached, candidate)):
                    return cached
            except (OSError, ValueError):
                pass
        pair = {**key, "rows": [r.to_dict() for r in evaluate(incumbent, held)]}
        if not _paired_rows(pair, candidate) or sha256_file(solver) != key["incumbent_sha256"]:
            return None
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


def _incumbent_improvement(solver: Path, held_rows: list[InstanceEval], held_score: float | None,
                           pair: dict | None, suite_hash: str | None, cfg: AgentConfig) -> dict:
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
    passed = delta >= cfg.min_score_lift - 1e-12 or (
        abs(delta) <= cfg.min_score_lift + 1e-12 and cut >= cfg.min_time_share_cut - 1e-12
    )
    return {
        **detail, "paired": True, "passed": passed, "held_suite_sha256": pair["held_suite_sha256"],
        "incumbent_score": inc_score, "score_delta": round(delta, 6),
        "incumbent_time_share": inc_ts, "time_share_reduction": round(cut, 4),
        "paired_rows": [
            {"instance": c.instance, "candidate_score": c.score, "incumbent_score": r.score,
             "candidate_time_share": c.time_share, "incumbent_time_share": r.time_share,
             "candidate_status": c.status, "incumbent_status": r.status}
            for c, r in zip(candidate, rows, strict=True)
        ],
    }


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
) -> dict:
    """Enforce all 5 hard gates before installation.

    paired_incumbent supplies incumbent_sha256, held_suite_sha256 and serialized InstanceEval rows
    from the same holdout. A historical score alone can never authorize replacement.
    """
    all_rows = [*dev_rows, *held_rows]
    max_rss = max((float(r.peak_rss_mb) for r in all_rows), default=0.0)
    g1_ok = bool(public_ok and max_rss < cfg.max_rss_mb)

    # Gate 2: dev failures count, but dev coverage cannot substitute for a missing holdout.
    def bucket_name(row: InstanceEval) -> str:
        return row.instance.removeprefix("ood_").rsplit("_", 2)[0]

    ood_buckets: dict[str, bool] = {}
    held_buckets = {bucket_name(r) for r in held_rows if r.instance.startswith("ood_")}
    dev_ood_failures = [r.instance for r in dev_rows if r.instance.startswith("ood_") and r.status != "feasible"]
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
    g2_ok = (held_all_feas and held_positive and not dev_ood_failures and not missing_buckets
             and not (ood_required and unavailable and not allow))

    # Gate 3: one-sided overfitting gap <= 0.05 when both dev and held-out are reference-scored.
    # A solver that scores better on held-out than on dev is not overfitting.
    ref_scored = ("official" in dev_scores) and ("official" in held_scores) and (held_score is not None)
    gap = max(0.0, float(dev_score) - float(held_score)) if ref_scored else None
    g3_ok = (gap <= cfg.max_generalization_gap + 1e-9) if gap is not None else True

    # Gate 4: compare only paired held-out measurements.
    incumbent_solver = out_root / slug / "solve.py"
    improvement = _incumbent_improvement(incumbent_solver, held_rows, held_score, paired_incumbent,
                                         held_suite_sha256, cfg)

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
            "all_feasible": held_all_feas and not dev_ood_failures,
            "dev_ood_failures": dev_ood_failures,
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
            and g1_ok and g2_ok and g3_ok and g5_ok and watchdog["passed"]):
        try:
            incumbent_watchdog = audit_watchdog(incumbent_solver.read_bytes())
        except OSError:
            incumbent_watchdog = {"passed": True}
        cand, inc = improvement["candidate_score"], improvement["incumbent_score"]
        delta = cand - inc if cand is not None and inc is not None else None
        if (not incumbent_watchdog["passed"] and delta is not None
                and delta >= -WATCHDOG_UPGRADE_TOLERANCE - 1e-12):
            improvement.update(passed=True, watchdog_upgrade=True,
                               incumbent_watchdog_passed=False,
                               watchdog_upgrade_tolerance=WATCHDOG_UPGRADE_TOLERANCE)
    failed = [name for name, g in gates.items() if not g["passed"]]
    return {"passed": not failed, "failed_gates": failed, "gates": gates}


def _cfg_dict(cfg: AgentConfig) -> dict:
    d = asdict(cfg)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


def _rescore(rows_by_id: dict[str, list[InstanceEval]], direction: str) -> dict[str, dict[str, float]]:
    """Rebase unreferenced dev cases without overwriting any official InstanceEval.score."""
    columns: dict[str, dict[str, InstanceEval]] = {}
    pairwise = {cid: {} for cid in rows_by_id}
    for cid, rows in rows_by_id.items():
        for row in rows:
            if row.reference is None:
                columns.setdefault(row.instance, {})[cid] = row
    for name, column in columns.items():
        ranks = rank_candidates_pairwise({
            cid: {name: row.objective if row.status == "feasible" else None} for cid, row in column.items()
        }, direction)
        for cid, score in ranks.items():
            pairwise[cid][name] = score
    return pairwise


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

    def update(self, pairwise: dict[str, float], time_limit: int) -> None:
        # Public examples gate the result. Only use them for scoring in a public-only smoke test.
        self.pairwise = pairwise
        development = [r for r in self.dev if not r.public] or self.dev
        scores = _scores(development, self.pairwise)
        dev_score = scores.get("official", scores.get("pairwise", 0.0)) if self.public_ok else 0.0
        feasible_rate = mean(r.status == "feasible" for r in self.dev)
        max_wall_ratio = max((r.runtime_s / time_limit for r in self.dev), default=0.0)
        self.entry.update(
            dev_score=dev_score, dev_scores=scores, summary=summary_text(development, scores),
            feasible_rate=feasible_rate, max_wall_ratio=max_wall_ratio,
            key=dev_rank(dev_score, self.public_ok, feasible_rate, max_wall_ratio, self.entry["iteration"]),
            eval=[{**r.to_dict(), "pairwise_score": self.pairwise.get(r.instance)} for r in self.dev],
        )

    def record(self, time_limit: int, root: Path) -> CandidateRecord:
        return CandidateRecord(
            id=self.snapshot.name, generation=self.entry["generation"], paradigm=self.entry["paradigm"],
            solver_path=root.resolve() / self.snapshot.name / "solve.py", dev_score=self.entry["dev_score"],
            parent_ids=self.entry["parent_ids"], public_ok=self.public_ok, iteration=self.entry["iteration"],
            feasible_rate=self.entry["feasible_rate"], max_wall_ratio=self.entry["max_wall_ratio"],
            bottleneck_summary=EvolutionaryArchive.summarize_bottlenecks(self.dev, time_limit),
            backend_name=self.entry["backend"], metadata={"solve_py_sha256": self.entry["solve_py_sha256"]},
        )


def _write_archive(candidates: dict[str, _Candidate], cfg: AgentConfig, workdir: Path) -> EvolutionaryArchive:
    # Records are immutable. Rebuild from the current scores so stale incumbents cannot remain elites.
    archive = EvolutionaryArchive()
    for candidate in candidates.values():
        archive.add_candidate(candidate.record(cfg.time_limit, workdir))
    (workdir / "archive.json").write_text(json.dumps(archive.to_dict(), indent=2) + "\n")
    return archive


def _task(problem: Problem, cfg: AgentConfig, workdir: Path, public: list[Instance]) -> str:
    sizes = ", ".join(f"{i.name} {i.path.stat().st_size // 1024} KB" for i in public)
    seed_note = ("- `seed/solve.py`: the original incumbent for this run\n"
                 if (workdir / "seed" / "solve.py").exists() else "")
    return prompts.TASK.format(
        slug=problem.slug, sizes=sizes, quick_limit=cfg.quick_limit, seed_note=seed_note, time_limit=cfg.time_limit,
        packages=prompts.PACKAGES, python=prompts.local_python(), direction=problem.direction, description=problem.text("problem_description.txt"),
        instance_schema=problem.text("instance_schema.json"), solution_schema=problem.text("solution_schema.json"))


def _feedback(candidate: _Candidate, best: _Candidate, cfg: AgentConfig) -> str:
    return prompts.FEEDBACK.format(
        time_limit=cfg.time_limit, table=prompts.format_table(candidate.dev, candidate.pairwise),
        summary=candidate.entry["summary"],
        best_iter=best.entry["iteration"], best_summary=best.entry["summary"],
        advice=prompts.advice_for(candidate.dev, cfg.time_limit))


def _seed_prompt(source: bytes, held_names: list[str]) -> str:
    instruction = (
        "Start from this incumbent in `candidate/solve.py`. Keep it correct and improve score and/or reduce "
        "time share. Do not rewrite from scratch."
    )
    if len(source) <= 60_000 and not any(name.encode() in source for name in held_names):
        return f"{instruction}\n\nIncumbent source\n```python\n{source.decode(errors='replace')}\n```"
    return f"Copy `seed/solve.py` into `candidate/solve.py` before editing. {instruction}"


def _search(cfg: AgentConfig, backend: _CheckedBackend, workdir: Path, artifacts: Path, task: str, direction: str,
            evaluate, dev: list[Instance]) -> tuple[list[dict], dict[str, _Candidate], str | None]:
    history: list[dict] = []
    candidates: dict[str, _Candidate] = {}
    stopped = None
    archive = EvolutionaryArchive()
    session_id = None
    prompt = task
    seed_path = workdir / "seed" / "solve.py"
    seed = seed_path.read_bytes() if seed_path.is_file() else None
    population = cfg.population_size if cfg.evolutionary else 1
    gen_summaries: list[dict] = []
    for it in range(1, cfg.iterations * population + 1):
        generation = (it - 1) // population + 1
        seeded = generation == 1 and seed is not None
        entry = {"iteration": it, "generation": generation, "dev_score": None, "held_out_score": None,
                 "warm_started": seeded, "seed_from": str(cfg.seed_from) if seeded else None}
        if cfg.evolutionary:
            # Steady-state evolution: sparse islands can import elites immediately.
            paradigm = cfg.paradigms[(it - 1) % len(cfg.paradigms)]
            parents = [] if seeded else archive.select_parents(paradigm, k=2 if it % 2 else 1, cross_island=True)
            reflection = "No development results yet."
            if parents:
                parent = candidates[parents[0].id]
                reflection = prompts.format_table(parent.dev, parent.pairwise) + "\n" + prompts.advice_for(parent.dev, cfg.time_limit)
            prompt = prompts.build_evolution_prompt(parents, reflection, paradigm, formulation=cfg.formulation,
                                                    base_prompt=task, warm_start=seeded)
            entry.update(paradigm=paradigm, parent_ids=[p.id for p in parents])
            # Start from the selected elite, never from an unrelated island's last edit or session.
            if parents:
                shutil.copytree(artifacts / parents[0].id, workdir / "candidate", dirs_exist_ok=True)
            session_id = None

        if seeded:
            (workdir / "candidate" / "solve.py").write_bytes(seed)
            prompt += "\n\n" + _seed_prompt(seed, backend.held_out_names)

        # Diagnostics from the evaluation harness can contain local paths.
        prompt = prompt.replace(str(paths.ROOT.resolve()), "[repo]")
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

        # Keep the exact bytes evaluated on dev outside the writable agent workspace.
        snap = artifacts / f"iter-{it}"
        _copy_solver(folder, snap)
        if cfg.evolutionary:
            folder.rename(workdir / snap.name)
            folder.mkdir()
        entry["solve_py_sha256"] = sha256_file(snap / "solve.py")
        candidate = _Candidate(snap, entry, evaluate(snap, dev))
        candidates[snap.name] = candidate
        pairwise = _rescore({cid: c.dev for cid, c in candidates.items()}, direction)
        for cid, c in candidates.items():
            c.update(pairwise[cid], cfg.time_limit)
        (workdir / "history.json").write_text(json.dumps(history, indent=2))
        if cfg.evolutionary:
            archive = _write_archive(candidates, cfg, workdir)
        else:
            best = max(candidates.values(), key=lambda c: c.entry["key"])
            prompt = _feedback(candidate, best, cfg)
        if it % population == 0 and candidates:
            cur_best = max(candidates.values(), key=lambda c: c.entry["key"])
            cur_ts = mean(r.time_share for r in cur_best.dev) if cur_best.dev else 1.0
            gen_summaries.append({"generation": generation, "best_score": cur_best.entry["dev_score"], "best_time_share": cur_ts})
            # Pairwise score_relative caps unreferenced best_score at 1.0, which looks like a stall.
            # Only early-stop on absolute official / frozen-reference scores.
            if "official" in cur_best.entry.get("dev_scores", {}):
                stop_now, reason = reference.should_early_stop(gen_summaries, mean_time_share=cur_ts)
            else:
                stop_now, reason = False, None
            if stop_now and it < cfg.iterations * population:
                entry["early_stop_reason"] = reason
                stopped = reason
                break
    return history, candidates, stopped


def _publish_run(workdir: Path, artifacts: Path, run_dir: Path) -> None:
    """Publish frozen solver snapshots and public/dev inputs and logs after the last backend call."""
    shutil.copytree(artifacts, run_dir)
    for name in ("problem", "instances", "practice", "notes", "seed"):
        source = workdir / name
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, run_dir / name, ignore=lambda root, names: [
                n for n in names if (Path(root) / n).is_symlink() or n == "__pycache__"
            ])
    for pattern in ("SLUG", "quicktest.py", "prompt-*.md", "agent-*.log"):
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
    problem = load_problem(slug, tasks_dir=cfg.tasks_dir)
    requested_time_limit = cfg.time_limit
    effective_time_limit = cfg.time_limit if cfg.time_limit is not None else problem.time_limit_s
    effective_formulation = cfg.formulation or problem.formulation_type
    target_root = cfg.out_root or paths.ALGORITHMS
    incumbent = target_root / slug
    seed_from = cfg.seed_from
    if seed_from is None and cfg.warm_start and (incumbent / "solve.py").is_file():
        seed_from = str(incumbent)
    cfg = replace(cfg, time_limit=effective_time_limit, formulation=effective_formulation, seed_from=seed_from)
    overrides = reference.load_references(cfg.reference_override, strict=True) if cfg.reference_override else {}
    provider = backend or cfg.build_backend(slug)
    selected = problem.instances if cfg.eval_instances is None else [problem.instance(n) for n in cfg.eval_instances]
    public = [i for i in selected if i.public]
    dev, held = split_dev_held_out(selected, seed=cfg.split_seed)
    practice, frozen = _stress_plan(slug, cfg)
    names = [i.name for i in selected + practice + frozen]
    if len(names) != len(set(names)):
        raise ValueError("generated and benchmark instance names must be distinct")
    checked = _CheckedBackend(provider, [i.name for i in held + frozen])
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
                extra_dev, extra_held = _generate(problem, synth_backend, workdir, private, practice, frozen)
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
                )
                known = {i.name for i in extra_dev + extra_held}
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
            frozen_refs: dict[str, reference.ReferenceEntry] = {}
            overrides = {i.name: overrides[i.name] for i in public + dev + held
                         if i.name in overrides and reference.can_override(i)}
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
            def evaluate(snapshot: Path, instances: list[Instance]) -> list[InstanceEval]:
                rows = evaluate_problem(snapshot, problem, instances, time_limit=requested_time_limit,
                                        public=[i.name for i in public], jobs=cfg.jobs,
                                        skip_after_public_failure=False, checker=checker)
                if frozen_refs:
                    rows = reference.score_against_references(rows, frozen_refs, problem.direction)
                return rows

            task = _task(problem, cfg, workdir, examples)
            history, candidates, stopped = _search(cfg, checked, workdir, artifacts, task, problem.direction,
                                                   evaluate, public + dev)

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
        suite_hash = held_suite_sha256(held, cfg.split_seed)
        held_rows = evaluate(best.snapshot, held) if held else []
        limits = {i.name: requested_time_limit or i.time_limit_s or problem.time_limit_s for i in held}
        paired = _paired_incumbent(incumbent, runs_root, held, held_rows, suite_hash, limits, checker,
                                   problem.direction, evaluate)
        held_scores = _scores(held_rows)
        held_score = held_scores.get("official", held_scores.get("unreferenced_feasible_rate"))
        if held_rows and not best.public_ok:
            held_score = 0.0
        summary = "Dev " + winner["summary"]
        if held_rows:
            summary += " | Held-out " + summary_text(held_rows, held_scores)
        diagnostics = reference.reference_diagnostics(best.dev + held_rows)
        if diagnostics["weak_reference"]:
            summary += " | WARNING: weak witness reference: " + ", ".join(diagnostics["reasons"])
        out["reference_diagnostics"] = diagnostics
        gate_verdicts = evaluate_promotion_gates(
            slug=slug,
            snapshot=best.snapshot,
            out_root=target_root,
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
        )
        (run_dir / "promotion_gates.json").write_text(json.dumps(gate_verdicts, indent=2) + "\n")
        out["promotion_gates"] = gate_verdicts
        if cfg.enforce_promotion_gates and not gate_verdicts["passed"]:
            out["blocked_candidate"] = {
                "iteration": winner["iteration"],
                "summary": summary,
                "dev_score": winner["dev_score"],
                "held_out_score": held_score,
                "failed_gates": gate_verdicts["failed_gates"],
            }
            return out

        prov = {
            "workflow": "forlab.agent.loop", "workflow_git_commit": git_commit(), "iterations_run": len(history),
            "timestamp": dt.datetime.now(dt.UTC).isoformat(), "config": _cfg_dict(cfg), "run_dir": str(run_dir),
            "warm_started": history[0]["warm_started"], "seed_from": history[0]["seed_from"],
            "eval_summary": summary, **split, "held_out_instances": [i.name for i in held],
            "eval": winner["eval"] + [r.to_dict() for r in held_rows],
            "held_out_scores": held_scores, "held_out_score": held_score,
            "held_suite_sha256": suite_hash, "paired_incumbent_rows": paired["rows"] if paired else [],
            "reference_diagnostics": diagnostics,
            "reference_overrides": {name: asdict(ref) for name, ref in overrides.items()},
            "synthesis_status": synthesis_status,
            "unavailable_buckets": list(synthesis_status.get("unavailable_buckets") or []),
            "promotion_gates": gate_verdicts,
            "human_edits": "none (algorithms/* is written only by forlab.agent.loop.save_algorithm)",
        }
        for key in ("backend", "model", "effort", "iteration", "prompt_sha256", "session_id",
                    "dev_score", "dev_scores", "paradigm", "generation", "parent_ids"):
            if key in winner:
                prov[key] = winner[key]
        backup_root = runs_root.parent / f"{runs_root.name}-backups"
        dest = save_algorithm(slug, best.snapshot, target_root, prov, backup_root=backup_root)
        out["promoted"] = True
        out["best"] = {"iteration": winner["iteration"], "summary": summary, "path": str(dest),
                       "dev_score": winner["dev_score"], "held_out_score": held_score}
    return out
