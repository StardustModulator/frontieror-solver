"""Run independent problem pipelines in parallel and report their local results."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from forlab import paths, round_state
from forlab.agent import loop, synthesis
from forlab.api import redact
from forlab.evaluate import (
    CpuSlots,
    InstanceEval,
    deadline_profile,
    evaluate_problem,
    private_evaluation,
    round_memory,
    summarize,
)
from forlab.problems import Instance, Problem, load_problem
from forlab.public_packet import public_index
from forlab.sandbox import MEMORY_LIMIT_MB, RoundCapacity
from forlab.scoring import normalize_direction

Solver = Callable[[Path, Path], dict | float | None]


@contextmanager
def _pipeline_slot(pool: CpuSlots, capacity: RoundCapacity | None = None):
    """Lease one CPU pair across synthesis, nested evaluation and replay on Linux.

    Setting affinity for the calling worker thread also scopes future child threads
    and processes. Never reacquire the outer pool inside a leased pipeline.
    """
    pair = pool.acquire()
    token = round_memory.set(capacity)
    original = None
    try:
        if not pair or len(pair) != 2:
            raise ValueError("A worker requires a CPU pair")
        if hasattr(os, "sched_setaffinity"):
            original = os.sched_getaffinity(0)
            os.sched_setaffinity(0, set(pair))
        yield CpuSlots(1)
    finally:
        round_memory.reset(token)
        try:
            if original is not None:
                os.sched_setaffinity(0, original)
        finally:
            pool.release(pair)


def _reclaimable_file_bytes(group: Path, *, v1: bool) -> int:
    """Credit only inactive file cache. Missing or invalid stats give no credit."""
    try:
        lines = (group / "memory.stat").read_text().splitlines()
        stats = {key: int(value) for key, value in (line.split() for line in lines if line.strip())}
    except (OSError, ValueError):
        return 0
    inactive = stats.get("inactive_file", 0)
    if v1:
        return max(0, stats.get("total_inactive_file", inactive))
    dirty, writeback = stats.get("file_dirty", 0), stats.get("file_writeback", 0)
    if dirty < 0 or writeback < 0:
        return 0
    return max(0, inactive - dirty - writeback)


def _cgroup_headroom_mb(root: Path = Path("/sys/fs/cgroup"),
                        membership: Path = Path("/proc/self/cgroup")) -> int | None:
    """Minimum remaining memory across visible v2 or conventional v1 ancestors."""
    if not root.is_dir():
        return None
    limits = []
    for line in membership.read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        if not controllers:
            mount, ceiling, usage = root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            mount, ceiling, usage = root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        if not group.startswith("/") or ".." in Path(group).parts:
            raise ValueError("Unknown cgroup location")
        current = mount / group.lstrip("/")
        if not current.is_dir():
            raise ValueError("Unknown cgroup capacity")
        while True:
            if (current / ceiling).is_file():
                limit = (current / ceiling).read_text().strip()
                if limit != "max":
                    used = int((current / usage).read_text())
                    if used < 0:
                        raise ValueError("Invalid memory usage")
                    reclaimable = _reclaimable_file_bytes(current, v1=bool(controllers))
                    effective_used = max(0, used - reclaimable)
                    limits.append(max(0, int(limit) - effective_used) // (1024 * 1024))
            if current == mount:
                break
            current = current.parent
    return min(limits, default=None)


def _admit(requested: int, available_mb: int, per_worker_mb: int) -> int:
    """Conservative admission estimate. Actual process memory limits still apply."""
    if available_mb < per_worker_mb:
        raise ValueError("Insufficient memory for a round worker")
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else min(os.cpu_count() or 0, 2)
    if cores < 2:
        raise ValueError("A worker requires a CPU pair")
    return min(requested, cores // 2, available_mb // per_worker_mb)


def _artifacts(dest: Path, roots: list[Path], include_ood: bool) -> str | None:
    if not roots:
        return None  # Score-only callback. Its implementation version belongs in the resume key.
    results = [dest / "results.json"]
    if include_ood:
        results.append(dest / "ood_results.json")
    solvers = [loop._package_sha256(r) for r in roots if (r / "solve.py").is_file()]
    if not solvers or not all(p.is_file() for p in results):
        return None
    return round_state.digest([solvers, [round_state.file_digest(p) for p in results]])


def _downloaded_problem(folder: Path) -> Problem:
    """Read the starter kit layout written by api.pull_round. All instances are public."""
    meta = json.loads((folder / "problem.json").read_text())
    index = public_index(folder)
    if meta["slug"] != folder.name or not index:
        raise ValueError("Problem slug mismatch or no public instances")
    instances = []
    limits: list[int] = []
    for item in index:
        inst_limit = item["time_limit_s"]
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


def _complete_suite(suite: synthesis.OodSuite) -> bool:
    """Require one distinct development and replay case per advertised bucket."""
    dev = {i.name for i in suite.dev}
    replay = {i.name for i in suite.held_out}
    buckets = set(synthesis.OOD_BUCKETS)
    if (suite.unavailable_buckets or set(suite.buckets) != buckets or dev & replay
            or len(dev) != len(suite.dev) or len(replay) != len(suite.held_out)
            or len(dev) != len(buckets) or len(replay) != len(buckets)):
        return False
    groups = list(suite.buckets.values())
    return ({name for group in groups for name in group} == dev | replay
            and all(len(g) == 2 and len(dev.intersection(g)) == len(replay.intersection(g)) == 1 for g in groups))


def _matches(slug: str, expected: list[Instance], results: list[InstanceEval]) -> bool:
    names = {i.name for i in expected}
    return (bool(names) and len(names) == len(expected) == len(results)
            and {(r.problem, r.instance) for r in results} == {(slug, n) for n in names})


def _write_results(path: Path, results: list[InstanceEval]) -> str:
    rows = [r.to_dict() for r in results]
    for row in rows:
        row["message"] = redact(row["message"])
        row["violations"] = [redact(v) for v in row["violations"]]
    return round_state.atomic_json(path, rows)


def _evaluate(
    folder: Path, output: Path, algo_root: Path | None, time_limit: int | None, slots: CpuSlots,
    agent_config: loop.AgentConfig | None, include_ood: bool = False,
    *, private_root: Path | None = None,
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
    proposal_digest = None
    if agent_config is not None:
        cfg = replace(
            agent_config,
            time_limit=time_limit if time_limit is not None else agent_config.time_limit,
        )
        result = loop.run_agent(slug, cfg)
        # A locked winner has scores but no installed solver to replay.
        locked = result.get("promotion_locked")
        if locked or not result.get("best"):
            blocked = result.get("blocked_candidate") or {}
            failed_gates = blocked.get("failed_gates") or (result.get("promotion_gates") or {}).get("failed_gates") or []
            incumbent = (cfg.incumbent_root or cfg.out_root or paths.ALGORITHMS) / slug / "solve.py"
            if not incumbent.is_file() and algo_root:
                incumbent = algo_root / slug / "solve.py"
            if (locked or "incumbent_improvement" in failed_gates) and incumbent.is_file():
                algo = incumbent.parent
                kept_incumbent = True
            elif locked:
                raise ValueError("Promotion locked and no incumbent available for replay")
            else:
                raise ValueError(f"Agent produced no algorithm ({result.get('stopped') or 'no candidate'})")
        else:
            kept_incumbent = False
            algo = Path(result["best"]["path"])
            if cfg.incumbent_root is not None:
                if algo == cfg.out_root / slug:
                    if (result.get("promoted") is not True
                            or (result.get("promotion_gates") or {}).get("passed") is not True):
                        raise ValueError("Proposal has no passing promotion verdict")
                    proposal_digest = loop._package_sha256(algo)
                elif algo != cfg.incumbent_root / slug:
                    raise ValueError("Unexpected proposal location")
        gates = (result.get("promotion_gates") or {}).get("gates", {})
        if not kept_incumbent:
            agent_held_out_score = result["best"].get("held_out_score")
        else:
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
    replay_binding = None
    if agent_config and agent_config.incumbent_root is not None:
        replay_binding = (algo, proposal_digest or loop._package_sha256(algo))
    results = evaluate_problem(algo, problem, time_limit=time_limit, jobs=1, slots=slots, checker=checker)
    if not _matches(slug, problem.instances, results):
        raise ValueError("Missing, duplicate or unexpected replay results")
    results_digest = _write_results(output / "results.json", results)
    stats = summarize(results)["problems"][slug]
    ood_feasible = False if include_ood else agent_ood_ok
    evidence = {"results_sha256": results_digest, "replay_deadlines": {"primary": deadline_profile(results)}}
    if include_ood:
        evidence["ood_replay"] = "skipped"
    if include_ood and stats["all_feasible"]:
        try:
            suite = synthesis.synthesize_ood_suite(problem, output / "ood_suite", backend=None, seed=42)
            if not _complete_suite(suite):
                evidence["ood_replay"] = "unavailable"
            else:
                archive = (private_root or output / ".evaluation-private") / slug / uuid4().hex
                with private_evaluation(archive):
                    ood_res = evaluate_problem(
                        algo, problem, suite.held_out, time_limit=time_limit, jobs=1, slots=slots,
                        skip_after_public_failure=False, checker=checker,
                    )
                if not _matches(slug, suite.held_out, ood_res):
                    evidence["ood_replay"] = "incomplete"
                else:
                    path = output / "ood_results.json"
                    evidence["replay_deadlines"]["ood"] = deadline_profile(ood_res)
                    evidence["ood_results_sha256"] = _write_results(path, ood_res)
                    passed = all(r.status == "feasible" for r in ood_res)
                    evidence["ood_replay"] = "passed" if passed else "failed"
                    ood_feasible = passed and agent_ood_ok is not False
        except Exception:
            evidence["ood_replay"] = "error"
    ok = stats["all_feasible"] and (ood_feasible is not False)
    if kept_incumbent and ok:
        status = "kept_incumbent"
    else:
        status = "ok" if ok else "failed"
    out = {**evidence, "status": status, "score": stats["mean_score"],
           "verification": "published" if problem.checker.is_file() else "local"}
    if proposal_digest is not None:
        out["proposal_digest"] = proposal_digest
    if replay_binding:
        out["replay_binding"] = replay_binding
    if ood_feasible is not None:
        out["ood_feasible"] = ood_feasible
    if agent_held_out_score is not None:
        out["held_out_score"] = agent_held_out_score
        if kept_incumbent:
            out["held_out_score_source"] = score_source
    return out


def _verified_ood(row: dict, dest: Path) -> bool:
    path = dest / "ood_results.json"
    return (row.get("ood_feasible") is True and row.get("ood_replay") == "passed"
            and path.is_file() and row.get("ood_results_sha256") == round_state.file_digest(path))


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
    resume_key: str | None = None,
    memory_budget_mb: int | None = None,
) -> dict:
    """Run each problem directory once and return the contents of round_summary.json.

    By default evaluate algorithms/<slug>/solve.py against downloaded or benchmark
    problems. With solve=True, each worker runs an agent on the round packet
    and evaluates its winner. The round supplies the task root and time limits.
    Generated solvers default to out_dir/algorithms. A custom solver_fn(problem_dir,
    problem_out_dir) may return a score, None (unscored), or a dict with optional status
    ("ok" on success), score and error. Exceptions affect only that problem.
    Pass the same nonempty resume_key from the first run through recovery. Use a
    fresh key for new experiments and when changing a custom score-only callback.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    if time_limit is not None and (type(time_limit) is not int or time_limit < 1):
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
    admitted = workers
    algorithms = Path(algo_root).resolve() if algo_root is not None else None
    if solver_fn is None:
        available = loop.mem_available_mb()
        for cap in (memory_budget_mb, _cgroup_headroom_mb()):
            if cap is not None:
                available = min(available, cap)
        # Mock dispatch has no model session. Keep full sandbox reservations for evaluation,
        # including reference generation and nested agent evaluations, even in a mock round.
        solver_slots = _admit(workers, available, MEMORY_LIMIT_MB)
        capacity = RoundCapacity(solver_slots)
        if cfg and cfg.backend == "mock":
            admitted = _admit(workers, available, max(1, math.ceil(cfg.max_rss_mb)))
        elif cfg:
            admitted = _admit(workers, available, max(MEMORY_LIMIT_MB, cfg.min_mem_mb))
        else:
            admitted = solver_slots
        pool = CpuSlots(admitted)
    elif memory_budget_mb is not None:
        raise ValueError("Custom callbacks own their resource policy")
    campaign = None
    if resume_key is not None:
        if not resume_key.strip():
            raise ValueError("Expected a nonempty resume key")
        override = round_state.file_digest(cfg.reference_override) if cfg and cfg.reference_override else None
        seed = loop._package_sha256(Path(cfg.seed_from)) if cfg and cfg.seed_from else None
        partner = loop._package_sha256(Path(cfg.partner_from)) if cfg and cfg.partner_from else None
        if cfg and cfg.donor_from:
            partner = [partner, loop._package_sha256(Path(cfg.donor_from))]
        guidance = round_state.file_digest(cfg.guidance_file) if cfg and cfg.guidance_file else None
        campaign = round_state.digest([resume_key, round_state.workflow_digest(), asdict(cfg) if cfg else None,
                                       time_limit, include_ood, algorithms, override, seed, partner, guidance,
                                       solver_fn is None])

    def charges(folder: Path) -> Path:
        # Charge the same budget even if a build or input change invalidates the completion.
        return output / folder.name / "attempts" / round_state.digest(resume_key)

    def one(folder: Path) -> dict:
        with ExitStack() as resources:
            return dispatch(folder, resources)

    def dispatch(folder: Path, resources: ExitStack) -> dict:
        t0 = time.monotonic()
        attempt = None
        state = "interrupted"
        try:
            dest = output / folder.name
            dest.mkdir(exist_ok=True)
            ledger = dest / "completion.json"
            replay_dir = dest
            binding = None
            identity = None
            proposal = None
            roots = []
            if campaign:
                original = round_state.packet_state(folder)
                identity = round_state.digest([campaign, folder.name, original[0]])
                if solver_fn is None:
                    if cfg:
                        roots.append(cfg.out_root / folder.name)
                    if algorithms or not cfg:
                        roots.append((algorithms or paths.ALGORITHMS) / folder.name)
                    # Never count an unverifiable self-check as a completed published replay.
                    if not _downloaded_problem(folder).checker.is_file():
                        identity = None
                if identity:
                    artifacts = _artifacts(dest, roots, include_ood)
                    saved = round_state.read_completed(ledger, identity, artifacts)
                    if (saved and (not roots or artifacts) and (not include_ood or _verified_ood(saved, dest))
                            and not round_state.contradicts_completion(charges(folder), saved.get("attempt_id"))):
                        if round_state.packet_state(folder) != original:
                            raise ValueError("Public packet changed during recovery")
                        if roots and _artifacts(dest, roots, include_ood) != artifacts:
                            raise ValueError("Winner or replay results changed during recovery")
                        return {**saved, "resumed": True, "runtime_s": 0.0}
                attempt = round_state.begin_attempt(charges(folder))
            with tempfile.TemporaryDirectory(dir=dest) if campaign else nullcontext() as tmp:
                packet, settings = folder, cfg
                if campaign:
                    packet = Path(tmp) / folder.name
                    staged = round_state.snapshot_packet(folder, packet, original)
                    if cfg:
                        # Keep warm starts and paired gates on the current winner. Only the
                        # provisional output path may be changed by the workflow.
                        cfg.out_root.parent.mkdir(parents=True, exist_ok=True)
                        staging = resources.enter_context(tempfile.TemporaryDirectory(
                            prefix=".round-proposal-", dir=cfg.out_root.parent))
                        proposal = Path(staging) / folder.name
                        winner = cfg.out_root / folder.name
                        prior = loop._package_sha256(winner) if (winner / "solve.py").is_file() else None
                        settings = replace(cfg, tasks_dir=packet.parent, out_root=Path(staging),
                                           incumbent_root=cfg.out_root)
                if solver_fn is None:
                    if campaign:
                        replay_dir = Path(resources.enter_context(tempfile.TemporaryDirectory(dir=dest)))
                        if not cfg and (roots[0] / "solve.py").is_file():
                            binding = (roots[0], loop._package_sha256(roots[0]))
                    with _pipeline_slot(pool, capacity) as slots:
                        options = {"private_root": output / ".evaluation-private"} if include_ood else {}
                        result = _evaluate(packet, replay_dir, algorithms, time_limit, slots, settings, include_ood,
                                           **options)
                    if campaign and cfg:
                        binding = result.get("replay_binding")
                    if binding and loop._package_sha256(binding[0]) != binding[1]:
                        raise ValueError("Replayed package changed during evaluation")
                else:
                    result = solver_fn(packet, dest)
                if campaign and round_state.packet_state(packet) != staged:
                    raise ValueError("Public snapshot changed during evaluation")
            if not isinstance(result, dict):
                result = {"score": result}
            score = result.get("score")
            if score is not None and (type(score) not in (float, int) or not math.isfinite(score)):
                raise ValueError("Invalid problem score")
            status = result.get("status", "error" if result.get("error") else "ok")
            if status in round_state.COMPLETE and (result.get("error") or result.get("ood_feasible") is False
                                                   or (include_ood and not _verified_ood(result, replay_dir))):
                status = "failed"
            row = {"status": redact(str(status)), "score": score}
            if solver_fn is None:
                row["verification"] = result.get("verification", "local")
                if "replay_deadlines" in result:
                    row["replay_deadlines"] = result["replay_deadlines"]
            for field in ("ood_feasible", "ood_replay", "ood_results_sha256"):
                if field in result:
                    row[field] = result[field]
            if "held_out_score" in result:
                row["held_out_score"] = result["held_out_score"]
            if "held_out_score_source" in result:
                row["held_out_score_source"] = result["held_out_score_source"]
            if result.get("error"):
                row["error"] = redact(str(result["error"]))
            if attempt:
                row["attempt_id"] = attempt.stem
                if round_state.packet_state(folder) != original:
                    raise ValueError("Public packet changed during evaluation")
            installation = nullcontext()
            if (proposal is not None and row["status"] == "ok"
                    and (proposal.exists() or "proposal_digest" in result)):
                expected = result.get("proposal_digest")
                if (not identity or row.get("verification") != "published" or not expected or not proposal.exists()
                        or loop._package_sha256(proposal) != expected):
                    raise ValueError("Missing or changed verified proposal")
                current = loop._package_sha256(winner) if (winner / "solve.py").is_file() else None
                if current != prior:
                    raise ValueError("Incumbent changed during evaluation")
                if round_state.packet_state(folder) != original:
                    raise ValueError("Public packet changed before installation")
                installation = round_state.install_checked(proposal, winner)
                binding = (winner, expected)
            if identity and row["status"] in round_state.COMPLETE and row.get("verification") != "local":
                evidence = (round_state.install_evidence(replay_dir, dest, include_ood)
                            if binding else nullcontext())
                with installation, evidence:
                    artifacts = _artifacts(dest if binding else replay_dir, roots, include_ood)
                    if roots and not artifacts:
                        raise ValueError("Incomplete recovery evidence")
                    if round_state.packet_state(folder) != original:
                        raise ValueError("Public packet changed before checkpoint")
                    if binding and (binding[0] not in roots or loop._package_sha256(binding[0]) != binding[1]):
                        raise ValueError("Winner differs from replayed package")
                    if binding and (round_state.file_digest(dest / "results.json") != result.get("results_sha256")
                                    or (include_ood and not _verified_ood(row, dest))):
                        raise ValueError("Installed results differ from replay verdicts")
                    round_state.checkpoint(ledger, identity, artifacts, row)
            state = "complete" if row["status"] in round_state.COMPLETE else "failed"
        except (Exception, SystemExit) as exc:
            state = "failed"
            row = {"status": "error", "score": None, "error": redact(f"{type(exc).__name__}: {exc}")}
        finally:
            elapsed = round(time.monotonic() - t0, 6)
            if attempt:
                try:
                    round_state.finish_attempt(attempt, state, elapsed)
                except (OSError, KeyError, TypeError, ValueError):
                    # The durable started marker remains unresolved. Never discard a verified result.
                    pass
        row["runtime_s"] = elapsed
        return row

    with ThreadPoolExecutor(max_workers=admitted) as executor:
        problems = {p.name: row for p, row in zip(folders, executor.map(one, folders))}
    if campaign:
        for folder in folders:
            row = problems[folder.name]
            required = row.get("attempt_id") if row["status"] in round_state.COMPLETE else None
            row.update(round_state.attempt_totals(charges(folder), required))
    passed = sum(row["status"] in round_state.COMPLETE for row in problems.values())
    summary = {
        "workers": workers,
        "admitted_workers": admitted,
        "resumed_problems": sum(bool(r.get("resumed")) for r in problems.values()),
        "worker_s": round(sum(r["runtime_s"] for r in problems.values()), 6),
        "wall_s": round(time.monotonic() - start, 6),
        "num_problems": len(problems),
        "passed_problems": passed,
        "published_passes": sum(r["status"] in round_state.COMPLETE and r.get("verification") == "published"
                                for r in problems.values()),
        "failed_problems": len(problems) - passed,
        "problems": problems,
    }
    if solver_fn is None:
        summary["evaluation_slots"] = min(admitted, solver_slots)
    if campaign:
        costs = [r["campaign_worker_s"] for r in problems.values()]
        summary["campaign_worker_s"] = None if None in costs else round(sum(costs), 6)
        summary["unresolved_attempts"] = sum(r["unresolved_attempts"] for r in problems.values())
    if cfg is not None:
        summary["out_root"] = str(cfg.out_root)
    round_state.atomic_json(output / "round_summary.json", summary)
    return summary
