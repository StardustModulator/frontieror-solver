"""Evaluate algorithms on instances: run in the sandbox-like harness, check, score, aggregate."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from forlab import paths
from forlab.problems import Instance, Problem, generated_instances, load_problem
from forlab.sandbox import rmtree, run_algorithm, run_checker, solver_budget
from forlab.scoring import instance_score, mean

# Which benchmark instances stand in for the site's public instances. The site lists 1-2 "test instances" per
# testing problem but not their names; the benchmark's tiny instance is public for every problem we've seen.
# Everything else is treated as a private stand-in. Override with --public.
DEFAULT_PUBLIC = ["tiny_instance"]

MAX_PARALLEL = 3


@dataclass
class InstanceEval:
    problem: str
    instance: str
    public: bool
    status: str  # feasible | infeasible | timeout | memory | crash | no_solution | too_large | no_objective |
    # checker_error | start_error | skipped
    score: float | None  # None: feasible but no reference to score against
    objective: float | None
    reference: float | None
    reference_status: str | None
    runtime_s: float
    time_share: float
    peak_rss_mb: float
    message: str = ""
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class CpuSlots:
    """Hands out disjoint pairs of CPUs to concurrent runs (2 vCPU per run, like the sandbox)."""

    def __init__(self, n: int):
        try:
            avail = sorted(os.sched_getaffinity(0))
        except AttributeError:  # pragma: no cover
            avail = list(range(os.cpu_count() or 2))
        pairs = [avail[i:i + 2] for i in range(0, len(avail) - 1, 2)]
        self._free = pairs[:max(1, n)] if pairs else [None]
        self._lock = threading.Condition()

    def acquire(self):
        with self._lock:
            while not self._free:
                self._lock.wait()
            return self._free.pop(0)

    def release(self, slot):
        with self._lock:
            self._free.append(slot)
            self._lock.notify()


def evaluate_instance(algo_dir: Path, problem: Problem, inst: Instance, time_limit: int, public: bool,
                      work_root: Path | None = None, cpus=None, keep_work: bool = False,
                      mem_mode: str = "both", python: str | None = None, reserve_seconds: int = 0) -> InstanceEval:
    safe = inst.name.replace(":", "_")
    work = (work_root or paths.RUNS / "eval") / problem.slug / f"{safe}-{os.getpid()}-{time.time_ns()}"
    run = run_algorithm(algo_dir, problem.slug, inst.path, time_limit=time_limit, workdir=work, cpus=cpus,
                        mem_mode=mem_mode, python=python, reserve_seconds=reserve_seconds)
    base = dict(problem=problem.slug, instance=inst.name, public=public, reference=inst.reference,
                reference_status=inst.reference_status, runtime_s=round(run.wall_s, 3),
                peak_rss_mb=round(run.peak_rss_mb, 1))
    try:
        if run.status != "ok":
            return InstanceEval(status=run.status, score=0.0, objective=None, time_share=1.0,
                                message=run.message, **base)
        chk = run_checker(problem.checker, inst.path, Path(run.solution_path), python=python)
        if not chk.feasible:
            return InstanceEval(status=chk.status, score=0.0, objective=chk.objective, time_share=1.0,
                                message=chk.message, violations=chk.violations[:20], **base)
        score = instance_score(chk.objective, inst.reference, problem.direction) if inst.reference is not None else None
        return InstanceEval(status="feasible", score=score,
                            objective=chk.objective, time_share=min(1.0, run.wall_s / time_limit), **base)
    finally:
        if not keep_work:
            rmtree(work)


def evaluate_problem(algo_dir: Path, problem: Problem, instances: list[Instance] | None = None,
                     time_limit: int | None = None, public: list[str] | None = None, jobs: int = 1,
                     skip_after_public_failure: bool = True, keep_work: bool = False, mem_mode: str = "both",
                     progress=None, slots: CpuSlots | None = None, python: str | None = None,
                     reserve_seconds: int = 0) -> list[InstanceEval]:
    """Evaluate one algorithm folder on a problem. Public instances run first; if one fails, the remaining
    instances are skipped and score 0 (the official rule) unless skip_after_public_failure is False."""
    instances = instances if instances is not None else problem.instances
    time_limit = time_limit or problem.time_limit_s
    solver_budget(time_limit, reserve_seconds)  # reject a bad reserve before any run
    public_names = set(DEFAULT_PUBLIC if public is None else public)
    pub = [i for i in instances if i.name in public_names]
    priv = [i for i in instances if i.name not in public_names]
    jobs = max(1, min(jobs, MAX_PARALLEL))
    slots = slots or CpuSlots(jobs)

    def one(inst: Instance, is_public: bool) -> InstanceEval:
        slot = slots.acquire()
        try:
            r = evaluate_instance(algo_dir, problem, inst, time_limit, is_public, cpus=slot, keep_work=keep_work,
                                  mem_mode=mem_mode, python=python, reserve_seconds=reserve_seconds)
        finally:
            slots.release(slot)
        if progress:
            progress(r)
        return r

    results: list[InstanceEval] = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        results += list(ex.map(lambda i: one(i, True), pub))
        failed = next((r for r in results if r.status != "feasible"), None)
        if failed and skip_after_public_failure:
            for inst in priv:
                results.append(InstanceEval(
                    problem=problem.slug, instance=inst.name, public=False, status="skipped", score=0.0,
                    objective=None, reference=inst.reference, reference_status=inst.reference_status,
                    runtime_s=0.0, time_share=1.0, peak_rss_mb=0.0,
                    message=f"Not run: the algorithm failed on public instance {failed.instance}"))
        else:
            results += list(ex.map(lambda i: one(i, False), priv))
    return results


def summarize(results: list[InstanceEval], private_only: bool = False) -> dict:
    """Per-problem means, overall mean (problems weighted equally), pass counts and time share."""
    by_problem: dict[str, list[InstanceEval]] = {}
    for r in results:
        by_problem.setdefault(r.problem, []).append(r)
    problems = {}
    for slug, rs in by_problem.items():
        counted = [r for r in rs if (not private_only or not r.public)] or rs
        scored = [r for r in counted if r.score is not None]
        problems[slug] = {
            "mean_score": round(mean(r.score for r in scored), 4) if scored else None,
            "feasible": sum(r.status == "feasible" for r in counted),
            "instances": len(counted),
            "all_feasible": all(r.status == "feasible" for r in counted),
            "mean_time_share": round(mean(r.time_share for r in counted), 4),
            "mean_runtime_s": round(mean(r.runtime_s for r in counted), 2),
        }
    scored_problems = [p["mean_score"] for p in problems.values() if p["mean_score"] is not None]
    return {
        "problems": problems,
        "overall_mean_score": round(mean(scored_problems), 4) if scored_problems else None,
        "overall_time_share": round(mean(p["mean_time_share"] for p in problems.values()), 4) if problems else None,
        "passed_problems": sum(p["all_feasible"] for p in problems.values()),
        "num_problems": len(problems),
        "private_only": private_only,
    }


def markdown_report(results: list[InstanceEval], summary: dict, title: str = "Benchmark") -> str:
    lines = [f"# {title}", ""]
    lines += ["| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in results:
        obj = "" if r.objective is None else f"{r.objective:.6g}"
        ref = "" if r.reference is None else f"{r.reference:.6g}" + (f" ({r.reference_status})" if r.reference_status else "")
        score = "" if r.score is None else f"{r.score:.4f}"
        name = r.instance + (" (public)" if r.public else "")
        lines.append(f"| {r.problem} | {name} | {r.status} | {obj} | {ref} | {score} | {r.runtime_s:.1f} | {r.peak_rss_mb:.0f} |")
    lines += ["", "## Per problem", "", "| problem | mean score | feasible | mean time share | mean runtime s |",
              "|---|---:|---:|---:|---:|"]
    for slug, p in summary["problems"].items():
        ms = "" if p["mean_score"] is None else f"{p['mean_score']:.4f}"
        lines.append(f"| {slug} | {ms} | {p['feasible']}/{p['instances']} | {p['mean_time_share']:.3f} | {p['mean_runtime_s']:.1f} |")
    ov = summary["overall_mean_score"]
    lines += ["", f"**Overall mean score** (problems weighted equally): {'' if ov is None else f'{ov:.4f}'}  ",
              f"**Problems with every instance feasible**: {summary['passed_problems']}/{summary['num_problems']}  ",
              f"**Overall mean time share**: {summary['overall_time_share']}", ""]
    return "\n".join(lines)


def bench(algo_root: Path, slugs: list[str], instance_filter: list[str] | None = None, time_limit: int | None = None,
          jobs: int = 1, include_generated: bool = False, public: list[str] | None = None,
          skip_after_public_failure: bool = True, mem_mode: str = "both", progress=None,
          reserve_seconds: int = 0) -> list[InstanceEval]:
    """Run <algo_root>/<slug>/solve.py for each slug. jobs <= 3 runs at once across all problems."""
    problems = [load_problem(slug) for slug in slugs]
    for problem in problems:  # limits can differ: check them all before the first run
        solver_budget(time_limit or problem.time_limit_s, reserve_seconds)
    jobs = max(1, min(jobs, MAX_PARALLEL))
    slots = CpuSlots(jobs)
    results: list[InstanceEval] = []
    lock = threading.Lock()

    def per_problem(problem: Problem) -> list[InstanceEval]:
        slug = problem.slug
        insts = list(problem.instances)
        if instance_filter:
            insts = [i for i in insts if i.name in instance_filter or i.name.split("_")[0] in instance_filter]
        if include_generated:
            insts += generated_instances(slug)
        algo = Path(algo_root) / slug
        return evaluate_problem(algo, problem, insts, time_limit=time_limit, public=public, jobs=jobs,
                                skip_after_public_failure=skip_after_public_failure, mem_mode=mem_mode,
                                progress=progress, slots=slots, reserve_seconds=reserve_seconds)

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for rs in ex.map(per_problem, problems):
            with lock:
                results += rs
    return results


def write_reports(results: list[InstanceEval], out_prefix: Path, title: str, meta: dict | None = None) -> dict:
    summary = summarize(results)
    summary_private = summarize(results, private_only=True)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "summary": summary, "summary_private_only": summary_private,
               "results": [r.to_dict() for r in results]}
    out_prefix.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    md = markdown_report(results, summary, title)
    if meta:
        md += "\n## Run settings\n\n" + "\n".join(f"- {k}: {v}" for k, v in meta.items()) + "\n"
    out_prefix.with_suffix(".md").write_text(md)
    return summary
