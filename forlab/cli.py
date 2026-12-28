"""Run, benchmark, compare and package FrontierOR algorithms, or access the Main-track API."""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import import_module
from pathlib import Path

from forlab import paths


def _progress(r):
    score = "-" if r.score is None else f"{r.score:.4f}"
    print(f"  {r.problem:14s} {r.instance:22s} {r.status:12s} obj={r.objective} ref={r.reference} "
          f"score={score} t={r.runtime_s:.1f}s rss={r.peak_rss_mb:.0f}MB {r.message[:120]}", flush=True)


def _budgets(a, problems):
    """Print and return each problem's watchdog and solver seconds; None if the reserve does not fit one of them."""
    from forlab.sandbox import solver_budget

    budgets = {}
    for p in problems:
        limit = a.time_limit or p.time_limit_s
        try:
            budgets[p.slug] = {"watchdog": limit, "solver": solver_budget(limit, a.reserve_seconds)}
        except ValueError as e:
            print(f"{a.cmd} failed: {p.slug}: {e}", file=sys.stderr)
            return None
    for slug, b in budgets.items():
        print(f"budget {slug}: watchdog {b['watchdog']} s, solver {b['solver']} s", flush=True)
    return budgets


def cmd_run(a):
    from forlab.evaluate import evaluate_problem, summarize
    from forlab.problems import generated_instances, load_problem

    problem = load_problem(a.slug)
    if _budgets(a, [problem]) is None:
        return 2
    insts = problem.instances
    if a.instance:
        insts = [problem.instance(n) for n in a.instance]
    if a.generated:
        insts = insts + generated_instances(a.slug)
    algo = Path(a.algo) if a.algo else paths.ALGORITHMS / a.slug
    if (algo / a.slug / "solve.py").exists() and not (algo / "solve.py").exists():
        algo = algo / a.slug
    rs = evaluate_problem(algo, problem, insts, time_limit=a.time_limit, public=a.public, jobs=a.jobs,
                          skip_after_public_failure=not a.no_skip, keep_work=a.keep, mem_mode=a.mem_mode,
                          progress=_progress, reserve_seconds=a.reserve_seconds)
    s = summarize(rs)
    print(json.dumps(s["problems"], indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps([r.to_dict() for r in rs], indent=2))
    return 0 if all(r.status == "feasible" for r in rs) else 1


def cmd_bench(a):
    from forlab.evaluate import bench, write_reports
    from forlab.problems import available_slugs, load_problem

    slugs = a.slugs or (paths.TESTING_SLUGS if not a.all else available_slugs())
    budgets = _budgets(a, [load_problem(s) for s in slugs])
    if budgets is None:
        return 2
    t0 = time.time()
    rs = bench(Path(a.algo_root), slugs, instance_filter=a.instance, time_limit=a.time_limit, jobs=a.jobs,
               include_generated=a.generated, public=a.public, skip_after_public_failure=not a.no_skip,
               mem_mode=a.mem_mode, progress=_progress, reserve_seconds=a.reserve_seconds)
    meta = {"algo_root": a.algo_root, "time_limit_s": a.time_limit or 60,
            "reserve_seconds": a.reserve_seconds, "budgets_s": budgets, "jobs": a.jobs,
            "mem_mode": a.mem_mode, "wall_s": round(time.time() - t0, 1),
            "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "python": sys.version.split()[0]}
    s = write_reports(rs, Path(a.out), a.title, meta)
    print(f"overall mean score {s['overall_mean_score']}, passed problems {s['passed_problems']}/{s['num_problems']}")
    print(f"wrote {a.out}.json and {a.out}.md")
    return 0


def cmd_pack(a):
    from forlab.audit import audit_zip
    from forlab.pack import PackError, pack

    try:
        info = pack(Path(a.round_dir), Path(a.output), slugs=a.slugs or None)
    except PackError as e:
        print(f"pack failed: {e}", file=sys.stderr)
        return 2
    report = audit_zip(Path(a.output), info["problems"])
    info["verify"] = report["problems"] or "ok"
    print(json.dumps(info, indent=2))
    return 0 if report["passed"] else 2


def cmd_audit_zip(a):
    from forlab.audit import audit_zip

    report = audit_zip(Path(a.archive), a.expected, a.provenance_root, require_watchdog=a.require_watchdog)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def cmd_fetch(a):
    from forlab.fetch import fetch_task

    for slug in a.slugs:
        for line in fetch_task(slug, include_large=not a.tiny_only, dry_run=a.dry_run):
            print(line)
    return 0


def cmd_gen(a):
    from forlab.generators import generate

    out = generate(a.kind, a.n, a.seed, Path(a.out) if a.out else None, size=a.size)
    for p in out:
        print(p)
    return 0


def cmd_knapsack_duel(a):
    from forlab.knapsack_duel import main as duel_main

    return duel_main(["--size", a.size, "--seeds", str(a.seeds)])


def cmd_netdesign_duel(a):
    from forlab.netdesign_duel import main as duel_main

    return duel_main(["--size", a.size, "--seeds", str(a.seeds)])


def _agent_settings(a):
    return dict(seed_from=a.seed_from, partner_from=a.partner_from, donor_from=a.donor_from, guidance_file=a.guidance_file,
                warm_start=a.warm_start, allow_unavailable_ood=a.allow_unavailable_ood,
                reference_override=a.reference_override, require_watchdog=a.require_watchdog)


def cmd_agent(a):
    from forlab.agent.loop import AgentConfig, run_agent

    cfg = AgentConfig(backend=a.backend, model=a.model, effort=a.effort, iterations=a.iterations,
                      codex_model=a.codex_model, codex_effort=a.codex_effort, evolutionary=a.evolutionary,
                      paradigms=tuple(a.paradigms), population_size=a.population_size,
                      time_limit=a.time_limit, eval_instances=a.instance, held_out=a.held_out,
                      max_budget_usd=a.max_budget_usd, jobs=a.jobs, **_agent_settings(a),
                      agent_timeout_s=a.agent_timeout, tasks_dir=Path(a.tasks_dir) if a.tasks_dir else None,
                      split_seed=a.split_seed)
    rc = 0
    for slug in a.slugs:
        res = run_agent(slug, cfg)
        print(json.dumps(res, indent=2, default=str))
        if res.get("stopped") == "usage_limit":
            print("usage limit reported by the backend: stopping (no retries)")
            return 3
        if not res.get("best"):
            rc = 1
    return rc


def cmd_api(a):
    from forlab import api

    try:
        if a.action == "me":
            result = api.me()
        elif a.action == "pull-round":
            result = api.pull_round(round_id=a.round_id, dest=a.dest)
        elif a.action == "submit":
            if not a.confirm and not a.dry_run:
                raise ValueError("Uploads count toward the Stage-1 quota (1/day, 7/week; Testing 4/day). Use --confirm to submit or --dry-run to check locally.")
            requirements = a.requirements_file.read_text() if a.requirements_file else a.requirements
            result = api.submit(a.zip_path, round_id=a.round_id, docker_image=a.docker_image,
                                requirements=requirements, acknowledge_missing=a.acknowledge_missing, dry_run=a.dry_run)
        else:
            result = api.status(submission_id=a.submission_id, round_id=a.round_id)
    except (api.ApiError, OSError, ValueError) as exc:
        print(api.redact(f"api {a.action} failed: {exc}"), file=sys.stderr)
        return 2
    print(result if isinstance(result, Path) else json.dumps(result, indent=2))
    return 0


def cmd_round_run(a):
    from forlab.agent.loop import AgentConfig
    from forlab.orchestrator import run_round

    options = {}
    if a.solve:
        options = dict(
            solve=True,
            agent_config=AgentConfig(jobs=1, **_agent_settings(a)),
            backend=a.backend,
            evolutionary=a.evolutionary,
            iterations=a.iterations,
            codex_model=a.codex_model,
            codex_effort=a.codex_effort,
            population_size=a.population_size,
            held_out=a.held_out,
            agent_timeout_s=a.agent_timeout,
            out_root=a.out_root,
        )
    if a.resume_key is not None:
        options["resume_key"] = a.resume_key
    if a.memory_budget_mb is not None:
        options["memory_budget_mb"] = a.memory_budget_mb
    try:
        summary = run_round(
            a.round_dir, a.out_dir, workers=a.workers, algo_root=a.algo_root, time_limit=a.time_limit,
            **options,
        )
    except (OSError, ValueError) as exc:
        print(f"round-run failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed_problems"] else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    # These modules own their argument parsers. Pass through even leading flags and --help.
    standalone = {
        "stress": "project a saved benchmark onto a slower machine",
        "portfolio": "choose a solver per problem from two benchmark reports",
        "blend": "build the mixed ZIP recommended by portfolio",
    }
    if argv and argv[0] in standalone:
        return import_module(f"forlab.{argv[0]}").main(argv[1:])

    p = argparse.ArgumentParser(prog="forlab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_eval(sp):
        sp.add_argument("--time-limit", type=int, default=None, help="seconds (default: problem's, 60)")
        sp.add_argument("--reserve-seconds", type=int, default=0, metavar="N",
                        help="local experiment: tell the solver N seconds less; the kill and scoring keep the full limit")
        sp.add_argument("--instance", nargs="*", help="instance names (default: all)")
        sp.add_argument("--public", nargs="*", default=None, help="instances treated as public (default tiny_instance)")
        sp.add_argument("--no-skip", action="store_true", help="run private instances even after a public failure")
        sp.add_argument("--generated", action="store_true", help="also run held-out generated instances")
        sp.add_argument("--jobs", type=int, default=1, help="concurrent runs (max 3)")
        sp.add_argument("--mem-mode", default="both", choices=["both", "rss", "as", "none"])

    sp = sub.add_parser("run", help="run one algorithm folder on a problem's instances")
    sp.add_argument("slug")
    sp.add_argument("--algo", help="folder with solve.py (default algorithms/<slug>)")
    sp.add_argument("--keep", action="store_true", help="keep run work dirs under runs/eval")
    sp.add_argument("--json")
    common_eval(sp)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("bench", help="run <algo-root>/<slug>/solve.py over many problems")
    sp.add_argument("slugs", nargs="*")
    sp.add_argument("--algo-root", default=str(paths.BASELINES))
    sp.add_argument("--all", action="store_true", help="every task on disk")
    sp.add_argument("--out", default=str(paths.RUNS / "bench"))
    sp.add_argument("--title", default="Benchmark")
    common_eval(sp)
    sp.set_defaults(fn=cmd_bench)

    sp = sub.add_parser("pack", help="build a submission archive")
    sp.add_argument("round_dir")
    sp.add_argument("-o", "--output", default="submission.zip")
    sp.add_argument("--slugs", nargs="*", help="required slugs (the open round's problems)")
    sp.set_defaults(fn=cmd_pack)

    sp = sub.add_parser("audit-zip", help="offline check of a packed archive (no extraction, no execution); JSON")
    sp.add_argument("archive")
    sp.add_argument("--expected", nargs="+", required=True, metavar="SLUG", help="exact set of problem slugs")
    sp.add_argument("--require-watchdog", action="store_true", help="fail on missing daemon os._exit watchdogs")
    sp.add_argument("--provenance-root", type=Path, metavar="DIR",
                    help="also require every packed file to match DIR/<slug>/provenance.json (local consistency only)")
    sp.set_defaults(fn=cmd_audit_zip)

    sp = sub.add_parser("fetch", help="download benchmark tasks from Hugging Face (optional)")
    sp.add_argument("slugs", nargs="+")
    sp.add_argument("--tiny-only", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(fn=cmd_fetch)

    sp = sub.add_parser("gen", help="generate seeded instances")
    sp.add_argument("kind", help="problem slug or generic kind (see forlab.generators.KINDS)")
    sp.add_argument("--n", type=int, default=3)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--size", default="medium", choices=["tiny", "small", "medium", "large"])
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_gen)

    sp = sub.add_parser("knapsack-duel", help="greedy vs price-guided knapsack with an upper bound; practice only, JSON")
    sp.add_argument("--size", default="medium", choices=["tiny", "small", "medium", "large"])
    sp.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 0")
    sp.set_defaults(fn=cmd_knapsack_duel)

    sp = sub.add_parser("netdesign-duel", help="one-pass vs slope-scaled network design with a lower bound; practice only, JSON")
    sp.add_argument("--size", default="medium", choices=["tiny", "small", "medium", "large"])
    sp.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 0")
    sp.set_defaults(fn=cmd_netdesign_duel)

    from forlab.agent.backends import CLAUDE_EFFORT, CLAUDE_MODEL, CODEX_EFFORT, CODEX_MODEL
    from forlab.agent.evolution import PARADIGMS

    def agent_options(sp):
        sp.add_argument("--backend", default="codex", choices=["claude", "codex", "failover", "auto", "mock"],
                        help="default: codex. failover/auto try Codex then Claude.")
        sp.add_argument("--iterations", type=int, default=3, help="linear iterations or evolutionary generations")
        sp.add_argument("--evolutionary", action=argparse.BooleanOptionalAction, default=True,
                        help="evolve candidates across solver paradigms (default: True; pass --no-evolutionary for linear)")
        sp.add_argument("--codex-model", default=CODEX_MODEL)
        sp.add_argument("--codex-effort", default=CODEX_EFFORT)
        sp.add_argument("--population-size", type=int, default=3, help="total candidates per evolutionary generation")
        sp.add_argument("--held-out", type=int, default=2, help="extra generated holdouts per problem")
        sp.add_argument("--agent-timeout", type=int, default=2400, help="seconds per agent call")
        sp.add_argument("--seed-from", help="folder whose solve.py takes priority over the incumbent")
        sp.add_argument("--partner-from", metavar="PATH",
                        help="development partner. With an explicit --seed-from, supply both distinct packages "
                             "on the first evolutionary call")
        sp.add_argument("--donor-from", metavar="PATH",
                        help="second development solver for a first evolutionary island with the seed and --partner-from")
        sp.add_argument("--guidance-file", type=Path, metavar="PATH",
                        help="UTF-8 development guidance to append to the solver task")
        sp.add_argument("--no-warm-start", dest="warm_start", action="store_false",
                        help="skip automatic seeding from the incumbent")
        sp.add_argument("--allow-unavailable-ood", action="store_true",
                        help="waive structurally unavailable OOD buckets")
        sp.add_argument("--reference-override", type=Path, metavar="PATH", help="JSON offline reference overrides")
        sp.add_argument("--no-require-watchdog", dest="require_watchdog", action="store_false",
                        help="allow promotion without a daemon os._exit watchdog")

    sp = sub.add_parser("agent", help="generate and evaluate algorithms/<slug>/solve.py")
    sp.add_argument("slugs", nargs="+")
    sp.add_argument("--tasks-dir", "--round-dir", dest="tasks_dir", help="benchmark tasks or a pulled round directory")
    agent_options(sp)
    sp.add_argument("--model", default=CLAUDE_MODEL, help="Claude model, including on failover")
    sp.add_argument("--effort", default=CLAUDE_EFFORT, help="Claude effort, including on failover")
    sp.add_argument("--paradigms", nargs="+", choices=PARADIGMS, default=PARADIGMS)
    sp.add_argument("--time-limit", type=int, default=None,
                    help="seconds (default: inherit each problem/instance time_limit_s)")
    sp.add_argument("--instance", nargs="*", help="benchmark pool before splitting (default all)")
    sp.add_argument("--max-budget-usd", type=float, default=None)
    sp.add_argument("--jobs", type=int, default=2)
    sp.add_argument("--split-seed", type=int, default=42,
                    help="seed for the dev/held-out split (default 42; change it for repeated runs)")
    sp.set_defaults(fn=cmd_agent)

    for name, help_text in standalone.items():
        sub.add_parser(name, help=help_text)

    sp = sub.add_parser("api", help="Main-track API (requires FRONTIEROR_API_TOKEN or FRONTIEROR_TOKEN)")
    sp.set_defaults(fn=cmd_api)
    actions = sp.add_subparsers(dest="action", required=True)
    actions.add_parser("me", help="show account, team, current round and quota")
    pull = actions.add_parser("pull-round", help="list current problems or download them with --dest")
    pull.add_argument("--dest", type=Path, help="empty directory for problems, checkers and public instances")
    submit = actions.add_parser("submit", allow_abbrev=False, help="audit a ZIP and optionally upload it")
    archive = submit.add_mutually_exclusive_group(required=True)
    archive.add_argument("zip_path", nargs="?", type=Path, default=argparse.SUPPRESS, metavar="ZIP")
    archive.add_argument("--zip-path", "--zip", type=Path, metavar="ZIP")
    submit.add_argument("--confirm", action="store_true", help="authorize an upload against the Stage-1 quota (1/day, 7/week; Testing 4/day)")
    submit.add_argument("--dry-run", action="store_true", help="check locally without contacting the portal or checking the round")
    submit.add_argument("--docker-image", default="python-3.12", choices=["python-3.12", "python-3.14"])
    deps = submit.add_mutually_exclusive_group()
    deps.add_argument("--requirements", help="extra packages as text, one per line")
    deps.add_argument("--requirements-file", type=Path, help="read extra packages from a file")
    submit.add_argument("--acknowledge-missing", action="store_true", help="accept zero scores for missing problems")
    status = actions.add_parser("status", help="get a submission by ID, or current round and quota without an ID")
    identifier = status.add_mutually_exclusive_group()
    identifier.add_argument("submission_id", nargs="?", default=argparse.SUPPRESS, metavar="ID")
    identifier.add_argument("--submission-id", metavar="ID")
    for action in (pull, submit, status):
        action.add_argument("--round-id", help="require this current round number (checked via /me)")

    sp = sub.add_parser("round-run", help="evaluate local algorithms in parallel across a round")
    sp.add_argument("--round-dir", type=Path, required=True, help="downloaded problems or benchmark tasks directory")
    sp.add_argument("--out-dir", type=Path, default=paths.RUNS / "round", help="output directory (default runs/round)")
    sp.add_argument("--workers", type=int, default=3, help="parallel problems (default 3)")
    sp.add_argument("--resume-key", help="reuse validated indexed public packet completions for this experiment")
    sp.add_argument("--memory-budget-mb", type=int, help="available memory for round pipelines after host reserve")
    sp.add_argument("--algo-root", type=Path, help="folder of <slug>/solve.py algorithms (default algorithms/)")
    sp.add_argument("--time-limit", type=int, help="override the problem time limit in seconds")
    sp.add_argument("--solve", action="store_true", help="run an agent on each problem before evaluating its winner")
    sp.add_argument("--out-root", type=Path, help="generated algorithms for --solve (default <out-dir>/algorithms)")
    agent_options(sp)
    sp.set_defaults(fn=cmd_round_run)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
