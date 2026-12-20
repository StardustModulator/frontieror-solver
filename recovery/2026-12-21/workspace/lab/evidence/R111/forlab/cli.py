"""forlab command line: run, bench, pack, fetch, gen, agent."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from forlab import paths


def _progress(r):
    score = "-" if r.score is None else f"{r.score:.4f}"
    print(f"  {r.problem:14s} {r.instance:22s} {r.status:12s} obj={r.objective} ref={r.reference} "
          f"score={score} t={r.runtime_s:.1f}s rss={r.peak_rss_mb:.0f}MB {r.message[:120]}", flush=True)


def cmd_run(a):
    from forlab.evaluate import evaluate_problem, summarize
    from forlab.problems import generated_instances, load_problem

    problem = load_problem(a.slug)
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
                          progress=_progress)
    s = summarize(rs)
    print(json.dumps(s["problems"], indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps([r.to_dict() for r in rs], indent=2))
    return 0 if all(r.status == "feasible" for r in rs) else 1


def cmd_bench(a):
    from forlab.evaluate import bench, write_reports
    from forlab.problems import available_slugs

    slugs = a.slugs or (paths.TESTING_SLUGS if not a.all else available_slugs())
    t0 = time.time()
    rs = bench(Path(a.algo_root), slugs, instance_filter=a.instance, time_limit=a.time_limit, jobs=a.jobs,
               include_generated=a.generated, public=a.public, skip_after_public_failure=not a.no_skip,
               mem_mode=a.mem_mode, progress=_progress)
    meta = {"algo_root": a.algo_root, "time_limit_s": a.time_limit or 60, "jobs": a.jobs,
            "mem_mode": a.mem_mode, "wall_s": round(time.time() - t0, 1),
            "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "python": sys.version.split()[0]}
    s = write_reports(rs, Path(a.out), a.title, meta)
    print(f"overall mean score {s['overall_mean_score']}, passed problems {s['passed_problems']}/{s['num_problems']}")
    print(f"wrote {a.out}.json and {a.out}.md")
    return 0


def _check_roster(round_dir, output, slugs, roster):
    """Return the selected slugs after requiring an exact match with an independent roster."""
    from forlab.pack import SLUG_RE, PackError, collect

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise PackError(f"roster: duplicate object key {key!r}")
            result[key] = value
        return result

    def reject_constant(value):
        raise PackError(f"roster: non-finite constant {value}")

    for slug in slugs or ():
        if not SLUG_RE.fullmatch(slug):
            raise PackError(f"invalid slug {slug!r}")

    path = Path(roster)
    try:
        for target in (Path(output), Path(f"{output}.tmp")):
            if path.resolve() == target.resolve() or (target.exists() and path.samefile(target)):
                raise PackError(f"roster: path conflicts with output file {str(target)!r}")
        raw = path.read_bytes()
    except (OSError, RuntimeError) as exc:
        raise PackError(f"roster: cannot read {str(path)!r}: {exc}") from exc

    try:
        entries = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys, parse_constant=reject_constant)
    except PackError:
        raise
    except (ValueError, RecursionError) as exc:
        raise PackError(f"roster: invalid UTF-8 JSON: {exc}") from exc

    if not isinstance(entries, list) or not entries:
        raise PackError("roster: expected a nonempty array")
    expected = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise PackError(f"roster entry {index}: expected an object")
        slug = entry.get("slug")
        if not isinstance(slug, str) or not SLUG_RE.fullmatch(slug):
            raise PackError(f"roster entry {index}: invalid slug {slug!r}")
        if slug in expected:
            raise PackError(f"roster entry {index}: duplicate slug {slug!r}")
        expected.add(slug)

    selected = sorted(collect(Path(round_dir))) if slugs is None else list(slugs)
    missing, unexpected = sorted(expected - set(selected)), sorted(set(selected) - expected)
    if missing or unexpected:
        raise PackError(f"roster mismatch: missing={missing}, unexpected={unexpected}")
    return selected


def cmd_pack(a):
    from forlab.pack import PackError, pack, verify

    try:
        if a.slugs is not None:
            if not a.slugs:
                raise PackError("empty --slugs selection")
            seen = set()
            for slug in a.slugs:
                if slug in seen:
                    raise PackError(f"duplicate --slugs name: {slug!r}")
                seen.add(slug)
        if a.roster is not None:
            a.slugs = _check_roster(a.round_dir, a.output, a.slugs, a.roster)
        info = pack(Path(a.round_dir), Path(a.output), slugs=a.slugs or None)
    except PackError as e:
        print(f"pack failed: {e}", file=sys.stderr)
        return 2
    probs = verify(Path(a.output), a.slugs or None)
    info["verify"] = probs or "ok"
    print(json.dumps(info, indent=2))
    return 0 if not probs else 2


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


def cmd_agent(a):
    from forlab.agent.loop import AgentConfig, run_agent

    cfg = AgentConfig(backend=a.backend, model=a.model, effort=a.effort, iterations=a.iterations,
                      time_limit=a.time_limit, eval_instances=a.instance, held_out=a.held_out,
                      seed_from=a.seed_from, max_budget_usd=a.max_budget_usd, jobs=a.jobs,
                      agent_timeout_s=a.agent_timeout)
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="forlab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_eval(sp):
        sp.add_argument("--time-limit", type=int, default=None, help="seconds (default: problem's, 60)")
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
    sp.add_argument(
        "--roster", metavar="PATH", help="JSON array of objects whose slugs must exactly match the selection"
    )
    sp.set_defaults(fn=cmd_pack)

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

    sp = sub.add_parser("agent", help="Claude Code writes/improves algorithms/<slug>/solve.py")
    sp.add_argument("slugs", nargs="+")
    sp.add_argument("--backend", default="claude", choices=["claude", "mock"])
    sp.add_argument("--model", default="claude-opus-5-5")
    sp.add_argument("--effort", default="medium")
    sp.add_argument("--iterations", type=int, default=3)
    sp.add_argument("--time-limit", type=int, default=60)
    sp.add_argument("--instance", nargs="*", help="benchmark instances used for feedback (default all)")
    sp.add_argument("--held-out", type=int, default=2, help="generated held-out instances per problem")
    sp.add_argument("--seed-from", default=None, help="optional folder whose solve.py the agent may start from")
    sp.add_argument("--max-budget-usd", type=float, default=None)
    sp.add_argument("--jobs", type=int, default=2)
    sp.add_argument("--agent-timeout", type=int, default=2400, help="seconds per agent call")
    sp.set_defaults(fn=cmd_agent)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
