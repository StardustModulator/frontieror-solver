"""Drop-in agent for the official FrontierOR starter (docs/starter-kit): `find_algorithm(problem, tools, settings)`
with the Claude Code CLI instead of OpenRouter.

Install: copy this `agent/` folder over the starter's `agent/`, and in frontieror.toml set
    [agent]
    entry = "agent:find_algorithm"
    model = "claude-opus-5-5"
    effort = "medium"
    max_attempts = 4
The `claude` CLI must be installed and signed in. Nothing else is needed (no API key in the repo).

Per problem: a work dir runs/<slug>/claude/ gets the description, schemas, the checker (when published) and the
public instances; Claude Code writes candidate/solve.py there (a complete program with its own argparse, so
`tools.test(..., add_data_loader=False)`), the toolkit tests it the sandbox way, the failures and objectives go back
to the same Claude session, and the best candidate is saved with `tools.save(code, add_data_loader=False)`.
A usage/rate limit reported by Claude stops the loop at once (no retries).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

USAGE = re.compile(r"usage limit|rate limit|limit reached|hit your limit|\b429\b|quota", re.IGNORECASE)

TASK = """\
Write a Python program `candidate/solve.py` for the optimization problem below. It is run as
    python solve.py --problem {slug} --instance <instance.json> --output <solution.json> --time-limit <seconds>
from its own read-only folder, with Python {python}, 2 CPUs, 4 GB RAM and no network. Packages: {packages}.
It must parse those four arguments, write one JSON solution in the solution schema with an objective_value equal
to the one recomputed from its decisions, and exit with code 0 a few seconds before the time limit (a program still
running at the limit scores 0). Write a feasible solution early, improve it while time remains, keep the best, use at
most 2 threads. The instance files in instances/ are public examples; the checker, when present, is
problem/feasibility_check.py. Instances are scored by objective relative to a reference (the problem is a
{objective} problem); infeasible solutions score 0.

# Description
{description}

# Instance schema
{instance_schema}

# Solution schema
{solution_schema}
"""


def _claude(prompt: str, cwd: Path, settings: dict, session: str | None) -> dict:
    cmd = ["claude", "-p", prompt, "--model", settings.get("model", "claude-opus-5-5"),
           "--effort", settings.get("effort", "medium"), "--permission-mode", "acceptEdits",
           "--output-format", "json", "--tools", "Read,Write,Edit,Glob,Grep",
           "--setting-sources", "", "--strict-mcp-config"]
    if session:
        cmd += ["--resume", session]
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=settings.get("timeout_s", 2400),
                          stdin=subprocess.DEVNULL)
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        data = {"is_error": True, "result": proc.stdout + proc.stderr}
    if proc.returncode != 0:
        data["is_error"] = True
    return data


def find_algorithm(problem, tools, settings: dict) -> None:
    work = tools.runs_dir / "claude"
    (work / "problem").mkdir(parents=True, exist_ok=True)
    (work / "instances").mkdir(exist_ok=True)
    (work / "candidate").mkdir(exist_ok=True)
    for inst in problem.instances:
        shutil.copyfile(inst.path, work / "instances" / inst.path.name)
    if problem.checker is not None:
        src = Path(problem.checker)
        for f in (src.parent if src.is_file() else src).glob("*.py"):
            shutil.copyfile(f, work / "problem" / f.name)
    prompt = TASK.format(slug=problem.slug, python=tools.environment.python_version,
                         packages=", ".join(tools.environment.packages), objective=problem.objective,
                         description=problem.description, instance_schema=problem.instance_schema,
                         solution_schema=problem.solution_schema)
    session, best = None, None
    for attempt in range(1, int(settings.get("max_attempts", 4)) + 1):
        tools.log(f"claude attempt #{attempt}")
        reply = _claude(prompt, work, settings, session)
        tools.log_file(f"claude-{attempt}.json", json.dumps(reply, indent=2))
        if reply.get("is_error") and USAGE.search(str(reply.get("result", ""))):
            tools.log("usage limit reported by Claude: stopping")
            break
        session = reply.get("session_id") or session
        path = work / "candidate" / "solve.py"
        if not path.exists():
            prompt = "candidate/solve.py does not exist yet; write it."
            continue
        code = path.read_text()
        report = tools.test(code, add_data_loader=False)
        ok = len(report.results) - len(report.failures)
        objs = [r.objective for r in report.results]
        tools.log(f"attempt {attempt}: {ok}/{len(report.results)} passed, objectives {objs}")
        key = (ok, sum(o or 0 for o in objs) * (1 if problem.objective == "maximize" else -1))
        if best is None or key > best[0]:
            best = (key, code)
        issues = "\n".join(f"- {r.instance}: {r.status} {r.message[:400]} objective={r.objective} "
                           f"time={r.wall_s:.1f}s/{r.time_limit_s}s" for r in report.results)
        prompt = (f"Test results of candidate/solve.py:\n{issues}\n\nFix any failure first, then improve the "
                  "objective (better construction, local search, or a solver step with a time limit). "
                  "Edit candidate/solve.py in place.")
    if best is None:
        tools.log("no algorithm was produced")
    else:
        tools.save(best[1], add_data_loader=False)
