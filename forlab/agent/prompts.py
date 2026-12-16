"""Prompts for the agent loop. They hold what the competition publishes (description, schemas, checker, public
instances, sandbox contract, packages) plus our workflow's technique notes. The formal formulation and the Gurobi
model are not given: the competition keeps formulations private, so the workflow must not depend on them."""

from __future__ import annotations

PACKAGES = "numpy, scipy, pandas, networkx, ortools (9.15), pulp, highspy (1.15.1), pyomo, and the standard library"

TASK = """\
You are the algorithm designer in an automated workflow for the FrontierOR Challenge (operations research).
Write a Python program `candidate/solve.py` that solves the optimization problem `{slug}` described below as well as
possible within the time limit. You are working in the folder that contains:

- `problem/problem_description.txt`, `problem/instance_schema.json`, `problem/solution_schema.json`
- `problem/feasibility_check.py`: the exact checker the evaluation runs on your solution
- `instances/*.json`: public instances (the private scoring instances are different but follow the same schema
  and similar sizes: {sizes})
- `notes/*.md`: technique notes from our workflow library (optional reading)
- `quicktest.py`: run `python3 quicktest.py instances/<name>.json <seconds>` to run your program on one instance
  and check it with the checker (keep test runs short: at most {quick_limit} s, one at a time)
- `practice/*.json`: generated instances at the large (private-like) scale, for your own testing with quicktest.py
  (`python3 quicktest.py practice/<name>.json 60`). They are not scored; the scored held-out instances are different.
- You may run Bash commands: `python3 ...` scripts you write (e.g. to inspect instances, check package APIs, run
  experiments), `ls`, `cat`, `head`, `wc`, `timeout`, `mkdir`, `cp`. Use them to test at realistic scale before
  finishing: a program that only works on the tiny public instance scores 0.
{seed_note}
## How the program is run (the sandbox contract)
    python solve.py --problem {slug} --instance /work/in/instance.json --output /work/out/solution.json --time-limit {time_limit}
- The working directory is the program's own folder, read-only. Only the --output path and $TMPDIR are writable.
- 2 vCPU (x86-64), 4 GB RAM (no swap; exceeding it kills the run), no network, Python 3.12.
- Available packages: {packages}. No Gurobi/CPLEX or other commercial solvers. Note: in this image highspy and
  ortools cannot be imported in the same process; scipy.optimize.milp/linprog work alongside ortools.
- The time limit is wall-clock and includes interpreter start and JSON parsing. A program still running at the
  limit scores 0 even if it already wrote a solution, so stop at about limit - max(3 s, 7%) and exit with code 0.
- The solution file is one JSON object in the solution schema with a numeric "objective_value" that must equal the
  value the checker recomputes from your decisions (a mismatch is rejected).

## Scoring
Each private instance scores (for {direction}imization) the ratio of your objective to a frozen reference objective
(1 = matching the reference, better solutions up to 2); infeasible, crashed, timed-out or missing solutions score 0.
The public instances run first: a failure there scores the whole problem 0. Ties are broken by lower run time.
So: robustness first (always write a feasible solution early, overwrite it atomically when you improve it, never
crash, always finish in time), then solution quality.

## Requirements for solve.py
1. Standalone: one file (or more files inside `candidate/`), no data embedded from the public instances; it must
   work for any instance of the schema, including larger ones and edge cases.
2. Record the start time first thing, write a quick feasible solution early, improve it anytime, keep the best.
3. Deterministic (fixed random seeds), at most 2 threads for any solver, memory well under 4 GB.
4. Parse --problem, --instance, --output, --time-limit with argparse.

Write `candidate/solve.py` now. Test it with quicktest.py on the public instances and on the practice/*.json instances at the full time limit. When you are done, reply with a
short summary of the algorithm (5 lines max).

# Problem description
{description}

# Instance schema
{instance_schema}

# Solution schema
{solution_schema}
"""

FEEDBACK = """\
The workflow evaluated your `candidate/solve.py` in the sandbox harness (time limit {time_limit} s, 2 CPUs,
4 GB) on the public instances, the benchmark stand-ins for the private instances, and freshly generated held-out
instances. Results:

{table}

Summary: {summary}
Best candidate so far: iteration {best_iter} with {best_summary}.

{advice}
Improve `candidate/solve.py` (edit it in place). Fix every failure first (any infeasible, crashed or timed-out
instance scores 0). Then raise the mean score: better construction, stronger local search / LNS, or an exact solver
step with a time limit — whatever you judge best for this problem. Keep the time safety margin. Test with
quicktest.py on practice/*.json at the full time limit (one run at a time), then reply with a 5-line summary of what you changed.
"""


def format_table(results) -> str:
    lines = ["| instance | status | objective | reference | score | runtime s | message |", "|---|---|---|---|---|---|---|"]
    for r in results:
        obj = "" if r.objective is None else f"{r.objective:.6g}"
        ref = "" if r.reference is None else f"{r.reference:.6g}"
        sc = "" if r.score is None else f"{r.score:.4f}"
        msg = (r.message or "").replace("|", "/").replace("\n", " ")[:300]
        lines.append(f"| {r.instance} | {r.status} | {obj} | {ref} | {sc} | {r.runtime_s:.1f} | {msg} |")
    return "\n".join(lines)


def advice_for(results, time_limit: int) -> str:
    tips = []
    if any(r.status == "timeout" for r in results):
        tips.append("- A run hit the time limit: stop earlier, check the clock inside every loop, and cap solver times.")
    if any(r.status in ("memory",) for r in results):
        tips.append("- A run exceeded 4 GB: avoid dense structures that grow with n^2 or n^3 when n is large.")
    if any(r.status == "infeasible" for r in results):
        tips.append("- Some solutions are infeasible: read the violations and problem/feasibility_check.py again.")
    if any(r.status in ("crash", "no_solution", "no_objective", "checker_error") for r in results):
        tips.append("- A run crashed or wrote no valid solution: write a fallback solution first and guard every phase.")
    slow = [r for r in results if r.status == "feasible" and r.runtime_s > 0.97 * time_limit]
    if slow:
        tips.append("- Some runs finished within 3% of the limit: that is too close; keep a larger margin.")
    return "\n".join(tips) + ("\n" if tips else "")
