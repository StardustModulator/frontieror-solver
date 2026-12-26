"""Prompts for the agent loop. They hold what the competition publishes (description, schemas, checker, public
instances, sandbox contract, packages) plus our workflow's technique notes. The formal formulation and the Gurobi
model are not given: the competition keeps formulations private, so the workflow must not depend on them."""

from __future__ import annotations

from pathlib import Path

from forlab.agent.evolution import CandidateRecord, internal_budget_s

PACKAGES = "numpy, scipy, pandas, networkx, ortools (9.15), pulp, highspy (1.15.1), pyomo, and the standard library"

SOLVER_GUARD = """\
## Hard wall-clock guard and progressive incumbent writes
These requirements override any looser timing advice in notes or parent solvers.
- Record t0 = time.monotonic() immediately after importing time, before heavy imports and parsing.
  Use the actual --time-limit in seconds. Set deadline = t0 + time_limit - max(3.5, 0.08 * time_limit).
  Exit with code 0 by this deadline. A process alive at the external limit scores 0 even with a solution on disk.
- Check time.monotonic() inside every expensive loop. Subtract validation, write and shutdown time from
  the remaining budget before each solver call. Skip work that cannot finish, including JIT compilation.
  Cap native solver time, use short batches and keep the last valid incumbent if improvement fails.
- Write a feasible seed immediately to --output (solution.json), before expensive optimization. On every
  better feasible incumbent, recompute objective_value from its decisions and publish atomically again.
  Write one complete JSON object to a temporary file beside the output and close it before os.replace.
  For example, with output equal to the --output string, use
      tmp = output + ".tmp"
      with open(tmp, "w") as f:
          json.dump(incumbent, f, allow_nan=False)
      os.replace(tmp, output)
"""

TASK = """\
You are the algorithm designer in an automated workflow for the FrontierOR Challenge (operations research).
Write a Python program `candidate/solve.py` that solves the optimization problem `{slug}` described below as well as
possible within the time limit. You are working in the folder that contains:

- `problem/problem_description.txt`, `problem/instance_schema.json`, `problem/solution_schema.json`
- `problem/feasibility_check.py` when published, or the workflow's independent self-checker if supplied
- `instances/*.json`: public instances (the private scoring instances are different but follow the same schema
  and similar sizes: {sizes})
- `notes/*.md`: technique notes from our workflow library (optional reading)
- `quicktest.py`: run `{python} quicktest.py instances/<name>.json <seconds>` to run your program on one instance
  and check it with the checker (keep test runs short: at most {quick_limit} s, one at a time)
- `practice/*.json`: generated instances at the large (private-like) scale, for your own testing with quicktest.py
  (`{python} quicktest.py practice/<name>.json {time_limit}`). The scored held-out instances are different.
- You may run Bash commands: `python3 ...` scripts you write (e.g. to inspect instances, check package APIs, run
  experiments), `ls`, `cat`, `head`, `wc`, `timeout`, `mkdir`, `cp`. Use them to test at realistic scale before
  finishing: a program that only works on the tiny public instance scores 0.
- Python interpreter for this machine: `{python}` (also exported as `$FORLAB_PYTHON`). It has every package
  listed in the sandbox contract below. Plain `python3` should be the same interpreter, but if an import such as
  `highspy`, `ortools`, `scipy`, `numpy` or `networkx` fails, rerun with `{python}` (or `"$FORLAB_PYTHON"`)
  before concluding the package is unavailable. Do not fall back to pure Python because of a failed import.
{seed_note}
## How the program is run (the sandbox contract)
    python solve.py --problem {slug} --instance /work/in/instance.json --output /work/out/solution.json --time-limit {time_limit}
- The working directory is the program's own folder, read-only. Only the --output path and $TMPDIR are writable.
- 2 vCPU (x86-64), 4 GB RAM (no swap; exceeding it kills the run), no network, Python 3.12.
- Available packages: {packages}. No Gurobi/CPLEX or other commercial solvers. Note: in this image highspy and
  ortools cannot be imported in the same process; scipy.optimize.milp/linprog work alongside ortools.
- The time limit includes interpreter startup, imports, JSON parsing, validation, writing and process shutdown.
- The solution file is one JSON object in the solution schema with a numeric "objective_value" that must equal the
  value the checker recomputes from your decisions (a mismatch is rejected).

""" + SOLVER_GUARD + """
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

Write `candidate/solve.py` now. Use quicktest.py on the public instances, then on practice/*.json if available
at the full time limit. Check that measured run times fit the internal deadline. Summarize the algorithm in 5 lines.

# Problem description
{description}

# Instance schema
{instance_schema}

# Solution schema
{solution_schema}
"""

FEEDBACK = """\
Development evaluation ({time_limit} s per instance)

{table}

Summary: {summary}
Best candidate so far: iteration {best_iter} with {best_summary}.

{advice}
""" + SOLVER_GUARD + """
Improve `candidate/solve.py` (edit it in place). Fix every failure first (any infeasible, crashed or timed-out
instance scores 0). Then raise the mean score: better construction, stronger local search / LNS, or an exact solver
step with a time limit — whatever you judge best for this problem. Keep the time safety margin. Test with
quicktest.py on practice/*.json at the full time limit (one run at a time), then reply with a 5-line summary of what you changed.
"""


FORMULATIONS = ("combinatorial", "mixed_integer", "quadratic", "stochastic", "robust_bilevel")
PARADIGM_GUIDANCE = {
    "exact_mip": (
        "Build a sparse exact model. Choose highspy, optional pyscipopt or ortools CP-SAT. "
        "NEVER import highspy and ortools together in the same module or process. "
        "Tighten bounds, warm-start from the feasible seed and validate incumbents even on early termination."
    ),
    "matheuristic": (
        "Use a heuristic incumbent and bounded mathematical subproblems. Try LP reduced-cost cores, "
        "fix-and-optimize neighborhoods or column generation with a restricted integer master. "
        "Retain incumbent support and relax heuristic fixings when progress stalls."
    ),
    "metaheuristic": (
        "Design an incremental search using ALNS / LNS, HGS, tabu search or simulated annealing (SA). "
        "Cache feasibility and move deltas, seed randomness and check deltas against full recomputation. "
        "Use short numba JIT kernels only if available and compilation fits the remaining budget."
    ),
}


def local_python() -> str:
    """Interpreter path to name in prompts.

    The loop replaces the repo root with ``[repo]`` in every prompt, so when the interpreter lives inside the
    repo (the usual ``.venv``) name an alias outside it that execs the same interpreter.
    """
    from forlab import paths
    from forlab.agent.backends import solver_python, solver_python_alias

    python = solver_python()
    roots = {str(paths.ROOT), str(paths.ROOT.resolve())}
    if any(str(python).startswith(root + "/") or str(python.resolve()).startswith(root + "/") for root in roots):
        return str(solver_python_alias())
    return str(python)


def load_formulation_notes(formulation: str | None = None) -> str:
    """Read a bundled note, falling back to general techniques for unclassified problems."""
    name = (formulation or "").strip().lower().replace("-", "_").replace(" ", "_")
    notes = Path(__file__).with_name("notes")
    if name in FORMULATIONS:
        return (notes / f"{name}.md").read_text(encoding="utf-8")
    # Use the current guard in place of the older deadline in the shared general note.
    general = (notes / "general.md").read_text(encoding="utf-8")
    return general.replace("T0 = time.time()", "T0 = time.monotonic()").replace(
        "limit - max(3, 0.07*limit)", "time_limit - max(3.5, 0.08 * time_limit)"
    )


def build_paradigm_prompt(paradigm: str, formulation: str | None = None, *, base_prompt: str = "") -> str:
    """Specialize a formatted task, or produce standalone instructions for a prepared work directory."""
    if paradigm not in PARADIGM_GUIDANCE:
        raise ValueError(f"unknown paradigm {paradigm!r}")
    sections = [
        base_prompt,
        f"## Solver paradigm `{paradigm}`\n"
        "Use the public description and schemas in problem/ to implement candidate/solve.py. "
        "Accept --problem, --instance, --output and --time-limit. Stay within 2 CPUs and 4 GB RAM. "
        + PARADIGM_GUIDANCE[paradigm],
    ]
    if formulation:
        # The standalone notes end with a shorter version of the guard below.
        sections.append(load_formulation_notes(formulation).partition("## Hard wall-clock guard")[0])
    if SOLVER_GUARD.strip() not in base_prompt:
        sections.append(SOLVER_GUARD)
    return "\n\n".join(section.strip() for section in sections if section)


def build_evolution_prompt(parents: list[CandidateRecord], bottleneck_reflection: str, paradigm: str,
                           formulation: str | None = None, *, base_prompt: str = "") -> str:
    """Expose parent snapshots and development feedback without revealing held-out scores or metadata."""
    sections = [build_paradigm_prompt(paradigm, formulation, base_prompt=base_prompt)]
    if parents:
        sections.append("## Read-only parent snapshots")
        for p in parents:
            solver = Path(p.solver_path)
            relative = Path(solver.parent.name) / solver.name
            sections.append(
                f"- {p.id} (generation {p.generation}, {p.paradigm}) at `{relative}` "
                f"dev score {p.dev_score:.4f}, feasible {p.feasible_rate:.1%}, worst wall ratio {p.max_wall_ratio:.1%}\n"
                f"  {p.bottleneck_summary}"
            )
    if len(parents) >= 2:
        action = ("Perform crossover. Keep the strongest feasible construction from one parent and integrate "
                  "a complementary improvement or evaluation method from another. Use one shared deadline.")
    elif parents:
        action = "Perform a targeted mutation of the parent. Change the algorithmic step behind the largest failure or gap."
    else:
        action = "Seed this island with a new feasible construction and an anytime improvement phase."
    sections.extend([
        f"## Development bottlenecks\n{bottleneck_reflection}",
        f"{action} Write only the child in candidate/. Test feasibility and timing with quicktest.py on public "
        "and available practice instances. Summarize the change and the evidence for it.",
    ])
    return "\n\n".join(sections)


def build_generator_synthesis_prompt(slug: str = "", description: str = "", instance_schema: str = "") -> str:
    return f"""\
Write generator.py for {slug or 'the current problem'} in the work directory, outside candidate/.
Use only the public problem description, instance schema and instances/*.json as examples.
Implement generate(seed: int, size: str = "medium") -> dict with local seeded randomness. Support tiny, small,
medium and large. Match schema types, index bases, dimensions, units, correlations and numeric ranges.
Vary density and tightness, include edge cases and construct a feasible witness before deriving constraints
where possible. Return only instance fields. Never copy a public instance or expose the witness to the solver.
Test JSON round trips, schema consistency, repeatability and variation over multiple seeds and sizes.
Use separate practice seeds and leave held-out generation to the workflow.

## Public description and instance schema (also in problem/)
{description}
{instance_schema}

If you test a solver on generated instances, verify that it follows this contract.
{SOLVER_GUARD}"""


def build_self_checker_prompt(slug: str = "", description: str = "", instance_schema: str = "",
                              solution_schema: str = "") -> str:
    return f"""\
Write self_checker.py for {slug or 'the current problem'} in the work directory, outside candidate/.
Derive an independent feasibility check from the public description and schemas. Leave published files intact.
Do not import solver code. Document any assumptions about ambiguous rules or tolerances.
Accept --instance_path, --solution_path and --result_path. Validate types, finite numbers, dimensions, indices,
uniqueness and all problem constraints. Recompute the objective from decisions and reject a missing, nonfinite
or inconsistent objective_value. Write a JSON result with boolean feasible, a list of specific violations and
numeric computed_objective_value when available. Exit 0 for both valid and invalid verdicts.
Test a hand-checkable feasible example and invalid variants including a changed objective and a broken constraint.

## Public description, instance schema and solution schema (also in problem/)
{description}
{instance_schema}
{solution_schema}

For end-to-end tests, check this solver contract separately from solution feasibility.
{SOLVER_GUARD}"""


def format_table(results, pairwise: dict[str, float] | None = None) -> str:
    lines = ["| instance | status | objective | reference | official (0–2) | pairwise (0–1) | runtime s | message |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        obj = "" if r.objective is None else f"{r.objective:.6g}"
        ref = "" if r.reference is None else f"{r.reference:.6g}"
        sc = "" if r.reference is None or r.score is None else f"{r.score:.4f}"
        relative = f"{pairwise[r.instance]:.4f}" if pairwise and r.instance in pairwise else ""
        msg = (r.message or "").replace("|", "/").replace("\n", " ")[:300]
        lines.append(f"| {r.instance} | {r.status} | {obj} | {ref} | {sc} | {relative} | {r.runtime_s:.1f} | {msg} |")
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
    deadline = internal_budget_s(time_limit)
    slow = [r for r in results if r.status == "feasible" and r.runtime_s > deadline]
    if slow:
        tips.append(f"- Some runs exceeded the internal {deadline:g} s deadline. Shorten search and budget shutdown.")
    return "\n".join(tips) + ("\n" if tips else "")
