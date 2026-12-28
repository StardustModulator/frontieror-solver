"""Prompts for the agent loop. They hold what the competition publishes (description, schemas, checker, public
instances, sandbox contract, packages) plus our workflow's technique notes. The formal formulation and the Gurobi
model are not given: the competition keeps formulations private, so the workflow must not depend on them."""

from __future__ import annotations

from pathlib import Path

from forlab.agent.evolution import CandidateRecord, internal_budget_s

PACKAGES = "numpy, scipy, pandas, networkx, ortools (9.15), pulp, highspy (1.15.1), pyomo, and the standard library"

CAPACITY_CONTROL = (
    "If one top-level numeric capacity is a pure upper bound, declare DEVELOPMENT_CAPACITY_FIELD "
    "as a literal string naming that field. Levels 0 and 1 then receive the same seed. Generate "
    "a loose case at level 0 and tighten only that capacity at level 1. Keep every other value "
    "identical and certify both witnesses. Omit this declaration if no such control is meaningful."
)

_COOPERATION = """\
Build a cooperative solver from the {count} supplied development parents. Preserve the fast exact
path and exit immediately on a validated global certificate. Keep a legal fallback within 2 s.
Use one worker on tiny inputs or when memory is tight. Otherwise start two isolated spawned
workers, one thread each including native pools. Choose methods by measured work, density and
structure. Each worker atomically publishes a complete plan to its own bounded checkpoint.
Only the supervisor writes the output. It independently replays each plan, recomputes the true
objective, and atomically shares its best verified plan. At the next search boundary each worker
adopts a better shared plan. Never wait on a worker lock. Try exchanging compatible subtrees or
blocks, repair boundary state and fully replay every combination. Budget aggregate memory and
reserve measured replay, writing and worker shutdown time. Reap both workers before the deadline.
Check each development family for regressions, including the original cases. The best of {count}
full-budget runs is an opportunity estimate, never a guarantee under a shared budget."""

COOPERATION = _COOPERATION.format(count="two")
HYBRID = _COOPERATION.format(count="three") + """
Compare both development donors with the incumbent. Choose or combine their methods by
observable instance features and measured progress under one shared budget. Keep the two-worker
limit. Never route by instance name, identifier or seed."""

_EXIT_RULE = "Exit early only on a global certificate covering all decisions."
_NAGY_EXIT_RULE = """Exit immediately on proven optimality. Also keep a heuristic early stop when search
  has stalled and the gap to a valid LP or dual lower bound is small. While hard instances are
  improving, use the available search budget up to the measured shutdown reserve.
  Claim optimality only on a global certificate covering all decisions."""

_GUARD_TEMPLATE = """\
## Hard wall-clock guard, watchdog, early-exit & anytime solver anatomy
These requirements override any looser timing advice in notes or parent solvers.
- Record t0 = time.monotonic() immediately after importing time, BEFORE heavy imports and JSON parsing.
  Use the actual --time-limit in seconds. Set deadline = t0 + time_limit - max(3.5, 0.08 * time_limit).
  Exit with code 0 by this deadline. A process alive at the external limit scores 0 even with a solution on disk.
  Measure replay and atomic write time on the fallback and every accepted plan. Track separate maxima.
  Stop search at deadline - reserve. Start with conservative estimates for full-size replay, serialization,
  write and shutdown. Raise reserve to at least twice the sum of measured replay and write maxima plus
  bounded worker shutdown and scheduling slack. Propagate earlier cutoffs immediately. Reap workers by
  the deadline. Skip any batch that cannot fit and exit immediately after verifying global optimality.
- Read notes/supervision.md. Keep a lightweight parent in charge of the output and deadline. Isolate
  native optimization in a killable spawned child. A daemon watchdog thread cannot preempt a GIL-holding
  native call. Once the parent has saved a legal fallback, arm a daemon watchdog in the parent to call
  os._exit(0) at deadline + 0.5 as a last resort. Stop and reap each child before that deadline.
- Write a legal feasible fallback solution in < 2 s to --output (solution.json) via atomic os.replace BEFORE any heavy optimization.
  On every better feasible incumbent, recompute objective_value from its decisions and publish atomically again.
  Write one complete JSON object to a temporary file beside the output and close it before os.replace:
      tmp = output + ".tmp"
      with open(tmp, "w") as f:
          json.dump(incumbent, f, allow_nan=False)
      os.replace(tmp, output)
- {exit_rule} Even mip_gap <= 1e-9 may leave a
  one-unit improvement at large objective scales. For integer costs, check that a valid full-model
  bound rules out the next better integer after accounting for numerical error. A restricted master
  or neighborhood can report zero gap while the full problem has room to improve. After fast fallback,
  spend usable time on complementary replay-checked improvements. Keep the shutdown reserve intact.
- Runtime regime router: inspect instance structure (n, m, density, tightness, T) at runtime and dispatch
  Exact MIP/CP-SAT (small/structured), Matheuristic (medium), or Incremental Metaheuristic (large/dense).
  Stress large cases at both extremes of load, density, skew, correlation and asymmetry when applicable.
  Use measured work and remaining time to switch methods. Never specialize to practice seeds or filenames.
- Check time.monotonic() inside every expensive loop. Cap native solver time, use short batches and keep
  the last valid incumbent if improvement fails.
- NEVER combine highspy and ortools anywhere in one candidate package. The submission audit rejects
  both imports even across files. For complementary search use one native backend and a different
  heuristic via multiprocessing.get_context("spawn"), one thread each. Use a single worker if aggregate
  RSS including the parent, duplicated data and native allocations could exceed 3200 MB. Avoid subprocess.
"""

SOLVER_GUARD = _GUARD_TEMPLATE.format(exit_rule=_EXIT_RULE)
NAGY_GUARD = _GUARD_TEMPLATE.format(exit_rule=_NAGY_EXIT_RULE)

TASK = """\
You are the algorithm designer in an automated workflow for the FrontierOR Challenge (operations research).
Write a Python program `candidate/solve.py` that solves the optimization problem `{slug}` described below as well as
possible within the time limit. You are working in the folder that contains:

- `problem/problem_description.txt`, `problem/instance_schema.json`, `problem/solution_schema.json`
- `problem/feasibility_check.py` when published, or the workflow's independent self-checker if supplied
- `instances/*.json`: public instances ({sizes}). **<1% Known-Sample Rule:** these public samples are <1% of
  the test distribution. Private scoring instances follow the same schema but can be arbitrarily larger (5x-20x+),
  much sparser (<5%) or denser (>60%), tighter (1.01x-1.05x feasibility cliffs), degenerate (n=1, equal costs),
  or numerically rescaled (1e-3x to 1e4x). Never hardcode constants or branch thresholds to public instance sizes.
- `notes/*.md`: technique notes from our workflow library (optional reading)
- `quicktest.py`: run `{python} quicktest.py instances/<name>.json <seconds>` to run your program on one instance
  and check it with the checker (keep test runs short: at most {quick_limit} s, one at a time)
- `practice/*.json`: generated instances at the large (private-like) scale, for your own testing with quicktest.py
  (`{python} quicktest.py practice/<name>.json {quick_limit}`). The scored held-out instances are different.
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
The workflow ranks feasible dev candidates by paired raw objectives, even when official scores hit the cap.
Write a feasible solution early, overwrite it atomically when you improve it and always finish in time.
Use measured incumbent objectives as targets when available. Prioritize the worst relative loss and
diagnose whether formulation, construction, or repair is limiting quality. Read notes/policy_search.md
for shared resources. Short quicktests can reverse the ranking of methods. Use them for feasibility
and phase timing. Leave quality comparisons at matched full budgets to the harness. Preserve a
promising slower phase behind a verified fallback until comparable measurements justify pruning it.
Optional diagnostic file $TMPDIR/practice_profile.json (under 1024 bytes): branch (exact, relaxation,
decomposition, repair or fallback), first_s, model_s, search_s, last_gain_s, replay_s, write_s,
shutdown_s and gap_pct. Report worst observed replay, atomic write and worker shutdown durations.
Use numeric seconds from startup or phase durations as applicable. Omit unknown fields. A reported gap
is diagnostic only. Never include identifiers, free text, or diagnostic fields in the solution.

## Requirements for solve.py
1. Standalone: one file (or more files inside `candidate/`), no data embedded from the public instances; it must
   work for any instance of the schema, including larger ones and edge cases.
2. Record the start time first thing, write a quick feasible solution early, improve it anytime, keep the best.
3. Deterministic (fixed random seeds), at most 2 threads for any solver, memory well under 4 GB.
4. Parse --problem, --instance, --output, --time-limit with argparse.

Write `candidate/solve.py` now. Use quicktest.py on the public instances, then on practice/*.json if available
within {quick_limit} s each including checking. Leave full evaluation to the harness. Summarize in 5 lines.

# Problem description
{description}

# Instance schema
{instance_schema}

# Solution schema
{solution_schema}
"""

FEEDBACK = """\
Development evaluation (default {time_limit} s, individual limits may differ)

{table}

Summary: {summary}
Best candidate so far: iteration {best_iter} with {best_summary}.

{advice}
""" + SOLVER_GUARD + """
Improve `candidate/solve.py` (edit it in place). Fix every failure first (any infeasible, crashed or timed-out
instance scores 0). Then raise the mean score: better construction, stronger local search / LNS, or an exact solver
step with a time limit — whatever you judge best for this problem. Keep the time safety margin. Test with
quicktest.py on practice/*.json one at a time, at most {quick_limit} s each including checking. Summarize in 5 lines.
"""


FORMULATIONS = ("combinatorial", "mixed_integer", "quadratic", "stochastic", "robust_bilevel")
PARADIGM_GUIDANCE = {
    "exact_mip": (
        "Build a sparse exact model using installed highspy (1.15.1), ortools CP-SAT (9.15), scipy.optimize.milp, "
        "or pulp/pyomo. NEVER import highspy and ortools together in the same module or process. "
        "Derive variable domains, a tight relaxation, symmetry reductions and a valid global bound first. "
        "Warm-start from a feasible construction, exit early only with a global certificate, "
        "and validate incumbents even on early termination."
    ),
    "matheuristic": (
        "First identify separable blocks and the scarce resources coupling them. Use a heuristic incumbent "
        "and bounded mathematical subproblems. Try LP reduced-cost cores, "
        "fix-and-optimize neighborhoods or column generation with a restricted integer master. "
        "Retain incumbent support and relax heuristic fixings when progress stalls."
    ),
    "metaheuristic": (
        "Design an incremental search using ALNS / LNS, HGS, tabu search or simulated annealing (SA) with "
        "vectorized numpy/scipy and networkx where helpful. Cache feasibility and move deltas, seed randomness "
        "and check deltas against full recomputation."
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
    return (notes / "general.md").read_text(encoding="utf-8")


def build_paradigm_prompt(paradigm: str, formulation: str | None = None, *, base_prompt: str = "") -> str:
    """Specialize a formatted task, or produce standalone instructions for a prepared work directory."""
    if paradigm not in PARADIGM_GUIDANCE:
        raise ValueError(f"unknown paradigm {paradigm!r}")
    guidance = PARADIGM_GUIDANCE[paradigm]
    nagy = NAGY_GUARD.strip() in base_prompt
    if nagy:
        guidance = guidance.replace("exit early only with a global certificate",
                                    "claim optimality only with a global certificate")
    sections = [
        base_prompt,
        f"## Solver paradigm `{paradigm}`\n"
        "Use the public description and schemas in problem/ to implement candidate/solve.py. "
        "Accept --problem, --instance, --output and --time-limit. Stay within 2 CPUs and 4 GB RAM. "
        + guidance,
    ]
    if formulation:
        # The standalone notes end with a shorter version of the guard below.
        sections.append(load_formulation_notes(formulation).partition("## Hard wall-clock guard")[0])
    if not nagy and SOLVER_GUARD.strip() not in base_prompt:
        sections.append(SOLVER_GUARD)
    return "\n\n".join(section.strip() for section in sections if section)


def build_evolution_prompt(parents: list[CandidateRecord], bottleneck_reflection: str, paradigm: str,
                           formulation: str | None = None, *, base_prompt: str = "", warm_start: bool = False,
                           cooperative: bool = False, partner_is_incumbent: bool = False) -> str:
    """Expose parent snapshots and development feedback without revealing held-out scores or metadata."""
    sections = [build_paradigm_prompt(paradigm, formulation, base_prompt=base_prompt)]
    hybrid = cooperative and [p.id for p in parents] == ["partner", "donor2"]
    if parents:
        sections.append("## Read-only parent snapshots")
        if partner_is_incumbent:
            sections.append("- Start from the complete primary package at `seed/solve.py` with all helpers. "
                            "The incumbent at `partner/solve.py` supplies the measured comparison target.")
        elif cooperative and (len(parents) == 1 or hybrid):
            sections.append("- Frozen incumbent at `seed/solve.py`. Its measured practice objectives appear below.")
        for p in parents:
            solver = Path(p.solver_path)
            relative = Path(solver.parent.name) / solver.name
            utility = p.metadata.get("dev_utility")
            quality = f"  Fixed-scale dev utility {utility:.6f}\n" if utility is not None else ""
            origin = {"partner": "external development partner", "donor2": "second development donor"}.get(
                p.id, f"generation {p.generation}, {p.paradigm}")
            sections.append(
                f"- {p.id} ({origin}) at `{relative}` "
                f"dev score {p.dev_score:.4f}, feasible {p.feasible_rate:.1%}, worst wall ratio {p.max_wall_ratio:.1%}\n"
                f"{quality}  {p.bottleneck_summary}"
            )
    if cooperative:
        if len(parents) not in (1, 2) or warm_start:
            raise ValueError("Cooperation requires two development parents")
        action = HYBRID if hybrid else COOPERATION
    elif warm_start:
        action = "Adapt the incumbent to this island's paradigm while preserving its feasible construction."
    elif len(parents) >= 2:
        action = ("Perform crossover. Keep the strongest feasible construction from one parent and integrate "
                  "a complementary improvement or evaluation method from another. Use one shared deadline.")
    elif parents:
        action = "Perform a targeted mutation of the parent. Change the algorithmic step behind the largest failure or gap."
    else:
        action = ("Seed this island from scratch. Derive a formulation from the contract, build a new "
                  "feasible construction and add an anytime improvement phase. Keep independent replay "
                  "separate from optimization. Do not look for previous solver implementations.")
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
Implement BOTH:
1. generate(seed: int, regime: str = "scale_up", scale: str = "medium", *, size: str | None = None) -> dict
   (if size is passed, treat it as scale for backward compatibility) with local seeded randomness.
2. witness(data: dict) -> dict returning a certified feasible solution (matching solution_schema.json and
   passing the published checker) for any instance produced by generate().

Cover all 5 adversarial OOD regimes:
- "degenerate": boundary cases (n=1 / minimal size, zero optional fees/costs, equal-cost symmetry).
- "scale_up": true 5x-20x structural scale-up with distinct seeded parameters (never naive identical tiling).
- "density_extreme": sparsity (<5%) and density (>60%) extremes.
- "tight_cliff": tight feasibility cliff (1.01x-1.05x witness capacity / budget slack).
- "numeric_scale": numerical-scale shifts (1e-3x and 1e4x respecting integer/float schema types).

Add generate_difficult(seed, level) for levels 0 through 4, beginning at large scale. Raise structural
work by varying horizon, item count, scenario branching, correlation and scarcity as applicable.
Control exponential growth. Certify each with witness(data) and keep the schema unchanged.
{CAPACITY_CONTROL}
Declare DEVELOPMENT_REGIMES as a literal tuple of 2 to 8 short lowercase identifiers for contrasting
structural modes supported by generate(regime=...) even at large scale. Implement classify_development(data)
using measured features such as load, density or clustering. Never add labels to instance data.
Support scales tiny, small, medium and large. Match schema types, index bases, dimensions, units,
correlations and numeric ranges. Return only instance fields from generate() (never expose the witness
to the solver). Test JSON round trips, schema consistency, witness checker feasibility, repeatability and
variation over multiple seeds, regimes and scales. Use separate practice seeds and leave held-out
generation to the workflow.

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
        obj = "" if r.objective is None else f"{r.objective:.12g}"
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
