# frontieror-solver

Our lab for the [FrontierOR Challenge](https://frontieror-challenge.com) (Main track): an **agentic workflow in which
Codex (`gpt-6.3-astra`), with Claude Code (`claude-opus-5-5`) as failover, writes and evolves the `solve.py`
algorithms**, plus everything needed to test them the way the competition's sandbox does, benchmark them, and pack a
submission.

- `forlab/` — Python package + CLI: sandbox-like harness, official scoring, bench, packer, HF fetcher, instance
  generators, and the agent loop (`forlab/agent/`).
- `algorithms/<slug>/` — **agent-written** algorithms with `provenance.json`. Never edited by hand (see `docs/RULES.md`).
- `baselines/<slug>/` — strong reference solvers for the 6 testing-stage problems (benchmark yardstick); `fallbacks/<slug>/` — trivial always-feasible solvers.
- `starter_plugin/` — the same workflow in the official starter's plugin shape (`find_algorithm(problem, tools, settings)`).
- `data/benchmark/` — 6 testing problems from the public FrontierOR dataset (CC BY 4.0) with checkers and Gurobi references.
- `results/` — benchmark reports. `docs/` — rules, status, saved official docs (`docs/refs/`) and starter kit copy.
- `STRATEGY.md` — how we plan to win. `SHIVA-STEPS.md` — what Shiva needs to do, in plain language.

## Setup
```sh
uv python install 3.12
uv sync                       # numpy 2.5.3, scipy 1.18.1, pandas 3.0.6, networkx 3.7, ortools 9.15.6755,
                              # pulp 4.0.0, highspy 1.15.1, pyomo 6.10.1 (= the python-3.12 sandbox image) + psutil
uv sync --extra extras        # optional "extra packages": pyscipopt, numba
```
Needs Linux (uses `setsid`, `RLIMIT_AS`, `sched_setaffinity`). No Docker needed.

## Harness: run one algorithm like the sandbox
```sh
uv run forlab run barnhart2000 --algo baselines/barnhart2000              # all 6 instances, 60 s each
uv run forlab run barnhart2000 --algo baselines/barnhart2000 --instance tiny_instance --time-limit 20
uv run forlab run cordeau2006 --algo algorithms/cordeau2006 --generated --jobs 2   # + held-out generated instances
```
Each run gets a read-only copy of the folder, the exact argv and env (`SANDBOX_PROBLEM`, `SANDBOX_TIMEOUT_S`,
`OMP_NUM_THREADS=2`, empty stdin), 2 pinned cores, a wall-clock kill of the whole process group at the limit
(→ `timeout`, score 0), a 4 GB address-space limit plus RSS polling of the process tree (→ `memory`, score 0;
`--mem-mode rss` if a solver's address space is large but its RSS small), then the problem's real checker and the
official score against the Gurobi reference. Public instances (default `tiny_instance`, `--public ...`) run first; a
failure there skips the rest with score 0, as on the site (`--no-skip` to run them anyway).

## Bench
```sh
uv run forlab bench --algo-root baselines --jobs 3 --out results/baselines --title "Baselines, 60 s"
uv run forlab bench --algo-root algorithms cordeau2006 nagy2015 --out runs/agent-bench
```
Writes `<out>.json` and `<out>.md`: per-instance objective, reference, score, status, runtime, peak RSS;
per-problem means, overall mean (problems weighted equally), pass counts, mean time share. `--jobs` is capped at 3.

### Headroom experiment (local only)
```sh
uv run forlab bench --algo-root algorithms --reserve-seconds 5 --out runs/reserve-5   # also on `forlab run`
```
Tells the solver it has N seconds less (`--time-limit` and `SANDBOX_TIMEOUT_S`), to measure what finishing earlier costs
in score. The kill and the time share still use the full limit. The default is 0; a negative N, or one that does not fit
below every selected problem's limit, exits 2 before anything runs. The console shows both budgets, and bench reports add
`reserve_seconds` and `budgets_s` to their metadata (`time_limit_s` stays the full limit, so deadline stress still works).
**The competition has no such reserve:** its sandbox tells the solver the full limit and kills it there, and `forlab pack`
does not carry the setting. To get the headroom in a submission, the algorithm itself must stop early.

### Deadline stress
```sh
uv run python -m forlab.stress results/agent.json --factor 1.1
```
Offline projection of a saved bench report onto a slower machine: multiplies the recorded runtimes, turns runs that
reach the limit into timeouts, applies the public-failure rule, and prints private proxy scores before/after and the
loss per problem. It runs no solver and keeps the recorded objectives, so it can overstate timeouts for solvers that
stop on their own clock and does not show any loss of solution quality.

### Choose a solver per problem
```sh
uv run python -m forlab.portfolio results/baselines.json results/agent.json --factor 1.1
```
Prints JSON naming the report to use for each problem. In-sample projection, not a measured score.

Add `--holdout` to backtest that choice: each private instance is hidden in turn, the report is chosen on the others, and
only the hidden one is scored. Compares `holdout` with the full-data choice and both fixed reports, and counts choice
flips. Needs two private instances per problem. Still a proxy from saved runs, not a fresh benchmark.

## Agent loop (v2: Codex / failover backends, evolutionary search, dev vs held-out)
```sh
uv run forlab agent nagy2015 --backend codex --evolutionary --iterations 2 --population-size 2   # Codex writes/evolves
uv run forlab agent nagy2015 --backend failover --evolutionary --iterations 3                  # Codex, Claude on failure
uv run forlab agent barnhart2000 --backend mock --iterations 2                                  # no model call (tests/CI)
```
Per problem the loop builds a temporary work dir outside the repo with the description, schemas, checker, public
instances, technique notes, generated `practice/` instances and a `quicktest.py`. The backend writes
`candidate/solve.py`. With `--evolutionary`, each generation asks for candidates under different solver paradigms
(exact MIP, matheuristic, metaheuristic) and mutates or crosses over parents from an archive of earlier candidates.

Instances are split into **dev** and **held-out** (`--split-seed`, default 42; change it between repeated runs on the
same problem so they do not reuse one held-out split). Every candidate is scored on dev only, and the winner is chosen
by dev score. After selection is frozen, the single dev winner is evaluated **once** on the held-out instances; held-out
results never feed back into prompts or selection. The winner is saved to `algorithms/<slug>/` with `provenance.json`
(or under `--out-root`). A usage/rate-limit message stops the loop at once (no retries); it won't start with less than
5000 MB `MemAvailable`. Options: `--backend`, `--codex-model`, `--codex-effort`, `--model`, `--effort`, `--iterations`,
`--evolutionary`, `--population-size`, `--paradigms`, `--held-out N`, `--split-seed`, `--instance ...`,
`--seed-from <dir>`, `--tasks-dir/--round-dir`, `--max-budget-usd`.

Agent shells get the project virtualenv on `PATH` (also after Codex's `/bin/bash -lc` login shell resets `PATH`), and
the prompt names the interpreter that has `highspy`, `ortools`, `scipy`, `numpy` and `networkx`. Backend isolation is
prompt/harness-level plus write sandboxing (`-s workspace-write`), not OS-level read isolation; see `docs/STATUS.md`.

## Generators
```sh
uv run forlab gen nagy2015 --n 3 --seed 1 --size large     # exact benchmark schema → data/generated/nagy2015/
uv run forlab gen cvrp --n 2 --size small                   # generic classes: cvrp vrptw knapsack binpacking
                                                            # assignment pmedian setcover jobshop maxcut netdesign
uv run python -m forlab.cvrp_duel --size medium --seed 1 --n 5   # greedy vs savings + 2-opt: JSON routes, practice only
uv run python -m forlab.jobshop_duel --size medium --seeds 50    # greedy vs critical path swaps: JSON starts, practice only
uv run python -m forlab.pmedian_duel --size medium --seed 1 --n 20   # greedy vs best one-for-one swaps: JSON placements
uv run python -m forlab.gap_duel --size medium --seeds 50        # greedy vs price-guided assignment + lower bound (seeds 0..49)
uv run python -m forlab.cover_duel --size medium --seeds 50      # greedy set cover vs small exchanges, not proven optimal
uv run python -m forlab.cut_duel --size large --seed 0           # one-flip max-cut vs pair flips + restarts, practice only
uv run forlab knapsack-duel --size medium --seeds 50             # greedy vs price-guided knapsack + upper bound (seeds 0..49)
uv run forlab netdesign-duel --size medium --seeds 50            # one-pass vs slope-scaled network design + lower bound
```
`pmedian_duel` stops when no single swap of an open and a closed site cuts the weighted distance. That is a local optimum,
not a proven best placement, and the generated practice instances say nothing about the competition score.

`gap_duel` emits integer `prices` and a `scale` so anyone can recompute `bound` without trusting the search:
`ceil((sum_j min_i(scale*cost[i][j] + prices[i]*resource[i][j]) - sum_i prices[i]*capacity[i]) / scale)`. No feasible
assignment costs less. An over-capacity greedy result has `valid: false`, no cost, and is left out of the savings.
`no_solution_found` means the search failed, not that the instance is proven infeasible.

`knapsack-duel` does the same for profit. Recompute `bound` from `prices` and `scale` in exact integers:
`floor((sum_k prices[k]*capacities[k] + sum_j max(0, scale*profits[j] - sum_k prices[k]*weights[k][j])) / scale)`.
No feasible selection earns more. The candidate is the best priced greedy fill, or the baseline if none beats it. There is
no exchange step, so a gap can come from the selection, the bound or both; only `proven_optimal` rows are known to be best.

`netdesign-duel` reprices each used arc at its real load, reroutes, and stops when a flow repeats or after 50 rounds. It
keeps the cheapest true cost, baseline included. Each row has both full flows and the `gap` (candidate cost minus `bound`).
Recompute `bound` from `potentials` p and `scale` in exact integers, with `u = min(capacity, total supply)` and
`w = scale*unit_cost + floor(scale*fixed_cost / max(1, u))` per arc:
`ceil((sum_i p[i]*supply[i] - sum_arcs u*max(0, p[from] - p[to] - w)) / scale)`. No feasible flow costs less. The bound
spreads fixed costs over `u`, so it is loose when arcs run part full: a large gap does not mean a bad design.

## Pack a submission
```sh
uv run forlab pack algorithms -o submission.zip --slugs cordeau2006 fischetti1998 barnhart2000 hoffman1993 bodur2017 nagy2015
```
Checks the official layout (one standalone folder per slug with `solve.py`), ≤ 4 MB, no links/unsafe paths, and
re-reads the archive. `provenance.json` is left out of the archive (kept in the repo). **We never upload without
Shiva's yes.**

### Pack the per-problem choice
```sh
uv run python -m forlab.blend results/baselines.json results/agent.json \
    --first-root baselines --second-root algorithms --factor 1.1 -o new.zip
```
Builds the ZIP that `forlab.portfolio` recommends: each problem's whole folder from the chosen root. Each root must match
its report's `algo_root`. The archive is audited in memory before `new.zip` is created; an existing file is never replaced.
Prints JSON with the choices, warnings and SHA256 of every member and of the ZIP; the same inputs give the same bytes (with
the same zlib). Exits 2 on any problem, and a ZIP without that JSON (e.g. disk full) is not usable. Reports hold no solver
hashes, so nothing shows that the benchmarked runs used these bytes: bench the result again. `baselines/` folders may not
be submitted without Shiva's explicit decision (`docs/RULES.md`).

### Audit the packed ZIP
```sh
uv run forlab audit-zip submission.zip --expected cordeau2006 fischetti1998 barnhart2000 hoffman1993 bodur2017 nagy2015
```
Offline preflight that never extracts or runs anything. Prints JSON (`sha256` of the exact bytes checked,
`python_files` per slug, `problems` with file and line, `passed`); exits 1 on any problem, 2 on bad usage. Checks pack
limits, the exact slug set, names, file types, every member's CRC, and that every `.py` compiles.
Limits: compiling does not catch missing imports, runtime errors or bad solutions (use `forlab run`), and syntax is
checked against the Python running `forlab`. It is for our own archives, not a sandbox for hostile ones.

Add `--provenance-root algorithms` to catch a stale or wrong solver that still compiles: every packed file must match the
`files` SHA256 list in `algorithms/<slug>/provenance.json`. Changed, missing and extra files, unusable records, and
repeated or unsafe slugs are listed in `problems`; `provenance` has recorded and matched file counts per slug.
This only checks consistency with trusted local records. It does not prove authorship, official compliance or feasibility.

## Fetch more benchmark tasks (Stage 1)
```sh
uv run forlab fetch adulyasak2015 --dry-run     # lists files; without --dry-run downloads to data/fetched/ (gitignored)
```

## Tests and CI
`uv run pytest -q` (fast suite; `-m slow` for slow ones), `uv run ruff check .`. GitHub Actions runs ruff, pytest and
a smoke bench of the baselines on the tiny instances.
