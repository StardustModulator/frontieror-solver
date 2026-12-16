# FrontierOR Challenge prep — build spec (SYL-19)

Owner: Shiva Karri. Repo: StardustModulator/frontieror-solver (PRIVATE). Work on branch `feat/prep`, open a PR to `main`,
merge only when CI is green (never push broken code to main).

## What the competition is (read the saved official docs first)
Read, in this order, everything under `docs/refs/` (saved copies of the public official pages, Dec 16 2026):
`docs.md`, `docs_problems.md`, `docs_main_submission-format.md`, `docs_main_submission-flow.md`,
`docs_main_example-code.md`, `docs_main_scoring.md`, `docs_main_api.md`, `faq.txt`, `getting-started.txt`,
`problems.txt`, `terms.txt`, `problems/*.txt` (the 6 testing-stage problem pages with statements + schemas),
and the official starter kit copy in `docs/starter-kit/` (esp. `toolkit/src/frontieror/tools.py` DATA_LOADER,
`agent/`, `frontieror.toml`, `AGENTS.md`).

Key facts (verify against the docs; if a doc disagrees, the doc wins, and note it in docs/RULES.md):
- Operations research competition. Teams build an **agentic workflow that designs algorithms**; the algorithms are Python `solve.py`.
  **Terms §4: "Algorithms must be produced by your team's agentic workflow. You may build and improve the workflow, but not edit its algorithms by hand."**
  Prize-eligible submissions are audited. Stage 2 Main-track finalists submit algorithm code AND the source of their agentic framework.
  => Our pipeline must make the submitted solve.py files be written by the agent (Claude Code), with provenance logged.
- Main track (where prizes are): open-source deps only; sandbox 2 vCPU x86-64, 4 GB RAM no swap, no network, time limit per instance
  (10 s / 60 s / 5 min by problem class; testing-stage problems 60 s). **An algorithm still running at the limit scores 0 even if it wrote a solution** — finish with margin.
  Only /work/out and /tmp (64 MB) writable; algorithm dir read-only. 256 processes/threads, 1024 open files.
- Images python-3.12 (default) / python-3.14 with numpy, scipy, pandas, networkx, ortools, pulp, highspy, pyomo. Extra open-source PyPI packages allowed (≤50), e.g. pyscipopt, numba. Commercial solvers refused.
- Invocation: `python solve.py --problem <slug> --instance /work/in/instance.json --output /work/out/solution.json --time-limit 60`.
  Solution: JSON object ≤16 MB with numeric `objective_value`; checker recomputes objective and rejects mismatches.
- Archive: zip/tar/tar.gz ≤4 MB, one folder per open-round problem named by slug, each with its own `solve.py`; folders stand alone
  (shared code must be copied into each folder). A problem without a folder scores 0.
- Scoring: feasible solution scores objective/reference ratio (1 = matches reference, capped at 2; sign rules in docs_main_scoring.md);
  infeasible/rejected = 0. Averaged within problem then across problems, private instances only. Ties broken by time share.
  Public instances run first; if the algorithm fails on a public instance, the problem's remaining instances are skipped and score 0.
  One submission per team per day (4/day in the testing stage), reset 00:00 EST (= 10:30 AM IST).
- Testing stage (open now until registration closes): 6 practice problems, scores don't count:
  cordeau2006 (DARP, routing), fischetti1998 (Orienteering), barnhart2000 (ODIMCF multicommodity flow),
  hoffman1993 (set partitioning crew scheduling), bodur2017 (stochastic capacitated facility location), nagy2015 (VRP with divisible deliveries & pickups).
- Stage 1: 4 weekly rounds of 15 problems (60 total) from the 180-problem FrontierOR benchmark, 6 categories × 5 formulations. Stage 2 (Feb 8–14): new problems outside the benchmark.
- Registration + team formation close 27 Dec 2026 23:59 EST = Mon 28 Dec 2026 10:29 AM IST. Shiva registers himself.

## Data already in the repo
`data/benchmark/tasks/<slug>/` holds the 6 testing-stage problems from the PUBLIC Hugging Face dataset `frontieror/FrontierOR`
(CC BY 4.0): problem_description.txt, mathematical_formulation.md, instance_schema.json, solution_schema.json,
feasibility_check.py (the real checker), gurobi_code.py (reference, needs Gurobi — do not depend on it), instance/{tiny_instance,large_instance_1..5}.json,
gurobi_solution/*.json (reference solutions with objective_value), gurobi_feasi_result/*.json.
`data/benchmark/metadata/paper_meta_info.json` (all 180 tasks: category, formulation, direction), `gurobi_references.csv`, `hard_ranking_180.csv`.
The competition's public instances are a subset of these benchmark instances (same names, e.g. tiny_instance.json, large_instance_3.json),
so treat the 5 large benchmark instances as stand-ins for the hidden private instances. The Gurobi reference objectives are the best
available proxy for the frozen reference objectives (some are 'incumbent', not proven optimal).
Do NOT commit anything over ~20 MB beyond what is already here. Do not download the whole 45 GB dataset.

## Local environment
- No Docker on this box. Build a venv that mirrors the sandbox image with `uv`: Python 3.12 + numpy, scipy, pandas, networkx,
  ortools==9.15.6755, pulp, highspy==1.15.1, pyomo (+ optionally pyscipopt, numba as "extra packages"). Record exact versions.
- Box: 8 cores, 16 GB RAM, shared with other builds. Keep parallelism modest (≤3 concurrent solver runs), and each run limited to 2 threads
  (OMP_NUM_THREADS=2 etc.). Never touch other projects' directories or processes. Kill processes only by exact PID.
- Memory limit enforcement without Docker: use RLIMIT_AS via a preexec / `prlimit --as=...` (document that RLIMIT_AS limits address space,
  an approximation of the 4 GB RSS limit), and poll RSS of the process tree as a second check. CPU: pin to 2 cores with `taskset` if available.
  Time: wall-clock kill of the whole process group at the limit -> status timeout -> score 0 (like the sandbox).

## Build (everything below)
1. **`forlab/` Python package + CLI** (`uv run forlab ...` or `python -m forlab`):
   - `harness`: `forlab run <slug> --algo <dir>` runs `<dir>/solve.py` exactly as the sandbox does (same argv, env vars SANDBOX_PROBLEM,
     SANDBOX_TIMEOUT_S, OMP_NUM_THREADS=2, HOME=/tmp, empty stdin), enforces time/memory limits, then runs the problem's checker
     (`python feasibility_check.py --instance_path .. --solution_path .. --result_path ..`), and computes the instance score with the official formula
     (use the Gurobi reference objective as reference; handle the sign cases exactly as docs_main_scoring.md). Apply the public-instance-failure rule
     when public/private splits are configured. `forlab bench` runs many problems/instances and writes JSON + markdown tables with per-problem
     averages, overall average, pass counts and time share.
   - `pack`: `forlab pack <round-dir> -o submission.zip` builds an archive in the official layout, checks ≤4 MB, no links, one folder per slug.
   - `fetch`: script to download more benchmark tasks from HF on demand (for Stage 1 rounds), excluding nothing needed; keep it optional.
2. **Instance generators** (`forlab/generators/`): for each of the 6 testing problems, a seeded generator that writes instances in the exact
   instance schema (verify generated instances load and that a baseline solution passes the real checker). Plus generic generators for the
   other likely Stage 1/Stage 2 classes: CVRP/VRPTW-style routing, knapsack/selection, bin packing/partition, assignment, facility location /
   p-median, set cover/partitioning, job-shop/scheduling, max-cut/quadratic, network design. Use them to make held-out instances so the agent
   can't overfit the public ones.
3. **Baseline solvers** (`baselines/<slug>/solve.py`, standalone folders in the official submission layout): strong, robust solvers per testing problem:
   greedy construction + local search / metaheuristics (2-opt, relocate, swap, ruin-and-recreate, simulated annealing / ILS), and MIP/CP
   formulations through open-source solvers (HiGHS via highspy, OR-Tools CP-SAT / routing, SCIP via pyscipopt if it installs) with anytime
   behaviour. Every solver must: write a feasible solution early (a safe fallback), keep the best solution found, respect a time budget with a
   safety margin (e.g. stop at time_limit − max(2 s, 5%)), never exceed 4 GB, be deterministic given a seed or at least stable, and output exactly
   the solution schema with a correctly recomputed objective. Also a trivial "always-feasible" fallback per problem where one exists
   (e.g. reject all commodities for barnhart2000).
4. **Agent loop** (`forlab/agent/`): an agentic workflow in which **Claude Code writes and improves `algorithms/<slug>/solve.py`**, never a human.
   - Backend: the `claude` CLI in print mode: `claude -p --model claude-opus-5-5 --effort medium --permission-mode acceptEdits ...`
     (allowed tools limited to reading the problem files and writing in the problem's work dir). Make the backend pluggable and add a
     `--backend mock` for tests/CI so CI never calls a model. Check `claude --help` for exact flags.
   - Usage guard: if Claude reports a usage limit / rate limit, stop immediately; no retry loops. Before launching, check MemAvailable ≥ 5000 MB.
   - Loop per problem: give the agent the description, schemas, checker source, public instances, sandbox contract, the allowed packages,
     and (optionally) generic technique notes from our library; the agent writes solve.py into its work dir; the harness evaluates it on the
     public instances + generated held-out instances; feed back status, checker violations, objectives vs reference, runtime and time share;
     iterate for up to N rounds (default 3–5), keep the best candidate by (all-feasible first, then mean score, then lower time share).
     Candidate selection, portfolio ideas (several candidate algorithms, pick best per instance by running them... careful: only one process
     budget), and evolutionary improvement are all workflow-level choices — fine.
   - Provenance: every saved algorithm gets `provenance.json` (agent backend, model, effort, iteration, prompt hash, timestamp, eval results,
     sha256 of solve.py) so we can show the algorithm was produced by the workflow. Add a rule in docs: humans never hand-edit algorithms/*.
   - Assemble final algorithms into `algorithms/<slug>/` and pack.
5. **Starter-kit compatibility**: also provide the workflow in the official starter's plugin shape if easy: an `agent/main.py` with
   `find_algorithm(problem, tools, settings)` that uses the Claude Code CLI instead of OpenRouter, so it drops into the official starter.
6. **Tests + CI**: pytest for scoring formula (all sign cases, cap at 2), timeout -> 0, memory kill -> 0, checker integration on reference
   solutions (each benchmark reference solution must be judged feasible by its checker), generators produce checkable instances, pack layout,
   agent loop with mock backend. GitHub Actions: install uv + python 3.12 + deps, ruff, pytest, and a quick smoke bench on tiny instances only
   (CI < 10 min). Mark slow tests.
7. **Benchmarks**: run the baselines on all 6 problems × all 6 instances at 60 s (respect the shared box; run sequentially or ≤3 parallel) and
   write `results/baselines.md` + JSON: per instance objective, reference, score, status, runtime; per-problem mean; overall mean.
   If time allows, run the agent loop on 1–2 problems with the real Claude backend (bounded, e.g. ≤3 iterations) and report its numbers separately
   in `results/agent.md`; if the usage limit is hit, stop and note it.
8. **Docs**:
   - `docs/RULES.md`: key rules with source page for each (tracks, sandbox, libs, scoring, submissions/day, no hand edits, deadlines in IST).
   - `README.md`: what this is, how to run harness/bench/agent/pack.
   - `STRATEGY.md`: how we plan to win: portfolio of methods, time management, robustness first (never 0), Stage 1 weekly routine, Stage 2 prep.
   - `SHIVA-STEPS.md`: plain-language steps for Shiva: (a) register on https://frontieror-challenge.com before Mon 28 Dec 10:29 AM IST, create a
     team of one, pick the **Main track** (prizes come from it; locks at registration close); (b) optionally use the testing stage (4 submissions/day)
     — we prepare the archive, he uploads or approves; (c) on Mon 4 Jan: Round 1 opens 00:00 EST = 10:30 AM IST; what happens then (we download the
     15 problems, run the agent, bench, pack; he approves each submission since we never submit without his yes); (d) weekly rounds 11, 18, 25 Jan;
     (e) Stage 2 Feb 8–14 if we qualify. Nothing here asks him to paste tokens.
   - `docs/STATUS.md`: what is built, benchmark numbers, known gaps.

## Process rules
- Work only inside /workspace/frontieror-solver. Commit in small steps on feat/prep. Push the branch, open a PR, wait for CI, merge if green.
- Never commit secrets/tokens/.env. No spending, no sign-ups, no submissions to the competition site, no public posts.
- Do not delete files outside what you created. Never delete the repo.
- Finish with the PR URL, CI status, and a summary of benchmark numbers in your final message.
