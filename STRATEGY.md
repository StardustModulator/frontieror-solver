# Strategy: how we plan to win the FrontierOR Challenge (Main track)

The ranking score is the mean over **all released problems** of the mean instance score (objective vs reference,
capped at 2, 0 for any failure). Two facts dominate everything:

1. **A zero is far more expensive than a few percent of quality.** One timeout, crash, OOM or infeasible solution
   costs a full instance; a failure on a *public* instance zeroes the whole problem. Robustness comes first.
2. **Coverage beats depth.** 60 Stage 1 problems, each weighted equally, one submission per day per round. A solid
   0.9 on all 15 problems of a round beats 1.1 on ten and nothing on five.

## 1. Robustness first (never 0)
- Every algorithm writes a feasible solution early (greedy/fallback), overwrites it atomically when it improves, and
  exits at `limit − max(3 s, 7 %)` — the harness and the agent prompt enforce this and the feedback flags runs
  within 3 % of the limit.
- Evaluate exactly like the sandbox (`forlab run`): read-only folder, 2 cores, 4 GB, wall-clock kill, real checker,
  public-first rule. Plus **generated held-out instances** (`forlab/generators/`) at large size, so the agent cannot
  overfit the public ones and we catch scaling failures (memory, parse time) before the private set does.
- Selection always prefers "all instances feasible" over a higher mean.
- Keep a trivial always-feasible fallback in mind for each problem; the workflow can fall back to it (via
  `--seed-from`) when nothing better passes.

## 2. Portfolio of methods (decided by the workflow, per problem)
The agent gets technique notes (`forlab/agent/notes/`) and picks the method; good defaults by class:
- Routing (DARP, OP, VRP variants): construction + ILS / ruin-and-recreate LNS with SA acceptance; OR-Tools routing
  with guided local search as a generic strong option.
- Set partitioning/covering, assignment: HiGHS/CP-SAT on the full model when it fits, LP-guided diving and local
  search otherwise.
- Facility location / stochastic two-stage: exact recourse evaluation + open/close/swap search; extensive-form MIP
  or Benders when small enough.
- Network flow/design: path-based heuristics + MIP on restricted path sets.
Workflow-level portfolio: several candidates per problem (different methods / seeds / iterations), evaluated on the
same instances; the best by (all feasible, mean score, time share) is packed. Only one process budget exists at run
time, so "portfolio" means choosing between candidates offline, or one program that runs a quick method then a
stronger one within the same budget.

## 3. Time management
- Inside an algorithm: parse + construct within a few seconds, then anytime improvement; MIP calls always get
  `time_limit = remaining − margin` and ≤ 2 threads.
- Ties go to lower time share, so once a problem's score is saturated (e.g. proven optimal), stopping early is a
  free tiebreak advantage — the agent is told this.
- Our own clock: a Stage 1 round gives 7 days but only 7 submissions (1/day). Use the first days for coverage.

## 4. Stage 1 weekly routine (each Monday 10:30 AM IST, round opens)
1. Day 0 (Mon): fetch the 15 problems (site + `forlab fetch` for the benchmark copies), add them to the lab, run
   `forlab agent` on all 15 (≤ 3 in parallel on this box, effort medium, 3 iterations), bench, pack. Shiva approves
   → first submission the same day (covers all 15 problems, even with modest quality).
2. Days 1–5: improve the weakest problems (lowest mean score or any failure) with more agent iterations, higher
   effort, or `--seed-from` the previous best; write generators for the new classes so held-out tests exist; one
   approved submission per day, only if the local bench improves and stays 100 % feasible.
3. Day 6: final consolidation; nothing risky.
Throughout: no human edits of `algorithms/*`; workflow improvements (prompts, notes, selection, evaluation) are
fair game and are committed with tests.

## 5. Stage 2 preparation (8–14 Feb, new problems outside the benchmark)
- The workflow must work from the description + schemas alone (Stage 2 checkers are private): we already give
  the agent nothing beyond what the site publishes. Add an agent step that writes its own checker from the
  description when none is published, and cross-check feasibility against it.
- Finalists submit the **agentic framework source**: keep this repo clean, reproducible and documented; keep
  provenance for every algorithm.
- Generic generators (CVRP, VRPTW, knapsack, bin packing, GAP, p-median, set cover, job shop, max-cut, network
  design) let us rehearse unseen classes end to end before Feb.
