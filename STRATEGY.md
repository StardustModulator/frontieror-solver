# How we plan to win the FrontierOR Challenge (Main track)

Under the [rules as of 26 Dec 2026](docs/RULES.md), the ranking averages **all released problems** using the
best completed submission per round. Each problem weighs equally and scores the mean over private instances
(objective vs reference, capped at 2, zero for failure).

1. **A zero is far more expensive than a few percent of quality.** One timeout, crash, OOM or infeasible solution
   costs a full instance. A failure on a *public* instance zeroes the whole problem. Robustness comes first.
2. **Coverage beats depth.** Stage 1 has 4 weekly rounds × 10 problems = 40 problems. A score of 0.9 on all 10
   beats 1.1 on eight with two zeros (0.88). Skipping a round puts zeros in a quarter of the final average.

Registration, team formation and testing close **Tue 29 Dec 2026, 23:59 EST = Wed 30 Dec 2026, 10:29 AM IST**.
Use the [8 practice problems](https://frontieror-challenge.com/problems), including `stocksim2026` and
`wang2019_lmts`, to rehearse packing and evaluation. Testing allows 4 submissions per team per day.
The workflow must generate all code and revisions. Testing scores don't count and the problems won't repeat.

## 1. Robustness first (never 0)
- Have each algorithm write a feasible solution early, replace it atomically when it improves and aim to exit at
  `limit − max(3 s, 7 % of limit)`. The agent prompt requests this margin and feedback flags runs within 3% of the limit.
- Use `forlab run` with a read-only folder, 2 cores, 4 GB, a wall-clock limit, the published checker and the
  public-first rule. Add large **generated held-out instances** (`forlab/generators/`) to catch overfitting,
  memory pressure and slow parsing before private evaluation.
- Selection always prefers "all instances feasible" over a higher mean.
- Develop a simple feasible fallback for each problem and use it as a seed via `--seed-from` when needed.

## 2. Portfolio of methods (decided by the workflow, per problem)
The agent picks a method using technique notes in `forlab/agent/notes/`.

| Problem class | Starting methods |
|---|---|
| Routing (DARP, OP, VRP variants) | Construction followed by iterated local search or ruin-and-recreate LNS with simulated annealing acceptance. OR-Tools routing with guided local search is another option. |
| Set partitioning, covering, assignment | HiGHS or CP-SAT on the full model when it fits, LP-guided diving and local search otherwise. |
| Facility location, stochastic two-stage | Exact recourse evaluation with open/close/swap search. Try an extensive-form MIP or Benders when small enough. |
| Network flow and design | Path-based heuristics and MIP on restricted path sets. |

Evaluate several candidates per problem on the same instances, varying methods, seeds and iterations.
Prefer feasibility, then higher mean score, then lower time share. Choose candidates offline or run a quick
method followed by a stronger one within a single instance budget.

## 3. Time management
- Parse and construct a solution within a few seconds, then improve it as time permits. MIP calls always get
  `time_limit = remaining − margin` and ≤ 2 threads.
- Ties go to lower time share, so once a problem's score is saturated (e.g. proven optimal), stopping early is a
  free tiebreak advantage — the agent is told this.
- Stage 1 allows **up to 5 submissions per team per round, 1 per day Monday–Friday EST only**. The daily reset
  is 00:00 EST (10:30 AM IST). Attempts expire each day. An accepted upload uses an attempt even if it later fails.

## 4. Stage 1 Qualification, 4–29 Jan 2027

The [four rounds](https://frontieror-challenge.com/docs) run 4–8, 11–15, 18–22 and 25–29 Jan EST.
Each opens Monday 00:00 EST (10:30 AM IST) and closes **Friday 23:59 EST (Saturday 10:29 AM IST)**.
The last cutoff in India is 30 Jan. No weekend submissions or revisions to previous rounds.

1. **Monday** — Download all 10 statements, schemas, public instances and checkers from the portal. Use
   `forlab fetch` for matching benchmark copies where available. Every round has unseen problems, with 20–40%
   of all 40 expected to be outside the public collection. Start those from the published material immediately.
   Run `forlab agent` on all 10 (≤ 3 in parallel on this box, medium effort, 3 iterations), benchmark, pack and
   audit. Aim for full coverage on Monday with Shiva's approval.
2. **Tuesday–Thursday** — Target failures and low scores with more iterations, higher effort or `--seed-from`
   the previous best. Write generators for new classes and benchmark held-out instances. Seek approval for an
   improved submission only when the whole archive stays feasible.
3. **Friday** — Recheck the full archive and get approval for any final improvement. Leave time for the portal
   to receive it before the cutoff. Evaluation may finish later.

The [21 Dec update](https://frontieror-challenge.com/terms) allows manual edits to workflow-generated code for
scored **Stage 1** submissions. Keep the generated originals and provenance in `algorithms/`, track edits in
separate copies and turn successful changes into tested workflow improvements before the final.

## 5. Stage 2 Final, 8–14 Feb 2027
- Detailed rules arrive 1 Feb. Rehearse autonomous evaluation on new problems outside the benchmark with
  unseen instances. No human intervention or manual edits during evaluation. Never use `--allow-stage1-manual` here.
- Stage 2 checkers are private. Train the workflow to use the published description and schemas alone.
  Add an agent step that writes a local checker when none is published and cross-checks feasibility against it.
- Main finalists submit algorithm code and the **agentic framework source**. Keep this repo reproducible and
  documented, with provenance for every algorithm.
- Generic generators (CVRP, VRPTW, knapsack, bin packing, GAP, p-median, set cover, job shop, max-cut, network
  design) let us rehearse unseen classes end to end before Feb.
