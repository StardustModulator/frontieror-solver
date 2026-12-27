# Technique notes (workflow library, given to the agent as optional context)

## Contract and robustness (never score 0)
- Record T0 = time.monotonic() before heavy imports. The ceiling is T0 + time_limit - max(3.5, 0.08 * time_limit).
  Stop search early enough for measured replay and atomic write time, worker shutdown and scheduling slack.
  Keep conservative full-size estimates until measured and increase reserves when plans grow.
  A run still alive at the limit scores 0 even with output.
- Check the largest scale under both light and heavy load, sparse and dense structure, skew and clustering.
  Bound work by measured cost per pass, including reconstruction. Avoid practice-specific thresholds.
- Write a feasible solution to --output as early as possible, then overwrite it atomically (tmp file in the same
  folder + os.replace) whenever a better one is found. Wrap improvement phases in try/except.
- Recompute objective_value from your own decisions with the checker's arithmetic; a mismatch is rejected.
- Memory 4 GB, 2 vCPU: dense n^2 numpy arrays are fine up to n ~ 5000 (float64 n=5000 -> 200 MB). Use <= 2 threads.
- Only the output path and $TMPDIR are writable; the algorithm folder is read-only.
- Local finding: highspy and ortools cannot be imported in one process (duplicate HiGHS symbols). scipy.optimize.milp
  / linprog work alongside ortools.

## Methods that usually pay off within 60 s
- Routing: savings / cheapest insertion construction, then local search (2-opt, or-opt, relocate, swap, cross-exchange)
  inside ILS or ruin-and-recreate LNS with simulated-annealing acceptance; keep evaluation incremental (O(1) deltas).
  OR-Tools routing (pywrapcp) with GUIDED_LOCAL_SEARCH and a time limit is a strong generic fallback for VRP variants.
- Set partitioning/covering: HiGHS or CP-SAT on the full model often solves medium instances; otherwise LP relaxation +
  rounding/diving, Lagrangian heuristics, and local search over columns.
- Facility location / two-stage stochastic: exact recourse evaluation for a fixed first stage (transport LP or greedy
  when it is a min-cost assignment), then open/close/swap local search; or extensive-form MIP with a time limit when
  small; Benders for larger.
- Multicommodity flow with rejection: path-based heuristics (shortest path with residual capacity, highest
  revenue/demand first), then MIP (CP-SAT or HiGHS) on a restricted path set (k-shortest paths per commodity).
- Orienteering / prize-collecting: greedy insertion by prize / added length, 2-opt to shorten, then insert more;
  remove-and-reinsert perturbations.
- Use a MIP solver as an improvement step only with a hard time limit; always keep the heuristic solution as backup.
