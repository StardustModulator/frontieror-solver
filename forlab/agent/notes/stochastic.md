# Stochastic optimization

## First stage and recourse
- Construct a feasible first stage with recourse for every required scenario. Share decisions across
  indistinguishable histories (nonanticipativity). Score fixed costs once and weight recourse by the
  supplied probabilities. Use the checker's risk measure if it differs from expectation.
- For small instances use a sparse extensive form. For larger ones try sample average approximation (SAA)
  with seeded probability-weighted draws. Use common samples across competing first stages. For scenario
  reduction, cluster similar demand vectors, transfer mass to representatives and retain rare extremes.
  Re-evaluate promising candidates on the full original scenario set before publishing.
- For two-stage minimization with continuous LP recourse min q_s y subject to W_s y >= h_s - T_s x, y >= 0,
  use Benders (L-shaped decomposition). Minimize c x + sum p_s theta_s in the master with valid lower
  bounds on theta_s. Add theta_s >= pi_s' (h_s - T_s x) from feasible optimal duals. Use infeasibility
  rays for feasibility cuts. Integer recourse needs additional logic or integer subproblem evaluation.
- Wait-and-see bounds allow first-stage decisions to vary by scenario. Their weighted optimum bounds
  expected cost from below for minimization and profit from above for maximization. Never submit those
  independent decisions as one policy.

## Wave 5 diagnosis for stocksim2026 (timeouts, architecture, quicktest cap)
- Timeout evidence from the previous stocksim2026 search: the incumbent timed out on one large generated
  case (score 0.0, harness wall 109.5 s against the 60 s kill). The next candidate timed out on two other
  large generated cases where the incumbent had been feasible. Do not name or look up those cases; they
  may be held out.
- Re-running those exact cases alone on an otherwise quiet machine did NOT reproduce the timeouts: each
  exited 0 in about 54.5 s, and the first solution file appeared within 0.07-0.09 s.
- So the zero-order fallback IS written early (Problem.__init__ saves it, and the daemon watchdog thread
  is started right after that first write). The missing early write is not the cause.
- Root cause: the process was still alive when the harness killed it at 60 s, so neither the internal
  deadline (time_limit - max(3.5, 0.08*time_limit) = 55.2 s) nor the daemon watchdog (deadline + 0.5 s)
  ended the process. A daemon threading.Thread cannot run os._exit while the main thread is inside a
  native call that holds the GIL, and HiGHS model build / presolve / a long branch-and-cut pass can do
  that; the recorded 109.5 s wall (and a 131.3 s timeout on another stochastic problem) shows the kill
  itself landed late under load. The failure is load- and instance-dependent, which is why it moved
  between rows. Any timeout scores 0.0 even if a feasible solution is already on disk.
- Mandatory rule: write a <0.5 s legal constructive/greedy fallback (the zero-order or a fast greedy plan)
  and arm the watchdog BEFORE any MIP model construction or heavy import. Do not rely on a Python thread
  to stop native code: give every HiGHS call a hard time_limit, keep models small enough that presolve
  cannot run for tens of seconds, and make the normal return path exit well before 55 s. Prefer a design
  where the parent writes the fallback, then runs improvement in a child process that can be killed, and
  the parent exits 0 with the best saved solution.
- Target primal architecture: a fast base-stock / order-up-to constructive policy that writes the first
  legal plan; then an LP-relaxation / scenario-aggregation / rolling-horizon matheuristic that warm-starts
  a tightly budgeted HiGHS solve with strict caps on variables, constraints and seconds; then subtree
  large-neighborhood repair that re-optimizes whole subtrees and express-day schedules and keeps the best
  replay-verified plan. Change the primal objective on large trees; do not just run the same extensive-form
  MIP longer.
- Mandatory quicktest cap: keep every internal quicktest / verification command inside a Codex turn to
  <=15 s per instance (`--time-limit 10` or `15`). Do not run 60 s solves repeatedly inside one turn.
  A single Codex iteration must finish in 8-15 minutes and never hit the backend timeout (the previous
  search died with "codex timed out after 2400s").

## Hard wall-clock guard
- Before heavy imports record t0 = time.monotonic(). Exit by t0 + time_limit - max(3.5, 0.08 * time_limit).
  Check inside scenario loops, cap each subsolve and budget full validation before starting another batch.
- Write the feasible seed and each improved incumbent progressively to --output (solution.json). Recompute
  objective_value over all scenarios, write and close a temporary sibling, then publish atomically with
  os.replace. Keep the last complete policy and exit with code 0.
