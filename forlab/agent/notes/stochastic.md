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

## Hard wall-clock guard
- Before heavy imports record t0 = time.monotonic(). Exit by t0 + time_limit - max(3.5, 0.08 * time_limit).
  Check inside scenario loops, cap each subsolve and budget full validation before starting another batch.
- Write the feasible seed and each improved incumbent progressively to --output (solution.json). Recompute
  objective_value over all scenarios, write and close a temporary sibling, then publish atomically with
  os.replace. Keep the last complete policy and exit with code 0.
