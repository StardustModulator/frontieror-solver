# Robust and bilevel optimization

## Separation and follower response
- Start with a conservative feasible decision. For robust rows, fix the candidate and maximize violation
  over the stated uncertainty set. Add the worst violated row to the master and repeat this cutting-plane
  adversarial separation until the maximum is within tolerance. Use an analytic support function if available.
- With adjustable recourse, use column-and-constraint generation. For each adversarial scenario add a fresh
  recourse block, its linking rows and an epigraph bound on its cost. Share first-stage variables. For
  minimization the restricted master gives a lower bound when solved to optimality. A verified worst-case
  evaluation gives an upper bound. A partial scenario search cannot certify robust feasibility.
- For a continuous LP follower, dualization can impose primal and dual feasibility plus strong duality.
  Check the signs and any leader-dual products. For a convex follower under constraint qualification use
  KKT conditions (primal and dual feasibility, stationarity and complementarity). Derive finite slack and
  multiplier bounds before using big-M, or use indicator constraints where supported.
- For integer followers, use enumeration, explicit follower solves or valid problem-specific cuts.
  Re-solve the follower at the final leader decision and honor the specified tie-breaking rule.

## Hard wall-clock guard
- Before heavy imports record t0 = time.monotonic(). Exit by t0 + time_limit - max(3.5, 0.08 * time_limit).
  Cap master, separation and follower solves individually. Leave time to verify decisions and exit with code 0.
- Write the feasible seed and each verified improved incumbent progressively to --output (solution.json).
  Recompute objective_value, write and close a temporary sibling, then publish atomically with os.replace.
  An interrupted separation must leave the certified incumbent intact.
