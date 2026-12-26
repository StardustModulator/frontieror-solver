# Mixed integer optimization

## Model and solver
- Start with a constructive feasible incumbent. Tighten bounds, eliminate impossible arcs and build sparse
  rows. Warm-start highspy (HiGHS) or optional pyscipopt (SCIP). For integer logic or scheduling, try
  ortools CP-SAT with hints. Scale fractional coefficients exactly and check integer overflow.
- NEVER import highspy and ortools together in the same module or process. Their HiGHS symbols conflict.
  Use scipy.optimize.linprog for LP guidance in a CP-SAT process. Limit solver threads to two.
- For reduced-cost fixing in a minimization MIP, solve the LP to optimality with bound L. A binary at zero
  with reduced cost greater than incumbent cost minus L (plus tolerance) cannot improve the incumbent.
  At one, use the negated reduced cost. With heuristic bounds, use a reversible restriction only.
- Build reduced-cost cores from incumbent support, fractional columns and cheap nonbasic columns. Fix the
  rest to the incumbent, solve briefly, then expand the core or rotate blocks for fix-and-optimize.
- For column generation, seed a restricted master with feasible coverage. Price columns against LP duals,
  add negative reduced-cost columns for minimization and periodically solve the restricted integer master.
  Heuristic pricing gives no optimality certificate.

## Hard wall-clock guard
- Before heavy imports record t0 = time.monotonic(). Exit by t0 + time_limit - max(3.5, 0.08 * time_limit).
  Recompute remaining time before every build, pricing and solve call. Cap native solver time below it.
- Write the feasible seed and each improved incumbent progressively to --output (solution.json). Validate
  integrality and objective_value, write and close a temporary sibling, then publish atomically with os.replace.
  On solver limits keep the last validated solution and exit with code 0.
