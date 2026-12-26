# Quadratic optimization

## Products and local search
- Normalize a binary QUBO to sum h[i] x[i] + sum(i<j) w[i,j] x[i] x[j]. Fold diagonals into h and
  combine both off-diagonal entries of x'Qx. For MaxCut, count each edge once with weight times
  x[i] + x[j] - 2 x[i] x[j]. Check the objective sign and restore any constant offset for reporting.
- For sparse MIQP linearization, create z = x[i] x[j] only for nonzero pairs. The Fortet inequalities
  0 <= z, z <= x[i], z <= x[j], z >= x[i] + x[j] - 1 are exact for binary factors.
- For binary b and L <= y <= U, use McCormick constraints L b <= z <= U b and
  y - U (1-b) <= z <= y - L (1-b) for z = b y. With two continuous factors the envelope is a relaxation.
- For dense models, try seeded multi-start tabu search or simulated annealing (SA). Cache
  field[i] = h[i] + sum(j != i) w[i,j] x[j] with symmetric pair weights. Flip delta is (1-2 x[i]) field[i].
  Update only adjacent fields after a flip. Allow tabu aspiration for a new global best. Use swaps or
  repair for constrained variants and validate the original constraints before accepting an incumbent.

## Hard wall-clock guard
- Before heavy imports record t0 = time.monotonic(). Exit by t0 + time_limit - max(3.5, 0.08 * time_limit).
  Cap each solve, scan and restart by remaining time, leaving room to write and exit with code 0.
- Write the feasible seed and each improved incumbent progressively to --output (solution.json). Recompute
  the original objective_value, write and close a temporary sibling, then publish atomically with os.replace.
