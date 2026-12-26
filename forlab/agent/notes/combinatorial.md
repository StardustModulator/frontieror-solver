# Combinatorial optimization

## Construction and improvement
- Build a feasible seed by savings or cheapest legal insertion. Insert the most constrained items first.
  Keep a separate copy of the best feasible decisions even if the search accepts worse or penalized moves.
- For LNS, remove a small random, costly or related group. Repair by regret-2 (largest difference between
  second-best and best insertion cost first). In ALNS, reward operators that improve the incumbent, keep an
  exploration floor and increase removal size after stalls. Use seeded simulated annealing (SA) for acceptance.
- For HGS-style routing, cross two giant tours by order crossover, split back into feasible routes by dynamic
  programming, then apply relocate, swap and 2-opt. Retain diverse survivors by broken-edge distance.
- Use fast delta evaluation. Inserting v between i and j adds d[i,v] + d[v,j] - d[i,j]. Cache loads and time
  slack, restrict moves to neighbor lists and recheck affected routes. Reversals also change internal arcs
  for asymmetric costs. Periodically compare incremental totals with a full recomputation.
- If numba is available, JIT short move batches with @njit(cache=False) over contiguous numeric arrays.
  Budget compilation after the seed write, check time between batches and keep a non-JIT path.

## Hard wall-clock guard
- Before heavy imports record t0 = time.monotonic(). Exit by t0 + time_limit - max(3.5, 0.08 * time_limit).
  Check inside repair and local search. Reserve time to validate, serialize and exit with code 0.
- Write the feasible seed and each improved incumbent progressively to --output (solution.json). Recompute
  objective_value, write a temporary file in the same directory, close it and publish atomically with os.replace.
