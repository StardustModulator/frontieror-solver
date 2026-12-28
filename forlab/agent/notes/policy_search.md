# Formulation and improvement under shared resources

Derive the event order and objective from the description and checker. Build an
independent evaluator before optimizing. Compare it with the checker on a tiny
example, single-action perturbations and deliberate quota or storage violations.
Preserve a legal fallback before importing native libraries in a spawned worker.

## Contingent procurement and other multistage decisions

- Index decisions by the information available before each outcome. Use a single
  decision for all paths sharing that history. Weight charges by descendant path
  counts for a sum over equally likely paths, or by probabilities for an expectation.
  Do not multiply an already weighted subtree cost twice.
- For oldest-first consumption, let P[k] be the available units in the first k
  expiry classes and d the realized demand. Remaining prefix units satisfy
  R[k] = max(0, P[k] - d). Differences give the surviving lots. Handle expiry,
  aging, final holding and disposal in the specified order. Never treat a
  relaxation as feasible. If relaxing this equality, start with both lower
  bounds, enforce monotonicity and upper bounds, replay exactly and add exact
  disjunctions at the earliest violated prefixes using tight bounds. A lower
  bound is valid only if every original solution maps into the relaxation.
- Construct a cheap policy using conditional demand quantiles over the replenishment
  delay. The critical fractile underage / (underage + overage) is a starting
  heuristic. Adjust for surviving stock, outstanding shipments, pack multiples,
  minimum quantities, life and volume. Reserve storage before sales for arrivals
  already committed even on low-demand descendants. Replay every affected path.
- For a decomposed search, build several complete policies per supplier or other
  coupled block. Include no action when legal, the current plan, and variants
  around joint rebate thresholds. Charge a block fee once and apply an all-units
  discount to the correct total. Price express activation separately if it is
  shared across suppliers.
- Choose one column per block. Constrain the sums of pre-sale storage and mode
  volumes at each decision node. Link any expedited action to one shared binary
  per node, charge it once, and bound its root-to-leaf sums. Column costs must
  exclude all charges modeled in the master. This works when a block's trajectory
  is independent of the other blocks given those coupling constraints. Otherwise
  use the master only to propose plans and repair them jointly.
- Use relaxation prices to identify scarce nodes, then generate coordinated
  exchanges, threshold crossings, or short subtree reoptimizations. Include
  boundary inventory, pending arrivals, remaining path quotas and downstream
  costs. Keep all unfixed boundary consequences in the independent replay.
- Compare paired plans by cost component. A more expensive purchase can save
  more in lost sales than it costs. A cheaper purchase can come from moving
  packs across a tier. Reconcile the net change with the full objective before
  choosing the next move. Count path weights even for supplier setup charges.
- For a fast exchange of two independent blocks, cache each block's resource
  use and costs by node. Subtract both old columns before adding either new
  one. Keep a count of blocks using each shared service. Its fixed charge and
  path quota change only when that count crosses zero. Check changed nodes and
  descendant path totals together. Replaying only the most likely child misses
  storage overflows from committed deliveries after low demand.
- Test whether a shared capacity can ever bind before paying to coordinate
  it. For pre-sale inventory, bound each day's load by surviving initial
  stock plus every release that could still be on hand if nothing sold.
  Count each release limit once across all eligible lead times. With a
  pathwise limit on expedited days, sum only the largest eligible allowances
  up to that limit. A capacity above every such bound is redundant. Keep
  other shared charges and quotas in the model and verify the original plan.
  Observed spare space in one feasible plan cannot prove redundancy.

## Use the remaining budget

If a full model is too large, a quick construction is the beginning of search.
Keep the best feasible plan and improve overlapping blocks until a valid global
certificate or the safe cutoff. An optimal restricted solve only certifies its
restricted decisions. When an improvement phase stalls, try a complementary
neighborhood. Check every proposed gain with the original objective.
Use short practice runs to check feasibility and find bottlenecks. Compare
quality at equal budgets. If the order changes with time, check when each
method first improves and retain the strongest verified plan at every cutoff.

For interchangeable demands with identical eligibility and costs, consider
aggregate queue balances and reconstruct individual decisions in valid order.
Prove equivalence on small cases before relying on aggregation. For route pools,
use master dual prices to guide insertion and merging or splitting visits only
where allowed. Check prefix loads, time windows and service precedence after
each change. No restricted pool supplies a global stopping certificate by itself.
