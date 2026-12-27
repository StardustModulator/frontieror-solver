# Independent primal search and route recombination

For pickup and delivery variants, verify the exact service semantics with the published checker. Track delivery and pickup coverage separately when services can be split. Replay each route from its initial delivery load, testing capacity at every service prefix, order of operations, visit restrictions and true travel cost. Keep the incumbent route set available to the master.

On difficult instances compare two independent single-thread workers under the supervision protocol. One prices routes against LP duals and recombines a diverse feasible route pool by integer set partitioning. The second uses long-horizon simulated annealing with relocate, exchange, cross-exchange and ruin/repair moves. Use fixed seeds and incremental load summaries, then verify deltas against full replay. Offer useful routes to the master periodically without blocking either worker. For easy regimes keep a cheap single search.

Retain the best validated solution from either method. A restricted master or incomplete pricing pass cannot certify a global lower bound. Curtail only on a valid certificate or the shutdown budget. Compare quality over time and final checked costs against each worker alone across development families. Never branch on file names or individual instances.
