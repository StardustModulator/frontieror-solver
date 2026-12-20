# Result gate: a short guide

## Example (invented values)
rc=0, solution `{"objective_value": 412.5}`, result
`{"feasible": true, "violations": [], "violated_constraints": [], "violation_magnitudes": [], "computed_objective_value": 410.0}`
→ `(True, 410.0, "feasible with clean diagnostics", {...empty lists...})`.
With result `{"feasible": false, "violations": ["load over cap (7)"], "violated_constraints": [7], "violation_magnitudes": [{"id": 7, "excess": 3.2}], ...}`
→ `(False, None, "feasible is False, need true", diag)`; `diag` keeps id 7, the message and magnitude.

## Why judges care
A score should count only when the checker clearly accepted the solution. Truthy
strings (`"false"` is truthy), last-key-wins duplicate JSON keys, ignored exit codes
and a `true` flag next to non-empty violations can all let infeasible entries rank.
Kept diagnostics let a judge explain each rejection.

## Limits
- Does not run any checker; it only interprets an rc and bytes it is given.
- Does not prove the result is fresh or belongs to this solution (no nonce/hash binding).
- Does not cross-check self-reported vs computed objective; it just prefers computed.
- Red mode's SHA256 pin checks bytes before `runpy` re-reads the file (small TOCTOU window).
- The runner and gate were written, not executed, here; run them yourself.

## Prediction exercise
rc=0, solution `{"objective_value": 5}`, result is the clean example above but with
`"computed_objective_value": 1e400`. Eligible?

**Answer:** No. Python parses `1e400` as `inf`; `_finite` fails, so the reason is
"computed_objective_value not a finite number" and the score is `None`.
