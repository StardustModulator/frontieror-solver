# LEARN: violations guard

## Example
Input row: `{"status": "feasible", "score": 2, "violations": []}` (eight such
rows, two with `"score": None`).
Process: the baseline checks hashes, statuses, structure and mean, and returns
MATCH PASS. The guard then checks that every row has `violations` as an
exact empty list.
Output: the baseline card unchanged, e.g. `candidate_mean: "2.0000"`.
If one row has `[{"rule": "x"}]`, the output is MATCH, FAIL, `None`,
`violations_nonempty`.

## Why it matters for selection
Candidates are ranked by mean. If violations are ignored, a candidate that
breaks constraints can win on score. Leaving out the field must not count as
clean, so missing or falsy stand-ins (`None`, `{}`, `False`, `0`, `""`) fail.

## Limits
- It trusts the baseline for everything else.
- It checks only whether violations are present and empty, not what they mean.
- It reports the first failing row only.
- The field names `status`, `score`, `violations` are assumed.

## Exercise
An unscored row (`score: None`) has `"violations": False`. Predict the card.

**Answer:** `MATCH`, `FAIL`, `None`, `violations_malformed`. Unscored rows are
checked too, and `False` is not a list.
