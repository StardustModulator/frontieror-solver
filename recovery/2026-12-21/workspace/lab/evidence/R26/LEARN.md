# Duplicate-instance guard

## Synthetic example
Input: Group `g1` is clean; group `g2` has `"x"` with score `0.9` then `"x"` with `None`.

Process: each group's rows are snapshotted (generators consumed once), every id
is checked for string type and per-group uniqueness, then the peer `rank` runs.

Output: the guard raises `ValueError` before the peer or scorer runs.
`"a"` in both groups is fine.

## Why judges care
Duplicate rows silently inflate counts and weights, so practice priorities drift
toward whatever was repeated rather than what is actually weak.

## Limitation
Only exact string identity is checked: `"a"` and `"a "` pass as distinct.
Snapshotting holds all rows in memory.

## Prediction
Q: Group `g1` is clean; group `g2` has `"x"` with score `0.9` then `"x"` with `None`.
How many scorer calls happen?
A: Zero. All groups are validated before the delegate runs, so the error fires first.
