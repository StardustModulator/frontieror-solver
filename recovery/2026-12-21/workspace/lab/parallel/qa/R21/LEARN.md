# LEARN — duplicate-evaluation masking

## Input → process → output
- **Input:** a module path (`rank`) and a JSON file with two clean priority rows for one problem, ordered by largest deficit first.
- **Process:** build a frozen reference lookup. Run a control on the unchanged pair. Then run a mutation with the same row count, where one row is replaced by a copy of the other (`reverse` swaps which row).
- **Output:** the control identities, then either "rejected" (exit 0) or the observed identities, unique count, rows/ranked counts and missing originals before failing (exit 1). Exit 2 means inconclusive.

## Why it matters
If counts stay at 2 while only one identity is unique, the summary looks complete even though the worst row is gone in default mode.

## Prediction exercise (write answers before running)
1. Default mode: which identity will be missing if the duplicate is accepted?
2. What will `counts.rows` and `counts.ranked` be?
3. Reverse mode: is the worst deficit still visible? Why is it still a failure?
4. Which exit code do you expect for each mode?
5. After running: which predictions differed, and why? Compare with RESULT.md.
