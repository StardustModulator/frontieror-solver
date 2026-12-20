# LEARN — why a shared deepcopy memo freezes snapshots

Attribution: authored by claude-opus-5-5 (medium effort), together with probe.py.

## Input → process → output
- Input: one group whose stream yields the same nested dict 3 times, mutated in place
  after each yield; a reviewed checker reached through an injected hook.
- Process: the hook drains each stream, snapshotting every yield with deepcopy.
  - Fresh memo: each call builds new objects reflecting the current value.
  - Shared memo: deepcopy finds `id(item)` already in the memo and returns the first
    copy, so every later snapshot is the identical first-value object.
  The hook passes group->list to the recorder; the probe independently measures
  identities, live overlap, and JSON value diversity, then compares to saved JSON.
- Output: compact counts per mode and a single `RESULT PASS` or `RESULT FAIL:<category>`.

## Prediction exercise
Before running, write down your predictions for each mode:
1. Shared-count with final live rows for each mode.
2. Value-distinct snapshot count for each mode.
3. Whether the final live row differs between modes.
4. Which failure category appears if the checker accepted the faulty run.
Then compare with the verifier's observations in RESULT.md; do not assume outcomes.

## Takeaway
A stream can fully drain yet record stale data. Checks must inspect snapshot values
and identities, not just that iteration completed.
