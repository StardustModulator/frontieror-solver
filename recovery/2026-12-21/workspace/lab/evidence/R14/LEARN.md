# Practice scorecard (synthetic benchmark)

Nothing here has been run by the author of this note; outputs below are expected, not observed.

## Commands (templates)

    python3 -IB test_card.py -v
    python3 -IB card.py ROOT TINY LARGE_PREFIX GEN_PREFIX N1 N2 N3 N4 N5 N6

Before `card.py` exists, only `test_swapped_eval_table_rejected` runs; it uses a naive source-only fallback and should go red. Other tests skip.

## Worked synthetic example

Input `ROOT/a1/provenance.json`: SHA256 of `solve.py` in `solve_py_sha256` and `files: {"solve.py": same}`, `selected_from: "runs/x/algorithms/a1"`, `iteration: 3`, eight rows for problem `a1`, all `feasible`: `tiny`, `L1`..`L5` with scores 1,2,3,2,2,2 (finite references); `g3000`, `g3001` with `score: null, reference: null`; summary `synthetic 8/8 feasible, mean score 2.0000 over 6 scored instances, mean time share 0.125`.

Process: hash bytes (never import), strict-parse JSON, check source, then rows, recompute `statistics.mean` = 2, compare `2.0000` to the summary.

Expected output slot: `{"slot": 1, "source_status": "MATCH", "eval_status": "PASS", "candidate_mean": "2.0000", "reason": "ok"}`. Controls should all show `verdict: PASS`. Exit 0 only if all six originals pass and all four controls pass; UNEVALUATED originals count as not-ok.

## Why a judge cares

A score is only meaningful if it belongs to the exact code being judged. Self-reported summaries can be stale, copied, or padded; recomputing the mean and binding rows to the folder name catches common slips. Controls prove the checker can actually say no.

## Limitation

Provenance is unsigned. Anyone able to edit it can relabel another run's rows to this problem with a consistent summary, and it will pass. Problem binding stops cross-problem swaps, not same-problem substitution. Real assurance needs signed or independently regenerated results.

## Prediction exercise

`a2`'s summary says `mean score 2.00 over 6 scored instances` while rows average 2. Predict `eval_status`, `reason`, exit code.

Answer: `FAIL`, `summary_mismatch` (four decimals required), `candidate_mean` null, exit 1.
