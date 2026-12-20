# RESULT — feasible-with-hard-breach regression probe

## Command
From `~/sylvie`, Python 3.14.9. R14 practice scorecard only, reviewed `card.py` SHA-256 `d0a8d56335661aaf0f905e1c2259166202f5b6a792eac7357c8f815f7c885e48`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R14/probe.py lab/evidence/R14/card.py repos/frontieror-solver/algorithms tiny_instance large_instance_ gen:s cordeau2006 nagy2015 barnhart2000 bodur2017 fischetti1998 hoffman1993
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/evidence/R14/card.py repos/frontieror-solver/algorithms tiny_instance large_instance_ gen:s cordeau2006 nagy2015 barnhart2000 bodur2017 fischetti1998 hoffman1993
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/evidence/R14/test_card.py -v
```

## Observed
**FINDING: 6/6 contradictory copies still returned MATCH PASS with the original mean.** Probe exit 1, reproduced after formatting. Clean CLI exit 0 (6 source matches, 6 evaluations passed, 4 built-in controls passed). Existing suite exit 0 (8 passed, 0 failed, 0 skipped). Probe Ruff check and format check passed.

| Label | Clean CLI mean | Only row 0 violations changed | Also set status infeasible | Clean replay |
|---|---:|---|---|---|
| cordeau2006 | 1.0108 | MATCH PASS 1.0108 | MATCH FAIL null | unchanged |
| nagy2015 | 1.0833 | MATCH PASS 1.0833 | MATCH FAIL null | unchanged |
| barnhart2000 | 0.9997 | MATCH PASS 0.9997 | MATCH FAIL null | unchanged |
| bodur2017 | 1.0006 | MATCH PASS 1.0006 | MATCH FAIL null | unchanged |
| fischetti1998 | 1.0000 | MATCH PASS 1.0000 | MATCH FAIL null | unchanged |
| hoffman1993 | 1.0351 | MATCH PASS 1.0351 | MATCH FAIL null | unchanged |

All 48 original rows had an empty violations array. The hard breach was synthetic, injected in memory only. `card.py:110–135` checks the status string at line 119, then collects scores without inspecting `violations`. The contradiction was tested through `card()`; only clean data went through the CLI. No solver was executed. This is not evidence of an actual infeasible plan or an official score.

## Attribution
Claude Code `claude-opus-5-5`, medium: `probe.py`, `RESULT.md` and `LEARN.md` templates from the abstract brief. Sylvie: scope, review, local verification and measured fields.

## Question
A synthetic dispatch-plan row says `status: feasible` while its `violations` list names a hard capacity breach. Should a numeric `candidate_mean` be released?

## Rationale
- The two fields contradict each other. A hard constraint breach makes a plan infeasible, whatever the status label says.
- Releasing a mean from such a row turns a self-contradictory record into a confident number. The gate should fail closed: `MATCH FAIL null`.
- The probe changes only `violations` on the first scored row of a clean `MATCH PASS` input. Any change in the verdict is then caused by that field alone.
- Controls guard the conclusion: clean input must give `MATCH PASS` with a numeric mean; the negative control (breach plus `infeasible`) must give `MATCH FAIL null`; a replay of the untouched input must equal the clean card.
- If a control breaks, the label is reported as unjudgeable (exit 2), not as a pass or a failure.

## Proposed correction (not implemented here)
- Treat a row as feasible only if `status == "feasible"` **and** `violations` is empty.
- Any non-empty hard violation, or any disagreement between status and violations, should give `eval_status: FAIL` and `candidate_mean: None`, with a `reason` naming the inconsistency.
- Re-run this probe and expect exit 0, with all controls `ok`.

## Limitations
- Only the first numeric-score row is perturbed. Breaches on other rows, or several breaches at once, are not covered.
- Only one breach string is tested. Other wordings or severities are untested.
- `SMALL`, `PREFIX` and `GENERATED` are passed through as given strings. Their semantics are not exercised.
- Importing the reviewed module runs its top-level code. The probe trusts that this code was reviewed. It never runs the opaque bytes.
- Equality checks assume deterministic, comparable card output (no NaN or timestamps).
