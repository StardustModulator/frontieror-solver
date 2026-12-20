# RESULT — duplicate-evaluation masking regression test

## Reproduction (from ~/sylvie/lab/parallel/qa/R21)
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB test.py ../../../evidence/R21/rank.py ../../../evidence/R21/RESULT.json
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB test.py ../../../evidence/R21/rank.py ../../../evidence/R21/RESULT.json reverse

## Actual outcomes — barnhart2000
| Mode | Exit code | Control | Observed identities | Unique | rows / ranked |
|---|---|---|---|---|---|
| default | 1 | OK: large_instance_5, large_instance_3 | large_instance_3, large_instance_3 | 1 | 2 / 2 |
| reverse | 1 | OK: large_instance_5, large_instance_3 | large_instance_5, large_instance_5 | 1 | 2 / 2 |

Exit codes: 0 = rejected with ValueError, 1 = silently accepted, 2 = inconclusive.

Independent verification: at rank.py:64, the clean return contained deficits 0.0014681208053691774 and 0.00041902367483759306. The default mutation returned 0.00041902367483759306 twice. Both returned rows=ranked=2. Ruff check and format check (100 columns) passed after automatic whitespace formatting.

## Attribution
- Test and RESULT.md / LEARN.md templates: Claude Code, claude-opus-5-5, medium. Verified outputs filled locally by Sylvie.
- Module under test: R21/rank.py SHA-256 f5b2a5ed0e255bf8ad7641e21721871e0464a1b9d1bb3e0fe34d5a3cc34b2374
- Input source: R21/RESULT.json priorities, SHA-256 b656a63ce0a9753ca5b5ca2f71aaed82ec7ee4976510398a7a6fbeda912a7dfd. Derived practice data: SmartOR/FrontierOR authors, CC BY 4.0; duplicates introduced in memory only.
- Run by / date: Sylvie / 2026-12-18 IST, Python 3.14.9.

## Scope
- Tests the `rank` function boundary only, using a synthetic frozen lookup, optimal status and reference/objective scorer on the saved pair.
- Upstream eligibility/deduplication of records is not tested. No full evaluation, solver or official scoring run.
- A reproduction does not imply that duplicates occur in real data.

## Impact
A duplicate (name, instance) record is accepted; in default mode the worst-deficit row disappears from priorities while counts still look complete.

## Proposed correction
Inside `rank`, raise ValueError when a problem's records repeat an instance id, before scoring; add this test to the suite.
