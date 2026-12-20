# R10 · FrontierOR · FINDING: evaluation linkage is unchecked

The six original practice records passed. The source hash result stands. The gap is narrower: a record with an entire evaluation table for the wrong problem still passes the source comparator. Do not use its `matched` bucket as evidence that a score belongs to a problem.

## Reproduce from ~/sylvie (Python 3.14.9)

```sh
test ! -e lab/HOLD && test ! -L lab/HOLD && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R10/qa_link.py -v
```

`qa_link.py` pins the reviewed R10 audit and loads only `unique` and `compare`. It checks the files cited in R10's results as bytes, never importing algorithm or packer code. The expected failure is the last assertion: 1 test, 1 failure, 0 errors, 0 skipped, exit 1. That is the QA process exit, not a packer or competition verdict.

- All six sources matched R10's reported byte lengths and digests. The unmodified records returned `[]` and each had eight evaluation rows naming its own folder. Re-encoding the clean `cordeau2006` record also returned `[]`.
- In memory, change only `cordeau2006`'s `eval` array to the real eight rows from `nagy2015`. Leave source, both hashes, workflow and `selected_from` untouched. Expected a problem-link warning or block; actual `[]` (no issues). No such mix-up observed in the original inputs.
- One curated Opus 5.5 medium opinion verified. Independent control: two declared paths with identical bytes passed `compare`; moving one copy without changing the declaration returned `['missing:a/data.csv', 'extra:b/data.csv']`. Equal content alone is not a defect. This was a comparator control, not a claim that the single-source collector audit allows extra files.

## Cause and proposed correction

`lab/evidence/R10/audit.py:41–49` checks problem identity via the suffix of `selected_from`; lines 52–60 check names and digests. Neither links the evaluation rows to the folder. Preserve the byte-match result but separately reject conflicting evaluation evidence before reporting a score. A missing or empty evaluation should be labeled unevaluated, not proof of performance.

I tested this additional check in a process-local wrapper after the original comparator succeeded, without changing the audit:

```python
rows = json.loads(raw).get('eval', [])
if not isinstance(rows, list) or any(
    not isinstance(row, dict) or row.get('problem') != slug for row in rows
):
    return ['eval-problem-mismatch']
```

Same test with wrapper: 1 passed, 0 failures, 0 errors, 0 skipped, exit 0. The mixed record returned `['eval-problem-mismatch']`; all clean controls and path checks stayed as before. Ruff lint and format checks passed on the QA script. No production fix applied. This check alone cannot tie scores to a particular generation within the same problem, verify authorship, or establish eligibility. No live run, CLI audit, packaging or submission.
