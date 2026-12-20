# RESULT — R26 uniqueness gate vs. reused row buffer

**FINDING:** A streaming reader that reuses a dictionary can cause the guard to reject two different Barnhart priorities before ranking. This is a false duplicate under yield-time snapshot semantics, not evidence of an error in the saved fresh-row run.

**Authorship:** Claude Code `claude-opus-5-5`, medium, authored `probe.py` and the `RESULT.md` and `LEARN.md` templates. Sylvie reviewed the code, ran the test, checked object identity with the debugger and supplied the measured results. No product changes.

## Command
From `~/sylvie`, Python 3.14.9, with the reviewed R26 files only:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R26/probe.py lab/evidence/R26/guard.py lab/evidence/R26/RESULT.json clean_order rank instance reverse
```

Exit **1**: `FAIL: reused-buffer: correct unique stream rejected` twice. Ruff check and format check (isolated, no cache) passed for the probe.

## Input → process → output

- Input: `clean_order` from R26 `RESULT.json`, group `barnhart2000`. Below, 5 and 3 denote `large_instance_5` and `large_instance_3` respectively. Only the IDs are real; the stream and ID-only row wrappers are test fixtures. Source credit: SmartOR/FrontierOR authors, CC BY 4.0, via the R26 practice results.
- Process: record each ID at yield, call the reviewed guard, replace the downstream loader with a spy, compare delegate IDs and call count. `reverse` tests both orders.
- Output: no load-problem or scorer callback ran in any case. “Duplicate N” denotes `ValueError: duplicate id 'large_instance_N' in group 'barnhart2000'`.

| Case | Yielded | Delegate IDs | Calls | Guard verdict |
|---|---|---|---:|---|
| Fresh | 5,3 | 5,3 | 1 | accepted |
| True duplicate | 5,5 | — | 0 | duplicate 5 |
| Copy at yield | 5,3 | 5,3 | 1 | accepted |
| Reused buffer | 5,3 | — | 0 | **false duplicate 3** |
| Fresh | 3,5 | 3,5 | 1 | accepted |
| True duplicate | 3,3 | — | 0 | duplicate 3 |
| Copy at yield | 3,5 | 3,5 | 1 | accepted |
| Reused buffer | 3,5 | — | 0 | **false duplicate 5** |

## Independent verification and interpretation

In `python3 -IB -m pdb` on the same probe without `reverse`, break at the absolute path to `guard.py:10`. Inspect `snapshot` and `snapshot['barnhart2000'][0] is snapshot['barnhart2000'][1]`. In case order the observations were `(5,3) False`, `(5,5) False`, `(5,3) False`, `(3,3) True`. Line 8 collects references with `list(rows)` before validation. Only the reused case points at the same dictionary twice. `test_guard.py:17` yields fresh dictionaries instead.

## Limits and proposed correction

This tests a single group at the guard boundary, not the peer ranker, full records, solver, feasibility or official scores. It does not show that current upstream data reuse a buffer. If streaming readers are supported, copy each row as it is yielded, before advancing the iterator. Preserve the complete row for the delegate and validate all groups before delegating. Rerun the probe and existing clean and duplicate tests after any change. No fix applied.

SHA-256, unchanged across the probe:
- guard.py: `24e90601917eae392889975733b842dfea9b0c024e4d834091d348b265189d59`
- RESULT.json: `124b75b99f34efa0731d477d9f76c4f27783a1973b4db47ae9efb8d4e5e19bce`
