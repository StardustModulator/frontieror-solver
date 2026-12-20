# R5 | FrontierOR replay dependency check

**No defect reproduced in this check.** Does the preflight refuse to start a checker if either the checker source or the problem instance changes, even if file timestamps stay the same? A positive verdict under different rules or for a different problem would be a poor reason to shortlist a route.

## Reproduction

From `~/sylvie`:

```bash
test ! -e lab/HOLD && test ! -L lab/HOLD && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R5/test_pins.py
```

Python 3.14.9. One unittest passed, zero failed or skipped, 0.004 s. Ruff check and format check (110 columns) passed with cache disabled.

R5 `preflight.py` SHA-256: `093316bb43796b85cce734b8c2f4b614616a5368f2dd9155729c022b834acec9`. The test exercises its `replay` and `pinned` functions. Only R5 files were used as inputs. The real bytes of `preflight.py` and `test_pair.py` stand in for checker and instance respectively. The first case uses the original pin; the control and its two variants use the measured fixture hashes in memory. A variant appends one space to one byte stream without changing its timestamp. The test intercepts compilation before any checker code can run.

| Case | Snapshot reads | Reached compile hook | Observed result |
|---|---:|---|---|
| Original checker pin, wrong source | 1 | No | `checker or instance changed` |
| Matching fixture pins | 2 | Yes | QA stopped execution |
| Checker +1 byte | 1 | No | `checker or instance changed` |
| Instance +1 byte | 2 | No | `checker or instance changed` |

The matching control rules out an unconditional rejection. Neither changed stream reached compilation. No correction indicated for this boundary. This does not verify the repository files against their pins, the official checker, solution feasibility, ranking, or a live score. No solver, checker, or repository tests ran.
