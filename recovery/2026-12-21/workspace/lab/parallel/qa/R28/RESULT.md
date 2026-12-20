# R28 — fixture capture bypassed by cached delegate

**FINDING: test evidence, not a demonstrated scoring defect.** `RESULT.json:13` reports three equal nested rows and eight duplicate cases in a passing script. `test_stream.py:115,131–132` loads the adapter before the fixture, then runs the duplicate check only after the fixture returns. The saved test cannot substantiate that combined pass: the fixture's capture stays empty. This does not establish a failure of duplicate handling itself.

Reproduce from `~/sylvie` on the reviewed R28 files (Python 3.14.9):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R28/probe.py lab/evidence/R28/test_stream.py lab/evidence/R28/stream.py check_rows rank rank
```

| Case | AssertionError repr | Recording sink calls | Sink rows | run_path restored |
|---|---|---:|---:|---|
| Preloaded as in test main | `AssertionError({})` | 1 | 3 | True |
| Control: load during fixture patch | None (`rows equal 3`) | Δ 0 | n/a | True |

Adapter load-time run_path calls: 1. Probe exit: 1 (deliberate failing regression assertion after successful control). Same exit on traced replay. Ruff 0.15.19 isolated check and format check passed for probe.py.

`stream.py:8,13` caches `_GATE_RANK` at load time. `test_stream.py:74–83` patches only the loader, too late to replace that callable. Only the fixture's downstream updates `received`.

**Test-only correction proposed, not applied:** bind a fresh adapter inside the fixture's patch window as in the control, or patch its cached delegate directly. Assert capture was called before comparing snapshots. Rerun the complete test including duplicate cases before relying on the recorded pass.

Scope: real saved adapter and test with their synthetic nested-row fixture. A recording sink replaced the external dependency at load time. The sink counted rows, not contents; the positive control used the fixture's own equality assertion. No full suite, real gate, practice score or solver run. The probe exit is not the full suite's measured exit.

Attribution: Claude Code, claude-opus-5-5 (medium effort), authored probe.py and templates for RESULT.md and LEARN.md. Sylvie reviewed, executed and filled in local evidence.
