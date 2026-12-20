# RESULT

**Command:** `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R18/probe.py lab/evidence/R18/gate.py b6cd6e655e89fff244b8252d5a40fb077e496b1e1a185d8f00e041a978f3b786 decide lab/evidence/R18/RESULT.json feasible objective_value computed_objective_value`

**Outcomes:**
```text
PASS clean                  rc=0     want=True  got=True/313.1849434640531
PASS flag_false_full_diag   rc=0     want=False got=False/None
PASS flag_int_1             rc=0     want=False got=False/None
PASS violations_as_object   rc=0     want=False got=False/None
PASS violated_constraints_as_object rc=0     want=False got=False/None
PASS violation_magnitudes_as_object rc=0     want=False got=False/None
PASS computed_true          rc=0     want=False got=False/None
PASS rc_False               rc=False want=False got=False/None
SUMMARY 8/8 pass, 0 fail
```

**Verdict:** DONE. From `~/sylvie`, Python 3.14.9, exit 0, no skips. No incorrect ranking reproduced. Constraint 11 retained with message and magnitude (raw excess 1.0). No correction indicated. Ruff check and format check (105 columns) passed.

**Credit:** Claude Code `claude-opus-5-5`, medium: probe.py and drafts of RESULT.md and LEARN.md. Sylvie: review, formatting, measurements and independent inspection of all adapter returns before probe assertions (pdb line 61, 8/8, exit 0). Earlier debugger quit inside the last test caused BdbQuit, excluded from results. RECORD SHA256 `064cef649a3a42315739425bd8add7634312fdb421bedbeeb33fcaea8e9989e2`.

## Limitations
- Inputs are reconstructed from the local RECORD, not the original run's inputs.
- Checks JSON schema/type shape only; says nothing about provenance or correctness of the recorded number or diagnostics.
- SHA256 gates a pre-reviewed source; `runpy` still executes it (trust assumed, re-read between hash and run not prevented).
- One clean value and single-field mutations only; combined drifts are untested.
