# LEARN

**Input:** trusted SOURCE (hash-pinned), RECORD with `observed[0][2]` (number N) and `early_direct_replay` (3 nonempty arrays).

**Process:** build solution `{VALUE: N}` and clean result `{FLAG: true, arrays: [], COMPUTED: N}`; call `FUNC(rc, solution, result)` for clean, FLAG=false with real arrays, and one-at-a-time type drifts (`true→1`, `[]→{}`, `N→true`, `rc 0→False`).

**Output:** one PASS/FAIL row per case, a summary, exit 0 only if all pass.

**Why:** in Python `1 == True`, `False == 0`, and `isinstance(True, int)`; truthiness treats `[]` and `{}` alike. Loose checks silently rank drifted records.

**Prediction exercise:** for an adapter using `if res[FLAG] and not any(res[k] for k in names) and isinstance(res[COMPUTED], (int, float)) and rc == 0`, predict which rows FAIL before running.
