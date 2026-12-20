# R5 — FrontierOR saved-result preflight

Use on local `cordeau2006/tiny_instance` snapshots only. Given `x.json`, require its `x.check.json` sibling **and** a new matching positive check of those exact solution bytes. A saved positive alone has no solution identifier. A copied verdict can look newer than the wrong file.

## Replay from ~/sylvie (Bash)

```bash
P=/usr/bin/python3.12
D=lab/evidence/R5
E=lab/evidence/E/run-hm0b45gc
"$P" -ISB -m unittest discover -s "$D" -v
ruff check --no-cache "$D"
ruff format --no-cache --line-length 110 --check "$D"
"$P" -ISB "$D/preflight.py" "$E/control.json"
"$P" -ISB "$D/preflight.py" "$E/early.json" "$E/control.json" || test "$?" = 1
"$P" -ISB "$D/preflight.py" "$E/early.json" || test "$?" = 1
"$P" -ISB "$D/preflight.py" "$E/control.check.json" || test "$?" = 1
```

Read `ranked` only, lowest reported distance first. Exit 1 means at least one candidate was blocked, even if others ranked. Exit 0 means all passed. No file output. For a missing or stale check, regenerate the paired result from the exact solution in a fresh location; don't touch timestamps. Recheck the printed SHA-256 against the solution before reuse.

## Measured locally

Python 3.12.3; Ruff 0.15.19. Source `repos/frontieror-solver` main `50539ef1749bfef4c4e6ae08251acf986ca9386e`, clean before and after. The checker and instance hashes are pinned in `preflight.py` against E. This invokes the reviewed benchmark checker function in memory with the original JSON, not a reimplementation of its constraints. No solver rerun. E's commands.log recorded both checker processes exiting 0.

| Inputs in order | Ranked | Blocked | Exit |
|---|---|---|---:|
| control | control, 313.1849434640531 | none | 0 |
| early, control | control, 313.1849434640531 | early: infeasible [11] | 1 |
| early | none | early: infeasible [11] | 1 |
| control.check as candidate | none | missing or unsafe verdict | 1 |

Control SHA-256: `8a1cfd97a164c20c07dd50a2dca6831ed4ea8a98ae915f47a7d3f83766984045`. Early SHA-256: `d645c47db9949a62fc240298f842dfaf3be4b02b09183b11c737e03441462b06`.

Test-first: pair failed before CLI existed; initial sidecar-only check then failed `test_newer_positive_copied_onto_early` (`Block not raised`). With replay: **10 passed, 0 failed, 0 skipped in 0.061 s**. Ruff check passed and all 3 files formatted. Adversarial variants are in-memory edits, not additional solver runs. Tests cover older timestamps, disagreement in either direction, diagnostic conflicts, truncated/duplicate/extra fields, false positives from wrong types, nonfinite numbers and changed solution bytes.

## Verdict: validated for this fixture

Fresh replay, not mtime, establishes feasibility for this byte snapshot. It cannot authenticate who originally generated the sidecar. Equal times require replay too. Only the pinned checker semantics apply, including its objective tolerance. This isn't a proof of optimality, a sandbox for hostile inputs, a general task evaluator or a live score. The repository evaluator already checks feasibility; this protects separate saved-file comparisons. No repo edits, full repo suite, entry packaging or submission.