# FrontierOR · testing-stage integrity check · 18 Dec 2026 IST

**MATCHED 6 · BLOCKED 0**, CLI exit 0. The actual default collector chose one `solve.py` per folder, 176,328 bytes total. All matched both recorded SHA-256 fields. No algorithms executed or edited; no archive built. These are practice folders, not round-one entries.

From `~/sylvie`, on a stationary checkout of `repos/frontieror-solver` at `50539ef1749bfef4c4e6ae08251acf986ca9386e` (main, clean before and after). Python 3.14.9 standard library; Ruff 0.15.19. No installation required.

```sh
python3 -IB lab/evidence/R10/test_audit.py -v
python3 -IB lab/evidence/R10/audit.py
sha256sum repos/frontieror-solver/algorithms/*/solve.py
ruff check --isolated --no-cache lab/evidence/R10
ruff format --isolated --no-cache --check lab/evidence/R10
```

## Matched · collector-relative path is solve.py in every row

| Folder | Bytes | SHA-256 (actual = files[solve.py] = solve_py_sha256) |
|---|---:|---|
| barnhart2000 | 20583 | f93e03103e0d9f448c99fab98983aa2da5bef68342c5f75af24b163e51694b45 |
| bodur2017 | 29782 | 403d6144e7d71fc9c21e74c28bb43932a614f898944cb4e117a947b916c64571 |
| cordeau2006 | 23358 | 27aa1467f3e039bb8e5e4998291e37c4a5cfebad4bcd452ddf585d99da42cffe |
| fischetti1998 | 48636 | 64023364daa5a88820ebfbe76db4186a2166c89c7575ebf2c39e4f1906588bc2 |
| hoffman1993 | 31491 | bebce69554b1e41f1feb636aac9d662189f785318933338bc6b50f24562759c1 |
| nagy2015 | 22478 | 5778826509e0b3d39fcc1ea1a6d2e5552c76e32049d95ac807c077df6abc4133 |

## Blocked · none on this checkout

12 tests passed, 0 failures, 0 errors, 0 skipped. Lint and format passed. Independent CLI JSON replay checked all six against raw byte digests and both record fields. The initial test failed without the checker. Subsequent red tests exposed missing file-set, digest consistency and problem identity checks before implementation.

In-memory `cordeau2006` controls: untouched → no issues; missing provenance → `missing-record`; first byte XOR 1 → `changed:solve.py`; added identically hashed copy → `extra:lib/helper.py`; omitted source → `missing:solve.py`. Also tested malformed or duplicate records, hash disagreement, a changed helper, a mismatched folder and missing workflow. No damaged fixtures saved.

## Scope

Local `docs/refs/terms.txt:34` requires workflow-produced algorithms. `forlab/agent/loop.py:157–165` records the hashes. `audit.py` pins the reviewed `forlab/pack.py` bytes and calls `collect(root)` only. The collector excludes metadata by default; the checker reads it separately, compares paths in both directions, verifies the workflow label and selected folder suffix and checks both byte digests. Exit 2 means stop: investigate generation records and selection, not hand edits or rewriting hashes. A collector failure blocks the batch under `@collection` without assigning individual verdicts.

Intentionally scoped to the six current single-source folders. Other collected files are blocked without reading them (even if recorded); input limit 1 MiB per file. Re-review any new collector or layout. Local unsigned metadata can change together with source. This does not establish authorship, licensing, performance, official eligibility or future-round readiness. No live checks, solver suite, packaging, registration or submission.
