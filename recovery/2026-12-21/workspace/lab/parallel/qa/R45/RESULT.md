# RESULT — synthetic deepcopy-memo discrimination probe

Attribution: probe.py and this template authored by claude-opus-5-5 (medium effort).
Observations below are filled in by the local verifier only.

## Purpose
Test whether an existing reviewed recorder check distinguishes:
- clean: `copy.deepcopy(item, {})` per yield (fresh memo), and
- faulty: one `memo` shared across yields of the SAME mutable nested dict, which
  returns the first copy on every later yield, freezing snapshots at the first value
  while the stream still drains.

This is a synthetic probe. It does not claim a bug in any real adapter.

## Reproduction
Command (as run by the local verifier):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -IB lab/parallel/qa/R45/probe.py lab/evidence/R45/replay.py test_direct_recorder isolated lab/evidence/R45/RESULT.json measurements direct_batches live_after_drain distinct_mutable_objects shared_with_live

Positional args: checker path, function name, hook name, saved JSON path, section key,
batches key, live key, distinct-count key, shared-count key.

Run order: faulty first (must raise SystemExit with code starting `FAIL:` and
containing `batch`), then clean (must return normally). Hook restoration is verified.

## Metric definitions
- distinct-count: size of the union of dict/list identities found recursively in all
  snapshot rows (outer batches/groups/stream wrappers excluded). Not a value count.
- shared-count: overlap of that union with dict/list identities of the final live rows.
- aliased: identities repeated between snapshots (clean must be 0).
- values: distinct snapshots by sorted JSON (clean must be 3, faulty must be 1).
- **batches**: a list of group-to-rows mappings. Each element is a dict mapping a group key to its list of row dicts.
- **saved live**: the single final row itself, a row dict. It is not a group-to-row mapping.
  Both, plus the two counts, are compared to the saved section by strict sorted-JSON string equality.

## Observations

Sylvie — Python 3.14.9, cwd ~/sylvie, exit 0:

```
faulty: batches=1 rows=3 distinct=4 shared=0 aliased=8 values=1 exit=str
clean: batches=1 rows=3 distinct=12 shared=0 aliased=0 values=3 exit=none
checks=14 failed=0
RESULT PASS
```

R45 rejected the frozen batch despite zero live overlap. The clean run matched all four saved fields. No new defect found.

Negative linkage control: same command with only the final two arguments reversed (`shared_with_live distinct_mutable_objects`); same case summaries, exit 1 as expected:

```
checks=14 failed=2
RESULT FAIL:saved-mismatch:shared_with_live
```

Ruff isolated check and format check (100 columns) passed. R45 source and saved data SHA-256 unchanged:

- replay.py: 6be859b6380a11dd129f95f8f38ae41f790cc934d490267826f1d48021269f22
- RESULT.json: 4bc79a28a84df72a8709b5433c34078c60d0121a24c31602d72e984929b85451

## Limits
- Single synthetic stream; no ranking, scoring quality, or real adapter run.
- Identity metrics use `id()` on objects kept alive during measurement only.
- Only dict/list are treated as mutable containers; other types are not tracked.
- A PASS shows discrimination for this pattern only, not general recorder correctness.

## Preventive guidance
- Never reuse a deepcopy memo across yields of an object that is mutated in place.
- Assert per-snapshot value diversity and zero identity overlap with live state.
- Keep a test that injects the shared-memo variant and expects the checker to fail.
