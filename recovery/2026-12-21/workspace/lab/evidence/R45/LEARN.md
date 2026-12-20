# LEARN — replay.py

## Nested example (input → process → output)
- **Input:** `{"g": stream()}`; `stream` yields the *same* dict `row` three times. `row["m"]` is a list of lists, mutated in place after every yield.
- **Process:** a fresh ADAPTER is loaded with the original `run_path` while `runpy.run_path` is patched to return `{"rank": recorder}`; the adapter forwards to the recorder, which drains each stream with `list()` (no deepcopy).
- **Output:** exactly one batch equal to the snapshots `k=0,1,2`; 12 distinct object ids (row, `m`, `m[0]`, `m[1]` per row), none shared with the live `row`; `runpy.run_path` is the original again.

## Judge relevance
Catches aliasing: an adapter that forwards live objects lets later mutation rewrite earlier rows.
The sink test pins the known old-fixture outcome (`AssertionError({})`, one sink call, three rows)
without treating it as proof the real delegate fails — it may load another stage dynamically.
The real-delegate phase checks the 8 rejected duplicates and 4 successful mode calls by counting
at a forwarding wrapper, not by trusting printed lines.

## Limit
Assumes: the sink/recorder may return `{}`; cards are subscriptable; EXPECTED has keys
`recomputed` and `priorities`; `instance` is compared as `str`. Loads and executes trusted local
code and prepends ROOT to `sys.path`.

## Prediction and answer
- **Prediction (not a measured result):** an adapter that only shallow-copies rows (`dict(row)`) fails the recorder test.
- **Answer:** the batch-equality check fires first — `k` survives as 0,1,2, but all three rows share the live `m`, which shows its final state `[[3], [0, 0, 1, 2, 3]]`.
