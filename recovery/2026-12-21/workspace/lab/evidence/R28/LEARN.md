# LEARN: snapshot streams

**Input:** group `g` yields one dict mutated in place:
`{"instance": "a", "v": [1]}`, then `{"instance": "b", "v": [2]}`.

**Process:** `stream.rank` deep-copies each row when pulled, then calls the unchanged gate.

**Output:** the gate sees rows `a` and `b`, each with its own nested list.

**Relevance:** the gate stores references, so a reused dict looked like `b, b`, a false duplicate.

**Limitation:** copying costs time and memory per row; values that cannot be deep-copied fail.

**Question:** `g` yields two fresh dicts both with instance `a`. What happens?

**Answer:** a `ValueError` naming duplicate `a`, raised before any loader or scorer call.
