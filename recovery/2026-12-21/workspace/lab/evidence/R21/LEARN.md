# rank.py practice

**Input (synthetic):** `{"toy": [{"instance": "t1", "objective": 12, "reference": 10,
"reference_status": "optimal", "score": 0.8}]}`, min scorer `reference / objective`.

**Process:** check finite numbers, match local reference/status, recompute 10/12 = 0.8333.

**Output:** `ValueError` (stale 0.8); whole ranking withheld.

**Judge value:** ordered deficits are trustworthy only after recomputation.

**Limitation:** trusts local references and scorer; wrong references pass silently.

**Predict:** score fixed to `10/12`? **Answer:** one priority, deficit ≈ 0.1667.
