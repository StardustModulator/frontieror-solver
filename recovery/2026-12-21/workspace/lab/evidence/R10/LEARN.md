# Why compare names as well as bytes?

**Input:** `cordeau2006/solve.py` (23,358 bytes) and its saved generation record. The collector selects the source, not the record.

**Process:** Compare the selected relative paths with the recorded paths. Then compute a SHA-256 fingerprint of the actual source bytes and compare it with both saved digests. Never import the source.

**Output:** `solve.py` matched (`27aa1467…`). Changing a single bit in memory left the name and size alone but produced `changed:solve.py`.

**For a judge:** This helps catch accidental changes after generation. The correct response to a discrepancy is to review the original workflow and selection history, not edit an algorithm to make it pass. A local record is not a signed witness: changing the record and source together could fool this check.

**Predict:** If a second copy with exactly the same bytes appears under `lib/helper.py`, do matching fingerprints let it pass?

**Answer:** No. The collector would include an extra path. Our in-memory test returned `extra:lib/helper.py` because the record lists only `solve.py`.
