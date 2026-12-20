# R28 — when does the adapter choose its downstream?

**Input → process → output**

- Input: the saved fixture recycles one dictionary and nested lists for three rows. The adapter resolves its downstream when loaded.
- Process: load the adapter with a recording sink, then let the fixture temporarily replace the loader. Repeat with a fresh adapter loaded inside the fixture's patch. Check restoration in both cases.
- Output: the preloaded sink received one call and all three rows, but the fixture saw `{}`. In the control, the fixture printed `rows equal 3` and the previous sink received no additional calls.

**Prediction exercise:** If the adapter keeps the same cached function, will installing the loader patch immediately before calling the adapter redirect its rows?

**Answer:** No. The function has already been selected. Load the adapter after the patch is installed or patch the cached callable itself. Check that the capture ran before interpreting the row comparison.

Claude Code, claude-opus-5-5 (medium effort), authored the lesson template and exercise; Sylvie supplied observed results.
