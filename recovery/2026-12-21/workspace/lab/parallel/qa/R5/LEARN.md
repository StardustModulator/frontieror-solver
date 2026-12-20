# Same route, different rules

**Input →** Two byte streams represent the checker and the problem instance. Each has an expected SHA-256 digest, a fingerprint of its contents.

**Process →** Before running the checker, R5 compares each fingerprint to the expected one. A timestamp says when a file was modified, not which rules or depot hours it contains. The test changed just one stream in memory at a time and kept its timestamp.

**Output →** Matching inputs reached the point where compilation would begin. One extra space in either stream stopped replay before compilation. This is an identity check, not a feasibility verdict.

**Predict:** If only the instance changes, will R5 stop after reading the checker or after reading both files? Will a saved positive verdict make the new instance acceptable?

**Answer:** Both files are read. The checker matches first, then the instance fails the fingerprint comparison. A saved positive cannot make that replay succeed. Even a harmless whitespace change requires checking which version is intended.
