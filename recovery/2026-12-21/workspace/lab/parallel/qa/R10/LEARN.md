# A correct fingerprint can sit beside the wrong score

**Input →** A solver's bytes, its saved hashes, the folder name and the problem label on each evaluation row.

**Process →** Hash the bytes to check whether the source changed. Separately compare every row's problem label to the folder. To isolate the difference, keep the source and hashes fixed and swap only the evaluation table in memory.

**Output →** All six original records agreed. When `cordeau2006` got eight `nagy2015` results, the original checker still reported no issues. The extra row check flagged the mismatch. A source digest covers the source, not the evaluation attached to it.

**Predict:** What if the rows came from an older run of the *same* problem?

**Answer:** The folder check would pass. To distinguish runs, bind each evaluation to the exact source digest and run identity recorded at evaluation time. A matching problem name is necessary but not sufficient.
