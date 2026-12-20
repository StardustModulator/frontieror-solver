# Why distance cannot decide a tie

**Input:** Both E schedules visit the same stops in the same order. Vehicle 0 starts at 89.883841 in the control and 88.883841 in the early version. Both report 313.1849434640531. Both historical checker processes exited successfully.

**Process:** Distance depends on the route. Permission to depart depends on the depot window. Read a snapshot, reject missing or contradictory evidence, then replay the pinned checker on that snapshot. Compare its decision to the saved result before sorting by distance. Print the digest of the exact bytes checked.

**Output:** The control ranks. The early start violates constraint 11 and is excluded. A successful process finished the calculation; it did not certify the route.

**Why a judge cares:** A short route that cannot run on schedule is not a valid alternative. Feasibility comes before optimization. This demonstration does not establish a higher score or performance on other instances.

**Prediction:** What if someone copies the control's positive verdict next to the early solution with a newer timestamp?

**Answer:** It clears the age check, but replay finds the depot violation. The decisions disagree, so the early file still cannot rank. See `test_newer_positive_copied_onto_early`.