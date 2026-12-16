# FrontierOR hard-50 selection

The published `hardset.json` is a **frozen 50-task subset** of the 180 canonical
tasks. It was selected using task metadata, instance-size summaries, and Gurobi
reference performance.

## Published evidence

- `hardset.json`: authoritative selected task IDs in descending hard-rank order.
- `hard_selection_inputs_180.csv`: frozen, one-row-per-task input snapshot used
  for this selection. It includes the relevant paper metadata, mean instance
  size fields, and historical five-large-instance Gurobi summary statistics.
- `hard_ranking_180.csv`: derived scores, rule flags, rank, and membership for
  all 180 tasks, including the 130 tasks not selected.
- `reproduce_hard.py`: recomputes the ranks from the frozen inputs and checks
  the selected set against `hardset.json`.

The frozen Gurobi summary fields came from the benchmark's historical
`gurobi_results_11/21/31/41/51.csv` analysis. In that analysis, `time_out`
was assigned the instance time limit; a large instance counted as not
certified optimal if it timed out, its status was not `optimal`, or its
recorded runtime was at least 3,600 seconds. Per-task runtime is the median
over the available large records. These aggregates are frozen in the input
CSV because the underlying historical CSVs are not part of this dataset.
The raw `median_gurobi_time` is retained for provenance. For hard-set scoring
and the runtime-based candidate threshold, it is treated as a right-censored
time: `capped_median_gurobi_time = min(median_gurobi_time, 3600)`. Times above
the 3,600-second solve budget are therefore tied, not ordered by overrun.
Current `metadata/gurobi_references.parquet` and `.csv.gz` are authoritative
for **evaluation**, but include later reference updates and must not be
silently substituted when reproducing this historical subset selection.

## Selection rule

For each task, compute percentile ranks across the 180 tasks of
`log1p(avg_num_var)`, `log1p(avg_num_int_var)`, and
`log1p(avg_num_constr)`. Ties receive their average percentile rank; missing
values receive zero. The scale score is

```text
scale = 0.4 * variable_percentile
      + 0.4 * integer_variable_percentile
      + 0.2 * constraint_percentile
```

The class-coupling score is 1.0 if the concatenated problem class,
formulation type, category, application field, and title contain any strong
class or formulation keyword, 0.5 if they contain a moderate keyword only,
and 0 otherwise. `reproduce_hard.py` contains the exact, case-insensitive
keyword lists and matching order.

```text
runtime_pressure = capped_median_gurobi_time / 3600
solver_saturation_score = 0.6 * fraction_not_certified_optimal
                        + 0.4 * runtime_pressure
hardness_score = 0.50 * solver_saturation_score
               + 0.25 * scale
               + 0.25 * class_coupling_score
```

Missing runtime or nonoptimal-fraction values contribute zero to their
respective score terms. A task is a hard candidate when

```text
(class_coupling_score >= 0.5 OR scale >= median(scale))
AND
(fraction_not_certified_optimal > 0
 OR capped_median_gurobi_time >= 75th_percentile(capped_median_gurobi_time))
```

Selection has two stages: the structural and solver-saturation conditions
define the hard-candidate pool, then `hardness_score` ranks tasks within that
pool. The saturation condition prevents a large or structurally complex task
whose Gurobi runs all finish with certified optima below the runtime threshold
from qualifying solely because of its structure. Candidate status takes
priority over score in the full ranking.

In the frozen snapshot, `median(scale) = 0.5261111111111111` and the capped
runtime 75th percentile is `3600` seconds. There are 109 hard candidates. Sort
all tasks by candidate flag, hardness score, solver-saturation score, and
scale score (all descending), then by `paper_id` (ascending); take the first
50. The full ranking and exact Boolean flags are in `hard_ranking_180.csv`.

## Reproduce

With Python, `pandas`, and `numpy` installed, run from the dataset root:

```bash
python metadata/hardset/reproduce_hard.py
```

To materialize the computed ranking for comparison:

```bash
python metadata/hardset/reproduce_hard.py --ranking-out /tmp/hard_ranking_180.csv
```

The script verifies that the computed top 50 IDs and their ranking order
match `hardset.json`.
