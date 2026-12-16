"""Set partitioning (crew scheduling) instances in the exact hoffman1993 benchmark schema. A hidden feasible
partition is planted (so a feasible solution always exists), then random columns with density close to the
benchmark's (100 rows x 15000 columns, 4-35 % density) are added; costs grow with column size plus noise.
No base constraints (has_base_constraints false), as in all benchmark instances."""

from __future__ import annotations

import random

SIZES = {"tiny": (30, 25), "small": (60, 1000), "medium": (100, 5000), "large": (100, 15000)}


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    rows, ncols = SIZES[size]
    density = rng.choice([0.05, 0.12, 0.2, 0.3]) if size != "tiny" else 0.18
    avg = max(2, int(rows * density))
    cols: list[list[int]] = []
    # planted partition
    perm = list(range(rows))
    rng.shuffle(perm)
    i = 0
    while i < rows:
        k = max(1, min(rows - i, int(rng.gauss(avg, avg / 3))))
        cols.append(sorted(perm[i:i + k]))
        i += k
    while len(cols) < ncols:
        k = max(1, min(rows, int(rng.gauss(avg, avg / 3))))
        cols.append(sorted(rng.sample(range(rows), k)))
    rng.shuffle(cols)
    costs = [max(1, int(len(c) * rng.uniform(2.0, 6.0) + rng.randint(-5, 5))) for c in cols]
    nnz = sum(len(c) for c in cols)
    return {
        "problem_type": "SPB",
        "description": "Set Partitioning Problem with optional base constraints",
        "formulation": {"objective": "minimize",
                        "constraint_type": "equality (partition: each row covered exactly once)",
                        "variable_type": "binary"},
        "dimensions": {"num_rows": rows, "num_cols": len(cols),
                       "density_percent": round(100.0 * nnz / (rows * len(cols)), 2), "num_nonzeroes": nnz},
        "cost_vector": costs,
        "constraint_matrix_A": {
            "storage_format": "column-wise: for each column j, a sorted list of row indices i where a_ij = 1",
            "columns": cols},
        "has_base_constraints": False,
        "base_constraints": None,
        "generation_metadata": {"seed": seed, "successful_attempt": 0, "attempt_seed": seed * 1000},
    }
