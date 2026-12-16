"""Fallback for hoffman1993 (set partitioning has no trivially feasible solution): CP-SAT exact-cover model
minimising cost, stopped at a fraction of the time budget; writes the first/best feasible partition."""

import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402

from ortools.sat.python import cp_model  # noqa: E402

p = argparse.ArgumentParser()
for n in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(n, required=True)
a = p.parse_args()
limit = float(a.time_limit)
with open(a.instance) as f:
    inst = json.load(f)
cols = inst["constraint_matrix_A"]["columns"]
cost = inst["cost_vector"]
rows = inst["dimensions"]["num_rows"]
m = cp_model.CpModel()
x = [m.NewBoolVar(f"x{j}") for j in range(len(cols))]
cover = [[] for _ in range(rows)]
for j, c in enumerate(cols):
    for i in c:
        cover[i].append(x[j])
for i in range(rows):
    m.AddExactlyOne(cover[i])
bc = inst.get("base_constraints") if inst.get("has_base_constraints") else None
if bc:
    for b, row in enumerate(bc["D_matrix"]["rows"]):
        expr = sum(int(round(v * 1000)) * x[j] for j, v in enumerate(row) if v)
        m.Add(expr >= int(bc["lower_bounds_d1"][b] * 1000 - 1e-6 + 0.999))
        m.Add(expr <= int(bc["upper_bounds_d2"][b] * 1000))
m.Minimize(sum(int(cost[j]) * x[j] for j in range(len(cols))))
s = cp_model.CpSolver()
s.parameters.num_workers = 2
s.parameters.random_seed = 1
s.parameters.max_time_in_seconds = max(1.0, 0.5 * limit - (time.time() - T0))
st = s.Solve(m)
sel = [j for j in range(len(cols)) if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) and s.Value(x[j])]
sol = {"objective_value": float(sum(cost[j] for j in sel)), "selected_rotations": sel,
       "variable_values": {str(j): (1.0 if j in set(sel) else 0.0) for j in range(len(cols))}}
with open(a.output, "w") as f:
    json.dump(sol, f)
