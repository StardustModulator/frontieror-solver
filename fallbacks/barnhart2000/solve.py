"""Always-feasible fallback for barnhart2000: reject every commodity (objective = sum artificial_arc_cost*demand)."""

import argparse
import json

p = argparse.ArgumentParser()
for n in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(n, required=True)
a = p.parse_args()
with open(a.instance) as f:
    inst = json.load(f)
cs = inst["commodities"]["commodity_list"]
obj = sum(float(c["artificial_arc_cost"]) * float(c["demand"]) for c in cs)
sol = {"objective_value": obj,
       "commodities": [{"commodity_id": c["commodity_id"], "rejected": True, "path_arcs": []} for c in cs]}
with open(a.output, "w") as f:
    json.dump(sol, f)
