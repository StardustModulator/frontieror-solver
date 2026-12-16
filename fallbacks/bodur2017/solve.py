"""Trivial always-feasible fallback for bodur2017 (stochastic CAP).

Open every facility (constraint 15d holds whenever the instance is feasible at all), then serve each scenario with
a greedy transportation plan: facility-customer pairs in increasing unit cost, ship min(residual demand, residual
capacity). Pure Python/numpy, no solver. Objective recomputed exactly like the checker.
"""
import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="bodur2017")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()

    with open(args.instance) as f:
        d = json.load(f)
    I, J, K = int(d["num_facilities"]), int(d["num_customers"]), int(d["num_scenarios"])
    fac, scen, Q = d["facilities"], d["scenarios"], d["transportation_costs"]
    cap = [float(fac[i]["capacity"]) for i in range(I)]
    q = np.array(Q, dtype=float)[:I, :J]
    order = np.argsort(q, axis=None, kind="stable")
    pairs = [(int(o // J), int(o % J)) for o in order]

    y = {}
    for k in range(K):
        rem_d = [float(v) for v in scen[k]["demands"][:J]]
        rem_c = list(cap)
        left = sum(1 for v in rem_d if v > 0)
        yk = {}
        for i, j in pairs:
            if left == 0:
                break
            dj = rem_d[j]
            if dj <= 0 or rem_c[i] <= 0:
                continue
            a = dj if dj <= rem_c[i] else rem_c[i]
            rem_c[i] -= a
            rem_d[j] = dj - a
            if rem_d[j] <= 0:
                rem_d[j] = 0.0
                left -= 1
            yk.setdefault(str(i), {})[str(j)] = a
        y[str(k)] = yk

    x = {str(i): 1 for i in range(I)}
    opening = sum(fac[i]["opening_cost"] * 1.0 for i in range(I))
    tr = 0.0
    for k_str, sd in y.items():
        p = scen[int(k_str)]["probability"]
        for i_str, rd in sd.items():
            row = Q[int(i_str)]
            for j_str, val in rd.items():
                tr += p * row[int(j_str)] * float(val)
    sol = {"objective_value": opening + tr, "open_facilities": list(range(I)), "x": x, "y": y}
    out = os.path.abspath(args.output)
    tmp = os.path.join(os.path.dirname(out), ".fb_tmp.json")
    with open(tmp, "w") as f:
        json.dump(sol, f, separators=(",", ":"))
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
