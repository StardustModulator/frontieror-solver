"""Trivial always-feasible fallback for fischetti1998 (Orienteering Problem).

Returns the triangle depot -> a -> b -> depot with the largest prize among triangles whose travel time fits t0
(the checker needs the depot to have degree 2, so a depot-only tour is rejected). Standalone, numpy only.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="fischetti1998")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60)
    a = ap.parse_args()
    with open(a.instance) as f:
        data = json.load(f)
    n = int(data["n"])
    depot = int(data["depot"])
    t0 = float(data["t0"])
    P = np.zeros(n + 1)
    for k, v in data["prizes"].items():
        if 1 <= int(k) <= n:
            P[int(k)] = float(v)
    D = np.full((n + 1, n + 1), 1e18)
    for k, v in data["travel_times"].items():
        i, j = (int(s) for s in k.strip().strip("()").split(","))
        D[i, j] = D[j, i] = float(v)
    others = np.array([v for v in range(1, n + 1) if v != depot])
    sub = D[np.ix_(others, others)]
    tri = D[depot, others][:, None] + sub + D[others, depot][None, :]
    np.fill_diagonal(tri, np.inf)
    val = P[others][:, None] + P[others][None, :]
    feas = tri <= t0 + 1e-9
    if feas.any():
        score = np.where(feas, val * 1e6 - tri, -np.inf)
    else:
        score = -tri
    ia, ib = np.unravel_index(int(np.argmax(score)), score.shape)
    va, vb = int(others[ia]), int(others[ib])
    tour = [depot, va, vb, depot]
    sol = {
        "objective_value": float(P[va] + P[vb]),
        "visited_nodes": [depot, va, vb],
        "edges": [[tour[i], tour[i + 1]] for i in range(3)],
        "tour": tour,
    }
    tmp = a.output + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sol, f)
    os.replace(tmp, a.output)


if __name__ == "__main__":
    main()
