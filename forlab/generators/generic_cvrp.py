"""Capacitated VRP. Instance: {n (customers, ids 1..n; depot 0), capacity, num_vehicles, coords[n+1],
demand[n+1], dist[n+1][n+1] (int, rounded Euclidean), objective: minimize}. Solution: {objective_value (total
distance), routes: [[customer ids]] (depot implicit at both ends)}."""

from __future__ import annotations

import random

from forlab.generators._common import dist_matrix, n_for, points


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n = n_for(size, 200, 5)
    pts = [[50, 50]] + points(rng, n)
    dem = [0] + [rng.randint(1, 30) for _ in range(n)]
    cap = 100
    k = -(-sum(dem) // cap) + 2
    return {"name": f"cvrp_s{seed}_{size}", "n": n, "capacity": cap, "num_vehicles": k, "coords": pts,
            "demand": dem, "dist": dist_matrix(pts), "objective": "minimize"}


def route_cost(d, r):
    path = [0, *r, 0]
    return sum(d[a][b] for a, b in zip(path, path[1:]))


def evaluate(inst, sol):
    routes, v = sol.get("routes", []), []
    seen = sorted(c for r in routes for c in r)
    if seen != list(range(1, inst["n"] + 1)):
        v.append("every customer must be visited exactly once")
    if len([r for r in routes if r]) > inst["num_vehicles"]:
        v.append("too many routes")
    for i, r in enumerate(routes):
        if sum(inst["demand"][c] for c in r if 0 < c <= inst["n"]) > inst["capacity"]:
            v.append(f"route {i} over capacity")
    if v:
        return False, None, v
    obj = sum(route_cost(inst["dist"], r) for r in routes)
    if obj != sol.get("objective_value"):
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    """Nearest-neighbour construction with capacity."""
    d, unv, routes = inst["dist"], set(range(1, inst["n"] + 1)), []
    while unv:
        r, load, cur = [], 0, 0
        while True:
            cand = [c for c in unv if load + inst["demand"][c] <= inst["capacity"]]
            if not cand:
                break
            c = min(cand, key=lambda c: d[cur][c])
            r.append(c)
            load += inst["demand"][c]
            unv.discard(c)
            cur = c
        routes.append(r)
    return {"objective_value": sum(route_cost(d, r) for r in routes), "routes": routes}
