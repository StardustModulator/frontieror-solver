"""Capacitated VRP. Instance: {n (customers, ids 1..n; depot 0), capacity, num_vehicles, coords[n+1],
demand[n+1], dist[n+1][n+1] (int, rounded Euclidean), objective: minimize}. Solution: {objective_value (total
distance), routes: [[customer ids]] (depot implicit at both ends)}."""

from __future__ import annotations

import random

from forlab.generators._common import dist_matrix, n_for, points

_DEMAND_RANGES = {"light": (4, 8), "moderate": (12, 20), "heavy": (35, 49)}
DEV_AXES = {"load": tuple(_DEMAND_RANGES)}


def dev_features(data):
    mean_load = sum(data["demand"][1:]) / (data["n"] * data["capacity"])
    return {"load": "light" if mean_load < 0.1 else "heavy" if mean_load >= 0.3 else "moderate"}


def generate(seed: int, size: str = "medium", *, development=None) -> dict:
    rng = random.Random(seed)
    n = n_for(size, 200, 5)
    pts = [[50, 50]] + points(rng, n)
    load = (development or {}).get("load")
    bounds = _DEMAND_RANGES[load] if load is not None else (1, 30)
    dem = [0] + [rng.randint(*bounds) for _ in range(n)]
    cap = 100
    k = -(-sum(dem) // cap) + 2
    if load is not None:
        # Aggregate demand alone can underestimate fleet size for indivisible loads.
        per_route = cap // max(dem)
        k = max(k, -(-n // per_route))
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


def oversized(inst):
    """Customers no vehicle can carry; `baseline` would never return on such an instance."""
    return [c for c in range(1, inst["n"] + 1) if inst["demand"][c] > inst["capacity"]]


def savings_routes(inst):
    """Symmetric Clarke-Wright. Merges that save nothing are only made while the fleet limit is exceeded."""
    d, dem, n = inst["dist"], inst["demand"], inst["n"]
    route, count = {c: [c] for c in range(1, n + 1)}, n  # customer -> its (shared) route
    pairs = sorted((d[i][j] - d[0][i] - d[0][j], i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1))
    for neg_saving, i, j in pairs:
        if neg_saving >= 0 and count <= inst["num_vehicles"]:
            break
        a, b = route[i], route[j]
        if a is b or i not in (a[0], a[-1]) or j not in (b[0], b[-1]) or sum(dem[c] for c in a + b) > inst["capacity"]:
            continue
        merged = (a if a[-1] == i else a[::-1]) + (b if b[0] == j else b[::-1])  # i ends a, j starts b
        route.update(dict.fromkeys(merged, merged))
        count -= 1
    return [r for c, r in route.items() if r[0] == c]


def two_opt(d, r):
    """Reverse segments (depot edges included) until none shortens the route. Needs symmetric distances."""
    p, better = [0, *r, 0], True
    while better:
        better = False
        for i in range(len(p) - 3):
            for j in range(i + 2, len(p) - 1):
                if d[p[i]][p[j]] + d[p[i + 1]][p[j + 1]] < d[p[i]][p[i + 1]] + d[p[j]][p[j + 1]] - 1e-9:
                    p[i + 1 : j + 1] = p[i + 1 : j + 1][::-1]
                    better = True
    return p[1:-1]


def improved(inst):
    """Best feasible of 2-opted savings and 2-opted baseline, so never worse than a feasible baseline. None if neither
    is feasible; only an oversized demand makes that a proof of infeasibility."""
    d, found = inst["dist"], []
    if any(d[i][j] != d[j][i] for i in range(len(d)) for j in range(i)):
        raise ValueError("distances must be symmetric")
    if oversized(inst):
        return None
    for start in (savings_routes(inst), baseline(inst)["routes"]):
        routes = [two_opt(d, r) for r in start]
        sol = {"objective_value": sum(route_cost(d, r) for r in routes), "routes": routes}
        if evaluate(inst, sol)[0]:
            found.append(sol)
    return min(found, key=lambda s: s["objective_value"], default=None)
