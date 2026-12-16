"""VRP with time windows (Solomon-like). Instance: CVRP fields + ready[n+1], due[n+1], service[n+1]; travel time =
dist. Waiting allowed; arrival after due is infeasible; return to depot by due[0]. Solution as CVRP."""

from __future__ import annotations

import random

from forlab.generators._common import dist_matrix, n_for, points


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n = n_for(size, 100, 5)
    pts = [[50, 50]] + points(rng, n)
    d = dist_matrix(pts)
    horizon = 1000
    ready, due, svc = [0], [horizon], [0]
    for c in range(1, n + 1):
        lo = d[0][c]
        hi = horizon - d[c][0] - 10
        a = rng.randint(lo, max(lo, hi - 60))
        ready.append(a)
        due.append(min(hi, a + rng.randint(30, 200)))
        svc.append(10)
    dem = [0] + [rng.randint(1, 30) for _ in range(n)]
    return {"name": f"vrptw_s{seed}_{size}", "n": n, "capacity": 200, "num_vehicles": n, "coords": pts,
            "demand": dem, "dist": d, "ready": ready, "due": due, "service": svc, "objective": "minimize"}


def _times_ok(inst, r):
    d, t, cur = inst["dist"], 0, 0
    for c in r:
        t = max(t + inst["service"][cur] + d[cur][c] if cur else d[0][c], inst["ready"][c])
        if t > inst["due"][c]:
            return False
        cur = c
    return t + inst["service"][cur] + d[cur][0] <= inst["due"][0]


def evaluate(inst, sol):
    from forlab.generators.generic_cvrp import evaluate as cvrp_eval

    ok, obj, v = cvrp_eval(inst, sol)
    for i, r in enumerate(sol.get("routes", [])):
        if r and not _times_ok(inst, r):
            v.append(f"route {i} violates time windows")
    return not v, obj, v


def baseline(inst):
    from forlab.generators.generic_cvrp import route_cost

    unv = sorted(range(1, inst["n"] + 1), key=lambda c: inst["due"][c])
    routes = []
    for c in unv:  # cheapest feasible insertion
        best = None
        for ri, r in enumerate(routes):
            if sum(inst["demand"][x] for x in r) + inst["demand"][c] > inst["capacity"]:
                continue
            for pos in range(len(r) + 1):
                nr = r[:pos] + [c] + r[pos:]
                if _times_ok(inst, nr):
                    delta = route_cost(inst["dist"], nr) - route_cost(inst["dist"], r)
                    if best is None or delta < best[0]:
                        best = (delta, ri, nr)
        if best:
            routes[best[1]] = best[2]
        else:
            routes.append([c])
    return {"objective_value": sum(route_cost(inst["dist"], r) for r in routes), "routes": routes}
