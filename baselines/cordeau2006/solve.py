"""Dial-a-Ride Problem (Cordeau 2006) baseline solver.

Pipeline:
  1. parse instance, build exact (float) Euclidean matrix exactly as the checker does;
  2. greedy cheapest-insertion construction with an exact schedule check (difference constraints /
     Bellman-Ford) -> written immediately as a safe fallback;
  3. OR-Tools routing (pickup & delivery, time windows, capacity, route duration, ride-time side
     constraints, integer data scaled conservatively so integer-feasible => float-feasible) with
     guided local search, warm-started from the greedy solution; every improving solution is
     re-scheduled exactly in floats, verified by an internal copy of the checker logic and written
     atomically.
"""
import time

T0 = time.time()

import argparse
import json
import math
import os
import random
import sys

SEED = 12345
SCALE = 1000  # integer scaling for OR-Tools


# ----------------------------------------------------------------------------------------------
# instance / exact evaluation
# ----------------------------------------------------------------------------------------------
class Inst:
    def __init__(self, data):
        self.data = data
        self.n = int(data["num_users"])
        self.K = int(data["num_vehicles"])
        self.Q = data["vehicle_capacity"]
        self.L = data["maximum_ride_time"]
        self.T = data["maximum_route_duration"]
        self.N = int(data.get("num_nodes", 2 * self.n + 2))
        n = self.n
        self.N = max(self.N, 2 * n + 2)
        by = {nd["node_id"]: nd for nd in data["nodes"]}
        self.x = [0.0] * self.N
        self.y = [0.0] * self.N
        self.e = [0.0] * self.N
        self.l = [0.0] * self.N
        self.s = [0.0] * self.N
        self.q = [0] * self.N
        for i in range(self.N):
            nd = by[i]
            self.x[i] = nd["x"]
            self.y[i] = nd["y"]
            self.e[i] = nd["earliest_time"]
            self.l[i] = nd["latest_time"]
            self.s[i] = nd["service_duration"]
            self.q[i] = nd["load"]
        self.o = 0
        self.dd = 2 * n + 1
        N = self.N
        self.t = [[math.sqrt((self.x[i] - self.x[j]) ** 2 + (self.y[i] - self.y[j]) ** 2) if i != j else 0.0
                   for j in range(N)] for i in range(N)]


def route_cost(I, r):
    c = 0.0
    for a in range(len(r) - 1):
        if r[a] != r[a + 1]:
            c += I.t[r[a]][r[a + 1]]
    return c


def schedule(I, r):
    """Exact feasibility of a route (list of nodes incl. both depots): returns list of service
    start times B (same length as r) or None. Solves the difference-constraint system with
    Bellman-Ford; the returned schedule is the latest feasible one."""
    m = len(r)
    n = I.n
    # capacity
    load = 0
    for v in r:
        load += I.q[v]
        if load < max(0, I.q[v]) - 1e-9 or load > min(I.Q, I.Q + I.q[v]) + 1e-9:
            return None
    # quick forward earliest-time check (necessary)
    B = I.e[r[0]]
    for k in range(1, m):
        B = max(I.e[r[k]], B + I.s[r[k - 1]] + I.t[r[k - 1]][r[k]])
        if B > I.l[r[k]] + 1e-9:
            return None
    pos = {}
    for k, v in enumerate(r):
        pos[v] = k
    # edges u->v weight w meaning x_v - x_u <= w ; z = m
    z = m
    edges = []
    for k in range(m - 1, 0, -1):
        edges.append((k, k - 1, -(I.s[r[k - 1]] + I.t[r[k - 1]][r[k]])))
    for k, v in enumerate(r):
        if 1 <= v <= n:
            dk = pos.get(v + n)
            if dk is None or dk < k:
                return None
            edges.append((k, dk, I.L + I.s[v]))
    edges.append((0, m - 1, I.T))
    for k, v in enumerate(r):
        edges.append((k, z, -I.e[v]))
    dist = [I.l[v] for v in r] + [0.0]
    for it in range(m + 3):
        changed = False
        for (u, v, w) in edges:
            nv = dist[u] + w
            if nv < dist[v] - 1e-12:
                dist[v] = nv
                changed = True
        # z -> k edges
        dz = dist[z]
        for k in range(m):
            nv = dz + I.l[r[k]]
            if nv < dist[k] - 1e-12:
                dist[k] = nv
                changed = True
        if not changed:
            break
    else:
        return None
    if changed:
        return None
    base = dist[z]
    Bs = [d - base for d in dist[:m]]
    return Bs


def check_solution(I, routes):
    """routes: list of K node lists. Returns (ok, sol_dict)."""
    n = I.n
    seen = [0] * I.N
    st = {}
    rt = {}
    obj = 0.0
    out_routes = {}
    for k in range(I.K):
        r = routes[k] if k < len(routes) else [I.o, I.dd]
        if len(r) < 2 or r[0] != I.o or r[-1] != I.dd:
            return False, None
        B = schedule(I, r)
        if B is None:
            return False, None
        for idx, v in enumerate(r[1:-1]):
            seen[v] += 1
        st[f"depot_start_{k}"] = B[0]
        st[f"depot_end_{k}"] = B[-1]
        for idx in range(1, len(r) - 1):
            st[str(r[idx])] = B[idx]
        obj += route_cost(I, r)
        out_routes[str(k)] = list(r)
    for v in range(1, 2 * n + 1):
        if seen[v] != 1:
            return False, None
    tol = 1e-6
    for i in range(1, n + 1):
        Bp, Bd = st[str(i)], st[str(n + i)]
        ride = Bd - (Bp + I.s[i])
        if ride > I.L + tol or ride < I.t[i][n + i] - tol:
            return False, None
        if Bp < I.e[i] - tol or Bp > I.l[i] + tol or Bd < I.e[n + i] - tol or Bd > I.l[n + i] + tol:
            return False, None
        rt[str(i)] = ride
    # recompute obj exactly as the checker
    true_obj = 0.0
    for k in range(I.K):
        r = out_routes[str(k)]
        for a in range(len(r) - 1):
            if r[a] != r[a + 1]:
                true_obj += I.t[r[a]][r[a + 1]]
    sol = {"objective_value": true_obj, "routes": out_routes, "service_times": st, "ride_times": rt}
    return True, sol


# ----------------------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------------------
class Writer:
    def __init__(self, path):
        self.path = path
        self.best = math.inf
        self.best_routes = None

    def offer(self, I, routes):
        ok, sol = check_solution(I, routes)
        if not ok:
            return False
        if sol["objective_value"] < self.best - 1e-9:
            self.best = sol["objective_value"]
            self.best_routes = [list(r) for r in routes]
            d = os.path.dirname(os.path.abspath(self.path)) or "."
            tmp = os.path.join(d, ".tmp_solution_%d.json" % os.getpid())
            with open(tmp, "w") as f:
                json.dump(sol, f)
            os.replace(tmp, self.path)
            return True
        return False


# ----------------------------------------------------------------------------------------------
# greedy construction
# ----------------------------------------------------------------------------------------------
def insert_request(I, routes, i, rng=None, noise=0.0):
    """Cheapest feasible insertion of user i (pickup i, dropoff n+i). Modifies routes. Returns bool."""
    n = I.n
    p, d = i, n + i
    t = I.t
    cands = []
    for k, r in enumerate(routes):
        m = len(r)
        for a in range(1, m):  # insert p before r[a]
            dp = t[r[a - 1]][p] + t[p][r[a]] - t[r[a - 1]][r[a]]
            for b in range(a, m):  # insert d before r[b] (after p)
                if b == a:
                    dc = dp - t[p][r[a]] + t[p][d] + t[d][r[a]]
                else:
                    dc = dp + t[r[b - 1]][d] + t[d][r[b]] - t[r[b - 1]][r[b]]
                if noise and rng is not None:
                    dc *= 1.0 + noise * rng.random()
                cands.append((dc, k, a, b))
    cands.sort()
    for dc, k, a, b in cands:
        r = routes[k]
        nr = r[:a] + [p] + r[a:b] + [d] + r[b:]
        if schedule(I, nr) is not None:
            routes[k] = nr
            return True
    return False


def greedy(I, order, rng=None, noise=0.0):
    routes = [[I.o, I.dd] for _ in range(I.K)]
    for i in order:
        if not insert_request(I, routes, i, rng, noise):
            return None
    return routes


def construct(I, deadline, writer):
    n = I.n
    rng = random.Random(SEED)
    users = list(range(1, n + 1))

    def key_time(i):
        return min(I.l[i], I.l[n + i] - I.s[i] - I.t[i][n + i])

    orders = [sorted(users, key=key_time), sorted(users, key=lambda i: I.e[i])]
    best = None
    tries = 0
    while time.time() < deadline:
        if tries < len(orders):
            order = orders[tries]
            noise = 0.0
        else:
            order = sorted(users, key=lambda i: key_time(i) + rng.uniform(-30, 30))
            noise = 0.3
        tries += 1
        r = greedy(I, order, rng, noise)
        if r is not None:
            writer.offer(I, r)
            if best is None or sum(route_cost(I, x) for x in r) < sum(route_cost(I, x) for x in best):
                best = r
            if tries >= 3:
                break
        if tries > 200:
            break
    return best


# ----------------------------------------------------------------------------------------------
# OR-Tools routing
# ----------------------------------------------------------------------------------------------
def ortools_solve(I, deadline, writer, init_routes):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n, K, N = I.n, I.K, I.N
    S = SCALE
    o, dd = I.o, I.dd
    nodes = list(range(N))
    manager = pywrapcp.RoutingIndexManager(N, K, [o] * K, [dd] * K)
    routing = pywrapcp.RoutingModel(manager)
    tt = [[0] * N for _ in range(N)]
    cc = [[0] * N for _ in range(N)]
    for i in nodes:
        for j in nodes:
            if i != j:
                tt[i][j] = int(math.ceil(S * I.s[i] + S * I.t[i][j] - 1e-9))
                cc[i][j] = int(round(S * I.t[i][j]))
    # forbid impossible arcs by large cost? keep simple: rely on dimensions.

    def time_cb(a, b):
        return tt[manager.IndexToNode(a)][manager.IndexToNode(b)]

    def cost_cb(a, b):
        return cc[manager.IndexToNode(a)][manager.IndexToNode(b)]

    tcb = routing.RegisterTransitCallback(time_cb)
    ccb = routing.RegisterTransitCallback(cost_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(ccb)
    horizon = int(math.floor(S * max(I.l))) + 10
    routing.AddDimension(tcb, horizon, horizon, False, "Time")
    td = routing.GetDimensionOrDie("Time")

    def dem_cb(a):
        return I.q[manager.IndexToNode(a)]

    dcb = routing.RegisterUnaryTransitCallback(dem_cb)
    routing.AddDimensionWithVehicleCapacity(dcb, 0, [int(I.Q)] * K, True, "Load")

    def rng_of(v):
        lo = int(math.ceil(S * I.e[v] - 1e-9))
        hi = int(math.floor(S * I.l[v] + 1e-9))
        return lo, max(lo, hi)

    for v in range(1, 2 * n + 1):
        idx = manager.NodeToIndex(v)
        lo, hi = rng_of(v)
        td.CumulVar(idx).SetRange(lo, hi)
    for k in range(K):
        lo, hi = rng_of(o)
        td.CumulVar(routing.Start(k)).SetRange(lo, hi)
        lo, hi = rng_of(dd)
        td.CumulVar(routing.End(k)).SetRange(lo, hi)
        td.SetSpanUpperBoundForVehicle(int(math.floor(S * I.T + 1e-9)), k)
    solver = routing.solver()
    for i in range(1, n + 1):
        pi = manager.NodeToIndex(i)
        di = manager.NodeToIndex(n + i)
        routing.AddPickupAndDelivery(pi, di)
        solver.Add(routing.VehicleVar(pi) == routing.VehicleVar(di))
        solver.Add(td.CumulVar(pi) <= td.CumulVar(di))
        solver.Add(td.CumulVar(di) - td.CumulVar(pi) <= int(math.floor(S * (I.L + I.s[i]) + 1e-9)))
    for k in range(K):
        routing.AddVariableMinimizedByFinalizer(td.CumulVar(routing.End(k)))
        routing.AddVariableMaximizedByFinalizer(td.CumulVar(routing.Start(k)))

    best = {"c": math.inf}

    def extract():
        rs = []
        for k in range(K):
            idx = routing.Start(k)
            r = []
            while True:
                r.append(manager.IndexToNode(idx))
                if routing.IsEnd(idx):
                    break
                idx = routing.NextVar(idx).Value()
            rs.append(r)
        return rs

    last_write = [0.0]

    def cb():
        try:
            c = routing.CostVar().Value()
            if c < best["c"]:
                best["c"] = c
                rs = extract()
                best["routes"] = rs
                writer.offer(I, rs)
        except Exception:
            pass

    routing.AddAtSolutionCallback(cb)
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    remaining = deadline - time.time()
    if remaining < 1.0:
        return
    params.time_limit.FromMilliseconds(int(remaining * 1000))
    sol = None
    if init_routes is not None:
        try:
            inner = [list(r[1:-1]) for r in init_routes]
            routing.CloseModelWithParameters(params)
            assign = routing.ReadAssignmentFromRoutes(inner, True)
            if assign is not None:
                sol = routing.SolveFromAssignmentWithParameters(assign, params)
        except Exception:
            sol = None
    if sol is None and time.time() < deadline - 1.0:
        remaining = deadline - time.time()
        params.time_limit.FromMilliseconds(int(remaining * 1000))
        sol = routing.SolveWithParameters(params)
    if sol is not None:
        rs = []
        for k in range(K):
            idx = routing.Start(k)
            r = []
            while True:
                r.append(manager.IndexToNode(idx))
                if routing.IsEnd(idx):
                    break
                idx = sol.Value(routing.NextVar(idx))
            rs.append(r)
        writer.offer(I, rs)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="cordeau2006")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    tl = float(args.time_limit)
    deadline = T0 + tl - max(3.0, 0.07 * tl)
    random.seed(SEED)
    with open(args.instance) as f:
        data = json.load(f)
    I = Inst(data)
    writer = Writer(args.output)
    init = None
    try:
        init = construct(I, min(deadline, T0 + 0.3 * tl), writer)
    except Exception as ex:  # noqa
        print("construct failed:", repr(ex), file=sys.stderr)
    try:
        ortools_solve(I, deadline, writer, init)
    except Exception as ex:  # noqa
        print("ortools failed:", repr(ex), file=sys.stderr)
    if writer.best_routes is None:
        # last resort: keep trying randomized greedy until the deadline
        try:
            construct(I, deadline, writer)
        except Exception as ex:  # noqa
            print("construct2 failed:", repr(ex), file=sys.stderr)
    print("best objective:", writer.best, "elapsed", round(time.time() - T0, 2))


if __name__ == "__main__":
    main()
