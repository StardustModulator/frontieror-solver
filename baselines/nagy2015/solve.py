"""VRP with Divisible Deliveries and Pickups (Nagy et al. 2015) baseline solver.

Model: each customer i is split into a linehaul node i (delivery q_i) and a co-located backhaul node n+i
(pickup p_i), as in the checker (VRPMDP). A route is a sequence of such nodes; the vehicle leaves the depot with
all deliveries of the route, so the load after k stops is Dtot + g[k] where g[k] = pickups - deliveries done so
far. Route feasible <=> Dtot + max_k g[k] <= C. With prefix/suffix maxima of g every insertion is an O(1) check.

Search: Slack Induction by String Removals (Christiaens & Vanden Berghe 2020): adjacent string removal ruin,
greedy insertion with blinks recreate, simulated annealing acceptance, time-based cooling. The initial solution
is a greedy insertion; it is written immediately and the best solution is rewritten atomically on improvement.
The checker's arc (n+i -> i) prohibition is handled by swapping such adjacent twins on output (same cost, load
never worse).
"""
import time

T0 = time.time()

import argparse
import json
import math
import os
import random
import sys

SEED = 20240611
CBAR = 10.0  # average number of removed nodes
LMAX = 10.0  # max string length
BLINK = 0.01
KNN = 40
TSTART = 0.30  # x average depot distance
TEND = 0.005


class Inst:
    def __init__(self, data):
        self.n = n = int(data["num_customers"])
        self.C = data["vehicle_capacity"]
        cm = {c["id"]: c for c in data["customers"]}
        dm = data["distance_matrix"]
        self.q = [0] * (2 * n + 1)  # demand magnitude
        self.is_del = [False] * (2 * n + 1)
        for i in range(1, n + 1):
            self.q[i] = cm[i]["delivery_demand"]
            self.q[n + i] = cm[i]["pickup_demand"]
            self.is_del[i] = True
        loc = [0] + list(range(1, n + 1)) + list(range(1, n + 1))
        self.loc = loc
        N = 2 * n + 1
        self.d = [[dm[loc[a]][loc[b]] for b in range(N)] for a in range(N)]
        # neighbour lists (by distance, ties by id), excluding self and depot
        self.nb = [None] * N
        for a in range(1, N):
            row = self.d[a]
            self.nb[a] = sorted((b for b in range(1, N) if b != a), key=lambda b: (row[b], b))


class Route:
    __slots__ = ("nodes", "D", "g", "pre", "suf", "cost")

    def __init__(self, I, nodes):
        self.nodes = nodes
        self.update(I)

    def update(self, I):
        nodes = self.nodes
        q, isd, d = I.q, I.is_del, I.d
        D = 0
        g = [0]
        cur = 0
        cost = 0
        prev = 0
        for v in nodes:
            if isd[v]:
                D += q[v]
                cur -= q[v]
            else:
                cur += q[v]
            g.append(cur)
            cost += d[prev][v]
            prev = v
        cost += d[prev][0]
        m = len(g)
        pre = g[:]
        for k in range(1, m):
            if pre[k - 1] > pre[k]:
                pre[k] = pre[k - 1]
        suf = g[:]
        for k in range(m - 2, -1, -1):
            if suf[k + 1] > suf[k]:
                suf[k] = suf[k + 1]
        self.D = D
        self.g = g
        self.pre = pre
        self.suf = suf
        self.cost = cost

    def feasible(self, C):
        return self.D + self.pre[-1] <= C


def total_cost(routes):
    return sum(r.cost for r in routes)


def best_insertion(I, routes, v, rng, blink, cand=None):
    """Return (delta, route_index, position) of the cheapest feasible insertion of v; route_index -1 = new route.
    cand: optional iterable of route indices to scan (default all)."""
    C = I.C
    dv = I.d[v]
    q = I.q[v]
    best = dv[0] + dv[0]
    bi, bp = -1, 0
    isd = I.is_del[v]
    rnd = rng.random
    if cand is None:
        cand = range(len(routes))
    for ri in cand:
        r = routes[ri]
        nodes = r.nodes
        m = len(nodes)
        if isd:
            lim = C - r.D - q
            pre = r.pre
            if pre[0] > lim:
                continue
            prev = 0
            for p in range(m + 1):
                if pre[p] > lim:
                    break
                nxt = nodes[p] if p < m else 0
                dl = dv[prev] + dv[nxt] - I.d[prev][nxt]
                if dl < best and (blink <= 0 or rnd() >= blink):
                    best, bi, bp = dl, ri, p
                prev = nxt
        else:
            lim = C - r.D - q
            suf = r.suf
            if suf[m] > lim:
                continue
            prev = 0
            for p in range(m + 1):
                nxt = nodes[p] if p < m else 0
                if suf[p] <= lim:
                    dl = dv[prev] + dv[nxt] - I.d[prev][nxt]
                    if dl < best and (blink <= 0 or rnd() >= blink):
                        best, bi, bp = dl, ri, p
                prev = nxt
    return best, bi, bp


def recreate(I, routes, removed, rng, blink=0.01, owned=None, knn=40):
    mode = rng.random()
    if mode < 0.4:
        rng.shuffle(removed)
    elif mode < 0.7:
        removed.sort(key=lambda v: -I.q[v])
    elif mode < 0.9:
        removed.sort(key=lambda v: -I.d[0][v])
    else:
        removed.sort(key=lambda v: I.d[0][v])
    if owned is None:
        owned = set(id(r) for r in routes)
    where = {}
    for ri, r in enumerate(routes):
        for v in r.nodes:
            where[v] = ri
    use_knn = knn and len(routes) > 12
    for v in removed:
        cand = None
        if use_knn:
            cs = set()
            for u in I.nb[v][:knn]:
                ri = where.get(u)
                if ri is not None:
                    cs.add(ri)
            cand = sorted(cs)
        dl, ri, p = best_insertion(I, routes, v, rng, blink, cand)
        if ri < 0:
            routes.append(Route(I, [v]))
            owned.add(id(routes[-1]))
            where[v] = len(routes) - 1
        else:
            r = routes[ri]
            if id(r) not in owned:
                r = _clone(r)
                routes[ri] = r
                owned.add(id(r))
            r.nodes.insert(p, v)
            r.update(I)
            where[v] = ri


def ruin(I, routes, rng, cbar, lmax):
    """SISR string removal. Mutates routes (copies the touched ones). Returns removed nodes."""
    where = {}
    for ri, r in enumerate(routes):
        for k, v in enumerate(r.nodes):
            where[v] = ri
    nroutes = len(routes)
    avg_card = 2.0 * I.n / max(1, nroutes)
    ls_max = min(lmax, avg_card)
    ks_max = 4.0 * cbar / (1.0 + ls_max) - 1.0
    ks = int(rng.uniform(1.0, ks_max + 1.0))
    N = 2 * I.n
    seed = rng.randint(1, N)
    removed = []
    ruined = set()
    owned = set()
    for c in [seed] + I.nb[seed]:
        if len(ruined) >= ks:
            break
        ri = where.get(c)
        if ri is None or ri in ruined:
            continue
        r = routes[ri]
        nodes = r.nodes
        m = len(nodes)
        lmax_t = min(m, ls_max)
        l = int(rng.uniform(1.0, lmax_t + 1.0))
        l = max(1, min(l, m))
        pos = nodes.index(c)
        # string of length l containing pos
        lo = max(0, pos - l + 1)
        hi = min(pos, m - l)
        st = rng.randint(lo, hi) if hi >= lo else max(0, min(pos, m - l))
        if rng.random() < 0.5 or m - l < 1:
            out = nodes[st:st + l]
            keep = nodes[:st] + nodes[st + l:]
        else:  # split string: keep a random substring of size mm inside a longer window
            mm = 1
            while rng.random() > 0.5 and mm < m - l:
                mm += 1
            L2 = l + mm
            lo2 = max(0, pos - L2 + 1)
            hi2 = min(pos, m - L2)
            st2 = rng.randint(lo2, hi2) if hi2 >= lo2 else max(0, min(pos, m - L2))
            window = nodes[st2:st2 + L2]
            kst = rng.randint(0, l)
            kept_mid = window[kst:kst + mm]
            out = window[:kst] + window[kst + mm:]
            keep = nodes[:st2] + kept_mid + nodes[st2 + L2:]
        removed.extend(out)
        for v in out:
            where.pop(v, None)
        nr = Route(I, keep)
        routes[ri] = nr
        owned.add(id(nr))
        ruined.add(ri)
    # drop empty routes
    routes[:] = [r for r in routes if r.nodes]
    return removed, owned


def fix_twins(I, nodes):
    """Swap adjacent (n+i, i) pairs into (i, n+i): same cost, load never larger; checker forbids arc n+i -> i."""
    n = I.n
    nodes = list(nodes)
    changed = True
    while changed:
        changed = False
        for k in range(len(nodes) - 1):
            a, b = nodes[k], nodes[k + 1]
            if a > n and b == a - n:
                nodes[k], nodes[k + 1] = b, a
                changed = True
    return nodes


def verify(I, routes_nodes):
    """Mirror of the checker. Returns objective or None."""
    n, C, d, q = I.n, I.C, I.d, I.q
    seen = [0] * (2 * n + 1)
    arcs = set()
    obj = 0
    for nodes in routes_nodes:
        if not nodes:
            return None
        full = [0] + nodes + [0]
        D = sum(q[v] for v in nodes if v <= n)
        load_d, load_p = D, 0
        for k in range(len(full) - 1):
            a = full[k]
            if 1 <= a <= n:
                load_d -= q[a]
            elif a > n:
                load_p += q[a]
            if load_d + load_p > C or load_d < 0:
                return None
            b = full[k + 1]
            if a == b:
                return None
            if a > n and b == a - n:
                return None
            if (a, b) in arcs:
                return None
            arcs.add((a, b))
            obj += d[a][b]
        for v in nodes:
            if v < 1 or v > 2 * n:
                return None
            seen[v] += 1
    if any(seen[v] != 1 for v in range(1, 2 * n + 1)):
        return None
    return obj


class Writer:
    def __init__(self, I, path):
        self.I = I
        self.path = path
        self.best = math.inf

    def offer(self, routes):
        I = self.I
        n = I.n
        rn = [fix_twins(I, r.nodes) for r in routes if r.nodes]
        obj = verify(I, rn)
        if obj is None or obj >= self.best:
            return False
        self.best = obj
        out_routes, detailed = [], []
        for nodes in rn:
            out_routes.append([0] + nodes + [0])
            det = [{"node": 0, "type": "depot"}]
            for v in nodes:
                if v <= n:
                    det.append({"node": v, "type": "linehaul", "original_customer": v, "delivery_demand": I.q[v]})
                else:
                    det.append({"node": v, "type": "backhaul", "original_customer": v - n, "pickup_demand": I.q[v]})
            det.append({"node": 0, "type": "depot"})
            detailed.append(det)
        sol = {"objective_value": float(obj), "routes": out_routes, "routes_detailed": detailed,
               "num_routes": len(out_routes)}
        dname = os.path.dirname(os.path.abspath(self.path)) or "."
        tmp = os.path.join(dname, ".tmp_solution_%d.json" % os.getpid())
        with open(tmp, "w") as f:
            json.dump(sol, f)
        os.replace(tmp, self.path)
        return True


def trivial(I):
    """Always feasible: one route per node (if any single demand fits)."""
    return [Route(I, [v]) for v in range(1, 2 * I.n + 1)]


def construct(I, rng):
    routes = []
    order = list(range(1, 2 * I.n + 1))
    order.sort(key=lambda v: -I.d[0][v])
    for v in order:
        dl, ri, p = best_insertion(I, routes, v, rng, 0.0)
        if ri < 0:
            routes.append(Route(I, [v]))
        else:
            routes[ri].nodes.insert(p, v)
            routes[ri].update(I)
    return routes


def sisr(I, routes, deadline, writer, rng):
    cur = routes
    cur_cost = total_cost(cur)
    best_cost = cur_cost
    best = [Route(I, list(r.nodes)) for r in cur]
    avg = sum(I.d[0][v] for v in range(1, 2 * I.n + 1)) / max(1, 2 * I.n)
    Ts, Tf = TSTART * avg, TEND * avg
    start = time.time()
    span = max(1e-3, deadline - start)
    it = 0
    last_write = 0.0
    T = Ts
    while True:
        if (it & 7) == 0:
            now = time.time()
            if now >= deadline:
                break
            frac = (now - start) / span
            T = Ts * (Tf / Ts) ** frac
        it += 1
        new = list(cur)  # shallow; ruin replaces touched routes with fresh objects
        removed, owned = ruin(I, new, rng, CBAR, LMAX)
        recreate(I, new, removed, rng, BLINK, owned, KNN)
        new = [r for r in new if r.nodes]
        nc = total_cost(new)
        if nc < cur_cost - T * math.log(rng.random()):
            cur, cur_cost = new, nc
            if nc < best_cost:
                best_cost = nc
                best = [_clone(r) for r in new]
                now = time.time()
                if now - last_write > 1.0:
                    writer.offer(best)
                    last_write = now
    writer.offer(best)
    return best, it


def _clone(r):
    c = Route.__new__(Route)
    c.nodes = list(r.nodes)
    c.D, c.g, c.pre, c.suf, c.cost = r.D, r.g, r.pre, r.suf, r.cost
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="nagy2015")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    tl = float(args.time_limit)
    deadline = T0 + tl - max(3.0, 0.07 * tl)
    rng = random.Random(SEED)
    with open(args.instance) as f:
        data = json.load(f)
    I = Inst(data)
    writer = Writer(I, args.output)
    writer.offer(trivial(I))
    routes = None
    try:
        routes = construct(I, rng)
        writer.offer(routes)
    except Exception as ex:  # noqa
        print("construct failed:", repr(ex), file=sys.stderr)
    try:
        if routes is not None:
            best, it = sisr(I, routes, deadline, writer, rng)
            print("iterations", it, file=sys.stderr)
    except Exception as ex:  # noqa
        import traceback
        traceback.print_exc()
        print("sisr failed:", repr(ex), file=sys.stderr)
    print("best objective:", writer.best, "elapsed", round(time.time() - T0, 2))


if __name__ == "__main__":
    main()
