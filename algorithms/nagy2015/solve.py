#!/usr/bin/env python3
"""VRPDDP (nagy2015) solver: SISR ruin-and-recreate + simulated annealing.

Every customer i is split into a linehaul node i (delivery) and a backhaul node n+i (pickup), co-located.
A route is feasible iff the max on-board load (remaining deliveries + collected pickups) <= C; checked in O(1)
per insertion position via segment concatenation: M(A+B) = max(M(A) + D(B), M(B) + P(A)).
"""
import time

T0 = time.time()

import argparse
import json
import math
import os
import random
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="nagy2015")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=2)
    return ap.parse_args()


class Inst:
    def __init__(self, data):
        n = int(data["num_customers"])
        self.n = n
        self.C = data["vehicle_capacity"]
        cm = {int(c["id"]): c for c in data["customers"]}
        raw = data["distance_matrix"]
        N = 2 * n + 1
        self.N = N
        loc = [0] * N
        dd = [0] * N
        pp = [0] * N
        for i in range(1, n + 1):
            loc[i] = i
            loc[n + i] = i
            dd[i] = cm[i]["delivery_demand"]
            pp[n + i] = cm[i]["pickup_demand"]
        self.loc = loc
        self.dd = dd
        self.pp = pp
        self.raw = raw
        # node distance matrix
        rows = []
        for v in range(N):
            r = raw[loc[v]]
            rows.append([r[loc[w]] for w in range(N)])
        self.D = rows
        # neighbor lists (nodes sorted by distance, excluding self and depot)
        order_loc = []
        for i in range(n + 1):
            r = raw[i]
            order_loc.append(sorted(range(1, n + 1), key=lambda j: (r[j], j)))
        nb = [None] * N
        for v in range(1, N):
            li = loc[v]
            lst = []
            for j in order_loc[li]:
                if j != v:
                    lst.append(j)
                if n + j != v:
                    lst.append(n + j)
            nb[v] = lst
        self.nb = nb


class RData:
    __slots__ = ("nodes", "D", "P", "A", "B", "E", "arcc", "cost")


def make_rdata(inst, route):
    """route: tuple of nodes (no depot)."""
    dd = inst.dd
    pp = inst.pp
    Dm = inst.D
    m = len(route)
    ext = (0,) + route + (0,)
    preD = [0] * (m + 1)
    preP = [0] * (m + 1)
    preM = [0] * (m + 1)
    for k in range(m):
        v = route[k]
        d = dd[v]
        p = pp[v]
        mv = d if d > p else p
        a = preM[k] + d
        b = mv + preP[k]
        preM[k + 1] = a if a > b else b
        preD[k + 1] = preD[k] + d
        preP[k + 1] = preP[k] + p
    sufD = [0] * (m + 1)
    sufP = [0] * (m + 1)
    sufM = [0] * (m + 1)
    for k in range(m - 1, -1, -1):
        v = route[k]
        d = dd[v]
        p = pp[v]
        mv = d if d > p else p
        # v + suffix(k+1)
        a = mv + sufD[k + 1]
        b = sufM[k + 1] + p
        sufM[k] = a if a > b else b
        sufD[k] = sufD[k + 1] + d
        sufP[k] = sufP[k + 1] + p
    rd = RData()
    rd.nodes = ext
    rd.D = preD[m]
    rd.P = preP[m]
    rd.A = [preM[k] + sufD[k] for k in range(m + 1)]
    rd.B = [preP[k] + sufD[k] for k in range(m + 1)]
    rd.E = [sufM[k] + preP[k] for k in range(m + 1)]
    arcc = [Dm[ext[k]][ext[k + 1]] for k in range(m + 1)]
    rd.arcc = arcc
    rd.cost = sum(arcc)
    return rd


def route_feasible(inst, route):
    C = inst.C
    load = sum(inst.dd[v] for v in route)
    if load > C:
        return False
    for v in route:
        load += inst.pp[v] - inst.dd[v]
        if load > C or load < 0:
            return False
    return True


def fix_route(inst, route):
    """Swap adjacent (n+i, i) to (i, n+i): same cost, not-worse load (checker forbids arc n+i -> i)."""
    n = inst.n
    r = list(route)
    changed = True
    while changed:
        changed = False
        for k in range(len(r) - 1):
            a, b = r[k], r[k + 1]
            if a > n and b == a - n:
                r[k], r[k + 1] = b, a
                changed = True
    return tuple(r)


def sol_cost(inst, routes):
    Dm = inst.D
    tot = 0
    for r in routes:
        if not r:
            continue
        ext = (0,) + tuple(r) + (0,)
        for k in range(len(ext) - 1):
            tot += Dm[ext[k]][ext[k + 1]]
    return tot


def write_solution(inst, routes, path):
    n = inst.n
    out_routes = []
    det = []
    tot = 0
    raw = inst.raw
    for r in routes:
        if not r:
            continue
        r = fix_route(inst, r)
        ext = [0] + [int(v) for v in r] + [0]
        out_routes.append(ext)
        dl = []
        for v in ext:
            if v == 0:
                dl.append({"node": 0, "role": "depot", "customer": 0, "quantity": 0})
            elif v <= n:
                dl.append({"node": v, "role": "linehaul", "customer": v, "quantity": inst.dd[v]})
            else:
                dl.append({"node": v, "role": "backhaul", "customer": v - n, "quantity": inst.pp[v]})
        det.append(dl)
        for k in range(len(ext) - 1):
            tot += raw[inst.loc[ext[k]]][inst.loc[ext[k + 1]]]
    sol = {"objective_value": float(tot), "routes": out_routes, "routes_detailed": det}
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(sol, f)
    os.replace(tmp, path)
    return tot


class Solver:
    def __init__(self, inst, seed):
        self.inst = inst
        self.rng = random.Random(seed)
        self.routes = []  # list of tuples
        self.rdata = []

    def set_routes(self, routes):
        self.routes = [tuple(r) for r in routes if r]
        self.rdata = [make_rdata(self.inst, r) for r in self.routes]

    def total(self, rdata):
        return sum(rd.cost for rd in rdata)

    # ---------------- recreate ----------------
    def insert_all(self, routes, rdata, removed, blink, K=0, G=False):
        inst = self.inst
        if K > 0:
            rof = [-1] * inst.N
            for ri, r in enumerate(routes):
                for u in r:
                    rof[u] = ri
            nbl = inst.nb
        C = inst.C
        dd = inst.dd
        pp = inst.pp
        Dm = inst.D
        rnd = self.rng.random
        tdelta = 0
        for v in removed:
            d = dd[v]
            p = pp[v]
            mdp = d if d > p else p
            dv = Dm[v]
            best = 2 * dv[0]  # new route
            bri = -1
            bk = 0
            Cd = C - d
            Cp = C - p
            Cm = C - mdp
            if K > 0:
                cand = set()
                for u in nbl[v][:K]:
                    ri = rof[u]
                    if ri >= 0:
                        cand.add(ri)
                cand = sorted(cand)
                if G:
                    # granular: only positions adjacent to neighbour nodes (+ route ends)
                    pc = {}
                    for u in nbl[v][:K]:
                        ri = rof[u]
                        if ri >= 0:
                            s_ = pc.get(ri)
                            if s_ is None:
                                rd = rdata[ri]
                                if rd.D > Cd or rd.P > Cp:
                                    pc[ri] = False
                                    continue
                                s_ = pc[ri] = {0, len(rd.arcc) - 1}
                            elif s_ is False:
                                continue
                            k = routes[ri].index(u)
                            s_.add(k)
                            s_.add(k + 1)
                    for ri, s_ in pc.items():
                        if s_ is False:
                            continue
                        rd = rdata[ri]
                        nodes = rd.nodes
                        A = rd.A
                        B = rd.B
                        E = rd.E
                        arcc = rd.arcc
                        for k in s_:
                            delta = dv[nodes[k]] + dv[nodes[k + 1]] - arcc[k]
                            if delta < best:
                                if A[k] <= Cd and B[k] <= Cm and E[k] <= Cp:
                                    if blink <= 0.0 or rnd() >= blink:
                                        best = delta
                                        bri = ri
                                        bk = k
                    cand = ()
            else:
                cand = range(len(routes))
            for ri in cand:
                rd = rdata[ri]
                if rd.D > Cd or rd.P > Cp:
                    continue
                nodes = rd.nodes
                A = rd.A
                B = rd.B
                E = rd.E
                arcc = rd.arcc
                a = 0
                for k in range(len(arcc)):
                    b = nodes[k + 1]
                    delta = dv[a] + dv[b] - arcc[k]
                    if delta < best:
                        if A[k] <= Cd and B[k] <= Cm and E[k] <= Cp:
                            if blink <= 0.0 or rnd() >= blink:
                                best = delta
                                bri = ri
                                bk = k
                    a = b
            tdelta += best
            if bri < 0:
                nr = (v,)
                if K > 0:
                    rof[v] = len(routes)
                routes.append(nr)
                rdata.append(make_rdata(inst, nr))
            else:
                r = routes[bri]
                nr = r[:bk] + (v,) + r[bk:]
                routes[bri] = nr
                rdata[bri] = make_rdata(inst, nr)
                if K > 0:
                    rof[v] = bri
        return tdelta

    # ---------------- ruin (SISR) ----------------
    def ruin(self, routes, rdata, cbar, Lmax_param, rof):
        inst = self.inst
        rng = self.rng
        rr = rng.random
        nroutes = len(routes)
        if nroutes == 0:
            return [], 0
        pos = rof
        avg = (inst.N - 1) / nroutes
        Lmax = min(Lmax_param, avg)
        ksmax = 4.0 * cbar / (1.0 + Lmax) - 1.0
        ks = int(rng.uniform(1.0, ksmax + 1.0))
        if ks < 1:
            ks = 1
        seed = 1 + int(rr() * (inst.N - 1))
        ruined = set()
        delta = 0
        removed = []
        newr = {}
        rs_all = set()
        for c in [seed] + inst.nb[seed]:
            if len(ruined) >= ks:
                break
            ri = pos[c]
            if ri in ruined or c in rs_all:
                continue
            r = routes[ri]
            k = r.index(c)
            m = len(r)
            lmax = min(m, Lmax)
            l = int(rng.uniform(1.0, lmax + 1.0))
            if l > m:
                l = m
            if l < m and m > 1 and rng.random() < 0.5:
                # split string: string of length l+mm, keep mm in the middle
                mm = 1
                while l + mm < m and rng.random() > 0.5:
                    mm += 1
                L = l + mm
                if L > m:
                    L = m
                lo = max(0, k - L + 1)
                hi = min(k, m - L)
                st = rng.randint(lo, hi)
                keep_st = st + rng.randint(0, L - mm)
                keep = set(range(keep_st, keep_st + mm))
                rem_idx = [j for j in range(st, st + L) if j not in keep]
            else:
                lo = max(0, k - l + 1)
                hi = min(k, m - l)
                st = rng.randint(lo, hi)
                rem_idx = list(range(st, st + l))
            rs = set(rem_idx)
            for j in rem_idx:
                removed.append(r[j])
            newr[ri] = tuple(r[j] for j in range(m) if j not in rs)
            ruined.add(ri)
        # apply
        for ri, nr in newr.items():
            routes[ri] = nr
            delta -= rdata[ri].cost
            if nr:
                rd = make_rdata(inst, nr)
                delta += rd.cost
                rdata[ri] = rd
            else:
                rdata[ri] = None
        keep_idx = [i for i in range(len(routes)) if routes[i]]
        if len(keep_idx) != len(routes):
            routes[:] = [routes[i] for i in keep_idx]
            rdata[:] = [rdata[i] for i in keep_idx]
        return removed, delta

    def sort_removed(self, removed):
        rng = self.rng
        inst = self.inst
        x = rng.random()
        if x < 4 / 11:
            rng.shuffle(removed)
        elif x < 8 / 11:
            removed.sort(key=lambda v: -(inst.dd[v] + inst.pp[v]))
        elif x < 10 / 11:
            removed.sort(key=lambda v: -inst.D[0][v])
        else:
            removed.sort(key=lambda v: inst.D[0][v])
        return removed

    def construct(self):
        inst = self.inst
        routes = []
        rdata = []
        nodes = list(range(1, inst.N))
        nodes.sort(key=lambda v: (-inst.D[0][v], v))
        self.insert_all(routes, rdata, nodes, 0.0)
        return routes, rdata

    def sa(self, routes, rdata, deadline, best_cb, T_start, T_end, cbar=10.0, Lmax=10.0, pool=None,
           pool_max=80000, pool_gap=1.005, K=0):
        rng = self.rng
        cur_r, cur_d = routes, rdata
        if pool is not None:
            for r, d in zip(cur_r, cur_d):
                key = frozenset(r)
                old = pool.get(key)
                if old is None or old[0] > d.cost:
                    pool[key] = (d.cost, r)
        cur_c = self.total(cur_d)
        best_c = cur_c
        best_r = list(cur_r)
        N = self.inst.N

        def mk_rof(rs):
            rof = [0] * N
            for ri, r in enumerate(rs):
                for v in r:
                    rof[v] = ri
            return rof

        cur_rof = mk_rof(cur_r)
        t_begin = time.time()
        span = max(1e-3, deadline - t_begin)
        it = 0
        T = T_start
        rr = rng.random
        log = math.log
        while True:
            if (it & 15) == 0:
                now = time.time()
                if now >= deadline:
                    break
                frac = (now - t_begin) / span
                T = T_start * (T_end / T_start) ** frac
            it += 1
            nr = list(cur_r)
            nd = list(cur_d)
            removed, d1 = self.ruin(nr, nd, cbar, Lmax, cur_rof)
            self.sort_removed(removed)
            d2 = self.insert_all(nr, nd, removed, 0.01, abs(K), K < 0)
            c = cur_c + d1 + d2
            if c < cur_c - T * log(1.0 - rr()):
                if pool is not None and c <= best_c * pool_gap and len(pool) < pool_max:
                    oid = set(map(id, cur_r))
                    for r, d in zip(nr, nd):
                        if id(r) not in oid:
                            key = frozenset(r)
                            old = pool.get(key)
                            if old is None or old[0] > d.cost:
                                pool[key] = (d.cost, r)
                cur_r, cur_d, cur_c = nr, nd, c
                cur_rof = mk_rof(cur_r)
                if c < best_c:
                    best_c = c
                    best_r = list(nr)
                    best_cb(best_r, best_c)
        best_c = sol_cost(self.inst, best_r)
        return best_r, best_c, it


def sp_solve(inst, cols, incumbent, time_limit):
    """Set partitioning over route columns. cols: list of (cost, route tuple). Returns list of routes or None."""
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import csc_matrix
    # make sure incumbent routes are present
    seen = {}
    for c, r in cols:
        k = frozenset(r)
        if k not in seen or seen[k][0] > c:
            seen[k] = (c, r)
    for r in incumbent:
        k = frozenset(r)
        c = sol_cost(inst, [r])
        if k not in seen or seen[k][0] > c:
            seen[k] = (c, tuple(r))
    items = list(seen.values())
    m = inst.N - 1
    indptr = [0]
    indices = []
    costs = []
    for c, r in items:
        indices.extend(v - 1 for v in r)
        indptr.append(len(indices))
        costs.append(c)
    A = csc_matrix((np.ones(len(indices)), np.array(indices), np.array(indptr)), shape=(m, len(items)))
    inc_set = set(frozenset(r) for r in incumbent)
    res = milp(c=np.array(costs, dtype=float),
               constraints=LinearConstraint(A, np.ones(m), np.ones(m)),
               integrality=np.ones(len(items)), bounds=Bounds(0, 1),
               options={"time_limit": max(0.5, time_limit), "disp": False, "mip_rel_gap": 1e-6})
    if res.x is None:
        return None
    sel = [items[j][1] for j in range(len(items)) if res.x[j] > 0.5]
    return sel


def sp_solve_highs(inst, cols, incumbent, time_limit):
    """Set partitioning with highspy, warm-started from the incumbent. Returns list of routes or None."""
    import numpy as np
    import highspy
    seen = {}
    for c, r in cols:
        k = frozenset(r)
        if k not in seen or seen[k][0] > c:
            seen[k] = (c, tuple(r))
    for r in incumbent:
        k = frozenset(r)
        c = sol_cost(inst, [r])
        if k not in seen or seen[k][0] > c:
            seen[k] = (c, tuple(r))
    items = list(seen.values())
    m = inst.N - 1
    ncol = len(items)
    starts = [0]
    indices = []
    for c, r in items:
        indices.extend(v - 1 for v in r)
        starts.append(len(indices))
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(max(0.3, time_limit)))
    h.setOptionValue("mip_rel_gap", 1e-6)
    h.setOptionValue("random_seed", 1)
    lp = highspy.HighsLp()
    lp.num_col_ = ncol
    lp.num_row_ = m
    lp.col_cost_ = np.array([c for c, r in items], dtype=float)
    lp.col_lower_ = np.zeros(ncol)
    lp.col_upper_ = np.ones(ncol)
    lp.row_lower_ = np.ones(m)
    lp.row_upper_ = np.ones(m)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.array(starts, dtype=np.int32)
    lp.a_matrix_.index_ = np.array(indices, dtype=np.int32)
    lp.a_matrix_.value_ = np.ones(len(indices))
    lp.integrality_ = [highspy.HighsVarType.kInteger] * ncol
    h.passModel(lp)
    inc_keys = set(frozenset(r) for r in incumbent)
    x0 = np.array([1.0 if frozenset(r) in inc_keys else 0.0 for c, r in items])
    sol = highspy.HighsSolution()
    sol.col_value = list(x0)
    sol.value_valid = True
    try:
        h.setSolution(sol)
    except Exception:
        pass
    h.run()
    try:
        x = h.getSolution().col_value
    except Exception:
        return None
    if x is None or len(x) != ncol:
        return None
    sel = [items[j][1] for j in range(ncol) if x[j] > 0.5]
    cov = sorted(v for r in sel for v in r)
    if cov != list(range(1, inst.N)):
        return None
    return sel


def worker_run(inst, seed, deadline, conn=None, out_path=None, cbar=10.0):
    s = Solver(inst, seed)
    routes, rdata = s.construct()
    c0 = s.total(rdata)
    state = {"best": (list(routes), c0), "last_write": 0.0}

    def cb(r, c):
        state["best"] = (r, c)
        if out_path is not None:
            now = time.time()
            if now - state["last_write"] > 2.0:
                state["last_write"] = now
                write_solution(inst, r, out_path)

    if out_path is not None:
        write_solution(inst, routes, out_path)
        state["last_write"] = time.time()
    # temperature scale: relative to average arc length
    avg_arc = c0 / max(1, (inst.N - 1 + len(routes)))
    T_start = 1.0 * avg_arc
    T_end = 0.01 * avg_arc
    try:
        br, bc, it = s.sa(routes, rdata, deadline, cb, T_start, T_end, cbar, 10.0)
        sys.stderr.write("seed %d construct %d best %d iters %d\n" % (seed, c0, bc, it))
        if bc < state["best"][1]:
            state["best"] = (br, bc)
    except Exception as e:  # keep the best found
        sys.stderr.write("worker error: %r\n" % (e,))
    r, c = state["best"]
    if conn is not None:
        try:
            conn.send(([list(x) for x in r], c))
            conn.close()
        except Exception:
            pass
    return r, c


def main():
    args = parse_args()
    limit = float(args.time_limit)
    hard_end = T0 + limit - max(3.0, 0.07 * limit)
    with open(args.instance) as f:
        data = json.load(f)
    inst = Inst(data)
    out = args.output
    # trivial feasible solution first: one route per customer (linehaul then backhaul)
    triv = [(i, inst.n + i) for i in range(1, inst.n + 1)]
    write_solution(inst, triv, out)
    best_r, best_c = triv, sol_cost(inst, triv)

    deadline = hard_end - 0.6
    if inst.n <= 25:
        deadline = min(deadline, T0 + 1.0 + 0.2 * inst.n)
    child = None
    parent_conn = None
    if args.workers > 1 and inst.n >= 5:
        try:
            import multiprocessing as mp
            ctx = mp.get_context("fork")
            parent_conn, child_conn = ctx.Pipe(duplex=False)
            child = ctx.Process(target=worker_run, args=(inst, args.seed + 7919, deadline - 0.3, child_conn, None, 15.0))
            child.daemon = True
            child.start()
            child_conn.close()
        except Exception:
            child = None
    try:
        r, c = worker_run(inst, args.seed, deadline, None, out)
        if c < best_c and all(route_feasible(inst, x) for x in r):
            best_r, best_c = r, c
    except Exception as e:
        sys.stderr.write("main worker error: %r\n" % (e,))
    if child is not None:
        try:
            wait = max(0.05, hard_end - time.time() - 0.2)
            if parent_conn.poll(wait):
                r, c = parent_conn.recv()
                r = [tuple(x) for x in r]
                if c < best_c and all(route_feasible(inst, x) for x in r):
                    best_r, best_c = r, c
        except Exception:
            pass
        try:
            if child.is_alive():
                child.terminate()
        except Exception:
            pass
    # final check of node coverage
    seen = sorted(v for r in best_r for v in r)
    if seen != list(range(1, inst.N)) or not all(route_feasible(inst, x) for x in best_r):
        best_r = triv
    tot = write_solution(inst, best_r, out)
    sys.stdout.write("objective %d routes %d time %.1f\n" % (tot, len(best_r), time.time() - T0))


if __name__ == "__main__":
    main()
