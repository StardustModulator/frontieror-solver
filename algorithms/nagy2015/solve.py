#!/usr/bin/env python3
"""VRPDDP (nagy2015): string removal, resource pricing and cut-guided route crossover.

Every customer i is split into a linehaul node i (delivery) and a backhaul node n+i (pickup), co-located.
A route is feasible iff the max on-board load (remaining deliveries + collected pickups) <= C; checked in O(1)
per insertion position via segment concatenation: M(A+B) = max(M(A) + D(B), M(B) + P(A)).
"""
import time

T0 = time.monotonic()

import argparse
import json
import math
import os
import random
import sys
import threading
from itertools import chain, combinations

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'


class OutOfTime(Exception):
    pass


def check(end):
    if time.monotonic() >= end:
        raise OutOfTime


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
        self.depot = data["depot"]
        self.customers = data["customers"]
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

    def prepare(self, end):
        # Share distance rows between co-located visits. Keep only a local
        # neighbourhood for very large instances.
        n, raw = self.n, self.raw
        rows = []
        if n > 900:
            import numpy as np
        # Budget the expanded copies separately from the original matrix.
        indirect = n*n*16 > 500_000_000
        for i, r in enumerate(raw):
            if not i % 128:
                check(end)
            rows.append(DistanceRow(r,self.loc) if indirect else r + r[1:])
        self.D = rows + rows[1:]
        nb = [None] * self.N
        nodes = range(1, n + 1)
        for i in nodes:
            if i % 16 == 1:
                check(end)
            if n > 900:
                costs = np.asarray(raw[i])[1:]
                near = np.argpartition(costs,191)[:192]
                near = (near[np.lexsort((near,costs[near]))]+1).tolist()
            else:
                near = sorted(nodes, key=raw[i].__getitem__)[:192]
            order = [v for j in near if i != j for v in (j, n + j)]
            nb[i] = [i+n] + order
            nb[i+n] = [i] + order
        self.nb = nb


class DistanceRow:
    __slots__ = ('raw','loc')

    def __init__(self, raw, loc):
        self.raw = raw
        self.loc = loc

    def __getitem__(self, v):
        return self.raw[self.loc[v]]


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
        if len(raw)==1 and len(r) == 2 and r[1] == r[0] + n:
            # Symmetry and co-location make the depot row sufficient
            # for a dedicated delivery and pickup trip.
            tot += 2*raw[0][r[0]]
        else:
            for k in range(len(ext) - 1):
                tot += raw[inst.loc[ext[k]]][inst.loc[ext[k + 1]]]
    sol = {"objective_value": tot, "routes": out_routes, "routes_detailed": det}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sol, f, allow_nan=False, separators=(",", ":"))
    os.replace(tmp, path)
    return tot


class Solver:
    def __init__(self, inst, seed, end):
        self.end = end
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
    def insert_all(self, routes, rdata, removed, blink, K=0, G=False, joint=False):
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
        paired = set(removed) if joint else None
        for idx, v in enumerate(removed):
            if not idx % 16:
                check(self.end)
            if joint and v > inst.n and v-inst.n in paired:
                continue
            together = joint and v <= inst.n and v+inst.n in paired
            d = dd[v]
            p = pp[v+inst.n] if together else pp[v]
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
                if ri and not ri % 1024:
                    check(self.end)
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
            block = (v, v+inst.n) if together else (v,)
            if K and together:
                rof[v+inst.n] = len(routes) if bri < 0 else bri
            if bri < 0:
                nr = block
                if K > 0:
                    rof[v] = len(routes)
                routes.append(nr)
                rdata.append(make_rdata(inst, nr))
            else:
                r = routes[bri]
                nr = r[:bk] + block + r[bk:]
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
        for c in chain((seed,), inst.nb[seed]):
            if len(ruined) >= ks:
                break
            ri = pos[c]
            if ri in ruined:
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

    def construct(self, joint=False):
        inst = self.inst
        routes = []
        rdata = []
        nodes = list(range(1, inst.N))
        nodes.sort(key=lambda v: (-inst.D[0][v], v))
        self.insert_all(routes, rdata, nodes, 0.0, 52 if inst.n > 600 else 0, joint=joint)
        return routes, rdata

    def sa(self, routes, rdata, deadline, incumbent, T_start, T_end, cbar=10.0, Lmax=10.0, pool=None,
           pool_max=65000, pool_gap=1.03, K=0, it_limit=None):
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
        t_begin = time.monotonic()
        span = max(1e-3, deadline - t_begin)
        it = 0
        T = T_start
        rr = rng.random
        log = math.log
        while time.monotonic() < deadline and (it_limit is None or it < it_limit):
            if (it & 15) == 0:
                frac = it / it_limit if it_limit else (time.monotonic() - t_begin) / span
                T = T_start * (T_end / T_start) ** frac
            it += 1
            nr = list(cur_r)
            nd = list(cur_d)
            removed, d1 = self.ruin(nr, nd, cbar, Lmax, cur_rof)
            self.sort_removed(removed)
            joint = N > 6*len(cur_r) and rr() < .6
            d2 = self.insert_all(nr, nd, removed, 0.01, abs(K), K < 0, joint)
            c = cur_c + d1 + d2
            if not it % 256:
                # Periodically cross-check accumulated move deltas against
                # the full sequence of depot and customer legs.
                c = sol_cost(self.inst, nr)
            if c <= cur_c or c < cur_c - T * log(1.0 - rr()):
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
                    incumbent.offer(best_r, best_c)
                    if incumbent.proved.is_set():
                        break
        best_c = sol_cost(self.inst, best_r)
        return best_r, best_c, it


class Best:
    """Only validated, strictly improving partitions may replace the output."""
    def __init__(self, inst, path):
        self.inst = inst
        self.path = path
        self.lock = threading.Lock()
        self.proved = threading.Event()
        self.lower = -math.inf
        self.cost = math.inf
        self.routes = []
        self.changed = T0
        self.repriced = math.inf

    def offer(self, routes, cost=None):
        if cost is not None and cost >= self.cost:
            return
        inst = self.inst
        routes = [fix_route(inst, r) for r in routes if r]
        seen = bytearray(inst.N)
        for r in routes:
            for v in r:
                if not 0 < v < inst.N or seen[v]:
                    return
                seen[v] = 1
            if not route_feasible(inst, r):
                return
        if seen.count(1) != inst.N - 1:
            return
        with self.lock:
            if self.routes and sol_cost(inst, routes) >= self.cost:
                return
            if self.path is None:  # local sector with no independent output file
                self.cost = sol_cost(inst, routes)
            else:
                self.cost = write_solution(inst, routes, self.path)
            self.routes = routes
            self.changed = time.monotonic()
            if self.cost - 1 < self.lower:
                self.proved.set()
            if self.path and time.monotonic()-T0>2.:
                report('best',self.cost)

    def search_limit(self, end):
        # Only curtail a stalled search with a small gap to a valid
        # lower bound. This stopping test does not prove optimality.
        if self.path and self.cost - self.lower <= .001*self.cost:
            # Give the new neighborhoods time to run even if the previous
            # improvement predates the tightened bound by several seconds.
            end = min(end, max(self.repriced + 2., self.changed + 4.))
        if self.path and self.cost - self.lower <= .003*self.cost:
            return min(end, self.changed + max(9., .18*(end-T0)))
        return end


class SearchBranch(Best):
    """Independent trajectory: message timing never changes the next move.
    Forward each improvement immediately to the one shared output."""
    def __init__(self, global_best):
        super().__init__(global_best.inst, None)
        self.global_best = global_best
        self.routes = global_best.routes
        self.cost = global_best.cost
        self.proved = global_best.proved

    def offer(self, routes, cost=None):
        prev = self.cost
        super().offer(routes,cost)
        if self.cost < prev:
            self.global_best.offer(self.routes,self.cost)

    def search_limit(self, end):
        return self.global_best.search_limit(end)


def remember(pool, route, cost):
    key = frozenset(route)
    old = pool.get(key)
    if old is None or old[0] > cost:
        pool[key] = cost, route
        return True
    return False


def count_subsets(values, cap, limit, end):
    """Count feasible subsets up to a work limit. Also bound route length."""
    q = sorted(values)
    length = 0
    remaining = cap
    for x in q:
        remaining -= x
        if remaining < 0:
            break
        length += 1
    if length > 32:
        return limit+1, length
    count = 0

    def visit(pos, free):
        nonlocal count
        count += 1
        if count % 2048 == 0:
            check(end)
        for j in range(pos, len(q)):
            if q[j] > free or count > limit:
                break
            visit(j+1, free-q[j])

    visit(0, cap)
    return count, length


def enumerate_routes(inst, pool, end):
    """Elementary path DP. At equal visited set and last vertex, pickup
    quantity is fixed. A cheaper prefix with lower peak dominates."""
    n, C, dist = inst.n, inst.C, inst.D
    dd, pp = inst.dd, inst.pp
    order = sorted(range(1, inst.N), key=lambda j: dd[j]+pp[j])
    layers = {(1 << i, i): [(dist[0][i], dd[i]+pp[i], (i,), pp[i])] for i in order}
    while layers:
        nxt = {}
        for idx, ((mask, i), labels) in enumerate(layers.items()):
            if idx % 256 == 0:
                check(end)
                if len(nxt) > 300000:
                    return False
            for cost, peak, path, p in labels:
                remember(pool, path, cost + dist[i][0])
                for j in order:
                    if dd[j] + pp[j] + p > C:
                        break
                    if mask >> j & 1 or (i > n and i - n == j):
                        continue
                    m = max(peak+dd[j], p+pp[j])
                    if m > C:
                        continue
                    val = cost+dist[i][j]
                    key = mask | (1 << j), j
                    group = nxt.get(key)
                    if group:
                        if any(c <= val and z <= m for c, z, _, _ in group):
                            continue
                        group = [t for t in group if t[0] < val or t[1] < m]
                    else:
                        group = []
                    group.append((val, m, path+(j,), p+pp[j]))
                    nxt[key] = group
        layers = nxt
    return True


def solver_model(inst, items, end, integer=False):
    """Sparse set-partitioning master. Every column is an entire legal trip."""
    m = inst.N - 1
    ncol = len(items)
    starts = [0]
    indices = []
    for k, (_, r) in enumerate(items):
        if not k % 4096:
            check(end)
        indices.extend(r)
        starts.append(len(indices))
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 1)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.0)
    lp = highspy.HighsLp()
    lp.num_col_ = ncol
    lp.num_row_ = m
    lp.col_cost_ = np.array([c for c, r in items], dtype=float)
    lp.col_lower_ = np.zeros(ncol)
    # Upper bounds are implied for the LP. Omitting them gives usable duals.
    lp.col_upper_ = np.full(ncol, 1.0 if integer else np.inf)
    lp.row_lower_ = np.ones(m)
    lp.row_upper_ = np.ones(m)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.asarray(starts, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(indices, dtype=np.int32)-1
    lp.a_matrix_.value_ = np.ones(len(indices))
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * ncol
    h.passModel(lp)
    return h


def run_model(h, end):
    budget = end - time.monotonic()
    if budget <= 0.005:
        return False
    # Highs accumulates time across reoptimizations of the same LP.
    h.setOptionValue("time_limit", budget+h.getRunTime())
    h.run()
    return h.getModelStatus() == highspy.HighsModelStatus.kOptimal


def extract(x, items, best):
    if len(x) != len(items):
        return
    x = np.asarray(x)
    if np.max(np.abs(x - (x > 0.5))) > 1e-6:
        return
    best.offer([items[i][1] for i in np.flatnonzero(x > .5)])


def add_cuts(inst, h, items, cuts, end):
    if cuts:
        rows = [[] for _ in range(inst.N)]
        for i,(_,r) in enumerate(items):
            for v in r:
                rows[v].append(i)
        for subset in cuts:
            check(end)
            idx = list(chain.from_iterable(rows[v] for v in subset))
            value = np.bincount(idx)//2
            cols = np.flatnonzero(value).astype(np.int32)
            # Preserve the dual row indices even if a restricted master
            # happens not to contain a route meeting this cut twice.
            h.addRow(-np.inf,float(len(subset)//2),len(cols),cols,value[cols].astype(float))


def sp_solve_highs(inst, cols, best, end, cuts=()):
    """Warm-start the integer master and save improvements during search.
    Optimality here refers only to the supplied columns."""
    seen = {}
    for r in best.routes:
        remember(seen, r, sol_cost(inst, [r]))
    nstart = len(seen)
    for k, (c, r) in enumerate(cols):
        if not k % 4096:
            check(end)
        remember(seen, r, c)
    items = list(seen.values())
    h = solver_model(inst, items, end, True)
    add_cuts(inst, h, items, cuts, end)
    hint = np.zeros(len(items))
    hint[:nstart] = 1
    h.setSolution(len(items), np.arange(len(items), dtype=np.int32), hint)

    def improving(event):
        extract(event.data_out.mip_solution, items, best)

    def interrupt(event):
        if best.proved.is_set() or time.monotonic() >= end:
            event.interrupt()

    h.cbMipImprovingSolution.subscribe(improving)
    h.cbMipInterrupt.subscribe(interrupt)
    optimal = run_model(h, end)
    sol = h.getSolution()
    if sol.value_valid:
        extract(sol.col_value, items, best)
    info = h.getInfo()
    return (optimal and info.mip_gap <= 1e-9 and
            abs(info.objective_function_value - best.cost) < 1e-5)


class Master:
    def __init__(self, inst, items, end):
        self.h = solver_model(inst, items, end)
        self.h.setOptionValue("solver", "simplex")
        self.h.setOptionValue("presolve", "off")
        self.items = items
        self.costs = {frozenset(r): c for c, r in items}

    def update(self, pool, end, cuts=()):
        # Adding columns preserves primal feasibility and the old basis.
        extra = []
        indices = []
        ptr = []
        for i, (key, item) in enumerate(pool.items()):
            if not i % 8192:
                check(end)
            if item[0] < self.costs.get(key, math.inf):
                extra.append(item)
                self.costs[key] = item[0]
                if not cuts:
                    ptr.append(len(indices))
                    indices.extend(item[1])
        if extra:
            if cuts:
                # Include the entries for the existing odd subset rows in
                # each new column. Routes here are short, as are the cuts.
                first = self.h.getNumRow() - len(cuts)
                masks = [sum(1 << v for v in subset) for subset in cuts]
                values = []
                for i, (_, route) in enumerate(extra):
                    if not i % 128:
                        check(end)
                    ptr.append(len(indices))
                    indices.extend(route)
                    values.extend([1.] * len(route))
                    mask = sum(1 << v for v in route)
                    for k, other in enumerate(masks, first + 1):
                        coefficient = (mask & other).bit_count() // 2
                        if coefficient:
                            indices.append(k)
                            values.append(coefficient)
                values = np.asarray(values, float)
            else:
                values = np.ones(len(indices))
            self.items.extend(extra)
            self.h.setOptionValue("simplex_strategy", 4)
            self.h.addCols(len(extra), np.asarray([t[0] for t in extra], float),
                           np.zeros(len(extra)), np.full(len(extra), np.inf), len(indices),
                           np.asarray(ptr, np.int32), np.asarray(indices, np.int32)-1,
                           values)

    def solve(self, best, end):
        if not run_model(self.h, end):
            raise OutOfTime
        sol = self.h.getSolution()
        extract(sol.col_value, self.items, best)
        return self.h.getObjectiveValue(), [0.] + sol.row_dual, np.asarray(sol.col_value)


def rc_order(items, dual, end):
    rc = []
    for i, (c, r) in enumerate(items):
        if i % 8192 == 0:
            check(end)
        rc.append(c - sum(dual[v] for v in r))
    return np.asarray(rc)


def complete_master(inst, pool, best, end):
    items = list(pool.values())
    lb, dual, x = Master(inst, items, end).solve(best, end)
    if lb > best.cost - 1 + 1e-6:
        return True
    rc = rc_order(items, dual, end)
    # All routes of an improving integer solution have reduced cost
    # at most incumbent - 1 - LP optimum.
    cols = [items[i] for i in np.flatnonzero(rc <= best.cost-1-lb+1e-6)]
    return sp_solve_highs(inst, cols, best, end)


class Pricing:
    """Bound elementary paths by solving a relaxed resource DP backwards.

    With peak M and pickups P so far, u=C-M limits future deliveries,
    v=C-P limits future pickup. Appending d changes u to u-d. Appending
    p changes v to v-p and clips u to the new v. Rounding demands down
    and allowing repeated visits in the DP give optimistic suffix costs.
    The forward search always enforces the real loads and elementarity.
    """
    def __init__(self, inst, units, end):
        n, C = inst.n, inst.C
        self.n = n
        self.C = C
        self.dd = np.asarray(inst.dd[1:], dtype=np.int64)
        self.pp = np.asarray(inst.pp[1:], dtype=np.int64)
        self.dmin = int(self.dd[:n].min())
        self.pmin = int(self.pp[n:].min())
        self.D = np.asarray(inst.D, dtype=np.float64)
        self.dist = self.D[1:n+1, 1:n+1].copy()
        np.fill_diagonal(self.dist, np.inf)
        self.nodes = np.arange(1, 2*n+1)
        self.ret = self.D[1:, 0]
        self.arcs = self.D[:, 1:].copy()
        self.arcs[self.nodes, self.nodes-1] = np.inf
        self.arcs[self.nodes[n:], self.nodes[:n]-1] = np.inf
        gcd = math.gcd(C, *inst.dd, *inst.pp)
        g = min(min(self.dmin, self.pmin), max(gcd, (C+units-1)//units))
        if g <= 0 or C//g > 100:
            raise ValueError("resource grid too large")
        self.g = g
        K = C//g
        # Assign a compact index to each achievable relaxed state.
        d = self.dd//g
        p = self.pp//g
        self.index = np.full((K+1, K+1), -1, dtype=np.int32)
        self.states = []
        ds = np.unique(d[:n])
        ps = np.unique(p[n:])
        def state(a, b):
            k = self.index[a, b]
            if k >= 0:
                return int(k)
            if not len(self.states) % 256:
                check(end)
            for x in ds:
                if x > a:
                    break
                state(a-int(x), b)
            for x in ps:
                if x > b:
                    break
                state(min(a, b-int(x)), b-int(x))
            j = np.flatnonzero((d <= a) & (p <= b))
            v = b-p[j]
            u = np.minimum(a-d[j], v)
            k = len(self.states)
            self.index[a, b] = k
            self.states.append((j, self.index[u, v]))
            return k
        self.first = state(K, K)
        self.s_d, self.s_p = np.empty(len(self.states), dtype=int), np.empty(len(self.states), dtype=int)
        ii, jj = np.nonzero(self.index >= 0)
        self.s_d[self.index[ii,jj]] = ii
        self.s_p[self.index[ii,jj]] = jj
        self.rd, self.rp = d, p
        self.F = np.full((len(self.states), 2*n), np.inf)
        self.B = np.empty_like(self.F)
        self.temp = np.empty_like(self.dist)

    def bounds(self, dual, end):
        n, B, F, temp = self.n, self.B, self.F, self.temp
        # Co-located delivery and pickup can share a distance minimum,
        # except that only a delivery can go straight to its own pickup.
        for k, (j, succ) in enumerate(self.states):
            if not k % 128:
                check(end)
            f = F[k]
            f[j] = B[succ, j] - dual[j]
            np.add(self.dist, np.minimum(f[:n], f[n:]), out=temp)
            tail = np.minimum(self.ret[:n], temp.min(axis=1))
            B[k, n:] = tail
            B[k, :n] = np.minimum(tail, f[n:])

    def price(self, dual, cutoff, pool, width, max_len, end, rng, reuse=False):
        """Collect negative or low reduced-cost routes. If a beam limit
        was applied, the resulting master has no global certificate."""
        dual = np.asarray(dual[1:])
        if not reuse:
            self.bounds(dual, end)
        n, C = self.n, self.C
        first = self.first
        state = np.array([first])
        paths = np.zeros((1, 1), dtype=np.int32)
        rc = np.zeros(1)
        cost = np.zeros(1, dtype=np.int64)
        u = np.array([C])
        v = u
        complete = True
        added = 0
        batch = max(32, 850000//(2*n))
        for step in range(max_len):
            check(end)
            candidates = []
            pending = 0
            for i in range(0, len(rc), batch):
                check(end)
                sl = slice(i, i+batch)
                # Min completion cost after taking each possible next arc.
                bound = self.F[state[sl]]
                bound += self.arcs[paths[sl, -1]]
                rows, col = np.nonzero(bound <= (cutoff-rc[sl])[:, None])
                if len(rows) == 0:
                    continue
                score = rc[rows+i] + bound[rows, col]
                rows += i
                # Prevent large transient arrays when early duals are loose.
                if len(rows) > 20*width and step >= 2:
                    take = np.argpartition(score, 6*width)[:6*width]
                    rows, col, score = rows[take], col[take], score[take]
                    complete = False
                a = u[rows] - self.dd[col]
                b = v[rows] - self.pp[col]
                ok = (a >= 0) & (b >= 0)
                # Reject infeasible continuations in the true resources
                # before spending a beam slot on the rounded relaxation.
                if self.g > 1:
                    done = (a < self.dmin) & (b < self.pmin)
                    if done.any():
                        ids = np.flatnonzero(done)
                        dst = col[ids]
                        score[ids] = (rc[rows[ids]] + self.arcs[paths[rows[ids],-1], dst]
                                      + self.ret[dst] - dual[dst])
                        ok[ids] &= score[ids] <= cutoff
                if step >= 2:
                    for t in range(1, step):
                        ok &= paths[rows, t] != col+1
                if ok.any():
                    pending += int(ok.sum())
                    candidates.append((rows[ok], col[ok], score[ok],
                                       np.minimum(a[ok], b[ok]), b[ok]))
                    if pending > 550000:
                        # Cap scratch storage even on a nearly all-tie layer.
                        data = [np.concatenate(t) for t in zip(*candidates)]
                        pending = width*4
                        take = np.argpartition(data[2], pending)[:pending]
                        candidates = [tuple(t[take] for t in data)]
                        del data
                        complete = False
            if not candidates:
                break
            rows, col, score, a, b = (np.concatenate(t) for t in zip(*candidates))
            j = col+1
            leg = self.D[paths[rows, -1], j].astype(np.int64)
            rnew = rc[rows] + leg - dual[col]
            cnew = cost[rows] + leg
            finish = rnew + self.ret[col]
            close = np.flatnonzero(finish <= cutoff)
            if len(close) > width*2:
                close = close[np.argpartition(finish[close], width*2)[:width*2]]
                complete = False
            for i, k in enumerate(close):
                if i % 2048 == 0:
                    check(end)
                r = tuple(paths[rows[k], 1:].tolist()) + (int(j[k]),)
                c = int(cnew[k]) + int(self.ret[col[k]])
                added += remember(pool, r, c)
                if added >= (36000 if cutoff > 0 else 14000):
                    return added, False
            if step+1 >= max_len:
                break
            keep = np.flatnonzero((a >= self.dmin) | (b >= self.pmin))
            if len(keep) == 0:
                break
            if len(keep) > width:
                complete = False
                # Concentrate on promising continuations but also keep
                # labels from many different regions of the instance.
                q = score[keep]
                if cutoff < 0:
                    q = q + 0.18*rnew[keep]
                # Retain at least one promising prefix per destination
                # and starting request, even with many near ties.
                parts = []
                for keys in (col[keep], paths[rows[keep], 1]):
                    mins = np.full(2*n+1,np.inf)
                    np.minimum.at(mins, keys, q)
                    group = np.flatnonzero(q <= mins[keys])
                    parts.append(group[np.unique(keys[group],return_index=True)[1]])
                must = np.unique(np.concatenate(parts))
                q[must] = -np.inf
                count = width*3//4
                perm = np.argpartition(q, count)
                part = rng.choice(perm[count:], width-count, replace=False)
                keep = keep[np.concatenate((perm[:count], part))]
            j = j[keep]
            rows = rows[keep]
            paths = np.column_stack((paths[rows], j.astype(np.int32)))
            rc, cost = rnew[keep], cnew[keep]
            u, v = a[keep], b[keep]
            state = self.index[np.minimum(self.s_d[state[rows]]-self.rd[j-1],
                                          self.s_p[state[rows]]-self.rp[j-1]),
                               self.s_p[state[rows]]-self.rp[j-1]]
        return added, complete


def report(*a):
    if os.environ.get("VRP_DEBUG"):
        print(round(time.monotonic()-T0,3), *a, flush=True)


def add_nearby(inst, pool, end):
    """Seed the master with singletons, pairs, and short local trips."""
    D, C, dd, pp = inst.D, inst.C, inst.dd, inst.pp
    n = inst.n
    near = min(12, max(4, 3400//n))
    for i in range(1, inst.N):
        if not i % 16:
            check(end)
        remember(pool, (i,), D[0][i] + D[i][0])
        for j in inst.nb[i][:near]:
            if i > n and j == i-n:
                continue
            m = max(dd[i]+dd[j], pp[i]+pp[j], pp[i]+dd[j])
            if m > C:
                continue
            c = D[0][i] + D[i][j]
            remember(pool, (i, j), c + D[j][0])
            for k in inst.nb[j][:4]:
                if k == i or (j > n and k == j-n):
                    continue
                if m+dd[k] <= C and pp[i]+pp[j]+pp[k] <= C:
                    remember(pool, (i, j, k), c+D[j][k]+D[k][0])


def separate_triples(h, items, x, pairs, cuts, end):
    """Rank-1 subset-row cuts. At most one selected trip may contain
    two or more members of any three-element set of requests."""
    w = {}
    triple = {}
    adj = {}
    for t in np.flatnonzero((x>1e-7) & (x<1-1e-7)):
        check(end)
        r = sorted(items[t][1])
        for i,j in combinations(r, 2):
            w[i,j] = w.get((i,j), 0.) + x[t]
            adj.setdefault(i,set()).add(j)
            adj.setdefault(j,set()).add(i)
        for key in combinations(r, 3):
            triple[key] = triple.get(key,0.) + x[t]
    violated = []
    for i,j in w:
        check(end)
        for k in adj[i] & adj[j]:
            if k<=j or (i,j,k) in cuts:
                continue
            value = w[i,j]+w[i,k]+w[j,k]-2*triple.get((i,j,k),0.)
            if value > 1.000001:
                violated.append((value,i,j,k))
    if not violated:
        return False
    if not pairs:
        for t, (_, r) in enumerate(items):
            if not t % 2048:
                check(end)
            for key in combinations(sorted(r), 2):
                pairs.setdefault(key,set()).add(t)
    for _,i,j,k in sorted(violated,reverse=True)[:150]:
        cuts[i,j,k] = len(cuts)
        cols = sorted(pairs[i,j] | pairs[i,k] | pairs[j,k])
        h.addRow(-np.inf,1.,len(cols),np.asarray(cols,np.int32),np.ones(len(cols)))
    return True


def subset_rows(h, items, x, rows, cuts, end, rounds=1):
    """Separate odd subset-row inequalities by sparse elimination mod 2.
    A set S of odd size needs >= 1 selected route with odd overlap.
    Eliminate large fractional columns first to minimize the weight of
    the remaining odd overlaps, retaining short, strongly violated sets.
    """
    active = np.flatnonzero((x>1.e-7)&(x<.9999999))
    if not len(active):
        return False
    active = active[np.argsort(-x[active])]
    weights = x[active].tolist()
    masks = {}
    for b, j in enumerate(active):
        for v in items[j][1]:
            masks[v] = masks.get(v,0) | (1<<b)
    found = {}
    keys = sorted(masks,key=lambda v:masks[v].bit_count())
    for phase in range(rounds):
        check(end)
        pivot = {}
        for pos, v in enumerate(keys):
            if not pos % 64:
                check(end)
            mask = masks[v]
            use = 1<<v
            while mask:
                bit = mask & -mask
                if bit not in pivot:
                    pivot[bit] = (mask,use)
                    break
                other, prev = pivot[bit]
                if prev.bit_count() > use.bit_count():
                    pivot[bit] = (mask,use)
                mask ^= other
                use ^= prev
                size = use.bit_count()
                if not 3 <= size <= 17 or not size%2 or use in found:
                    continue
                w = 0.
                tmp = mask
                while tmp and w < .9999:
                    low = tmp & -tmp
                    w += weights[low.bit_length()-1]
                    tmp ^= low
                if w < .9999:
                    found[use] = (1.-w)/size**.5
        keys.reverse()
    if not found:
        return False
    if not rows:
        for t, (_, r) in enumerate(items):
            if not t % 4096:
                check(end)
            for v in r:
                rows.setdefault(v, []).append(t)
    added = 0
    for use in sorted(found,key=found.get,reverse=True):
        if added >= 30:
            break
        check(end)
        key = []
        while use:
            low = use & -use
            key.append(low.bit_length()-1)
            use ^= low
        key = tuple(key)
        if key in cuts:
            continue
        idx = list(chain.from_iterable(rows[v] for v in key))
        value = np.bincount(idx)//2
        cols = np.flatnonzero(value).astype(np.int32)
        if value[cols] @ x[cols] <= len(key)//2+1.e-6:
            continue
        cuts[key] = len(cuts)
        h.addRow(-np.inf,float(len(key)//2),len(cols),cols,value[cols].astype(float))
        added += 1
    return added>0


def anneal(s, best, pool, end, heat=0.65, cbar=10.0, it_limit=None):
    inst = s.inst
    if time.monotonic() >= end:
        return
    s.set_routes(best.routes)
    arc = max(1.e-6, best.cost / (inst.N-1+len(best.routes)))
    K = 0 if inst.n <= 350 else 46
    if (inst.N-1)/len(best.routes) > 24:
        K = -36
    _, _, it = s.sa(s.routes, s.rdata, end, best, heat*arc, .009*arc,
                    cbar, 10., pool, pool_max=min(65000, max(500, 1400000*len(best.routes)//inst.N)),
                    K=K, it_limit=it_limit)
    report('anneal', it, best.cost, len(pool))


def split_order(inst, order, end):
    """Shortest path over feasible contiguous trips in a giant tour.
    Both orientations have the same cost but can have very different loads."""
    n, C, D = inst.n, inst.C, inst.raw
    cost = [0] + [math.inf]*n
    pred = [None]*(n+1)
    for i in range(n):
        if not i%16:
            check(end)
        length = cost[i]
        d = p = fwd = rev = last = 0
        for j in range(i,n):
            a = order[j]
            x, y = inst.dd[a], inst.pp[a+n]
            fwd = max(fwd+x, p+y)
            rev = max(rev+y, d+x)
            if fwd > C and rev > C:
                break
            d += x
            p += y
            length += D[last][a]
            last = a
            if length+D[a][0] < cost[j+1]:
                cost[j+1] = length+D[a][0]
                pred[j+1] = i,rev<fwd
    routes = []
    j = n
    while j:
        i, flip = pred[j]
        segment = order[i:j]
        if flip:
            segment.reverse()
        routes.append(tuple(v for a in segment for v in (a,a+n)))
        j = i
    return routes


def polish_route(inst, route, end):
    """Capacity-aware 2-opt on visits, keeping co-located pairs together.
    If loads at block boundaries are L, reversing blocks [i,j) changes
    the maximum inside to L[i]+L[j]-min(L[i:j+1])."""
    if len(route)<4:
        return route
    blocks = []
    load = [sum(inst.dd[v] for v in route)]
    for v in route:
        if v>inst.n and blocks and blocks[-1]==(v-inst.n,):
            blocks[-1] += (v,)
            load[-1] += inst.pp[v]
        else:
            blocks.append((v,))
            load.append(load[-1]+inst.pp[v]-inst.dd[v])
    m, D, C = len(blocks), inst.D, inst.C
    if m < 3:
        return route
    loc = [b[0] for b in blocks]+[0]
    for _ in range(4):
        changed = False
        for i in range(m-1):
            if not i%16:
                check(end)
            left, start = D[loc[i-1]], D[loc[i]]
            cut = left[loc[i]]
            low = load[i+1]
            chosen = gain = 0
            for j in range(i+2,m+1):
                last, after = loc[j-1], loc[j]
                diff = cut + D[last][after] - left[last] - start[after]
                if diff > gain and load[i]+load[j]-low <= C:
                    chosen, gain = j, diff
                if load[j]<low:
                    low = load[j]
            if chosen:
                j = chosen
                total = load[i]+load[j]
                load[i+1:j] = [total-v for v in reversed(load[i+1:j])]
                blocks[i:j] = reversed(blocks[i:j])
                loc[i:j] = reversed(loc[i:j])
                changed = True
        if not changed:
            break
    result = fix_route(inst,chain.from_iterable(blocks))
    if route_feasible(inst,result) and sol_cost(inst,[result]) < sol_cost(inst,[route]):
        return result
    return route


def polish(inst, best, pool, end):
    routes = []
    for r in best.routes:
        check(end)
        q = polish_route(inst,r,end)
        routes.append(q)
        remember(pool,q,sol_cost(inst,[q]))
    best.offer(routes)


def sweep(inst, best, pool, end):
    """Independent long-route seeds for the ruin/recreate search."""
    x, y = inst.depot['x'], inst.depot['y']
    points = sorted(inst.customers,key=lambda a:math.atan2(a['y']-y,a['x']-x))
    order = [a['id'] for a in points]
    for off in (0, inst.n//3):
        routes = split_order(inst,order[off:]+order[:off],end)
        best.offer(routes)
        routes = [polish_route(inst,r,end) for r in routes]
        best.offer(routes)
        for r in routes:
            remember(pool,r,sol_cost(inst,[r]))
    polish(inst,best,pool,end)


def loose_tour(inst, best, end):
    """A TSP on the metric closure lower-bounds every set of depot trips,
    including with rounded distances. Try serving both requests in tour order."""
    n = inst.n
    dist = [r.copy() for r in inst.raw]
    for k in range(n+1):
        for row in dist:
            for j in range(n+1):
                row[j] = min(row[j], row[k]+dist[k][j])
    from functools import lru_cache
    calls = 0

    @lru_cache(None)
    def path(i, mask):
        nonlocal calls
        calls += 1
        if calls % 1024 == 0:
            check(end)
        if not mask:
            return dist[i][0], 0
        rest = mask
        winner = math.inf, 0
        while rest:
            bit = rest & -rest
            j = bit.bit_length()
            val = dist[i][j]+path(j, mask^bit)[0]
            if val < winner[0]:
                winner = val, j
            rest -= bit
        return winner

    mask = (1<<n)-1
    lower = path(0,mask)[0]
    order = []
    i = 0
    while mask:
        i = path(i,mask)[1]
        order.append(i)
        mask ^= 1 << (i-1)
    path.cache_clear()
    for perm in (order,order[::-1]):
        for k in range(n):
            r = tuple(v for j in perm[k:]+perm[:k] for v in (j,j+n))
            best.offer([r])
            if best.cost == lower:
                return True
    return False


def sectors(inst, best, args, end):
    """Bound pricing work on huge matrices by solving angular sectors.
    Only the combined solution competes with the global incumbent."""
    n = inst.n
    dx,dy = inst.depot['x'], inst.depot['y']
    points = sorted(inst.customers, key=lambda c: math.atan2(c['y']-dy, c['x']-dx))
    span = end - time.monotonic()
    target = max(40,min(155,int(90*(span*40/n)**.5)))
    groups = (n+target-1)//target
    chunks = [points[i*n//groups:(i+1)*n//groups] for i in range(groups)]
    tours = [[(c['id'], c['id']+n) for c in chunk] for chunk in chunks]
    stop = time.monotonic()+span*.78
    for j,chunk in enumerate(chunks):
        if time.monotonic() >= stop:
            break
        limit = time.monotonic()+(stop-time.monotonic())/(groups-j)
        ids = [0]+[c['id'] for c in chunk]
        part = Inst(dict(num_customers=len(chunk),vehicle_capacity=inst.C,depot=inst.depot,
                         customers=[dict(c,id=i+1) for i,c in enumerate(chunk)],
                         distance_matrix=[[inst.raw[a][b] for b in ids] for a in ids]))
        incumbent = Best(part,None)
        incumbent.routes = [(i,i+part.n) for i in range(1,part.n+1)]
        incumbent.cost = sum(2*part.raw[0][i] for i in range(1,part.n+1))
        try:
            optimize(part, incumbent, args, limit)
        except OutOfTime:
            pass
        mapping = ids+[i+n for i in ids[1:]]
        tours[j] = [tuple(mapping[v] for v in route) for route in incumbent.routes]
        best.offer(list(chain.from_iterable(tours)))
        report('sector',j,part.n,incumbent.cost,best.cost)


def select_priced(inst, batch, dual, end):
    """Keep several bargains per request, so one attractive region
    cannot fill the whole LP with very similar columns."""
    m = inst.N-1
    if len(batch) <= 2*m:
        return batch
    items = list(batch.items())
    rc = rc_order(list(batch.values()), dual, end)
    uses = [0]*inst.N
    keep = {}
    for t, j in enumerate(np.argsort(rc, kind='stable')):
        if t%2048 == 0:
            check(end)
        key, item = items[j]
        r = item[1]
        if any(uses[v] < 5 for v in r):
            keep[key] = item
            for v in r:
                uses[v] += 1
    return keep


def trim_pool(inst, pool, dual, best, limit, end):
    """Keep a low reduced-cost working set on dense pricing problems.
    This restriction is reversible: pricing may generate a route again."""
    items = list(pool.values())
    rc = rc_order(items,dual,end)
    retained = {}
    for k,i in enumerate(np.argsort(rc,kind='stable')[:limit]):
        if not k%4096:
            check(end)
        cost,r = items[i]
        remember(retained,r,cost)
    for r in best.routes:
        remember(retained,r,sol_cost(inst,[r]))
    for v in range(1,inst.N):
        remember(retained,(v,),2*inst.D[0][v])
    pool.clear()
    pool.update(retained)


def column_generation(inst, pool, best, max_len, end, price_until, seed):
    """Primal simplex column generation. Truncated pricing is only a
    search heuristic. An exhaustive pass gives a valid dual certificate."""
    m = inst.N-1
    tol = m*2.e-6
    master = Master(inst, list(pool.values()), end)
    rng = np.random.default_rng(seed)
    pricer = None
    width = min(5000, 5*m)
    fine = False
    certified = -math.inf
    dual = None
    for it in range(48):
        if dual is not None and time.monotonic() >= price_until:
            break
        try:
            lb, dual, x = master.solve(best, min(time.monotonic()+2.5, end))
            report('lp', it, len(master.items), round(lb, 4), best.cost)
            if time.monotonic() >= price_until:
                break
            if len(master.items)>max(32000,90*m):
                trim_pool(inst,pool,dual,best,16*m,price_until)
                master = Master(inst,list(pool.values()),price_until)
                continue
            if len(pool)>max(110000,150*m):
                trim_pool(inst,pool,dual,best,50*m,price_until)
            if pricer is None:
                pricer = Pricing(inst, 50 if fine else 26, price_until)
            batch = {}
            num, exact = pricer.price(dual, -1.e-6, batch, width, max_len, price_until, rng)
            report('price', len(batch), exact)
            if num:
                master.update(select_priced(inst, batch, dual, price_until), price_until)
                for c, r in batch.values():
                    remember(pool, r, c)
            if not exact and num <= max(2,m//30) and width < min(45*m,18000):
                width = min(18000, width*3)
                if not fine:
                    fine = True
                    pricer = None
                continue
            if not num:
                base = sum(dual)
                if exact:
                    best.lower = base - tol
                    if best.cost-1 < best.lower:
                        best.proved.set()
                        return [], None, math.inf
                # Enumerate enough additional columns to allow integer
                # repair, including all columns inside a small exact gap.
                gap = max(0., best.cost - 1 - base) + 3*tol
                radius = min(gap, best.cost/max(1,m)*.25 + tol)
                extra, complete = pricer.price(dual, radius, pool,
                            min(28000,4*width), max_len, price_until, rng, True)
                report('repair columns',extra,complete,'radius',round(radius,3))
                if complete and exact:
                    certified = radius - tol
                break
        except OutOfTime:
            break
    check(end)
    items = list(pool.values())
    if dual is None:
        return items, None, -math.inf
    rc = rc_order(items, dual, end)
    order = np.argsort(rc,kind='stable')
    return [items[i] for i in order], rc[order], certified


def fractional_core(inst, items, best, end, seed):
    """Strengthen the relaxation with subset rows, then sample adjacent
    bases. Frequent columns and their LP substitutes form small IPs."""
    h = solver_model(inst, items, end)
    h.setOptionValue('presolve','off')
    h.setOptionValue('solver','simplex')
    h.setOptionValue('simplex_strategy',1)
    rng = np.random.default_rng(seed+37)
    cuts = {}
    pairs = {}
    rows = {}
    scores = np.zeros(len(items))
    for i in range(16):
        if not run_model(h, end):
            raise OutOfTime
        sol = h.getSolution()
        x = np.asarray(sol.col_value)
        extract(x,items,best)
        scores += x
        if best.proved.is_set():
            raise OutOfTime
        if i%5==4:
            report('sep',i,len(cuts),h.getObjectiveValue())
        if i == 15 or time.monotonic()+.03 >= end:
            break
        added = separate_triples(h,items,x,pairs,cuts,end)
        if (i >= 4 or not added) and not subset_rows(h,items,x,rows,cuts,end,2) and not added:
            break
    base = h.getObjectiveValue()
    rc = np.asarray(sol.col_dual)
    report('cuts',len(cuts),'bound',round(base,3),'nz',(x>1.e-6).sum())
    prices = np.asarray(sol.row_dual)
    price_rows = list(cuts)
    score = x*3. + scores/(i+1)
    root = h.getBasis()
    for attempt in range(2):
        if time.monotonic() >= end or best.proved.is_set():
            break
        active = []
        while h.getObjectiveValue() < best.cost - .9999 and time.monotonic()+.025 < end:
            w = np.asarray(h.getSolution().col_value)
            frac = np.flatnonzero((w>1.e-6)&(w<.999999))
            if not len(frac):
                extract(w,items,best)
                break
            score += w*.032
            if (len(active)%5 == 1 or len(frac)<65) and (
                    subset_rows(h,items,w,rows,cuts,end,2) or
                    separate_triples(h,items,w,pairs,cuts,end)):
                if not run_model(h,end):
                    break
                continue
            noise = (attempt%4)*.065
            rank = w[frac] + noise*rng.random(len(frac))
            top = frac[np.argmax(rank)]
            chosen = [top]
            if w[top] > .875:
                chosen = list(frac[w[frac] >= max(.87, w[top]-.05)])[:7]
            active.extend(chosen)
            h.changeColsBounds(len(chosen), np.asarray(chosen,np.int32),
                               np.ones(len(chosen)),np.ones(len(chosen)))
            if not run_model(h,end):
                break
        report('dive',attempt,len(active),round(h.getObjectiveValue(),3),best.cost)
        if not active or best.proved.is_set():
            break
        h.changeColsBounds(len(active),np.asarray(active,np.int32),np.zeros(len(active)),
                           np.full(len(active),np.inf))
        if len(root.row_status) == h.getNumRow():
            h.setBasis(root)
        if not run_model(h,end):
            break
        root = h.getBasis()
        rc = np.asarray(h.getSolution().col_dual)
        prices = np.asarray(h.getSolution().row_dual)
        price_rows = list(cuts)
        score += np.asarray(h.getSolution().col_value)
    return rc, score, prices, price_rows


def agreement_search(inst, ordered, ranked, quality, useful, best, end, seed, launch):
    """LP-guided large-neighbourhood search. Perturb the LP towards the
    current integer solution. Freeze most routes on which the two agree and
    recombine LP alternatives on the remaining requests."""
    rng = np.random.default_rng(seed+173)
    m = inst.N-1
    count = min(5*m, len(ranked))
    core = {}
    for c,r in chain(ranked[:count],ordered[:2*m]):
        remember(core,r,c)
    for r in best.routes:
        remember(core,r,sol_cost(inst,[r]))
    items = list(core.values())
    h = solver_model(inst,items,end)
    h.setOptionValue('presolve','off')
    h.setOptionValue('solver','simplex')
    h.setOptionValue('simplex_strategy',1)
    add_cuts(inst,h,items,useful,end)
    rows, pairs = {}, {}
    cuts = {s:i for i,s in enumerate(useful)}
    costs = np.array([c for c,r in items],float)
    pos = {key:i for i,key in enumerate(core)}
    cols = np.arange(len(items), dtype=np.int32)
    freq = np.asarray([quality.get(key,0.) for key in core])
    freq /= max(1.,freq.max())
    scale = best.cost/m
    strength = .009*scale
    for it in range(46):
        if it == 7:
            launch()
        stop = best.search_limit(end)
        if best.proved.is_set() or time.monotonic()+.10 >= stop:
            return
        incumbent = list(best.routes)
        idx = np.array([pos.get(frozenset(r),-1) for r in incumbent])
        valid = idx>=0
        if not valid.all():
            # A second search can introduce new columns. The integer
            # repair still includes all of the incumbent, even new trips.
            idx[~valid] = 0
        y = costs.copy()
        alpha = strength * (.5,0.,.9,.02,1.1,0.)[it%6]
        pref = freq[idx]*valid + rng.uniform(0.,rng.uniform(.30,1.6),len(idx))
        nfix = int(len(idx)*rng.uniform(.18,.38))
        fixed = np.argsort(-pref)[:nfix]
        bonus = rng.uniform(.1,1.9,len(idx))*alpha
        bonus[fixed] += 2.*scale
        y[idx[valid]] -= bonus[valid]
        h.changeColsCost(len(items), cols, y)
        if not run_model(h,stop):
            return
        for step in range(3):
            sol = h.getSolution()
            x = np.asarray(sol.col_value)
            extract(x,items,best)
            if best.proved.is_set():
                return
            if step==2 or not (subset_rows(h,items,x,rows,cuts,stop,2) or
                               separate_triples(h,items,x,pairs,cuts,stop)):
                break
            if not run_model(h,stop):
                return
        agreement = x[idx]*valid
        variable = np.flatnonzero(agreement<.999999)
        size = len(variable)
        freq = freq*.88 + x*.12
        if size > len(idx)*.60:
            strength = min(strength*1.25,.021*scale)
        if size < len(idx)*.18:
            strength = max(strength*.78,.001*scale)
            if size == 0:
                continue
        # Release some near-integral routes as well, so that an integer
        # completion need not use the LP support exclusively.
        priority = agreement + .17*rng.random(len(idx)) + .10*freq[idx]
        target = min(len(idx), max(7,int(size+rng.uniform(.02,.15)*len(idx))))
        target = min(target, max(8,int(len(idx)*rng.uniform(.43,.63))))
        free = set(chain.from_iterable(incumbent[i] for i in np.argsort(priority)[:target]))
        reduced = np.asarray(sol.col_dual)
        order = np.lexsort((-freq, np.round(reduced,7)))
        partial = [items[j] for j in order[:int(m*rng.uniform(3.,7.))]
                   if free.issuperset(items[j][1])]
        if not partial:
            continue
        t = time.monotonic()
        before = best.cost
        done = sp_solve_highs(inst,partial,best,min(stop,t+.5+it%3*.24),
                              useful if len(partial)>m*2 and it%2==0 else ())
        report('agree',it,size,target,len(partial),round(alpha,3),done,before,best.cost)


def cut_costs(inst, items, dual, cuts, end):
    """Reduced costs, including the floor(|S intersect route|/2) rows.
    Invert the short routes once rather than scan every route for every cut.
    """
    delta = rc_order(items, dual, end)
    hits = [[] for _ in range(inst.N)]
    for j, (_, r) in enumerate(items):
        if not j % 4096:
            check(end)
        for v in r:
            hits[v].append(j)
    for s, y in zip(cuts, dual[inst.N:]):
        if y >= 0:
            continue
        check(end)
        counts = np.bincount(list(chain.from_iterable(hits[v] for v in s)))
        cols = np.flatnonzero(counts >= 2)
        delta[cols] -= y * (counts[cols] // 2)
    return delta


def reprice(inst, ordered, ranked, cuts, best, max_len, end, seed):
    """Reopen pricing after the LP dives. Restricted LP prices can be very
    unstable. First restore cheap columns from the full pool, then search
    outside that pool. With nonpositive multipliers for the inequalities,
    ignoring their nonnegative penalties in the path DP is optimistic.
    """
    m = inst.N-1
    pool = {}
    for c,r in chain(ordered[:10*m], ranked[:4*m]):
        remember(pool,r,c)
    for r in best.routes:
        remember(pool,r,sol_cost(inst,[r]))
    master = Master(inst, list(pool.values()), end)
    add_cuts(inst,master.h,master.items,cuts,end)
    rng = np.random.default_rng(seed+271)
    outside = ordered[10*m:]
    oracle = None
    owner = getattr(best, 'global_best', best)
    tol = m * 2.e-6

    def restore(routes, dual):
        if not routes:
            return False
        rc = cut_costs(inst,routes,dual,cuts,end)
        negative = np.flatnonzero(rc < -1.e-6)
        if not len(negative):
            return False
        new = {}
        for j in negative[np.argsort(rc[negative],kind='stable')[:m]]:
            c,r = routes[j]
            remember(new,r,c)
        master.update(new,end,cuts)
        pool.update(new)
        return True

    for step in range(14):
        check(end)
        if best.proved.is_set():
            raise OutOfTime
        _, dual, x = master.solve(best,end)
        # HiGHS can return tiny positive prices on <= rows.
        dual[m+1:] = [min(0., y) for y in dual[m+1:]]
        if restore(outside,dual):
            continue
        if oracle is None:
            oracle = Pricing(inst,50,end)
        value = sum(dual[1:m+1]) + sum(y*(len(s)//2) for y,s in zip(dual[m+1:],cuts))
        batch = {}
        width = min(26000, max(1500,45*m))
        _, complete = oracle.price(dual[:m+1],-1.e-6,batch,width,max_len,end,rng)
        if restore(list(batch.values()),dual):
            continue
        if complete:
            owner.lower = max(owner.lower,value-tol)
            if owner.cost - 1 < owner.lower:
                owner.proved.set()
                raise OutOfTime
        support = {frozenset(master.items[j][1]): float(x[j])
                   for j in np.flatnonzero(x>1.e-6)}
        # Even a truncated second pass can add useful integer alternatives.
        radius = max(tol,min(best.cost-1-value+3*tol, .26*best.cost/m))
        _, full = oracle.price(dual[:m+1],radius,batch,width,max_len,end,rng,True)
        for k,(c,r) in enumerate(ordered):
            if not k % 4096:
                check(end)
            remember(pool,r,c)
        old_len = len(pool)
        for k,(c,r) in enumerate(batch.values()):
            if not k % 4096:
                check(end)
            remember(pool,r,c)
        items = list(pool.values())
        rc = cut_costs(inst,items,dual,cuts,end)
        order = np.argsort(rc,kind='stable')
        report('reprice',step,round(value,3),complete,full,len(batch),old_len,len(items))
        if complete:
            # Every trip in an improving integer partition must fit in
            # the gap, even if the positive-cost pass was beam limited.
            ceiling = owner.cost-1-value+2*tol
            order = order[rc[order] <= ceiling]
        new_rank = [items[j] for j in order]
        if complete and full and ceiling < radius and len(new_rank) <= 6*m:
            if sp_solve_highs(inst,new_rank,best,end,cuts):
                owner.proved.set()
                raise OutOfTime
        if complete:
            owner.repriced = time.monotonic()
        return new_rank,support
    return None


def local_mips(inst, ordered, ranked, quality, support, best, end, seed, useful, max_len):
    """Fix complete routes shared with a strong relaxation. Alternate with
    geographic neighbourhoods, expanding to include rarer columns."""
    rng = random.Random(seed+789)
    m = inst.N-1
    scale = max(quality.values(), default=1.)
    for k in range(70):
        if time.monotonic()+.08 >= best.search_limit(end) or best.proved.is_set():
            return
        if k == 6 and useful and max_len and best.search_limit(end)-time.monotonic()>2.:
            stop = best.search_limit(end)
            try:
                result = reprice(inst,ordered,ranked,useful,best,max_len,
                                 min(stop-.6,time.monotonic()+3.8),seed)
            except OutOfTime:
                result = None
            if best.proved.is_set():
                return
            if result is not None:
                ranked, votes = result
                quality = {key: val/scale for key,val in quality.items()}
                for key,val in votes.items():
                    quality[key] = quality.get(key,0.) + 1.5*val
                scale = max(quality.values(), default=1.)
                ordered = ranked
        if k and k%8 == 0 and support:
            # Combine the fractional support of multiple dives with the
            # current low reduced-cost alternatives.
            entrants = support + ordered[:int(m*(1.+k%3*.5))]
            sp_solve_highs(inst,entrants,best,min(best.search_limit(end),time.monotonic()+1.4))
            continue
        routes = list(best.routes)
        if k%3 == 1:
            row = inst.D[rng.randrange(1,inst.N)]
            routes.sort(key=lambda r: min(row[v] for v in r))
            size = int(len(routes)*rng.uniform(.32,.57))
            pool = ordered[:m*20]
        else:
            noise = rng.choice((.13,.28,.5,.8))
            routes.sort(key=lambda r: (quality.get(frozenset(r),0.)/scale + noise*rng.random()))
            size = int(len(routes)*rng.uniform(.52,.76))
            pool = (ranked if k%2==0 else ordered)[:int(m*rng.uniform(5.,13.))]
        free = set(chain.from_iterable(routes[:max(2,size)]))
        core = [pair for pair in pool if free.issuperset(pair[1])]
        old = best.cost
        if not core:
            continue
        done = sp_solve_highs(inst,core,best,min(best.search_limit(end),time.monotonic()+.65+k%4*.24))
        if k<4 or old>best.cost:
            report('local',k,len(core),done,best.cost)


def refine(inst, ordered, rc, certified, best, end, seed, workers, max_len=None):
    """Solve a sequence of reversible, reduced cost and LP support
    restrictions, always with a complete MIP start."""
    m = inst.N-1
    # Only the original dual objective can be combined with the original
    # reduced costs. The other trajectory can later improve best.lower.
    price_bound = best.lower
    start = time.monotonic()
    if best.proved.is_set():
        return True
    if start+.025 >= end or not ordered:
        return False
    # If enumeration reached the full integer improvement gap, there
    # is no reason to try heuristic cores before a small complete model.
    if rc is not None and best.cost-1 < best.lower + certified:
        needed = int(np.searchsorted(rc, best.cost-1-best.lower, side="right"))
        if needed <= 12*m:
            return sp_solve_highs(inst, ordered[:needed], best, end)
    count = min(len(ordered), m*10)
    seen = {}
    for c,r in ordered[:count]:
        remember(seen,r,c)
    for r in best.routes:
        remember(seen,r,sol_cost(inst,[r]))
    for i in range(1,inst.N):
        remember(seen, (i,), 2*inst.D[0][i])
    items = list(seen.values())
    lp_end = min(end-.04, start+min(6.5,(end-start)*.46))
    useful = []
    try:
        reduced, score, prices, cuts = fractional_core(inst,items,best,lp_end,seed)
        quality = {frozenset(items[i][1]):float(score[i]) for i in np.flatnonzero(score>1.e-6)}
        # Reconsider omitted columns at the dual prices *after* cutting.
        # A column can go from expensive to necessary after the parity rows.
        extra = ordered[count:30*m]
        if extra:
            delta = cut_costs(inst,extra,[0.]+prices.tolist(),cuts,end)
            report('reconsider',len(delta),sum(delta<-1.e-5))
            reduced = np.concatenate((reduced,delta))
            items.extend(extra)
        useful = [cuts[i] for i in np.argsort(prices[m:]) if prices[m+i]<-1.e-5]
        ranks = np.argsort(np.round(reduced,7),kind='stable')
        support = [items[i] for i in np.argsort(-score) if score[i]>1.e-5]
        rank_items = [items[i] for i in ranks]
        report('support',len(support),'time',round(time.monotonic()-start,3))
    except OutOfTime:
        rank_items, support, quality = items, [], {}
    if best.proved.is_set():
        return True
    if support:
        core = rank_items[:int(1.9*m)] + support[:m]
        done = sp_solve_highs(inst,core,best,min(end,time.monotonic()+1.1))
        report('cross',len(core),done,best.cost)
    if best.proved.is_set():
        return True

    def neighborhoods(local):
        try:
            local_mips(inst,ordered,rank_items,quality,support,local,end-.12,seed,useful,max_len)
        except OutOfTime:
            pass

    worker = None
    def launch():
        nonlocal worker
        if (worker is None and workers>1 and best.path and not best.proved.is_set()
                and best.search_limit(end)-time.monotonic()>1.2 and len(ordered)>m*2):
            worker = threading.Thread(target=neighborhoods,args=(SearchBranch(best),),daemon=True)
            worker.start()

    try:
        t = time.monotonic()
        try:
            agreement_search(inst,ordered,rank_items,quality,useful,SearchBranch(best),
                             min(t+19.,t+.82*(end-t)),seed,launch)
        except OutOfTime:
            pass
        launch()
        if not worker and not best.proved.is_set():
            neighborhoods(best)
        for k,factor in enumerate((3.5, 6., 10., 16., 24.)):
            left = end-time.monotonic()
            if best.search_limit(end)-time.monotonic() <= .04 or best.proved.is_set():
                break
            size = min(int(factor*m), len(ordered))
            if k<2 and support:
                core = rank_items[:size] + support[:m]
            else:
                core = ordered[:size]
            budget = min((2.,4.,7.,10.,12.)[k],max(.12,left*.6))
            done = sp_solve_highs(inst,core,best,min(best.search_limit(end),time.monotonic()+budget),
                                  useful if k in (0,2,4) else ())
            report('mip',k,len(core),done,best.cost)
            if done and (k>=2 or not support):
                omitted = min(certified, rc[size] if rc is not None and size<len(rc) else math.inf)
                if best.cost-1 < price_bound + omitted:
                    best.proved.set()
                    break
                if size==len(ordered):
                    break
    finally:
        if worker:
            worker.join(.15 if best.proved.is_set() else max(.05,best.search_limit(end)-time.monotonic()+.05))
    return best.proved.is_set()


def distance_bound(inst, end):
    """Every used vehicle has two depot legs. A trip visiting k distinct
    customers also needs at least k-1 non-depot legs between customers."""
    n, C = inst.n, inst.C
    depot = min(inst.raw[0][1:])
    inter = 2*depot
    for i in range(1,n+1):
        if not i%64:
            check(end)
        if not inter:
            break
        row = inst.raw[i]
        inter = min(inter, min(row[1:i],default=inter), min(row[i+1:],default=inter))
    vehicles = 1
    for demand in (inst.dd[1:n+1],inst.pp[n+1:]):
        if C:
            vehicles = max(vehicles, (sum(demand)+C-1)//C)
        # A route cannot hold k or more demands larger than C/k.
        for k in range(2,8):
            vehicles = max(vehicles,(sum(d*k>C for d in demand)+k-2)//(k-1))
    return vehicles*2*depot + (n-vehicles)*inter


def optimize(inst, best, args, end):
    global highspy, np
    check(end)
    n = inst.n
    if n == 1 or best.cost == 0:
        return True
    C = inst.C
    avail = end-time.monotonic()
    limit = min(65000, max(1500, int(12000*avail)))
    nd, dl = count_subsets(inst.dd[1:n+1], C, limit, end)
    npick, pl = count_subsets(inst.pp[n+1:], C, limit, end)
    max_len = dl+pl
    if max_len == 2:
        # Each request must pay at least its depot distance.
        return True
    best.lower = distance_bound(inst,end)
    if best.cost<=best.lower:
        return True
    inst.prepare(end)
    s = Solver(inst, args.seed, end)
    best.offer(s.construct()[0])
    report('construct', best.cost)
    if best.cost <= best.lower:
        return True
    check(end)
    avail = end-time.monotonic()
    pool = {}
    if avail < .45:
        anneal(s,best,pool,end)
        return False
    if (n < 20 and n*n*2**n < min(1.2e7, avail*2.e6)
            and max(sum(inst.dd),sum(inst.pp)) <= C):
        if loose_tour(inst, best, end):
            return True
    import highspy
    import numpy as np
    check(end)
    if nd*npick <= limit:
        stop = time.monotonic()+.40*(end-time.monotonic())
        try:
            if enumerate_routes(inst, pool, stop):
                report('full master', len(pool))
                return complete_master(inst, pool, best, end)
        except OutOfTime:
            pass
        check(end)
    avg = (sum(inst.dd)+sum(inst.pp))/max(1, 2*n*C)
    small_request = min(min(inst.dd[1:n+1]), min(inst.pp[n+1:]))
    work = n*n*max_len
    pricing = (small_request > 0 and C <= 100*small_request
               and max_len <= 24 and work < 4500000)
    if avg < .32:
        best.offer(s.construct(True)[0])
        if best.cost <= best.lower:
            return True
        try:
            sweep(inst,best,pool,time.monotonic()+.08*(end-time.monotonic()))
        except OutOfTime:
            pass
        if best.cost <= best.lower:
            return True
    remain = end-time.monotonic()
    if (avg >= .15 and n > 300 and remain > 1.
            and work > min(4.5e6, max(850000,remain*75000))):
        sectors(inst, best, args, end)
        anneal(s, best, pool, end, .10, 12.)
        return False
    if pricing:
        # Allow the seeded cooling schedule to finish on slower CPUs.
        initial_time = min(.12*remain, n*.009)
        warm_steps = 8*n
        if avg < .32:
            initial_time = max(initial_time, remain*.30)
            warm_steps = None
        anneal(s,best,pool,min(end,time.monotonic()+initial_time),it_limit=warm_steps)
        if best.proved.is_set():
            return True
        add_nearby(inst, pool, end)
        for r in best.routes:
            remember(pool,r,sol_cost(inst,[r]))
        price_until = time.monotonic()+.50*(end-time.monotonic())
        ordered, rc, certified = column_generation(inst,pool,best,max_len,end,price_until,args.seed)
        return refine(inst, ordered, rc, certified, best, end, args.seed,args.workers,max_len)
    # Loose capacities yield long tours. Generate columns with repeated
    # ruin/recreate and reoptimize the integer partition between restarts.
    for epoch in range(4):
        check(end)
        sub_end = time.monotonic()+(end-time.monotonic())/(4-epoch)
        anneal(s, best, pool, time.monotonic()+.78*(sub_end-time.monotonic()),
               .6 if epoch == 0 else .23, 10. if avg > .15 else 16.)
        if best.cost <= best.lower:
            return True
        if avg < .32:
            try:
                polish(inst,best,pool,sub_end)
            except OutOfTime:
                pass
        if len(pool) > len(best.routes) and sub_end-time.monotonic() > .15:
            try:
                candidates = list(pool.values())
                lb, dual, _ = Master(inst,candidates,sub_end).solve(best,sub_end)
                if lb <= best.cost - .99999:
                    order = np.argsort(rc_order(candidates,dual,sub_end))
                    sp_solve_highs(inst,[candidates[j] for j in order[:inst.N*12]],best,sub_end)
            except OutOfTime:
                pass
    return False


def watchdog(deadline):
    time.sleep(max(0., deadline + .5 - time.monotonic()))
    os._exit(0)


def read_instance(path):
    """On very large matrices, defer the quadratic parse until the
    dedicated trips are saved. Parse one row at a time to bound memory."""
    if os.path.getsize(path) > 32*1024*1024:
        import mmap
        import re
        with open(path, 'rb') as f:
            buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        key = re.search(rb'"distance_matrix"\s*:\s*\[', buf)
        if key:
            start = buf.find(b'[', key.end())
            close = buf.find(b']', start)
            end = close
            spans = [(start, close+1)]
            while end >= 0:
                pos = end+1
                while pos < len(buf) and buf[pos] in b' \n\r\t':
                    pos += 1
                if buf[pos:pos+1] != b',':
                    break
                start = buf.find(b'[',pos+1)
                end = buf.find(b']',start)
                spans.append((start,end+1))
            if end >= 0 and buf[pos:pos+1] == b']':
                data = json.loads(buf[:key.end()]+buf[pos:])
                if len(spans) == data["num_customers"]+1:
                    from array import array
                    def rows():
                        try:
                            for left,right in spans:
                                yield array("q", json.loads(buf[left:right]))
                        finally:
                            buf.close()
                    pending = rows()
                    data["distance_matrix"].append(next(pending))
                    return Inst(data), pending
        buf.close()
    with open(path) as f:
        return Inst(json.load(f)), ()


def main():
    args = parse_args()
    limit = args.time_limit
    deadline = T0 + limit - max(3.5, .08*limit)
    inst, pending = read_instance(args.instance)
    best = Best(inst, args.output)
    best.offer([(i, inst.n+i) for i in range(1, inst.n+1)])
    threading.Thread(target=watchdog, args=(deadline,), daemon=True).start()
    report('fallback',best.cost)
    proven = False
    try:
        for row in pending:
            check(deadline-.45)
            inst.raw.append(row)
        proven = optimize(inst, best, args, deadline-.45)
    except OutOfTime:
        pass
    except Exception as e:
        if os.environ.get('VRP_DEBUG'):
            raise
        print('Optimization stopped:', repr(e), file=sys.stderr)
    print('objective',best.cost,'routes',len(best.routes),'optimal' if proven else 'feasible',
          'time',round(time.monotonic()-T0,3), flush=True)


if __name__ == "__main__":
    main()
