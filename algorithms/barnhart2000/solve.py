import time
t0 = time.monotonic()

import argparse
import json
import math
import os
import random
import threading
from collections import defaultdict
from heapq import heappop, heappush
from itertools import chain

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

now = time.monotonic
INF = math.inf
TRACE = False


def log(*args):
    if TRACE:
        print(round(now() - t0, 3), *args, flush=True)


class Finished(Exception):
    pass


def check_time():
    if now() >= stop:
        raise Finished


def watchdog():
    time.sleep(max(0., deadline + .5 - now()))
    os._exit(0)


def publish(obj, items):
    tmp = output + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"objective_value": obj, "commodities": items}, f,
                  allow_nan=False, separators=(',', ':'))
    os.replace(tmp, output)


def shortest(adj, s, t, d, rem, weights, limit=INF):
    """Dijkstra with arc eligibility and an optional price ceiling."""
    dist = [INF] * len(adj)
    prev = [None] * len(adj)
    dist[s] = 0
    queue = [(0, s)]
    while queue:
        if len(adj) > 1000:
            check_time()
        r, u = heappop(queue)
        if r != dist[u]:
            continue
        if u == t:
            path = []
            while u != s:
                u, a = prev[u]
                path.append(a)
            return r, tuple(reversed(path))
        for v, a in adj[u]:
            if rem[a] >= d:
                w = r + weights[a]
                if w < dist[v] and w < limit:
                    dist[v] = w
                    prev[v] = (u, a)
                    heappush(queue, (w, v))
    return INF, ()


def to_integer_units(x, y):
    """Preserve exact decimal rescalings of otherwise integral data."""
    if all(isinstance(v, int) for v in chain(x, y)):
        return x, y
    for mult in (1, 10, 100, 1000, 10000, 100000, 1000000):
        if all(abs(v*mult-round(v*mult)) < 1e-9 and abs(v*mult) <= 1e10
               and (not v or round(v*mult)) for v in chain(x, y)):
            return [round(v*mult) for v in x], [round(v*mult) for v in y]
    return x, y


class Network:
    def __init__(self, data, initial):
        network = data["network"]
        arcs = network["arcs"]
        nodes = {v: i for i, v in enumerate(network["nodes"])}
        self.n, self.m = len(nodes), len(arcs)
        self.edges = [{"from": a["from_node"], "to": a["to_node"],
                       "arc_id": a["arc_id"]} for a in arcs]
        self.cap = [a["capacity"] for a in arcs]
        self.cost = [a["cost"] for a in arcs]
        self.free = not any(self.cost)
        self.adj = [[] for _ in nodes]
        self.rev = [[] for _ in nodes]
        self.tail, self.head = [], []
        for j, e in enumerate(self.edges):
            u, v = nodes[e["from"]], nodes[e["to"]]
            self.tail.append(u)
            self.head.append(v)
            if u != v and self.cap[j] > 0:
                self.adj[u].append((v, j))
                self.rev[v].append((u, j))
        C = data["commodities"]["commodity_list"]
        self.K = len(C)
        self.ids = [c["commodity_id"] for c in C]
        self.s = [nodes[c["origin"]] for c in C]
        self.t = [nodes[c["destination"]] for c in C]
        self.d = [c["demand"] for c in C]
        self.reject = [c["artificial_arc_cost"] for c in C]
        self.bandwidth, self.link_cost = self.d, self.cost
        self.penalty, self.capacity = self.reject, self.cap
        self.d, self.cap = to_integer_units(self.d, self.cap)
        self.reject, self.cost = to_integer_units(self.reject, self.cost)
        raw = [r * d for r, d in zip(self.reject, self.d)]
        # Use small, exact integer objective coefficients whenever possible.
        self.integral = all(isinstance(v, int) for v in chain(raw, self.d, self.cost))
        self.unit = 1
        if self.integral:
            self.unit = math.gcd(math.gcd(*raw),
                                 math.gcd(*self.cost) * math.gcd(*self.d)) or 1
        self.p = [v / self.unit for v in raw]
        if self.integral and all(isinstance(b, int) for b in self.cap):
            # Divide out bandwidth units. No arc can use its remainder.
            factor = math.gcd(*self.d)
            if factor > 1:
                self.d = [d//factor for d in self.d]
                self.cap = [b//factor for b in self.cap]
                self.cost = [v*factor for v in self.cost]
                self.reject = [v*factor for v in self.reject]
        self.total = sum(self.p)
        self.value, self.gain = initial, 0.
        self.best = [()] * self.K
        self.ub = INF
        self.rng = random.Random(7189)
        self.live = [k for k in range(self.K) if self.p[k] > 0
                     and self.s[k] != self.t[k] and self.adj[self.s[k]]
                     and self.rev[self.t[k]]]
        self.pool = [dict() for _ in C]
        self.pressure = [0.] * self.m
        self.priority = [0.] * self.K

    def profit(self, k, path):
        if self.free:
            return self.p[k]
        return self.p[k] - self.d[k] * sum(self.cost[a] for a in path) / self.unit

    def save(self, paths):
        """Independently check integrality, continuity, capacity and objective."""
        if len(paths) != self.K:
            return
        left = self.capacity[:]
        obj = 0.
        gain = 0.
        for k, path in enumerate(paths):
            d = self.bandwidth[k]
            if not path:
                obj += float(self.penalty[k]) * float(d)
                continue
            u = self.s[k]
            seen = {u}
            for a in path:
                if self.tail[a] != u:
                    return
                u = self.head[a]
                if u in seen:
                    return
                seen.add(u)
                left[a] -= d
                if left[a] < -1e-8:
                    return
                obj += float(self.link_cost[a]) * float(d)
            if u != self.t[k]:
                return
            gain += self.profit(k, path)
        if obj < self.value:
            items = [{"commodity_id": self.ids[k], "rejected": not path,
                      "path_arcs": [self.edges[a] for a in path]}
                     for k, path in enumerate(paths)]
            publish(obj, items)
            self.value, self.best, self.gain = obj, list(paths), gain
            log("saved", obj, "gain", gain)

    def proven(self):
        return self.ub < self.gain + (1 - 1e-6 if self.integral else 0.) or (
            self.ub <= self.gain + 1e-9)

    def route(self, k, rem, prices):
        return shortest(self.adj, self.s[k], self.t[k], self.d[k], rem, prices)[1]

    def greedy(self, order, paths, rem, weights, end=INF):
        for k in order:
            if now() >= end:
                break
            check_time()
            if paths[k]:
                continue
            path = self.route(k, rem, weights)
            if path and self.profit(k, path) > 0:
                paths[k] = path
                for a in path:
                    rem[a] -= self.d[k]
                self.pool[k][path] = None
        self.save(paths)

    def construct(self, huge):
        # One independent cheapest path gives an upper bound on potential
        # savings, and its load estimates the congestion on each link.
        first = self.best[:]
        weights = [1] * self.m if self.free else self.cost
        live = []
        ub = 0.
        for k in self.live:
            check_time()
            path = self.route(k, self.cap, weights)
            if path and self.profit(k, path) > 0:
                first[k] = path
                ub += self.profit(k, path)
                live.append(k)
                self.pool[k][path] = None
                for a in path:
                    self.pressure[a] += self.d[k] / self.cap[a]
        self.live, self.ub = live, ub
        if not live:
            return
        self.tightness = sum(self.pressure) / max(1, self.m)
        for k in live:
            path = first[k]
            deg = min(len(self.adj[self.s[k]]), len(self.rev[self.t[k]]))
            self.priority[k] = (self.profit(k, path) * (1 + .35 / deg)
                                / (self.d[k] ** .75 * len(path) ** .86))
        order = sorted(live, key=self.priority.__getitem__, reverse=True)
        for r in range(2 if huge else 4):
            check_time()
            if r == 1:
                order = sorted(live, key=lambda k: self.profit(k, first[k]) /
                               (self.d[k] ** .9 * sum(.5 + self.pressure[a] ** .65
                                                      for a in first[k])), reverse=True)
            elif r == 2:
                order = sorted(live, key=lambda k: self.p[k] /
                               (len(first[k]) ** .45 * (1 + len(self.adj[self.s[k]]) +
                                                         len(self.rev[self.t[k]])) ** .25),
                               reverse=True)
            elif r == 3:
                self.rng.shuffle(order)
                order.sort(key=lambda k: self.priority[k]*self.rng.uniform(.5, 1.5),
                           reverse=True)
            if self.free:
                weights = [1 + (.1, .7, .25, .4)[r]*z + self.rng.random()*.18
                           for z in self.pressure]
            self.greedy(order, [()] * self.K, self.cap[:], weights)
            if self.proven():
                return

    def enumerate_small(self):
        """Try exhaustive simple-path enumeration, abandoning large trees."""
        end = min(stop, now() + min(.6, .05 * (stop - now())))
        if self.n > 500 or len(self.live) > 5000:
            return False
        if self.m > 1.8*self.n and self.m*len(self.live) > 10000:
            return False
        size = count = steps = 0
        for k in self.live:
            if now() >= end:
                return False
            t, d = self.t[k], self.d[k]
            seen = {self.s[k]}
            path = []

            def visit(u, cost):
                nonlocal size, count, steps
                steps += 1
                if steps % 512 == 0 and (steps > 350000 or now() >= end):
                    return False
                if u == t:
                    count += 1
                    size += len(path)
                    self.pool[k][tuple(path)] = None
                    return count < 10000 and size < 220000 and len(self.pool[k]) < 600
                for v, a in self.adj[u]:
                    if v not in seen and self.cap[a] >= d and cost+self.cost[a] < self.reject[k]:
                        seen.add(v)
                        path.append(a)
                        if not visit(v, cost+self.cost[a]):
                            return False
                        path.pop()
                        seen.remove(v)
                return True

            if not visit(self.s[k], 0):
                return False
        return True

    def columns(self):
        return [(k, p) for k in self.live for p in self.pool[k]]


def solver():
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 7189)
    h.setOptionValue("mip_abs_gap", 0.)
    h.setOptionValue("mip_rel_gap", 0.)
    return h


def add_rows(h, bounds, starts=(), indices=(), values=()):
    if bounds:
        h.addRows(len(bounds), [-hp.kHighsInf]*len(bounds), bounds,
                  len(values), starts, indices, values)


def add_paths(h, g, cols, cuts=None, binary=False):
    offsets, indices, values, profits = [], [], [], []
    for j, (k, path) in enumerate(cols):
        if j % 512 == 0:
            check_time()
            if len(indices) > 5000000:
                raise Finished
        offsets.append(len(indices))
        profits.append(g.profit(k, path))
        indices.append(g.m + k)
        values.append(1)
        d = g.d[k]
        for a in path:
            indices.append(a)
            values.append(d)
            if cuts:
                for i, specific, common in cuts[a]:
                    w = specific.get(k, common.get(d, 0))
                    if w:
                        indices.append(i)
                        values.append(w)
    n = len(cols)
    h.addCols(n, profits, [0]*n, [1 if binary else hp.kHighsInf]*n,
              len(values), offsets, indices, values)
    if binary:
        h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.ones(n, np.uint8))


def mip(g, cols, seconds, exact=False, cuts=None, fixed=None, root_only=False):
    """Path packing IP. An optimal restricted IP proves nothing outside its pool."""
    check_time()
    if not cols or seconds < .025:
        return False
    h = solver()
    h.setMaximize()
    if root_only and not exact:
        # On a heuristic pool we want rounding and sub-MIPs at the root.
        # Proving a bound by branching here won't tighten the global bound.
        h.setOptionValue("mip_max_nodes", 1)
    cap = g.cap[:]
    if fixed is not None:
        for k, path in enumerate(fixed):
            for a in path:
                cap[a] -= g.d[k]
    bounds = cap + [1]*g.K
    extra = None
    if cuts:
        extra = [[] for _ in cap]
        for a, specific, common, b in cuts:
            extra[a].append((len(bounds), specific, common))
            bounds.append(b)
    add_rows(h, bounds)
    add_paths(h, g, cols, extra, binary=True)
    warm = np.array([float(g.best[k] == p) for k, p in cols])
    h.setSolution(len(cols), np.arange(len(cols), dtype=np.int32), warm)

    def accept(x):
        if len(x) != len(cols):
            return
        paths = fixed[:] if fixed is not None else [()]*g.K
        for j in np.flatnonzero(np.asarray(x) > .5):
            k, path = cols[j]
            if paths[k] or abs(x[j] - 1) > 1e-5:
                return
            paths[k] = path
        g.save(paths)

    return run_ip(h, g, seconds, accept, exact)


def run_ip(h, g, seconds, accept, exact):
    """Stream incumbents. Only a model that covers all improving choices
    can establish global optimality on reaching zero MIP gap.
    """
    def improved(e):
        accept(e.data_out.mip_solution)
        if g.proven() or now() >= stop:
            e.interrupt()

    budget = min(seconds, stop - now() - .05)
    if budget <= .01:
        return False
    h.cbMipImprovingSolution += improved
    h.setOptionValue("time_limit", budget)
    h.run()
    sol = h.getSolution()
    if sol.value_valid:
        accept(sol.col_value)
    info = h.getInfo()
    log("IP", h.getNumCol(), exact, info.objective_function_value, info.mip_dual_bound,
        info.mip_node_count)
    h.clearCallbacks()
    if g.proven():
        raise Finished
    if (exact and sol.value_valid and info.mip_gap <= 1e-9
            and g.gain + 1e-6 >= info.objective_function_value):
        raise Finished
    return info.mip_gap <= 1e-9


def arc_ip(g, pr, gap, end):
    """Exact alternative when there are many paths but few usable arcs.

    A path improving the incumbent cannot pay more than its reduced-cost
    budget, even if every other choice has zero reduced cost. Keep arcs
    consistent with that budget, plus the incumbent for a feasible start.
    """
    def distances(adj, src, sink, weights, d, limit):
        dist = [INF]*g.n
        dist[src] = 0.
        queue = [(0., src)]
        while queue:
            r, u = heappop(queue)
            if r != dist[u] or u == sink:
                continue
            for v, a in adj[u]:
                val = r+weights[a]
                if g.cap[a] >= d and val < dist[v] and val <= limit:
                    dist[v] = val
                    heappush(queue, (val, v))
        return dist

    if now() >= end-.2:
        return
    offsets, ind, values, profits, warm, lower = [], [], [], [], [], []
    rhs = g.cap[:]
    extra = [[] for _ in g.cap]
    for a, specific, common, b in pr.active:
        extra[a].append((len(rhs), specific, common))
        rhs.append(b)
    first_bal = len(rhs)
    blocks = []
    for k in g.live:
        check_time()
        if now() >= end-.15 or len(profits) > 25000:
            return
        s, t, d = g.s[k], g.t[k], g.d[k]
        weights = pr.weights(k)
        budget = g.p[k] - pr.beta[k] + gap + 1e-6
        fwd = distances(g.adj, s, t, weights, d, budget)
        back = distances(g.rev, t, s, weights, d, budget)
        old = set(g.best[k])
        arcs = [a for a, (u, v) in enumerate(zip(g.tail, g.head))
                if a in old or (u != t and v != s and u != v and g.cap[a] >= d
                                and fwd[u]+weights[a]+back[v] <= budget)]
        if not arcs:
            continue
        # Each flow equation has one unit of supply/demand when y=1.
        row = {s: len(rhs), t: len(rhs)+1}
        rhs.extend((0., 0.))
        blocks.append((k, len(profits), arcs))
        offsets.append(len(ind))
        profits.append(g.p[k])
        warm.append(int(bool(old)))
        lower.append(int(bool(old) and pr.beta[k] > gap))
        ind.extend((row[s], row[t]))
        values.extend((-1, 1))
        for a in arcs:
            offsets.append(len(ind))
            profits.append(-g.cost[a]*d/g.unit)
            warm.append(int(a in old))
            lower.append(0)
            u, v = g.tail[a], g.head[a]
            for node in (u, v):
                if node not in row:
                    row[node] = len(rhs)
                    rhs.append(0.)
            ind.extend((a, row[u], row[v]))
            values.extend((d, 1, -1))
            for i, specific, common in extra[a]:
                w = specific.get(k, common.get(d, 0))
                if w:
                    ind.append(i)
                    values.append(w)
    n = len(profits)
    if n == 0:
        return
    log("arc IP variables", n)
    h = solver()
    h.setMaximize()
    h.addRows(len(rhs), [-hp.kHighsInf]*first_bal + [0]*(len(rhs)-first_bal),
              rhs, 0, [], [], [])
    h.addCols(n, profits, lower, [1]*n, len(ind), offsets, ind, values)
    order = np.arange(n, dtype=np.int32)
    h.changeColsIntegrality(n, order, np.ones(n, np.uint8))
    h.setSolution(n, order, warm)

    def accept(x):
        if len(x) != n:
            return
        paths = [()]*g.K
        # A binary flow may also contain circulations. Extract only an s-t path.
        for k, start, arcs in blocks:
            if x[start] < .5:
                continue
            out = defaultdict(list)
            for j, a in enumerate(arcs, start+1):
                if x[j] > .5:
                    out[g.tail[a]].append(a)
            s, t = g.s[k], g.t[k]
            queue = [s]
            prev = {s: -1}
            for u in queue:
                if t in prev:
                    break
                for a in out[u]:
                    v = g.head[a]
                    if v not in prev:
                        prev[v] = a
                        queue.append(v)
            if t not in prev:
                return
            path = []
            while t != s:
                a = prev[t]
                path.append(a)
                t = g.tail[a]
            paths[k] = tuple(reversed(path))
        g.save(paths)

    run_ip(h, g, end-now(), accept, True)


def type_cuts(ds, b):
    """Small integer inequalities valid for any multiset of demands fitting b."""
    def extend(i, rhs, weights, dp):
        if i == len(ds):
            if (dp[b] == rhs and math.gcd(rhs, *weights) == 1 and
                    all(w + dp[b-d] == rhs for d, w in zip(ds, weights)) and
                    any(w*b > rhs*d for d, w in zip(ds, weights))):
                yield dict(zip(ds, weights)), rhs
            return
        d = ds[i]
        upper = min((rhs-dp[b-j]) // (j//d) for j in range(d, b+1, d))
        for w in range(dp[d], upper+1):
            nxt = dp[:]
            for j in range(d, b+1):
                nxt[j] = max(nxt[j], w+nxt[j-d])
            yield from extend(i+1, rhs, weights+[w], nxt)
    for rhs in range(1, 6):
        yield from extend(0, rhs, [], [0]*(b+1))


def patterns(ds, b):
    """Maximal feasible subsets of a small fractional support."""
    def visit(i, rem, skip, selected):
        if i == len(ds):
            if rem < skip and len(selected) > 1:
                yield selected
            return
        if ds[i] <= rem:
            yield from visit(i+1, rem-ds[i], skip, selected+(i,))
        yield from visit(i+1, rem, min(skip, ds[i]), selected)
    return list(visit(0, b, b+1, ()))


def lift(ds, b, weights, others):
    # Assign each new size the largest weight valid for arbitrarily many
    # copies of that size. The DP also checks the rounded separating cut.
    dp = [0] * (b+1)
    for d, w in zip(ds, weights):
        for j in range(b, d-1, -1):
            dp[j] = max(dp[j], dp[j-d]+w)
    rhs = dp[b]
    common = {}
    for d in others:
        if d <= b:
            w = min((rhs-dp[b-j])//(j//d) for j in range(d, b+1, d))
            if w > 0:
                common[d] = w
                for j in range(d, b+1):
                    dp[j] = max(dp[j], dp[j-d]+w)
    return common, rhs


class Master:
    def __init__(self, g, complete):
        self.g = g
        self.complete = complete
        self.h = solver()
        self.h.setMaximize()
        self.cuts = [[] for _ in g.cap]
        self.bounds = g.cap + [1]*g.K
        self.cols = []
        self.usage = [[] for _ in g.cap]
        self.sizes = sorted(set(g.d[k] for k in g.live), reverse=True)
        self.strong = (g.integral and len(self.sizes) <= 24 and
                       all(isinstance(b, int) for b in g.cap))
        self.patterns = {}
        self.last = [None]*g.m
        if self.strong and len(self.sizes) <= 6:
            cache = {}
            for a, b in enumerate(g.cap):
                if b <= 0 or b > 64:
                    continue
                check_time()
                if b not in cache:
                    ds = [d for d in reversed(self.sizes) if d <= b]
                    cache[b] = list(type_cuts(ds, b)) if ds else []
                for w, rhs in cache[b]:
                    self.cuts[a].append((len(self.bounds), {}, w))
                    self.bounds.append(rhs)
        add_rows(self.h, self.bounds)
        self.append(g.columns())

    def append(self, cols):
        if cols:
            add_paths(self.h, self.g, cols, self.cuts)
            for k, path in cols:
                for a in path:
                    self.usage[a].append((k, len(self.cols)))
                self.cols.append((k, path))
                self.g.pool[k][path] = None

    def separate(self, x, end):
        """Separate the individual arc knapsacks in a single block-diagonal LP.

        For current fractional arc users y, maximize w.y subject to w(S)<=1
        for every feasible subset S of those users. Lift the resulting cut
        to every commodity so it remains valid for paths added later.
        """
        g = self.g
        if not self.strong or now() >= end:
            return 0
        jobs, obj, starts, ind = [], [], [], []
        for a, users in enumerate(self.usage):
            b = g.cap[a]
            if b > 300 or b < 1:
                continue
            if now() >= end or len(ind) > 90000:
                break
            support = defaultdict(float)
            for k, j in users:
                if x[j] > 1e-7:
                    support[k] += x[j]
            if (len(support) > 12 or len(support) < 2
                    or sum(g.d[k] for k in support) <= b):
                continue
            if support == self.last[a]:
                continue
            self.last[a] = support
            ids = sorted(support, key=g.d.__getitem__, reverse=True)
            ds = tuple(g.d[k] for k in ids)
            if (ds, b) not in self.patterns:
                if len(self.patterns) > 3000:
                    self.patterns.clear()
                self.patterns[ds, b] = patterns(ds, b)
            jobs.append((a, ids, ds, len(obj)))
            for row in self.patterns[ds, b]:
                starts.append(len(ind))
                ind.extend(j+len(obj) for j in row)
            obj.extend(support[k] for k in ids)
        if not jobs or now() >= end:
            return 0
        sub = solver()
        sub.setMaximize()
        sub.setOptionValue("presolve", "off")
        sub.addCols(len(obj), obj, [0]*len(obj), [1]*len(obj), 0, [], [], [])
        add_rows(sub, [1]*len(starts), starts, ind, [1]*len(ind))
        sub.setOptionValue("time_limit", min(.25, max(.001, end-now())))
        sub.run()
        if sub.getModelStatus() != hp.HighsModelStatus.kOptimal:
            return 0
        z = sub.getSolution().col_value
        bounds, starts, ind, val = [], [], [], []
        for a, ids, ds, i in jobs:
            if now() >= end:
                break
            y, w = obj[i:i+len(ids)], z[i:i+len(ids)]
            if sum(u*v for u, v in zip(y, w)) <= 1.000001:
                continue
            for mul in range(1, 65):
                if all(abs(v*mul-round(v*mul)) < 1e-6 for v in w):
                    break
            weights = [round(v*mul) for v in w]
            common, rhs = lift(ds, g.cap[a], weights, self.sizes)
            if sum(u*v for u, v in zip(y, weights)) <= rhs+1e-6:
                continue
            specific = dict(zip(ids, weights))
            self.cuts[a].append((len(self.bounds), specific, common))
            self.bounds.append(rhs)
            bounds.append(rhs)
            starts.append(len(ind))
            for k, j in self.usage[a]:
                w = specific.get(k, common.get(g.d[k], 0))
                if w:
                    ind.append(j)
                    val.append(w)
        add_rows(self.h, bounds, starts, ind, val)
        return len(bounds)

    def solve_lp(self, end):
        if now() >= end:
            return None
        self.h.setOptionValue("time_limit", self.h.getRunTime() + max(.001, end-now()))
        self.h.run()
        if self.h.getModelStatus() == hp.HighsModelStatus.kOptimal:
            return self.h.getSolution()


class Prices:
    def __init__(self, master, dual):
        g = master.g
        self.g = g
        self.ub = 0.
        self.beta = [0.] * g.K
        self.base = []
        self.corrections = {}
        self.cache = {}
        self.active = []
        for a, rows in enumerate(master.cuts):
            b = max(0., dual[a])
            self.ub += b*g.cap[a]
            self.base.append(b+g.cost[a]/g.unit)
            weights = defaultdict(float)
            for i, specific, common in rows:
                price = dual[i]
                if price <= 0:
                    continue
                rhs = master.bounds[i]
                self.ub += price*rhs
                self.active.append((a, specific, common, rhs))
                for d, w in common.items():
                    weights[d] += w*price
                for k, w in specific.items():
                    diff = w - common.get(g.d[k], 0)
                    if diff:
                        self.corrections.setdefault(k, []).append((a, price*diff))
            if weights:
                self.cache[a] = weights
        self.by_size = {}

    def weights(self, k):
        d = self.g.d[k]
        w = self.by_size.get(d)
        if w is None:
            w = [v*d for v in self.base]
            for a, prices in self.cache.items():
                w[a] += prices.get(d, 0)
            if self.g.m * (len(self.by_size)+1) < 1000000:
                self.by_size[d] = w
        if k in self.corrections:
            w = w[:]
            for a, v in self.corrections[k]:
                w[a] = max(0., w[a]+v)
        return w

    def price(self, master, dual, end):
        g = self.g
        new = []
        for k in g.live:
            if now() >= end:
                return None
            weights = self.weights(k)
            if master.complete:
                dist = min(sum(weights[a] for a in path) for path in g.pool[k])
            else:
                dist, path = shortest(g.adj, g.s[k], g.t[k], g.d[k], g.cap, weights,
                                      g.p[k])
                if (path and dist + dual[g.m+k] < g.p[k]-1e-7
                        and path not in g.pool[k]):
                    new.append((k, path))
            # Repair every assignment dual, including when the current
            # restricted LP still has improving columns.
            self.beta[k] = max(0., g.p[k]-dist)
            self.ub += self.beta[k]
        g.ub = min(g.ub, self.ub)
        return new

    def losses(self, cols):
        g = self.g
        vals = []
        last = -1
        for i, (k, path) in enumerate(cols):
            if i % 1024 == 0:
                check_time()
            if k != last:
                w = self.weights(k)
                last = k
            vals.append(max(0., sum(w[a] for a in path) + self.beta[k] - g.p[k]))
        return vals

    def expand(self, gap, end, max_columns):
        """Enumerate simple paths within a dual-cost budget, pruning each
        extension by shortest distances to the sink. Return true iff complete.
        """
        g = self.g
        if g.n > 500:
            return False
        count = steps = 0
        complete = True
        per = max(8, max_columns*4//len(g.live))
        for k in g.live:
            if now() >= end or count >= max_columns:
                return False
            w = self.weights(k)
            s, t, d = g.s[k], g.t[k], g.d[k]
            budget = g.p[k] - self.beta[k] + gap + 1e-6
            dist = [INF]*g.n
            dist[t] = 0.
            q = [(0., t)]
            while q:
                r, u = heappop(q)
                if r != dist[u]:
                    continue
                for v, a in g.rev[u]:
                    z = r + w[a]
                    if z <= budget and g.cap[a] >= d and z < dist[v]:
                        dist[v] = z
                        heappush(q, (z, v))
            if dist[s] > budget:
                continue
            seen, path = {s}, []
            start, before = steps, count

            def visit(u, used):
                nonlocal count, steps
                steps += 1
                if steps-start > per*80 or (steps % 256 == 0 and now() >= end):
                    return False
                if u == t:
                    p = tuple(path)
                    if g.profit(k, p) > 0:
                        g.pool[k][p] = None
                        count += 1
                    return count - before < per
                for v, a in g.adj[u]:
                    if (used+w[a]+dist[v] <= budget and v not in seen
                            and g.cap[a] >= d):
                        seen.add(v)
                        path.append(a)
                        if not visit(v, used+w[a]):
                            return False
                        path.pop()
                        seen.remove(v)
                return True

            if not visit(s, 0.):
                complete = False
        log("priced paths", count, complete, gap)
        return complete


def relaxation(g, complete, end):
    master = Master(g, complete)
    prices = None
    mix = defaultdict(float)
    last, bestub = INF, INF
    for r in range(70):
        check_time()
        sol = master.solve_lp(end)
        if sol is None:
            break
        dual, x = sol.row_dual, sol.col_value
        pr = Prices(master, dual)
        new = pr.price(master, dual, end)
        if new is None:
            break
        if pr.ub < bestub + 1e-6:
            bestub, prices = pr.ub, pr
        if g.proven():
            raise Finished
        obj = master.h.getObjectiveValue()
        for j, val in enumerate(x):
            if val > 1e-7:
                mix[master.cols[j]] = .55*mix[master.cols[j]] + val
        if r % 4 == 0 or not new:
            paths = [()] * g.K
            rem = g.cap[:]
            for j in sorted((j for j, v in enumerate(x) if v > 1e-7),
                            key=lambda j: x[j], reverse=True):
                k, path = master.cols[j]
                if not paths[k] and all(rem[a] >= g.d[k] for a in path):
                    paths[k] = path
                    for a in path:
                        rem[a] -= g.d[k]
            g.save(paths)
            if g.proven():
                raise Finished
        ncuts = 0
        if complete or len(new) < .08*len(g.live) or r >= 5:
            ncuts = master.separate(x, end)
        log("LP", r, len(x), round(obj, 4), round(pr.ub, 4), len(new), ncuts)
        if not new and not ncuts:
            break
        if (len(x) > 40000 or len(master.bounds) > 36000 or
                master.h.getNumNz() > 2500000 or now() >= end):
            break
        if not new and abs(last-obj) < 1e-7 and r > 15:
            break
        master.append(new)
        last = obj
    if prices is None:
        return None
    # Prefer columns with positive mass in the final basis while retaining
    # historical alternatives in their order of usefulness.
    frac = {col: v for col, v in zip(master.cols, x) if v > 1e-7}
    return master, prices, frac, mix


def repair(master, pr, frac, end, trials):
    """LP-guided neighborhoods. Fix some incumbent paths, reoptimize the
    fractional packing, then solve a binary IP on its support and the incumbent.
    Reuse the root basis between neighborhoods.
    """
    g, h = master.g, master.h
    rng = g.rng
    cols = master.cols
    if len(cols) > 16000 or now() >= end or not g.live:
        return
    index = {v: j for j, v in enumerate(cols)}
    loss = pr.losses(cols)
    basis = h.getBasis()
    scale = max(g.p[k] for k in g.live)
    stall = 0
    for it in range(trials):
        if now() >= end-.06:
            break
        check_time()
        used = [k for k, p in enumerate(g.best) if p]
        if len(used) < 5:
            break
        # Mix neighborhoods close to the incumbent with ones close to
        # the optimal fractional packing.
        bias = rng.uniform(.3, 1.8)
        used.sort(key=lambda k: rng.random()+bias*frac.get((k, g.best[k]), 0.))
        size = min(len(used)-1, rng.randint(32, 70))
        if len(used) < 75:
            size = int(rng.uniform(.35, .88)*len(used))
        if stall > 16 and it % 3 == 2:
            # Reopen all flows contesting a few fractional paths.
            interesting = [col for col in frac if col[1] != g.best[col[0]]]
            focus = rng.sample(interesting, min(len(interesting), 1+size//10))
            arcs = {a for k, p in focus for a in p}
            used.sort(key=lambda k: arcs.isdisjoint(g.best[k]))
        fixed = g.best[:]
        for k in used[:size]:
            fixed[k] = ()
        fix = [index[k, p] for k, p in enumerate(fixed) if p]
        h.changeColsBounds(len(fix), fix, [1.]*len(fix), [1.]*len(fix))
        sol = master.solve_lp(end)
        if sol is None:
            break
        x = sol.col_value
        before = g.gain
        rate = rng.random()*.35
        if h.getObjectiveValue() > before + (.99999 if g.integral else 1e-8):
            sub = [(k, path) for j, (k, path) in enumerate(cols)
                   if not fixed[k] and (path == g.best[k] or x[j] > 1e-6 or
                       (rng.random() < rate and loss[j] < .032*scale))]
            mip(g, sub, min(.14, end-now()), fixed=fixed, root_only=True)
        stall = stall+1 if before == g.gain else 0
        h.changeColsBounds(len(fix), fix, [0.]*len(fix), [hp.kHighsInf]*len(fix))
        h.setBasis(basis)
        if stall >= 22:
            break


def dive_and_merge(master, pr, frac, end, patience):
    """Use LP diving to select alternative routes for a small integer model.

    Each dive fixes batches of high-valued LP variables to one. Undo *all*
    fixings before the IP, which can exchange even the early choices with
    incumbent routes. Enlarge the LP's path pool after a run of failed dives.
    """
    g, h, cols = master.g, master.h, master.cols
    if len(cols) > 16000 or len(frac) < 2 or now() >= end-.1:
        return
    rng = g.rng
    basis = h.getBasis()
    root = [frac.get(col, 0.) for col in cols]
    stall = 0
    expanded = master.complete
    tried = set()
    target = min(96, max(24, int(.45*len(frac))))
    while stall < patience and now() < end-.08:
        check_time()
        if not expanded and stall >= patience//2:
            expanded = True
            # Add detours with small reduced cost, up to a fraction of
            # the average penalty for rejecting a routable commodity.
            before = set(cols)
            scale = sum(g.p[k] for k in g.live) / len(g.live)
            radius = min(max(0., pr.ub-g.gain), .035*scale)
            pr.expand(radius, min(end, now()+.25), min(5000, 4*len(cols)))
            new = [col for col in g.columns() if col not in before]
            if new:
                losses = pr.losses(new)
                top = sorted(range(len(new)), key=lambda i: (losses[i], len(new[i][1])))
                master.append([new[i] for i in top[:min(len(cols), 2*len(frac))]])
                sol = master.solve_lp(end)
                if sol is None:
                    return
                root = sol.col_value
                basis = h.getBasis()
        start = g.gain
        x = root
        rem = g.cap[:]
        chosen = set()
        fix = []
        # Reduce the unresolved part to a size where a short IP can round it.
        for depth in range(9):
            if now() >= end-.04:
                return
            active = []
            for j, v in enumerate(x):
                if j % 2048 == 0:
                    check_time()
                if v > 1e-7:
                    k, path = cols[j]
                    if k not in chosen and all(rem[a] >= g.d[k] for a in path):
                        active.append(j)
            if len(active) <= target or depth == 8:
                break
            bias = rng.uniform(-.1, .35)
            power = rng.uniform(.1, 1.)

            def rank(j):
                k, path = cols[j]
                return (x[j] + bias*(g.best[k] == path))*(.35 + rng.random()**power)

            active.sort(key=rank, reverse=True)
            batch = []
            step = max(3, min(len(active)//5, (len(active)-target*4//5)//3))
            for j in active:
                k, path = cols[j]
                if k in chosen or any(rem[a] < g.d[k] for a in path):
                    continue
                chosen.add(k)
                batch.append(j)
                for a in path:
                    rem[a] -= g.d[k]
                if len(batch) >= step:
                    break
            fix.extend(batch)
            h.changeColsBounds(len(batch), batch, [1.]*len(batch), [1.]*len(batch))
            sol = master.solve_lp(end)
            if sol is None:
                return
            x = sol.col_value
        if fix:
            h.changeColsBounds(len(fix), fix, [0.]*len(fix), [hp.kHighsInf]*len(fix))
            h.setBasis(basis)
        if all(x[j] >= 1.-1e-7 for j in active):
            paths = [()] * g.K
            for j in fix+active:
                k, path = cols[j]
                paths[k] = path
            g.save(paths)
            if g.proven():
                raise Finished
        base = [(k, p) for k, p in enumerate(g.best) if p]
        sub = list(dict.fromkeys(base + [cols[j] for j in fix+active]))
        signature = frozenset(sub)
        if len(sub) > len(base) and signature not in tried:
            tried.add(signature)
            mip(g, sub, min(.16, end-now()), root_only=True)
        if start < g.gain:
            tried.clear()
        stall = stall+1 if start == g.gain else 0


def local_search(g, end, allow_ip):
    """Free the users of contested links and repair the affected routes."""
    rng = g.rng
    if not g.live:
        return
    iteration = 0
    stall = 0
    while now() < end-.03:
        check_time()
        paths = g.best[:]
        rejects = [k for k in g.live if not paths[k]]
        if not rejects and g.free:
            return
        start = g.gain
        size = min(len(g.live), 15 + stall % 80)
        chosen = rng.sample(rejects or g.live, min(len(rejects or g.live), 1+size//10))
        links = set()
        for k in chosen:
            if g.pool[k]:
                links.update(rng.choice(list(g.pool[k])))
        candidates = [k for k in g.live if paths[k] and not links.isdisjoint(paths[k])]
        if len(candidates) < size:
            candidates += rng.sample(g.live, min(size, len(g.live)))
        active = set(chosen + candidates[:size])
        rem = g.cap[:]
        for k, p in enumerate(paths):
            if k in active:
                paths[k] = ()
            else:
                for a in p:
                    rem[a] -= g.d[k]
        order = sorted(active)
        order.sort(key=lambda k: g.priority[k]*rng.uniform(.35, 1.65), reverse=True)
        if iteration % 2 == 0:
            order = chosen + order
        weights = ([.4 + rng.random() + .3*z for z in g.pressure]
                   if g.free else g.cost)
        fixed = paths[:]
        g.greedy(order, paths, rem, weights, end=end)
        if allow_ip and iteration % 4 == 3 and now() < end-.12:
            cols = [(k, p) for k in sorted(active) for p in g.pool[k]]
            if len(cols) < 8000:
                mip(g, cols, min(.35, end-now()), fixed=fixed)
        stall = stall+1 if g.gain <= start else 0
        iteration += 1
        if g.proven():
            return


def optimize(g):
    work = len(g.live)*g.m
    huge = work > 30000000 or len(g.live) > 12000 or g.m > 80000
    if huge:
        order = sorted(g.live, key=lambda k: g.p[k]/g.d[k]**.7, reverse=True)
        g.greedy(order, [()]*g.K, g.cap[:], [1]*g.m if g.free else g.cost,
                 end=now()+min(1., .15*(stop-now())))
    g.construct(huge)
    if g.proven() or not g.live:
        return
    if huge or stop-now() < .45:
        return local_search(g, stop, False)
    complete = g.enumerate_small()
    global hp, np
    import highspy as hp
    import numpy as np
    check_time()
    initial = g.columns()
    log("network", g.n, g.m, len(g.live), g.tightness, len(initial), complete)
    if complete and (len(initial) < 1000 or len(g.live) < 100):
        mip(g, initial, min(stop-now(), max(.35, .22*(stop-now()))), True)
    if work > 4500000 or len(g.live) > 4800:
        mip(g, initial, min(4., .18*(stop-now())), complete)
        return local_search(g, stop, True)
    res = relaxation(g, complete, now()+.28*(stop-now()))
    if not res:
        mip(g, g.columns(), .5*(stop-now()), complete)
        return local_search(g, stop, True)
    master, pr, frac, mix = res
    del res
    cols = master.cols
    # Solve first on the positive support of the LP. The incumbent
    # restricted to these columns is itself a feasible MIP start.
    seed = sorted(frac)
    mip(g, seed, min(2.5, .18*(stop-now())), exact=complete and len(seed)==len(cols),
        root_only=True)
    check_time()
    # Spend more time on the arc formulation in lightly loaded networks,
    # where large numbers of different paths have identical dual cost.
    light = g.tightness < 1.4 and work < 80000
    repair_time = (.10 if light else .34)*(stop-now())
    repair(master, pr, frac, now()+min(7., repair_time), 84)
    # When many routes compete for capacity, large reduced-cost cores
    # can use the entire IP budget at the root. Try compatible subsets.
    congested = not complete and g.tightness >= 2.5 and work >= 15000
    if congested and len(cols) <= 16000:
        near = g.ub - g.gain < .005*(g.total-g.gain)
        patience = 14 if near else 48
        dive_and_merge(master, pr, frac, now()+min(9., .32*(stop-now())), patience)
        if g.ub - g.gain < .005*(g.total-g.gain):
            return
    check_time()
    del master
    # Only paths with sufficiently small dual slack can participate in a
    # strict improvement. For integral gains the next improvement is >= 1.
    margin = 1e-5*max(1., abs(pr.ub)*1e-4)
    gap = max(0., pr.ub - g.gain - int(g.integral) + margin)
    if not complete:
        complete = pr.expand(gap, now()+.09*(stop-now()), 15000)
    cols = g.columns()
    losses = pr.losses(cols)
    core = [col for col, loss in zip(cols, losses)
            if loss <= gap or col[1] == g.best[col[0]]]
    log("bound", g.ub, "core", len(core), "exact", complete)
    if complete and len(core) < 8000:
        mip(g, core, stop-now(), True, pr.active)
        return
    if not complete and work < 80000 and (
            g.tightness < 2.5 or work < 15000):
        arc_ip(g, pr, gap, now()+.72*(stop-now()))
        check_time()
    # If enumeration exceeded its budget, solve larger and larger pools.
    n = max(len(g.live)//5, len(frac), 10)
    rank = sorted(range(len(cols)), key=lambda j: (
        round(losses[j], 6), -frac.get(cols[j], 0.), -mix.get(cols[j], 0.), len(cols[j][1])))
    stale = 0
    for ratio, share in [(1.8, .23), (3.5, .32), (8., .55)]:
        check_time()
        before = g.gain
        top = [cols[j] for j in rank[:min(6000, int(n*ratio))]]
        top = list(dict.fromkeys(top+[(k, g.best[k]) for k in g.live if g.best[k]]))
        budget = share*(stop-now())
        near = g.ub - g.gain < .005*(g.total-g.gain)
        if near:
            budget = min(2.5, budget)
        mip(g, top, budget, exact=complete and len(top)==len(cols))
        stale = stale+1 if before == g.gain else 0
        # Avoid spending the rest of the budget on stalled larger models
        # when the dual already certifies a small relative cost gap.
        if near and stale >= 2:
            return
    end = min(stop, now()+.75) if near else stop
    local_search(g, end, True)


def main():
    global output, deadline, stop
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-limit", type=float, required=True)
    args = parser.parse_args()
    deadline = t0 + args.time_limit - max(3.5, .08*args.time_limit)
    stop = deadline - .22
    output = args.output
    with open(args.instance) as f:
        data = json.load(f)
    C = data["commodities"]["commodity_list"]
    initial = sum(float(c["demand"])*float(c["artificial_arc_cost"]) for c in C)
    publish(initial, [{"commodity_id": c["commodity_id"], "rejected": True,
                       "path_arcs": []} for c in C])
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        check_time()
        optimize(Network(data, initial))
    except Finished:
        pass
    except Exception:
        # Preserve the validated solution even if a native solver fails.
        import traceback
        traceback.print_exc()
    log("finished")


if __name__ == "__main__":
    main()
