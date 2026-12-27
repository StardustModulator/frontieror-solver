#!/usr/bin/env python3
"""Dial-a-ride solver with adaptive paired insertion and fragment recombination.

The main process constructs, improves and verifies routes. A single-threaded
worker uses state-flow bounds and exact or restricted fragment networks.
Routes in the search omit depots and are replaced, never edited in place.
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
from collections import defaultdict
from bisect import bisect_left

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

EPS = 1e-6


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="cordeau2006")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    return ap.parse_args()


class Inst:
    def __init__(self, data):
        self.n = n = int(data["num_users"])
        self.K = int(data["num_vehicles"])
        self.Q = data["vehicle_capacity"]
        self.L = data["maximum_ride_time"]
        self.T = data["maximum_route_duration"]
        self.N = N = 2 * n + 2
        nodes = {nd["node_id"]: nd for nd in data["nodes"]}
        self.x = [float(nodes[i]["x"]) for i in range(N)]
        self.y = [float(nodes[i]["y"]) for i in range(N)]
        self.e = [float(nodes[i]["earliest_time"]) for i in range(N)]
        self.l = [float(nodes[i]["latest_time"]) for i in range(N)]
        self.d = [float(nodes[i]["service_duration"]) for i in range(N)]
        self.q = [int(nodes[i]["load"]) for i in range(N)]
        x, y = self.x, self.y
        self.end = N - 1
        if N * N < 3500000:
            self.c = [[math.hypot(xi - xj, yi - yj) for xj, yj in zip(x, y)] for xi, yi in zip(x, y)]
        else:
            self.c = [DistanceRow(i, x, y) for i in range(N)]
        # Bounds valid even when a request is served alone, by triangle inequality.
        e, l, d, c, end = self.e, self.l, self.d, self.c, self.end
        self.orig_e = e.copy()
        self.orig_l = l.copy()
        for i in range(1, end):
            e[i] = max(e[i], e[0] + d[0] + c[0][i])
            l[i] = min(l[i], l[end] - d[i] - c[i][end])
        for u in range(1, n + 1):
            w = n + u
            e[u] = max(e[u], e[w] - d[u] - self.L)
            e[w] = max(e[w], e[u] + d[u] + c[u][w])
            l[w] = min(l[w], l[u] + d[u] + self.L)
            l[u] = min(l[u], l[w] - d[u] - c[u][w])
        self.scale = max(
            1e-9, sum(c[0][i] + c[i][i + n] + c[i + n][end] for i in range(1, n + 1)) / max(1, n)
        )
        self.horizon = max(EPS, l[end] - e[0])
        self.width = sum(l[i] - e[i] for i in range(1, end)) / max(1, 2 * n)


class DistanceRow:
    def __init__(self, i, x, y):
        self.i, self.x, self.y = i, x, y

    def __getitem__(self, j):
        return math.hypot(self.x[self.i] - self.x[j], self.y[self.i] - self.y[j])


class Solver:
    def __init__(self, inst, seed, deadline, tf=0.3):
        self.tf = tf
        self.I = inst
        self.rng = random.Random(seed)
        self.deadline = deadline
        n = inst.n
        self.n = n
        self.rel = {}

        self.memo = {}
        self.sample = None
        self.pulse = lambda: None
        self.entries = 0
        self.max_entries = min(100000, 2400000 // (10 + 2 * n // inst.K))

    def related(self, a):
        if a not in self.rel:
            I = self.I
            c, e, n = I.c, I.e, I.n
            w = I.scale / max(I.width, I.scale, EPS)
            if len(self.rel) * n > 1500000:
                self.rel.clear()
            self.rel[a] = [
                c[a][b] + c[n + a][n + b] + w * (abs(e[a] - e[b]) + abs(e[n + a] - e[n + b]))
                for b in range(n + 1)
            ]
        return self.rel[a]

    # ---------- exact schedule ----------
    def schedule(self, r, witness=True):
        """r: list of request nodes. Returns B list for [0]+r+[end] or None."""
        I = self.I
        e, l, d, c, n = I.e, I.l, I.d, I.c, I.n
        seq = [0, *r, I.end]
        # Subtract cumulative service and travel. The remaining times w
        # are nondecreasing, and each ride gives w[drop] <= w[pick]+slack.
        # At a drop tighten its upper bound by the tightest bound since
        # pickup plus slack. A backward minimum then realizes all bounds.
        upper = [l[0]]
        offsets = [0.0]
        wait = e[0]
        h = 0.0
        pos = {}
        prev = 0
        for k in range(1, len(seq)):
            v = seq[k]
            h += d[prev] + c[prev][v]
            latest = l[v] - h
            if v <= n:
                pos[v] = k
            else:
                if v == I.end:
                    i = 0
                    slack = I.T - h
                else:
                    # A drop-off whose pickup is not earlier on this route cannot be scheduled.
                    if v - n not in pos:
                        return None
                    i = pos[v - n]
                    slack = I.L + offsets[i] + d[v - n] - h
                if slack < -EPS:
                    return None
                if i + 1 == k:
                    cap = upper[i]
                else:
                    cap = min(upper[i:])
                if cap + slack < latest:
                    latest = cap + max(slack, 0.0)
            if e[v] - h > wait:
                wait = e[v] - h
            if wait > latest + EPS:
                return None
            upper.append(latest)
            offsets.append(h)
            prev = v
        if not witness:
            return True
        for k in range(len(seq) - 1, -1, -1):
            if upper[k] < wait:
                wait = upper[k]
            offsets[k] += wait
        return offsets

    def route_cost(self, r):
        c = self.I.c
        if not r:
            return c[0][self.I.end]
        s = c[0][r[0]] + c[r[-1]][self.I.end]
        for a, b in zip(r, r[1:]):
            s += c[a][b]
        return s

    # ---------- insertion ----------
    def best_insert(self, r, p, info):
        seq, dep, load, back, memo, slack = info
        if p not in memo:
            memo[p] = self._scan(r, p, info)
            self.entries += 1 + len(r) // 64
        return memo[p]

    def _scan(self, r, p, info):
        # A new pickup/dropoff must fit both the service windows and the
        # unused travel allowance on each ride spanning a modified edge.
        I = self.I
        n, c, d, e, l, Q, L = I.n, I.c, I.d, I.e, I.l, I.Q, I.L
        dr = n + p
        qp = I.q[p]
        seq, dep, load, back, memo, slack = info
        last = len(seq) - 1
        cand = []
        lp, ld, dp, dd = l[p] + EPS, l[dr] + EPS, d[p], d[dr]
        cpd, cp, cd = c[p][dr], c[p], c[dr]
        if cpd > L + EPS or qp > Q or dep[0] > lp or e[dr] + dd > back[-1] + EPS:
            return None
        lo = max(0, bisect_left(back, e[p] + dp - EPS) - 1)
        for i in range(lo, last):
            if dep[i] > lp:
                break
            if load[i] + qp > Q:
                continue
            if i % 32 == 31 and time.monotonic() >= self.deadline:
                return None
            a, b = seq[i], seq[i + 1]
            arr = max(e[p], dep[i] + cp[a])
            if arr > lp or arr + dp + cp[b] > back[i + 1] + EPS:
                continue
            base = cp[a] - c[a][b]
            ins = base + cp[b]
            if ins + dp > slack[i]:
                continue
            pair = base + cpd + cd[b]
            t = max(e[dr], arr + dp + cpd)
            if pair + dp + dd <= slack[i] and t <= ld and t + dd + cd[b] <= back[i + 1] + EPS:
                cand.append((pair, i, i))
            ride = cp[b]
            tm = arr + dp + ride
            for j in range(i + 1, last):
                if j % 512 == 511 and time.monotonic() >= self.deadline:
                    return None
                x, y = seq[j], seq[j + 1]
                if load[j] + qp > Q or tm > back[j] + EPS:
                    break
                ride += d[x]
                if ride + cd[x] > L + EPS:
                    break
                tm = max(tm, e[x]) + d[x]
                t = max(e[dr], tm + cd[x])
                if t > ld:
                    break
                detour = cd[x] + cd[y] - c[x][y]
                if detour + dd <= slack[j] and t + dd + cd[y] <= back[j + 1] + EPS:
                    cand.append((ins + detour, i, j))
                tm += c[x][y]
                ride += c[x][y]
            if len(cand) > 25000:
                import heapq

                cand = heapq.nsmallest(1024, cand)
        cand.sort()
        for trial, (delta, i, j) in enumerate(cand):
            if trial % 32 == 31 and time.monotonic() >= self.deadline:
                return None
            nr = r[:i] + [p] + r[i:j] + [dr] + r[j:]
            if self.schedule(nr, False):
                return delta, nr
        return None

    def route_info(self, r):
        I = self.I
        key = tuple(r)
        got = self.memo.get(key)
        if got is not None:
            return got
        if self.entries > self.max_entries:
            self.memo.clear()
            self.entries = 0
        seq = [0, *r, I.end]
        e, l, d, c, q = I.e, I.l, I.d, I.c, I.q
        dep = [e[0] + d[0]]
        load = [0]
        begin = {}
        slack = [math.inf] * len(seq)
        length = 0.0
        for k in range(1, len(seq)):
            u, v = seq[k - 1], seq[k]
            dep.append(max(e[v], dep[-1] + c[u][v]) + d[v])
            load.append(load[-1] + q[v])
            length += d[u] + c[u][v]
            if v <= I.n:
                begin[v] = (k, length + d[v])
            elif v != I.end:
                idx, h = begin[v - I.n]
                left = I.L + h - length + 2 * EPS
                for j in range(idx, k):
                    if left < slack[j]:
                        slack[j] = left
        back = [l[-1]] * len(seq)
        left = I.T - length + 2 * EPS
        for k in range(len(seq) - 2, -1, -1):
            u = seq[k]
            back[k] = min(l[u], back[k + 1] - d[u] - c[u][seq[k + 1]])
            if left < slack[k]:
                slack[k] = left
        got = (seq, dep, load, back, {}, slack)
        self.memo[key] = got
        self.entries += 4 + len(r) // 4
        return got

    def insert_all(self, routes, unassigned, mode, noise):
        """mode: 0 greedy (random order), k>=2 regret-k."""
        rng = self.rng
        K = len(routes)
        infos = [self.route_info(r) for r in routes]
        unassigned = list(unassigned)
        failed = []
        if mode <= 0:
            if mode == 0:
                rng.shuffle(unassigned)
            # sort mostly by earliest time with randomness
            if mode == 0 and rng.random() < 0.5:
                unassigned.sort(key=lambda u: self.I.e[u] + rng.random() * self.I.width)
            for ix, u in enumerate(unassigned):
                if time.monotonic() >= self.deadline:
                    return failed + unassigned[ix:]
                best = None
                empty = False
                for k in range(K):
                    if k % 128 == 127 and time.monotonic() >= self.deadline:
                        return failed + unassigned[ix:]
                    if not routes[k]:
                        if empty:
                            continue
                        empty = True
                    res = self.best_insert(routes[k], u, infos[k])
                    if res is not None:
                        val = res[0] * (1 + noise * (rng.random() - 0.5)) if noise else res[0]
                        if best is None or val < best[0]:
                            best = (val, k, res[1])
                if best is None:
                    failed.append(u)
                else:
                    k = best[1]
                    routes[k] = best[2]
                    infos[k] = self.route_info(routes[k])
            return failed
        # In regret insertion only a single column of the table changes
        # after each move. Account for multiple available empty vehicles.
        pending = list(dict.fromkeys(unassigned))
        options = {u: {} for u in pending}
        fresh = range(K)
        while pending:
            if time.monotonic() >= self.deadline:
                return failed + pending
            choice = None
            blocked = []
            for u in pending:
                if time.monotonic() >= self.deadline:
                    return failed + pending
                row = options[u]
                for k in fresh:
                    if k % 128 == 127 and time.monotonic() >= self.deadline:
                        return failed + pending
                    res = self.best_insert(routes[k], u, infos[k])
                    if res is None:
                        row.pop(k, None)
                    else:
                        row[k] = res
                if not row:
                    blocked.append(u)
                    continue
                if noise:
                    vals = sorted(
                        (val * (1.0 + noise * (rng.random() - 0.5)), k) for k, (val, _) in row.items()
                    )
                else:
                    vals = sorted((val, k) for k, (val, _) in row.items())
                first, k = vals[0]
                regret = sum(v - first for v, _ in vals[1:mode])
                priority = (-min(mode, len(vals)), regret, -first)
                if choice is None or choice[0] < priority:
                    choice = priority, u, k
            if blocked:
                failed.extend(blocked)
                lost = set(blocked)
                pending = [u for u in pending if u not in lost]
            if choice is None:
                break
            _, u, k = choice
            routes[k] = options.pop(u)[k][1]
            infos[k] = self.route_info(routes[k])
            pending.remove(u)
            fresh = (k,)
        return failed

    # ---------- removal ----------
    def remove(self, routes, qn, op):
        rng = self.rng
        n = self.n
        where = {}
        for k, r in enumerate(routes):
            for v in r:
                if v <= n:
                    where[v] = k
        served = list(where.keys())
        if not served:
            return []
        qn = min(qn, len(served))
        if op == 0:  # random
            rem = rng.sample(served, qn)
        elif op == 1:  # shaw
            seed = rng.choice(served)
            rem = [seed]
            rest = [u for u in served if u != seed]
            while len(rem) < qn:
                if time.monotonic() >= self.deadline:
                    break
                ref = rng.choice(rem)
                rest.sort(key=self.related(ref).__getitem__)
                idx = int(len(rest) * (rng.random() ** 4))
                rem.append(rest.pop(idx))
        elif op == 2:  # worst removal
            c = self.I.c
            sav = []
            for k, r in enumerate(routes):
                seq = [0] + r + [self.I.end]
                posd = {v: i for i, v in enumerate(seq)}
                for v in r:
                    if v <= n:
                        i, j = posd[v], posd[v + n]
                        if j == i + 1:
                            s = (
                                c[seq[i - 1]][v]
                                + c[v][v + n]
                                + c[v + n][seq[j + 1]]
                                - c[seq[i - 1]][seq[j + 1]]
                            )
                        else:
                            s = (
                                c[seq[i - 1]][v]
                                + c[v][seq[i + 1]]
                                - c[seq[i - 1]][seq[i + 1]]
                                + c[seq[j - 1]][v + n]
                                + c[v + n][seq[j + 1]]
                                - c[seq[j - 1]][seq[j + 1]]
                            )
                        sav.append((s, v))
            sav.sort(reverse=True)
            rem = []
            while len(rem) < qn and sav:
                idx = int(len(sav) * (rng.random() ** 3))
                rem.append(sav.pop(idx)[1])
        elif op == 4:
            # Concentrate on competing requests in a short time interval.
            seed = rng.choice(served)
            e = self.I.e
            scale = self.I.width * rng.random() * 0.4
            rem = sorted(served, key=lambda u: abs(e[u] - e[seed]) + rng.random() * scale)[:qn]
        else:  # route-based: remove a chunk of a route (time-contiguous)
            k = rng.choice([k for k in range(len(routes)) if routes[k]])
            reqs = [v for v in routes[k] if v <= n]
            if len(reqs) > qn:
                st = rng.randrange(len(reqs) - qn + 1)
                rem = reqs[st : st + qn]
            else:
                rem = reqs
        rs = set(rem)
        for k in {where[u] for u in rem}:
            routes[k] = [v for v in routes[k] if (v if v <= n else v - n) not in rs]
        return rem

    def total(self, routes):
        return sum(self.route_cost(r) for r in routes)

    def exchange_tails(self, routes):
        """2-opt* on cuts with zero passengers, pruning by time slack."""
        I = self.I
        c = I.c
        cuts = []
        for k, r in enumerate(routes):
            if not r:
                continue
            seq, dep, load, back, _, _ = self.route_info(r)
            for i, h in enumerate(load[:-1]):
                if h == 0:
                    a, b = seq[i : i + 2]
                    cuts.append((k, i, a, b, c[a][b], dep[i], back[i + 1]))
        self.rng.shuffle(cuts)
        moved = set()
        for z, (k, i, a, b, w, t, s) in enumerate(cuts):
            if time.monotonic() >= self.deadline:
                break
            if k in moved:
                continue
            gain = 1e-9
            best = None
            for j, h, x, y, d, tx, sy in cuts[z + 1 : z + 401]:
                if j == k or j in moved or (i == h == 0):
                    continue
                save = w + d - c[a][y] - c[x][b]
                if save <= gain or t + c[a][y] > sy + EPS or tx + c[x][b] > s + EPS:
                    continue
                r1 = routes[k][:i] + routes[j][h:]
                r2 = routes[j][:h] + routes[k][i:]
                if self.schedule(r1, False) and self.schedule(r2, False):
                    gain = save
                    best = j, r1, r2
            if best:
                j, routes[k], other = best
                routes[j] = other
                moved.update((k, j))
        return bool(moved)

    def reverse_segment(self, r):
        """2-opt on a service interval containing no complete pair."""
        I = self.I
        n, c = I.n, I.c
        seq = [0] + r + [I.end]
        gain, best = 1.0e-9, None
        for i in range(1, len(r)):
            if i % 16 == 0 and time.monotonic() >= self.deadline:
                break
            a, b = seq[i - 1], seq[i]
            pickups = set()
            if b <= n:
                pickups.add(b)
            for j in range(i + 1, len(r) + 1):
                if j % 128 == 0 and time.monotonic() >= self.deadline:
                    return best
                x, y = seq[j], seq[j + 1]
                if x <= n:
                    pickups.add(x)
                elif x - n in pickups:
                    break
                if I.e[x] + I.d[x] + c[x][b] > I.l[b] + EPS:
                    continue
                delta = c[a][b] + c[x][y] - c[a][x] - c[b][y]
                if delta <= gain:
                    continue
                trial = r[: i - 1] + seq[j : i - 1 : -1] + r[j:]
                load = 0
                for v in trial:
                    load += I.q[v]
                    if load > I.Q:
                        break
                else:
                    if self.schedule(trial, False):
                        gain, best = delta, trial
        return best

    def move_trips(self, routes, qn):
        """Reassign intact groups, keeping efficient shared rides together."""
        I, rng, c = self.I, self.rng, self.I.c
        trips = [(k, tr) for k, r in enumerate(routes) for tr in fragments(I, r)]
        rem = rng.sample(trips, min(qn, len(trips)))
        dropped = {t for k, t in rem}
        for k in {h for h, _ in rem}:
            routes[k] = [u for t in fragments(I, routes[k]) if t not in dropped for u in t]
        for _, tr in rem:
            if time.monotonic() >= self.deadline:
                return False
            p, w = tr[0], tr[-1]
            cand = []
            empty = False
            for k, r in enumerate(routes):
                if k % 128 == 127 and time.monotonic() >= self.deadline:
                    return False
                if not r:
                    if empty:
                        continue
                    empty = True
                a = load = 0
                for i, b in enumerate(r + [I.end]):
                    if (
                        load == 0
                        and I.e[a] + I.d[a] + c[a][p] <= I.l[p] + EPS
                        and I.e[w] + I.d[w] + c[w][b] <= I.l[b] + EPS
                    ):
                        cand.append((c[a][p] + c[w][b] - c[a][b], k, i))
                    load += I.q[b]
                    a = b
            cand.sort()
            for _, k, i in cand:
                if time.monotonic() >= self.deadline:
                    return False
                r = routes[k]
                route = r[:i] + list(tr) + r[i:]
                if self.schedule(route, False):
                    routes[k] = route
                    break
            else:
                return False
        return True

    def polish(self, routes, report, fraction=0.1):
        # Retain time for destroy/repair even if a single pass over a large
        # fleet is expensive. Always pass through complete, legal moves.
        deadline = self.deadline
        now = time.monotonic()
        self.deadline = min(deadline, now + max(0.15, fraction * (deadline - now)))
        try:
            return self._descent(routes, report)
        finally:
            self.deadline = deadline

    def _descent(self, routes, report):
        n = self.n
        improved = True
        while improved and time.monotonic() < self.deadline:
            improved = self.exchange_tails(routes)
            if improved:
                report(routes, self.total(routes))
            for k, r in enumerate(routes):
                if time.monotonic() >= self.deadline:
                    break
                alt = self.reverse_segment(r)
                if alt:
                    routes[k] = alt
                    improved = True
                    report(routes, self.total(routes))
            reqs = [v for r in routes for v in r if v <= n]
            owner = {v: k for k, r in enumerate(routes) for v in r if v <= n}
            self.rng.shuffle(reqs)
            for ix, u in enumerate(reqs):
                if time.monotonic() > self.deadline:
                    break
                if ix % 32 == 0:
                    update = self.pulse()
                    if update is not None and self.total(update) < self.total(routes):
                        return update.copy()
                k0 = owner[u]
                old = routes[k0]
                cold = self.route_cost(old)
                nr = [v for v in old if v != u and v != u + n]
                gain_rm = cold - self.route_cost(nr)
                best = None
                for k in range(len(routes)):
                    if k % 64 == 63 and time.monotonic() >= self.deadline:
                        return routes
                    base = nr if k == k0 else routes[k]
                    res = self.best_insert(base, u, self.route_info(base))
                    if res is not None and res[0] < gain_rm - 1e-10:
                        if best is None or res[0] < best[0]:
                            best = (res[0], k, res[1])
                if best is not None:
                    _, k, r2 = best
                    routes[k0] = nr
                    routes[k] = r2
                    owner[u] = k
                    improved = True
                    report(routes, self.total(routes))
        return routes

    def run(self, report, initial):
        I, rng, n = self.I, self.rng, self.n
        cur = initial.copy()
        cur_cost = self.total(cur)
        best_routes, best_cost = cur, cur_cost
        # ---- LNS ----
        t_start = time.monotonic()
        span = max(1e-3, self.deadline - t_start)
        T_init = self.tf * cur_cost / max(1, n)
        ops_rem = 6
        ops_ins = [0, 2, 3]
        w_rem = [1.0] * ops_rem
        w_ins = [1.0] * len(ops_ins)
        sc_rem = [0.0] * ops_rem
        cn_rem = [0] * ops_rem
        sc_ins = [0.0] * len(ops_ins)
        cn_ins = [0] * len(ops_ins)
        it = 0
        last_imp = 0
        qmax = max(4, min(int(0.32 * n), int(320 / math.sqrt(I.K)), 32))
        qbase = max(3, int(0.65 * qmax))
        while True:
            now = time.monotonic()
            if now > self.deadline:
                break
            if (other := self.pulse()) is not None:
                kval = self.total(other)
                if kval < best_cost - 1e-9:
                    best_routes = cur = other
                    best_cost = cur_cost = kval
                    last_imp = it
            it += 1
            frac = (now - t_start) / span
            Temp = T_init * (1 - frac) ** 2 + 1e-9
            r2 = cur.copy()
            qn = rng.randint(2, min(qmax, qbase + (it - last_imp) // 30))
            ro = rng.choices(range(ops_rem), weights=w_rem)[0]
            io = rng.choices(range(len(ops_ins)), weights=w_ins)[0]
            if ro == 5:
                un2 = not self.move_trips(r2, 1 + qn // 2)
            else:
                rem = self.remove(r2, qn, ro)
                noise = 0.14 if rng.random() < 0.25 else 0.0
                un2 = self.insert_all(r2, rem, ops_ins[io], noise)
            score = 0.0
            if not un2:
                c2 = self.total(r2)
                if c2 < best_cost - 1e-9:
                    report(r2, c2)
                    r2 = self.polish(r2, report)
                    c2 = self.total(r2)
                    best_routes, best_cost = [list(r) for r in r2], c2
                    report(best_routes, best_cost)
                    cur, cur_cost = r2, c2
                    score = 5.0
                    last_imp = it
                elif c2 < cur_cost - 1e-7:
                    cur, cur_cost = r2, c2
                    score = 2.0
                elif abs(c2 - cur_cost) <= 1e-7:
                    cur, cur_cost = r2, c2
                elif c2 > cur_cost + 1e-7 and rng.random() < math.exp(-(c2 - cur_cost) / Temp):
                    cur, cur_cost = r2, c2
                    score = 0.5
            if score > 0.0:
                self.sample = cur
            sc_rem[ro] += score
            cn_rem[ro] += 1
            sc_ins[io] += score
            cn_ins[io] += 1
            if it % 50 == 0:
                for o in range(ops_rem):
                    if cn_rem[o]:
                        w_rem[o] = max(0.1, 0.7 * w_rem[o] + 0.3 * sc_rem[o] / cn_rem[o])
                    sc_rem[o] = 0.0
                    cn_rem[o] = 0
                for o in range(len(ops_ins)):
                    if cn_ins[o]:
                        w_ins[o] = max(0.1, 0.7 * w_ins[o] + 0.3 * sc_ins[o] / cn_ins[o])
                    sc_ins[o] = 0.0
                    cn_ins[o] = 0
            if it - last_imp > 450:
                cur, cur_cost = [list(r) for r in best_routes], best_cost
                last_imp = it
        return best_routes, best_cost, it


def build_solution(I, solver, routes):
    n = I.n
    out_routes = {}
    st = {}
    rides = {}
    obj = 0.0
    seen = set()
    if len(routes) > I.K:
        raise ValueError("too many vehicles")
    for k in range(I.K):
        r = routes[k] if k < len(routes) else []
        load, active = 0, set()
        for v in r:
            if v in seen or not (1 <= v <= 2 * n):
                raise ValueError("duplicate or invalid stop")
            seen.add(v)
            if v <= n:
                active.add(v)
            else:
                active.remove(v - n)
            load += I.q[v]
            if not 0 <= load <= I.Q:
                raise ValueError("overload")
        if active or load:
            raise ValueError("undelivered request")
        B = solver.schedule(r)
        if B is None:
            raise RuntimeError("infeasible route in output")
        if B[-1] - B[0] > I.T + 2e-6:
            raise ValueError("route duration")
        seq = [0] + list(r) + [I.end]
        if any(t < I.orig_e[v] - 2e-6 or t > I.orig_l[v] + 2e-6 for v, t in zip(seq, B)):
            raise ValueError("window")
        out_routes[str(k)] = seq
        st[f"depot_start_{k}"] = B[0]
        st[f"depot_end_{k}"] = B[-1]
        for idx in range(1, len(seq) - 1):
            st[str(seq[idx])] = B[idx]
        for idx in range(len(seq) - 1):
            a, b = seq[idx], seq[idx + 1]
            if a != b:
                distance = math.sqrt((I.x[a] - I.x[b]) ** 2 + (I.y[a] - I.y[b]) ** 2)
                if B[idx] + I.d[a] + distance > B[idx + 1] + 2e-6:
                    raise ValueError("travel time")
                obj += distance
    for u in range(1, n + 1):
        rides[str(u)] = ride = st[str(n + u)] - (st[str(u)] + I.d[u])
        if ride < I.c[u][n + u] - 2e-6 or ride > I.L + 2e-6:
            raise ValueError("ride time")
    return {"objective_value": obj, "routes": out_routes, "service_times": st, "ride_times": rides}


def write_atomic(path, sol):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sol, f, allow_nan=False)
    os.replace(tmp, path)


def _daemon_exit_watchdog(deadline):
    # Hard stop shortly after the solver deadline, armed only once a valid solution is on disk.
    time.sleep(max(0.0, deadline + 0.5 - time.monotonic()))
    os._exit(0)


def fragments(I, r):
    """Split a route at every service which leaves the vehicle empty."""
    load = start = 0
    for j, v in enumerate(r):
        load += I.q[v]
        if not load:
            yield tuple(r[start : j + 1])
            start = j + 1


class TripPool:
    """A column is an elementary trip from one empty state to the next.

    For a feasible trip, entering at t is possible up to 'late', and the
    earliest final service is max(early, t + span). Delaying the forward
    schedule can only absorb waiting, so cannot increase any ride time.
    """

    def __init__(self, s):
        self.s, self.I = s, s.I
        self.by_key = {}
        self.count = 0
        self.after = {}
        self.overlap = {}
        self.options = {}
        self.finish = {}
        self.expanded = 0

    def add(self, r, mask=None, check=True):
        I = self.I
        c, d, e, l = I.c, I.d, I.e, I.l
        a, b = r[0], r[-1]
        if mask is None:
            mask = sum(1 << u for u in r if u <= I.n)
        key = (a, b, mask)
        group = self.by_key.get(key, ())
        if any(z[0] == r for z in group):
            return
        if check and not self.s.schedule(r, False):
            return
        early, late, cost, span = e[a], l[a], 0.0, 0.0
        u = a
        for v in r[1:]:
            t = c[u][v]
            cost += t
            step = d[u] + t
            span += step
            early = max(early + step, e[v])
            late = min(late, l[v] - span)
            u = v
        for _, price, lo, hi, _ in group:
            if price <= cost and lo <= early and hi >= late:
                return
        keep = [z for z in group if z[1] < cost or z[2] < early or z[3] > late]
        self.count += 1 + len(keep) - len(group)
        keep.append((r, cost, early, late, span))
        self.by_key[key] = keep

    def seed(self, routes):
        if routes is not None:
            for r in routes:
                for trip in fragments(self.I, r):
                    self.add(trip, check=False)

    def all(self):
        return [z for group in self.by_key.values() for z in group]

    def pairs(self, until, users=None):
        I, sch = self.I, self.s.schedule
        n, c, d, q, l, e = I.n, I.c, I.d, I.q, I.l, I.e
        if users is None:
            users = range(1, n + 1)
        for i in users:
            self.add((i, n + i))
        for i in users:
            if time.monotonic() > until:
                return False
            a = i + n
            after = overlap = 0
            choices = []
            for j in users:
                if j == i or e[i] + d[i] + c[i][j] > l[j] + EPS:
                    continue
                b = n + j
                if e[a] + d[a] + c[a][j] <= l[j] + EPS and sch([i, a, j, b], False):
                    after |= 1 << j
                if q[i] + q[j] > I.Q or e[j] + d[j] + c[j][a] > l[a] + EPS:
                    continue
                ends = 0
                for k, h in ((a, b), (b, a)):
                    r = (i, j, k, h)
                    if sch(r, False):
                        ends |= 1 << (k - n)
                        self.add(r, check=False)
                if ends:
                    overlap |= 1 << j
                    choices.append(j)
                    self.finish[i, j] = ends
            self.overlap[i] = overlap
            self.after[i] = after
            self.options[i] = sorted(choices, key=lambda j: c[i][j] + c[a][n + j])
        return True

    def enumerate(self, until, max_count=36000, depth=None, width=None, bound=None):
        # Keep a bitset of pickups compatible with every trip already
        # finished. Each new pickup must also overlap all active riders.
        I = self.I
        n, q, c, d, L, l, e = I.n, I.q, I.c, I.d, I.L, I.l, I.e
        expand, after, overlap = self.options, self.after, self.overlap
        depth = depth or n
        red, allowance = bound if bound else (None, math.inf)

        def extend(r, active, used, free, cap, t, dist, mask, paid):
            self.expanded += 1
            if self.expanded % 256 == 0 and (time.monotonic() >= until or self.count >= max_count):
                raise TimeoutError
            v = r[-1]
            # Each passenger carries the start offset and an upper bound
            # on waiting accumulated up to pickup. Propagate these bounds
            # during DFS instead of scheduling the whole partial trip again.
            for u, start, cap_wait in active:
                leg = c[v][n + u]
                if (
                    dist + leg > start + L + EPS
                    or t + leg > l[n + u] + EPS
                    or t + leg > cap_wait + start + L + EPS
                ):
                    return
            for k, (u, start, cap_wait) in enumerate(active):
                bit = 1 << u
                if any(
                    not (self.finish[(u, b) if k < j else (b, u)] & bit)
                    for j, (b, _, _) in enumerate(active)
                    if k != j
                ):
                    continue
                w = u + n
                newpaid = paid + red.get((v, mask, w), 0.0) if red else 0.0
                if newpaid > allowance:
                    continue
                if len(active) == 1:
                    if len(r) > 3:
                        self.add(r + (w,), used)
                else:
                    dt = c[v][w]
                    h = dist + dt
                    ub = min(l[w] - h, cap_wait + max(0.0, start + L - h))
                    arr = max(t + dt, e[w])
                    if arr > h + ub + EPS:
                        continue
                    aboard = tuple((b, h0, min(prev, ub)) for b, h0, prev in active if b != u)
                    extend(
                        r + (w,),
                        aboard,
                        used,
                        free & after[u],
                        cap + q[u],
                        arr + d[w],
                        h + d[w],
                        mask ^ bit,
                        newpaid,
                    )
            if cap <= 0 or used.bit_count() >= depth:
                return
            allowed = free
            smallest = expand[active[0][0]]
            for u, _, _ in active:
                allowed &= overlap[u]
                if not allowed:
                    return
                if len(expand[u]) < len(smallest):
                    smallest = expand[u]
            count = 0
            for w in smallest:
                bit = 1 << w
                if not allowed & bit or q[w] > cap or t + c[v][w] > l[w] + EPS:
                    continue
                newpaid = paid + red.get((v, mask, w), 0.0) if red else 0.0
                if newpaid > allowance:
                    continue
                h = dist + c[v][w]
                length = h + d[w]
                ub = l[w] - h
                aboard = tuple((b, h0, min(prev, ub)) for b, h0, prev in active)
                extend(
                    r + (w,),
                    aboard + ((w, length, ub),),
                    used | bit,
                    free ^ bit,
                    cap - q[w],
                    max(t + c[v][w], e[w]) + d[w],
                    length,
                    mask | bit,
                    newpaid,
                )
                count += 1
                if width and count >= width:
                    break

        try:
            for i in self.options:
                mask = 1 << i
                extend(
                    (i,),
                    ((i, d[i], l[i]),),
                    mask,
                    ((1 << (n + 1)) - 2) ^ mask,
                    I.Q - q[i],
                    e[i] + d[i],
                    d[i],
                    mask,
                    0.0,
                )
            return not width and depth >= n
        except (TimeoutError, RecursionError):
            return False


class SparseModel:
    """Column-wise construction with interval rows."""

    def __init__(self):
        self.cost, self.lb, self.ub, self.cols = [], [], [], []
        self.lo, self.hi = [], []

    def row(self, lo=-math.inf, hi=math.inf):
        self.lo.append(lo)
        self.hi.append(hi)
        return len(self.lo) - 1

    def column(self, obj, lo=0.0, hi=1.0):
        self.cost.append(obj)
        self.lb.append(lo)
        self.ub.append(hi)
        self.cols.append([])
        return len(self.cost) - 1

    def put(self, j, i, x=1.0):
        if abs(x) > 1e-10:
            self.cols[j].append((i, x))

    def native(self, until, binaries=0):
        import highspy as hs
        import numpy as np

        h = hs.Highs()
        for key, val in (
            ("output_flag", False),
            ("threads", 1),
            ("random_seed", 13),
            ("mip_rel_gap", 0.0),
            ("mip_abs_gap", 1e-9),
            ("mip_feasibility_tolerance", 1e-7),
        ):
            h.setOptionValue(key, val)
        starts, idx, data = [0], [], []
        for j, col in enumerate(self.cols):
            if j % 2048 == 0 and time.monotonic() >= until:
                raise TimeoutError
            for i, x in col:
                idx.append(i)
                data.append(x)
            starts.append(len(idx))
        h.addRows(len(self.lo), self.lo, self.hi, 0, [], [], [])
        if (
            h.addCols(len(self.cols), self.cost, self.lb, self.ub, len(idx), starts, idx, data)
            == hs.HighsStatus.kError
        ):
            raise ValueError("invalid matrix")
        if binaries:
            h.changeColsIntegrality(
                binaries, np.arange(binaries, dtype=np.int32), np.ones(binaries, dtype=np.uint8)
            )
        return h


class Master:
    """Trip selection and empty vehicle flow.

    Rows ensure a partition of the requests, balance at the first pickup
    and final delivery of each trip, and a fleet limit. A column is either
    a loaded trip or an empty connection (including depot arcs).
    """

    def __init__(self, pool, until):
        self.pool = pool
        I = self.I = pool.I
        n, end, c, d, l, e = I.n, I.end, I.c, I.d, I.l, I.e
        self.scale = 100.0 / I.scale
        self.offset = c[0][end] * I.K
        self.arc = []
        min_end, max_start = {}, {}
        for trip, cost, early, late, span in pool.all():
            a, b = trip[0], trip[-1]
            min_end[b] = min(early, min_end.get(b, math.inf))
            max_start[a] = max(late, max_start.get(a, -math.inf))
            self.arc.append((trip[0], trip[-1], cost, early, late, span, trip))
        for i in range(1, n + 1):
            if time.monotonic() >= until or len(self.arc) > 135000:
                raise TimeoutError
            a = n + i
            if i in max_start:
                self.arc.append((0, i, c[0][i] - c[0][end], e[i], l[0], 0, ()))
            if a not in min_end:
                continue
            self.arc.append((a, end, c[a][end], e[end], l[a], 0, ()))
            for j in max_start:
                if (
                    i != j
                    and min_end[a] + d[a] + c[a][j] <= max_start[j] + EPS
                    and (i not in pool.after or pool.after[i] & (1 << j))
                ):
                    elapsed = d[a] + c[a][j]
                    self.arc.append(
                        (
                            a,
                            j,
                            c[a][j],
                            max(e[j], e[a] + elapsed),
                            min(l[a], l[j] - elapsed),
                            elapsed,
                            (),
                        )
                    )

    def formulation(self, timed, until):
        I, n, end = self.I, self.I.n, self.I.end
        e, l = I.e, I.l
        m = SparseModel()
        cover = [-1] + [m.row(1.0, 1.0) for _ in range(n)]
        flow = [m.row(0, I.K)] + [m.row(0, 0) for _ in range(end - 1)]
        incoming, outgoing = [[] for _ in range(end)], [[] for _ in range(end)]
        for j, (a, b, cost, early, late, span, r) in enumerate(self.arc):
            if j % 1024 == 0 and time.monotonic() >= until:
                raise TimeoutError
            m.column(self.scale * cost)
            m.put(j, flow[a])
            if b != end:
                m.put(j, flow[b], -1.0)
                incoming[b].append((early, j))
            if a:
                outgoing[a].append((late, j))
            for u in r:
                if u <= n:
                    m.put(j, cover[u])

        # Threshold cliques on the two sides of each flow vertex. An
        # arrival later than t is incompatible with leaving at or before t.
        for v in range(1, end):
            if time.monotonic() >= until:
                raise TimeoutError
            inn, out = incoming[v], outgoing[v]
            if not inn or not out:
                continue
            if v <= n:
                levels = sorted(set(t for t, _ in inn))
            else:
                levels = sorted(set(t + 2 * EPS for t, _ in out))
            stride = max(1, len(levels) // (20 if timed else 8))
            last = (-1, -1)
            for t in levels[::stride]:
                left = [j for s, j in inn if s >= t]
                right = [j for s, j in out if s < t - EPS]
                if left and right and (len(left), len(right)) != last:
                    last = (len(left), len(right))
                    # Use the smaller equivalent cut by flow conservation.
                    if len(left) * 2 < len(inn):
                        row = m.row(hi=0)
                        for j in left:
                            m.put(j, row)
                        for s, j in out:
                            if s >= t - EPS:
                                m.put(j, row, -1.0)
                    else:
                        row = m.row(hi=0)
                        for j in right:
                            m.put(j, row)
                        for s, j in inn:
                            if s < t:
                                m.put(j, row, -1.0)
        if not timed:
            return m

        # Time variables use offsets from the earliest times. Include a
        # propagated lower bound on departure only if duration can bind.
        factor = 100.0 / max(I.width, I.horizon / max(1, n), EPS)
        dur = I.T < I.horizon - EPS
        tm, dep = {}, {}
        for v in range(1, end):
            if not outgoing[v] or not incoming[v]:
                continue
            window = max(0.0, l[v] - e[v]) * factor
            tv = tm[v] = m.column(0, 0, window)
            earliest = m.row(hi=0.0)
            latest = m.row(hi=window)
            m.put(tv, earliest, -1.0)
            m.put(tv, latest)
            for t, j in incoming[v]:
                m.put(j, earliest, factor * (t - e[v]))
            for t, j in outgoing[v]:
                m.put(j, latest, factor * (l[v] - t))
            if dur:
                dep[v] = m.column(0, 0, (l[0] - e[0]) * factor)
                row = m.row(hi=(e[v] - e[0] - I.d[0] - I.c[0][v]) * factor)
                m.put(dep[v], row)
                m.put(tv, row, -1.0)
                row = m.row(hi=(I.T + e[0] - e[v] - I.d[v] - I.c[v][end]) * factor)
                m.put(tv, row)
                m.put(dep[v], row, -1.0)
        edges = {}
        for j, (a, b, _, _, _, span, r) in enumerate(self.arc):
            if j % 1024 == 0 and time.monotonic() >= until:
                raise TimeoutError
            if a not in tm or b not in tm:
                continue
            big = (l[a] + span - e[b]) * factor
            if big <= 0 and not dur:
                continue
            if (a, b) not in edges:
                row = m.row(hi=max(0.0, l[a] - e[a]) * factor)
                m.put(tm[a], row)
                m.put(tm[b], row, -1.0)
                rdep = None
                if dur:
                    rdep = m.row(hi=(l[0] - e[0]) * factor)
                    m.put(dep[b], rdep)
                    m.put(dep[a], rdep, -1.0)
                edges[a, b] = (row, rdep)
            row, rdep = edges[a, b]
            m.put(j, row, max(0.0, big))
            if dur:
                m.put(j, rdep, (l[0] - e[0]) * factor)
        return m

    def decode(self, x):
        I = self.I
        used = set()
        selected = {}
        roots = []
        for j in range(len(self.arc)):
            if x[j] < 0.5:
                continue
            a, b, _, _, _, _, r = self.arc[j]
            if not a:
                roots.append(b)
            else:
                selected[a] = (b, r)
        if len(roots) > I.K:
            return
        routes = []
        for v in roots:
            seq = []
            while v != I.end:
                if v in used or v not in selected:
                    return
                used.add(v)
                v, trip = selected[v]
                seq.extend(trip)
            if self.pool.s.schedule(seq) is None:
                return
            routes.append(seq)
        if len(used) != len(selected) or sum(map(len, routes)) != 2 * I.n:
            return
        return routes + [[] for _ in range(I.K - len(routes))]

    def hint(self, routes):
        if not routes:
            return None
        wanted = set()
        for r in routes:
            last = 0
            for trip in fragments(self.I, r):
                wanted.add((last, trip[0], ()))
                wanted.add((trip[0], trip[-1], trip))
                last = trip[-1]
            if last:
                wanted.add((last, self.I.end, ()))
        values = [float((a, b, r) in wanted) for a, b, _, _, _, _, r in self.arc]
        if sum(values) == len(wanted):
            return values

    def solve(self, until, current, send, complete):
        import highspy as hs
        import numpy as np

        if time.monotonic() >= until - 0.05:
            return False
        h = self.formulation(False, until).native(until)
        h.setOptionValue("time_limit", min(2.0, max(0.0, (until - time.monotonic()) * 0.2)))
        h.run()
        if h.getModelStatus() == hs.HighsModelStatus.kOptimal:
            sol = h.getSolution()
            z = h.getObjectiveValue()
            if all(v < 1e-7 or v > 1 - 1e-7 for v in sol.col_value):
                r = self.decode(sol.col_value)
                if r is not None:
                    send(r)
                    return complete
            now, inc = current()
            if inc is not None:
                slack = max(0.0, (now - self.offset) * self.scale - z) + 1.0e-5
                start = self.hint(inc)
                reduced = sol.col_dual
                self.arc = [
                    a for j, a in enumerate(self.arc) if reduced[j] <= slack or (start and start[j])
                ]
                if complete and z >= (now - self.offset) * self.scale - 1e-8:
                    return True
        del h
        if time.monotonic() >= until - 0.05:
            return False
        nb = len(self.arc)
        h = self.formulation(True, until).native(until, nb)

        def improvement(event):
            try:
                routes = self.decode(event.data_out.mip_solution)
                if routes is not None:
                    send(routes)
            except Exception:
                pass

        h.cbMipImprovingSolution += improvement
        while time.monotonic() < until - 0.05:
            hint = self.hint(current()[1])
            if hint:
                h.setSolution(nb, np.arange(nb, dtype=np.int32), np.array(hint))
            left = until - time.monotonic()
            if left < 0.04:
                return False
            h.setOptionValue("time_limit", max(0.01, left - 0.03))
            h.run()
            info, sol = h.getInfo(), h.getSolution()
            if not sol.value_valid:
                return False
            routes = self.decode(sol.col_value)
            if routes is not None:
                send(routes)
                return complete and info.mip_gap <= 1.0e-9
            # Exclude exceptional disconnected zero travel cycles or
            # numerically infeasible paths before trying again.
            values = sol.col_value
            bad = [j for j in range(nb) if values[j] > 0.5]
            if not bad or time.monotonic() >= until - 0.05:
                return False
            h.addRow(-math.inf, len(bad) - 1, len(bad), bad, [1.0] * len(bad))
        return False


def state_bound(pool, upper, until):
    """LP relaxation for pruning the enumeration.

    States remember just the last event and the onboard request set. Each
    feasible solution is a flow selecting every pickup once. A partial
    trip's accumulated positive reduced costs are a lower bound on what it
    adds to the LP bound, even if some other edges are at their upper bound.
    """
    import highspy as hs

    I = pool.I
    q, c, n, end = I.q, I.c, I.n, I.end
    # Projecting a route onto the users of a consecutive arc preserves
    # that arc and yields necessary compatibility and service bounds.
    allowed = [set() for _ in range(end)]
    for trip, *_ in pool.all():
        if len(trip) <= 4:
            for a, b in zip(trip, trip[1:]):
                allowed[a].add(b)
    for i in range(1, n + 1):
        allowed[0].add(i)
        allowed[n + i].add(end)
        for j in range(1, n + 1):
            if pool.after[i] & (1 << j):
                allowed[n + i].add(j)
    model = SparseModel()
    fleet = model.row(0, I.K)
    cover = [0] + [model.row(1.0, 1.0) for _ in range(n)]
    flow = {(0, 0): fleet}
    stack = [(0, 0, (), 0)]
    keys = []
    first = [0] * (n + 1)
    for (i, j), ends in pool.finish.items():
        if ends & (1 << i):
            first[i] |= 1 << j
        if ends & (1 << j):
            first[j] |= 1 << i
    scale = 100.0 / I.scale
    entering, leaving = defaultdict(list), defaultdict(list)
    e, l, d = I.e, I.l, I.d
    while stack:
        a, mask, onboard, load = stack.pop()
        if len(keys) > 80000 or time.monotonic() >= until:
            return None
        for b in sorted(allowed[a]):
            if b == end:
                if mask:
                    continue
            elif b <= n:
                if load + q[b] > I.Q or (mask & (1 << b)):
                    continue
                if any(not pool.overlap[u] & (1 << b) for u in onboard):
                    continue
                new = mask | (1 << b)
                rem = onboard + (b,)
            else:
                u = b - n
                if u not in onboard:
                    continue
                new = mask ^ (1 << u)
                if new & ~first[u]:
                    continue
                rem = tuple(k for k in onboard if k != u)
            # Project onto all passengers who stay on board over this
            # connection. This tightens the arrival and departure bounds.
            ds = d[a] + c[a][b]
            early, late = max(e[b], e[a] + ds), min(l[a], l[b] - ds)
            possible = True
            for u in onboard:
                extra = c[u][a] + (d[a] if a != u else 0.0) + c[a][b]
                back = c[b][n + u] + (d[b] if b != n + u else 0.0)
                if extra + back > I.L + EPS:
                    possible = False
                    break
                early = max(early, e[u] + d[u] + extra)
                late = min(late, l[n + u] - back - ds)
            if not possible or early > l[b] + EPS or e[a] > late + EPS:
                continue
            j = model.column(scale * (c[a][b] - (c[0][end] if a == 0 else 0.0)))
            if a:
                leaving[a, mask].append((late, j))
            if b != end:
                entering[b, new].append((early, j))
            model.put(j, flow[a, mask])
            keys.append((a, mask, b))
            if b != end:
                if (b, new) not in flow:
                    flow[b, new] = model.row(0.0, 0.0)
                    stack.append((b, new, rem, load + q[b]))
                model.put(j, flow[b, new], -1.0)
                if b <= n:
                    model.put(j, cover[b])
    for state, inn in entering.items():
        if time.monotonic() >= until:
            return None
        out = leaving[state]
        if not inn or not out:
            continue
        levels = sorted(set(t for t, _ in inn))
        last = -1
        for t in levels[:: max(1, len(levels) // 6)]:
            right = [j for s, j in out if s < t - EPS]
            if right and len(right) != last:
                last = len(right)
                row = model.row(hi=0.0)
                for j in right:
                    model.put(j, row)
                for s, j in inn:
                    if s < t:
                        model.put(j, row, -1.0)
    h = model.native(until)
    h.setOptionValue("time_limit", min(2.0, max(0.0, until - time.monotonic())))
    h.run()
    if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
        return None
    z = h.getObjectiveValue() / scale + c[0][end] * I.K
    if z >= upper - 1.0e-10 * I.scale:
        return {}, 0.0
    red = dict(zip(keys, (max(0.0, x / scale) for x in h.getSolution().col_dual)))
    return red, upper - z + I.scale * 1e-6


def append_seed(I, S, users):
    """Append pairs in time order with an incremental duration test."""
    n, c, d, e, l = I.n, I.c, I.d, I.e, I.l
    routes = [[] for _ in range(I.K)]
    failed = []
    used = 0
    ready = [(0, e[0] + d[0], d[0], l[0])] * I.K
    for ix, u in enumerate(users):
        if time.monotonic() >= S.deadline:
            return routes, failed + users[ix:]
        v = n + u
        best = None
        for k in range(min(used + 1, I.K)):
            if k % 512 == 511 and time.monotonic() >= S.deadline:
                return routes, failed + users[ix:]
            a, t, h, latest = ready[k]
            link = c[a][u]
            arrival = max(e[u], t + link)
            if arrival > l[u] + EPS:
                continue
            direct = d[u] + c[u][v]
            finish = max(e[v], arrival + direct) + d[v]
            total = h + link + direct + d[v]
            depart = min(latest, l[u] - h - link, l[v] + d[v] - total)
            if (
                finish > l[v] + d[v] + EPS
                or total + c[v][-1] > I.T + EPS
                or max(e[-1], finish + c[v][-1]) > depart + I.T + EPS
            ):
                continue
            cost = link - c[a][-1]
            if best is None or cost < best[0]:
                best = cost, k, (v, finish, total, depart)
        if best:
            _, k, ready[k] = best
            routes[k].extend((u, v))
            used = max(used, k + 1)
        else:
            failed.append(u)
    if failed:
        failed = S.insert_all(routes, failed, -1, 0.0)
    return routes, failed


def trivial_routes(I, S):
    """Keep the best partial attempt for the repair search."""
    best = None
    users = list(range(1, I.n + 1))
    if I.K >= I.n:
        return [[u, u + I.n] for u in users] + [[] for _ in range(I.K - I.n)], []
    if I.n**2 > 300000 or I.n**2 * min(1, I.width / I.horizon) / I.K > 25000:
        order = sorted(users, key=lambda i: I.l[i])
        best = append_seed(I, S, order)
        if not best[1] or time.monotonic() >= S.deadline:
            return best
    for mode in (-1, 0, 2, -2, -3):
        if mode == -1:
            users.sort(key=lambda i: I.l[i])
        elif mode == -2:
            users.sort(key=lambda i: I.l[i + I.n])
        elif mode == -3:
            users.sort(key=lambda i: (I.l[i] - I.e[i] + I.l[i + I.n] - I.e[i + I.n], -I.q[i]))
        if mode == 2 and I.K * I.n**2 > 1500000:
            continue
        routes = [[] for _ in range(I.K)]
        un = S.insert_all(routes, users, mode, 0.0)
        if not un:
            return routes, []
        if best is None or len(un) < len(best[1]):
            best = routes, un
        if time.monotonic() >= S.deadline:
            break
    return best


def repair(S, routes, un):
    """Swap an unserved request with a conflicting one, then ruin/recreate."""
    rng, I = S.rng, S.I
    freq = [0] * (I.n + 1)
    while un and time.monotonic() < S.deadline:
        update = S.pulse()
        if update is not None:
            return update, []
        u = rng.choice(un)
        freq[u] += 1
        near = S.related(u)
        eject = [
            (freq[v], near[v] * rng.uniform(0.25, 1.5), k, v)
            for k, r in enumerate(routes)
            for v in r
            if v <= I.n
        ]
        eject.sort()
        found = False
        for _, _, k, v in eject[: min(48, len(eject))]:
            if time.monotonic() >= S.deadline:
                return routes, un
            base = [b for b in routes[k] if b != v and b != v + I.n]
            res = S.best_insert(base, u, S.route_info(base))
            if res is not None:
                routes[k] = res[1]
                un.remove(u)
                un.append(v)
                un = S.insert_all(routes, un, 0, 0.0)
                found = True
                break
        if un and (not found or rng.random() < 0.45):
            cand = routes.copy()
            rem = S.remove(cand, rng.randint(2, min(20, max(3, I.n // 3))), rng.randrange(5))
            left = S.insert_all(cand, rem + un, rng.choice([0, 2, 3]), 0.2)
            if len(left) <= len(un):
                routes, un = cand, left
    return routes, un


def network(pool, until, bound=None):
    """Turn trips into the time-labelled arcs used by the compressed master.

    At pickups the state time is before service, at drops it is afterwards.
    Bounds from the onboard-state LP apply also to deadhead connections.
    """
    I = pool.I
    c, e, l, d, n, end = I.c, I.e, I.l, I.d, I.n, I.end
    arcs = [[] for _ in range(I.N)]
    latest, earliest = {}, {}
    red, gap = bound if bound else ({}, math.inf)
    for ix, (r, cost, early, late, span) in enumerate(pool.all()):
        if ix % 512 == 0 and time.monotonic() >= until:
            raise TimeoutError
        if red:
            paid = 0.0
            mask = 0
            for i, j in zip(r, r[1:]):
                mask ^= 1 << (i if i <= n else i - n)
                paid += red.get((i, mask, j), 0.0)
            if paid > gap:
                continue
        a, b = r[0], r[-1]
        early += d[b]
        arcs[a].append((b, late, early, span + d[b], cost, r))
        latest[a] = max(latest.get(a, -math.inf), late)
        earliest[b] = min(earliest.get(b, math.inf), early)
    for a, t in latest.items():
        if red.get((0, 0, a), 0.0) <= gap:
            arcs[0].append((a, t - c[0][a], e[a], c[0][a], c[0][a], ()))
    count = 0
    for b, start in earliest.items():
        if time.monotonic() >= until or count > 150000:
            raise TimeoutError
        allowed = pool.after.get(b - n)
        for a, last in latest.items():
            if (
                a == b - n
                or start + c[b][a] > last + EPS
                or (allowed is not None and not (allowed & (1 << a)))
                or red.get((b, 0, a), 0.0) > gap
            ):
                continue
            arcs[b].append((a, last - c[b][a], e[a], c[b][a], c[b][a], ()))
        if red.get((b, 0, end), 0.0) <= gap:
            arcs[b].append((end, l[end] - c[b][end], e[end], c[b][end], c[b][end] - c[0][end], ()))
        count += len(arcs[b])
    if I.T + EPS < I.horizon:
        return duration_graph(I, arcs, until)
    return compressed(I, arcs, until)


def compressed(I, arcs, until):
    """Generate reachable times, merging states with the same feasible
    suffixes. Each call returns the latest time preserving all its choices.
    Waiting arcs let each transition occur just once per head state."""
    from bisect import bisect_right

    end = I.end
    keys = [[] for _ in range(I.N)]
    vals = [[] for _ in range(I.N)]
    states = [{} for _ in range(I.N)]
    links = [{} for _ in range(I.N)]
    size = checks = 0

    def expand(u, t):
        nonlocal size, checks
        if u == end:
            return l[end], -1
        pos = bisect_right(keys[u], t) - 1
        if pos >= 0 and vals[u][pos][0] + 1e-10 >= t:
            return vals[u][pos]
        latest = l[u] + (d[u] if u > n else 0.0)
        if size > 24000 or checks > 500000 or time.monotonic() > until:
            raise TimeoutError
        choices = []
        for ix, (v, last, E, h, cost, seq) in enumerate(arcs[u]):
            if ix % 1024 == 1023 and time.monotonic() >= until:
                raise TimeoutError
            if t > last + EPS:
                continue
            checks += 1
            next_l, j = expand(v, max(E, t + h))
            latest = min(latest, last, next_l - h)
            choices.append((ix, j))
        latest = max(latest, t)
        idx = states[u].get(latest)
        if idx is None:
            idx = size
            size += 1
            states[u][latest] = idx
            for key in choices:
                old = links[u].get(key)
                if old is None or latest > old[0]:
                    links[u][key] = (latest, idx)
        pos = bisect_right(keys[u], t)
        keys[u].insert(pos, t)
        vals[u].insert(pos, (latest, idx))
        return latest, idx

    n, e, l, d = I.n, I.e, I.l, I.d
    _, root = expand(0, e[0] + d[0])
    edges = []
    for u in range(end):
        if time.monotonic() > until or len(edges) > 110000:
            raise TimeoutError
        for (ix, j), (_, i) in links[u].items():
            v, _, _, _, cost, seq = arcs[u][ix]
            edges.append((i, j, cost, seq, v))
        nodes = sorted(states[u].items())
        for (_, i), (_, j) in zip(nodes, nodes[1:]):
            edges.append((i, j, 0.0, (), u))
    return root, size, edges


def duration_graph(I, arcs, until):
    """For short shifts also track the maximum possible departure and
    elapsed driving + service. Merge equal suffix trees bottom-up."""
    end = I.end
    states = {}
    memo = {}
    edges = []
    visits = 0

    # On arrival at u the earliest time is t. For departure s<=latest,
    # the earliest attainable arrival is max(t, s+length).
    def visit(u, t, length, latest):
        nonlocal visits
        if u == end:
            return -1
        key = (u, t, length, latest)
        if key in memo:
            return memo[key]
        visits += 1
        if visits > 150000 or len(edges) > 42000 or time.monotonic() > until:
            raise TimeoutError
        choices = []
        for ix, (v, L, E, h, _, _) in enumerate(arcs[u]):
            if t > L + EPS or length + h > I.T + EPS:
                continue
            new_latest = min(latest, L - length)
            arrival = max(t + h, E)
            if arrival > new_latest + I.T + EPS:
                continue
            j = visit(v, arrival, length + h, new_latest)
            if j is not None:
                choices.append((ix, j))
        if not choices:
            memo[key] = None
            return None
        label = (u, tuple(choices))
        idx = states.get(label)
        if idx is None:
            idx = len(states)
            states[label] = idx
            for ix, j in choices:
                v, _, _, _, cost, seq = arcs[u][ix]
                edges.append((idx, j, cost, seq, v))
        memo[key] = idx
        return idx

    root = visit(0, I.e[0] + I.d[0], I.d[0], I.l[0])
    if root is None:
        raise TimeoutError
    return root, len(states), edges


def decode(I, net, x):
    root, size, edges = net
    nxt = {}
    roots = []
    for col in x:
        i, j, _, seq, _ = edges[col]
        if i == root:
            roots.append(j)
        else:
            nxt[i] = (j, seq)
    routes = []
    for i in roots:
        r = []
        while i != -1:
            if i not in nxt:
                return None
            i, seq = nxt.pop(i)
            r.extend(seq)
        routes.append(r)
    if nxt or len(routes) > I.K or sum(map(len, routes)) != 2 * I.n:
        return None
    return routes + [[] for _ in range(I.K - len(routes))]


def flow_master(S, net, until, send, current):
    """Unit arc variables, flow conservation, a fleet bound at the source,
    and one partitioning equality per request. The LP dual costs remove
    columns that cannot close the gap to a known feasible solution."""
    import highspy as hp
    import numpy as np

    I = S.I
    root, size, edges = net
    n = I.n
    start, idx, val, cost = [], [], [], []
    for k, (i, j, w, seq, v) in enumerate(edges):
        if k % 1024 == 0 and time.monotonic() > until:
            raise TimeoutError
        start.append(len(idx))
        cost.append(w)
        idx.append(i)
        val.append(1.0)
        if j != -1:
            idx.append(j)
            val.append(-1.0)
        for u in seq:
            if u <= n:
                idx.append(size + u - 1)
                val.append(1.0)
    rhs = np.ones(size + n)
    rhs[:size] = 0.0
    ub = rhs.copy()
    ub[root] = I.K
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 13)
    h.setOptionValue("mip_feasibility_tolerance", 1e-7)
    h.setOptionValue("mip_rel_gap", 1e-10)
    h.setOptionValue("mip_abs_gap", 1e-10)
    h.addRows(len(rhs), rhs, ub, 0, [], [], [])
    m = len(cost)
    # The LP has no explicit column upper bounds. A unit on a fragment
    # or a deadhead is already bounded by the request equalities.
    base = I.K * I.c[0][-1]
    scale = 10.0 / max(max(cost, default=0.0), 1e-10)
    h.addCols(
        m, np.asarray(cost) * scale, np.zeros(m), np.full(m, hp.kHighsInf), len(idx), start, idx, val
    )
    best = math.inf

    def offer(x):
        nonlocal best
        r = decode(I, net, np.flatnonzero(np.asarray(x) > 0.5))
        if r is not None and all(S.schedule(t, False) for t in r):
            w = S.total(r)
            if w < best:
                best = w
                send(r)

    rem = until - time.monotonic()
    if rem < 0.01:
        raise TimeoutError
    h.setOptionValue("presolve", "off")
    h.setOptionValue("time_limit", max(0.01, rem * 0.55))
    h.run()
    if h.getModelStatus() != hp.HighsModelStatus.kOptimal:
        return False
    best, hint = current()
    lb = base + h.getObjectiveValue() / scale
    sol = h.getSolution()
    x = np.asarray(sol.col_value)
    if np.all(abs(x - np.rint(x)) < 1e-6):
        offer(x)

    def closed(bound):
        return math.isfinite(best) and best - bound <= 1e-9 * max(abs(best), 1e-9)

    if closed(lb):
        return True

    costs = np.asarray(sol.col_dual)
    cutoff = max(0.0, (best - lb) * scale) + 1e-5
    keep = costs <= cutoff
    columns = follow_hint(I, net, hint) if hint else None
    if columns:
        keep[columns] = True
    a = np.arange(m, dtype=np.int32)
    h.setOptionValue("presolve", "on")
    h.changeColsBounds(m, a, np.zeros(m), np.array(keep, dtype=np.float64))
    h.changeColsIntegrality(m, a, np.ones(m, dtype=np.uint8))
    if columns:
        x = np.zeros(m)
        x[columns] = 1.0
        h.setSolution(m, a, x)

    def cb(event):
        try:
            offer(event.data_out.mip_solution)
        except (IndexError, ValueError, KeyError, RuntimeError):
            pass

    h.cbMipImprovingSolution.subscribe(cb)
    rem = until - time.monotonic()
    if rem <= 0.01:
        raise TimeoutError
    h.setOptionValue("time_limit", max(0.01, rem - 0.02))
    h.run()
    sol = h.getSolution()
    if sol.value_valid:
        offer(sol.col_value)
    info = h.getInfo()
    lb = info.mip_dual_bound / scale + base
    return info.mip_gap <= 1e-9 and closed(lb)


def follow_hint(I, net, routes):
    root, size, edges = net
    lookup = {}
    for k, (i, j, _, seq, v) in enumerate(edges):
        lookup[i, seq, v] = k
    columns = []
    for r in routes:
        if not r:
            continue
        idx, node = root, 0
        path = []
        for b in fragments(I, r):
            path.extend([((), b[0]), (b, b[-1])])
        path.append(((), I.end))
        for seq, v in path:
            while (idx, seq, v) not in lookup:
                k = lookup.get((idx, (), node))
                if k is None or len(columns) > size + 2 * I.n:
                    return None
                columns.append(k)
                idx = edges[k][1]
            k = lookup[idx, seq, v]
            columns.append(k)
            idx = edges[k][1]
            node = v
    return columns


def solve_pool(pool, until, current, send, full=False, bound=None):
    """Try the tight, time-expanded model. Fall back to continuous time
    variables when too many distinct arrival states are reachable."""
    start = time.monotonic()
    if start >= until - 0.04:
        return False
    expand_until = min(until, start + min(1.1, (until - start) * 0.32))
    try:
        net = network(pool, expand_until, bound)
        if net[2] and time.monotonic() < until - 0.03:
            if flow_master(pool.s, net, until, send, current):
                return full
    except (TimeoutError, RecursionError):
        pass
    if time.monotonic() >= until - 0.08:
        return False
    try:
        m = Master(pool, until)
        if len(m.arc) < 60000:
            return m.solve(until, current, send, full)
    except TimeoutError:
        pass
    return False


def exact_search(S, until, current, send):
    I = S.I
    n = I.n
    # The number of feasible overlapping pickup pairs, and in particular
    # their squared out-degrees, predict the cost of elementary trip DFS.
    if n * n > 170000:
        return False
    pool = TripPool(S)
    t = time.monotonic()
    if not pool.pairs(min(until, t + min(1.8, 0.15 * (until - t)))):
        return False
    work = sum(len(l) ** 2 for l in pool.options.values())
    links = sum(b.bit_count() for b in pool.after.values())
    if work > 14500 or links > 21000 or pool.count > 5500:
        return False
    # Load the optimizer in the worker while ALNS refines its first incumbent.
    import highspy  # noqa: F401

    value, inc = current()
    bound = None
    if work > 3 * n and inc is not None:
        limit = min(until, time.monotonic() + 2.4)
        try:
            bound = state_bound(pool, value, limit)
        except TimeoutError:
            pass
        if bound and bound[1] == 0:
            return True
    pool.seed(inc)
    t = time.monotonic()
    if t > until - 0.04:
        return False
    finish = min(until, t + min(2.0, 0.18 * (until - t)))
    full = pool.enumerate(finish, max_count=24000, bound=bound)
    if not full:
        # Avoid preference for the first few DFS roots in an interrupted
        # enumeration. Start with short trips from every pickup instead.
        pool.by_key = {k: ls for k, ls in pool.by_key.items() if k[2].bit_count() <= 2}
        pool.count = sum(map(len, pool.by_key.values()))
        pool.enumerate(
            min(until, time.monotonic() + 0.5), max_count=7000, depth=3, width=6, bound=bound
        )
    # ALNS runs throughout pricing. Use any newer cutoff for the final
    # network, including columns generated under the previous cutoff.
    now, inc = current()
    if bound and now < value:
        gap = bound[1] - (value - now)
        if gap <= 0:
            return True
        bound = (bound[0], gap)
        value = now
    pool.seed(inc)
    end = min(until, time.monotonic() + (10.0 if full else 3.0))
    if solve_pool(pool, end, current, send, full, bound):
        return True
    t = time.monotonic()
    if until - t < 0.3:
        return False
    if not full and bound:
        # Reprice with the improved cutoff. The prior dual solution remains
        # a valid bound regardless of the incumbent used to obtain it.
        val, inc = current()
        if val < value - 1e-9:
            gap = bound[1] - (value - val)
            if gap <= 0:
                return True
            bound = bound[0], gap
            pool.by_key = {k: ls for k, ls in pool.by_key.items() if k[2].bit_count() <= 2}
            pool.count = sum(map(len, pool.by_key.values()))
            pool.seed(inc)
            full = pool.enumerate(
                min(until, t + min(3.0, (until - t) * 0.2)), max_count=30000, bound=bound
            )
    if full and time.monotonic() < until - 0.1:
        # Continuous time often proves optimality with far fewer columns
        # when many different paths reach the same node.
        end = min(until, time.monotonic() + 8.0)
        return Master(pool, end).solve(end, current, send, True)
    return False


def mix_trips(S, routes, pool, step, until):
    """Reopen clusters of related passengers, letting other vehicles
    exchange whole trips or change the order of their pickups and drops."""
    from itertools import permutations

    I, rng = S.I, S.rng
    trips = [b for r in routes for b in fragments(I, r)]
    if not trips:
        return
    rng.shuffle(trips)
    anchor = trips[0][0]
    dist = S.related(anchor)
    if step % 5 == 3:
        trips.sort(key=lambda b: abs(I.e[b[0]] - I.e[anchor]) + rng.random() * 0.18 * I.width)
    else:
        trips.sort(key=lambda b: min(dist[u] for u in b if u <= I.n) * rng.uniform(0.55, 1.45))
    chosen = []
    limit = 6 + step % 7
    for b in trips:
        users = [u for u in b if u <= I.n]
        if len(chosen) + len(users) > limit and len(chosen) >= 4:
            break
        chosen.extend(users)
        if len(chosen) >= limit:
            break
    if len(chosen) > 14:
        chosen = rng.sample(chosen, 14)
    if step % 6 != 0:
        end = min(until, time.monotonic() + 0.13)
        if pool.pairs(end, chosen):
            pool.enumerate(end, max_count=pool.count + 2200, depth=3 + int(step % 3 == 1))
        # Only these customers were paired. All feasible empty links to
        # and from unselected customers must still be available.
        pool.after.clear()
    for ix, tr in enumerate(trips):
        if time.monotonic() > until:
            break
        users = [u for u in tr if u <= I.n]
        if 2 <= len(users) <= 3 and sum(I.q[u] for u in users) <= I.Q and (step % 4 == 0 or ix < 8):
            for a in permutations(users):
                for b in permutations([v + I.n for v in users]):
                    pool.add(a + b)
        if 1 < len(users) < 20 and (ix < 5 or step % 6 == 2):
            for u in users:
                pool.add((u, u + I.n))
                for part in fragments(I, tuple(v for v in tr if v != u and v != u + I.n)):
                    pool.add(part, check=False)


def local_solver(S, routes, step, until, send):
    """Select whole vehicles by relatedness for large instances. Map any
    changed routes back into the incumbent before sending an improvement."""
    I, rng = S.I, S.rng
    active = [k for k, r in enumerate(routes) if r]
    if not active:
        return
    k0 = rng.choice(active)
    pivot = rng.choice([v for v in routes[k0] if v <= I.n])
    scores = S.related(pivot)
    active.sort(key=lambda k: min(scores[v] for v in routes[k] if v <= I.n) * rng.uniform(0.6, 1.6))
    chosen = []
    total = 0
    for k in active:
        if total + len(routes[k]) // 2 > 50 + 10 * (step % 5) and len(chosen) >= 2:
            continue
        chosen.append(k)
        total += len(routes[k]) // 2
    if total > 220 or not chosen:
        return
    if len(active) < len(routes):
        chosen.append(next(k for k, r in enumerate(routes) if not r))
    clients = [v for k in chosen for v in routes[k] if v <= I.n]
    back = [0] + clients + [v + I.n for v in clients] + [I.end]
    local = {u: i for i, u in enumerate(back)}
    inc = [[local[u] for u in routes[k]] for k in chosen]
    nodes = [
        dict(
            node_id=j,
            x=I.x[u],
            y=I.y[u],
            earliest_time=I.e[u],
            latest_time=I.l[u],
            service_duration=I.d[u],
            load=I.q[u],
        )
        for j, u in enumerate(back)
    ]
    sub = Inst(
        dict(
            num_users=len(clients),
            num_vehicles=len(chosen),
            nodes=nodes,
            vehicle_capacity=I.Q,
            maximum_ride_time=I.L,
            maximum_route_duration=I.T,
        )
    )
    s = Solver(sub, rng.randrange(1000000), until)
    best = [s.total(inc), inc]

    def lift(rr):
        cost = s.total(rr)
        if cost < best[0] - 1e-10:
            best[:] = cost, rr
            updated = routes.copy()
            for k, r in zip(chosen, rr):
                updated[k] = [back[u] for u in r]
            send(updated)

    if exact_search(s, until, lambda: best, lift):
        return True
    t = time.monotonic()
    if t < until - 0.1:
        pool = TripPool(s)
        pool.seed(best[1])
        mix_trips(s, best[1], pool, step, min(until, t + 0.25))
        solve_pool(pool, until, lambda: best, lift)
    return True


def optimize(S, until, current, send):
    I = S.I
    if time.monotonic() > until - 0.1:
        return False
    if exact_search(S, until, current, send):
        return True
    archive = []
    step = 0
    while time.monotonic() < until - 0.18:
        _, routes = current()
        if not routes:
            return False
        step += 1
        t = time.monotonic()
        # A very large number of empty connections calls for a subfleet.
        active = sum(bool(r) for r in routes)
        if I.n * I.n > 100000 or (step % 7 == 0 and active >= 4):
            try:
                if local_solver(S, routes, step, min(until, t + 2.0), send):
                    continue
            except (TimeoutError, RecursionError):
                continue
            if I.n * I.n > 100000:
                return False
        pool = TripPool(S)
        pool.seed(routes)
        if step % 4:
            for old in archive[-3:]:
                pool.seed(old)
        if S.sample and step % 3:
            pool.seed(S.sample)
        if not archive or archive[-1] != routes:
            archive.append(routes)
            archive = archive[-4:]
        mix_trips(S, routes, pool, step, min(until, t + 0.24))
        solve_pool(pool, min(until, t + (0.85 if step % 5 else 2.0)), current, send)
    return False


def worker(data, seed, until, conn, initial):
    try:
        I = Inst(data)
        s = Solver(I, seed, until)
        best = [s.total(initial) if initial else math.inf, initial]

        waiting = False

        def current():
            nonlocal waiting
            if not waiting:
                conn.send(("pull", None))
                waiting = True
            if conn.poll(0.03):
                r, s.sample = conn.recv()
                waiting = False
                if r is not None:
                    cost = s.total(r)
                    if cost < best[0] - 1e-9:
                        best[:] = [cost, r]
            return best

        def send(r):
            if r is not None:
                z = s.total(r)
                if z < best[0] - 1e-9:
                    build_solution(I, s, r)
                    best[:] = [z, r]
                    conn.send(("route", r))

        if optimize(s, until, current, send):
            conn.send(("optimal", best[1]))
        elif time.monotonic() < until - 0.3 and current()[1] is not None:
            s.tf = 0.38
            s.run(lambda r, cost: send(r), current()[1])
    except (TimeoutError, BrokenPipeError, EOFError):
        pass
    except Exception as exc:
        print("MIP worker:", type(exc).__name__, str(exc)[:180], file=sys.stderr)
    finally:
        conn.close()


class Optimal(Exception):
    pass


def main():
    args = parse_args()
    deadline = T0 + args.time_limit - max(3.5, 0.08 * args.time_limit)
    with open(args.instance) as f:
        data = json.load(f)
    I = Inst(data)
    stop = deadline - 0.32
    S = Solver(I, args.seed, min(stop, T0 + 1.65), tf=0.20)
    best = [math.inf, None]

    # Each pair needs a vehicle path from origin to destination and the
    # other K-1 paths have at least the direct depot-to-depot length.
    lower = (
        max((I.c[0][u] + I.c[u][u + I.n] + I.c[u + I.n][I.end] for u in range(1, I.n + 1)), default=0.0)
        + (I.K - 1) * I.c[0][I.end]
    )

    def watchdog():
        time.sleep(max(0.0, deadline + 0.5 - time.monotonic()))
        os._exit(0)

    def accept(routes, cost):
        if routes is None or cost >= best[0] - 1.0e-9:
            return
        try:
            sol = build_solution(I, S, routes)
        except (KeyError, ValueError, RuntimeError, IndexError):
            return
        if sol["objective_value"] >= best[0] - 1.0e-9:
            return
        first = best[1] is None
        write_atomic(args.output, sol)
        best[:] = [sol["objective_value"], [list(r) for r in routes]]
        if first:
            threading.Thread(target=_daemon_exit_watchdog, args=(deadline,), daemon=True).start()
            threading.Thread(target=watchdog, daemon=True).start()
        elif best[0] <= lower + 1e-10:
            raise Optimal

    routes, un = trivial_routes(I, S)
    if un:
        routes, un = repair(S, routes, un)
    if not un:
        accept(routes, S.total(routes))
    if time.monotonic() >= stop or (best[1] and best[0] <= lower + 1e-10):
        return

    proc = conn = None

    def poll():
        nonlocal conn
        changed = None
        try:
            while conn is not None and conn.poll(0.0):
                tag, r = conn.recv()
                if tag == "pull":
                    conn.send((best[1], S.sample))
                elif r is not None:
                    accept(r, S.total(r))
                    changed = best[1]
                    if tag == "optimal" and best[1]:
                        raise Optimal
        except (EOFError, OSError):
            conn = None
        return changed

    # Only the parent publishes. The one-thread MIP runs in isolation so
    # native overruns can be stopped without delaying the incumbent writer.
    try:
        if args.workers > 1:
            try:
                import multiprocessing as mp

                ctx = mp.get_context("spawn")
                conn, child = ctx.Pipe()
                proc = ctx.Process(
                    target=worker,
                    args=(data, args.seed + 1000, stop - 0.18, child, best[1]),
                    daemon=True,
                )
                proc.start()
                child.close()
            except (ImportError, OSError, RuntimeError):
                conn = proc = None
        if proc is None:
            sub = min(stop - 0.1, time.monotonic() + 0.6 * (stop - time.monotonic()))
            try:
                if optimize(S, sub, lambda: best, lambda r: accept(r, S.total(r))):
                    return
            except Optimal:
                return
            except Exception:
                pass
        S.deadline = stop
        S.pulse = poll
        while best[1] is None and time.monotonic() < stop:
            poll()
            if best[1] is not None:
                break
            S.deadline = min(stop, time.monotonic() + max(0.5, 0.003 * I.n))
            if un:
                routes, un = repair(S, routes, un)
            if not un:
                accept(routes, S.total(routes))
                if best[1] is None:
                    routes, un = trivial_routes(I, S)
        if best[1] is None:
            return
        S.deadline = stop
        # Improvement after the incumbent is on disk must never turn it into a crash.
        try:
            if best[1] and I.n * I.n * I.K < 2000000:
                r = [[] for _ in range(I.K)]
                if not S.insert_all(r, range(1, I.n + 1), 2, 0.0):
                    accept(r, S.total(r))
                poll()
            if best[1] is not None:
                r = S.polish(best[1].copy(), accept, 0.25)
                accept(r, S.total(r))
                poll()
            S.run(accept, best[1])
            poll()
        except Optimal:
            raise
        except Exception:
            pass
    except Optimal:
        pass
    finally:
        if proc is not None:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=max(0.0, min(0.08, deadline - time.monotonic() - 0.04)))
            if proc.is_alive():
                proc.kill()


if __name__ == "__main__":
    main()
    os._exit(0)
