import time

t0 = time.monotonic()

import argparse
import bisect
import heapq
import json
import math
import os
import random
import threading
from collections import Counter, defaultdict, deque
from itertools import accumulate, combinations

now = time.monotonic
for _env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env] = "1"


class Finished(Exception):
    pass


def log(*args):
    if os.environ.get("LMTS_LOG"):
        print(round(now() - t0, 3), *args, flush=True)


def guard(end):
    if now() >= end:
        raise Finished()


def watchdog(deadline):
    time.sleep(max(0.0, deadline + 0.5 - now()))
    os._exit(0)


def ceildiv(a, b):
    return (a + b - 1) // b


class Problem:
    def __init__(self, data, output, deadline):
        self.output = output
        self.deadline = deadline
        self.end = deadline - min(0.7, 0.1 * max(0.0, deadline - t0))
        self.C = data["capacity"]
        self.M = data["fleet_size"]
        self.T = data["last_departure"]
        self.W = data["wait_weight"]
        self.R = data["ride_weight"]
        self.best = math.inf
        self.trips = None
        self.rand = random.Random(42)
        self.routes = routes = data["routes"]
        self.stops = [r["stops"] for r in routes]
        self.ride = [r["ride_times"] for r in routes]
        self.dur = [r["duration"] for r in routes]
        batches = Counter()
        for a in data["arrivals"]:
            for j, c in enumerate(a["counts"]):
                if c:
                    batches[a["time"], j] += c
        self.dem = [(u, j, c) for (u, j), c in sorted(batches.items())]
        self.N = sum(c for u, j, c in self.dem)
        self.M = min(self.M, max(1, self.N))
        self.C = min(self.C, max(1, self.N))
        self.A = sorted({u for u, j, c in self.dem})
        self.J = len(data["arrivals"][0]["counts"]) if self.N else 0
        self.start = self.A[0] if self.A else 0
        self.dest = [[] for _ in range(self.J)]
        self.releases = defaultdict(list)
        self.counts = [0] * self.J
        for i, (u, j, c) in enumerate(self.dem):
            self.dest[j].append(i)
            self.releases[u].append(i)
            self.counts[j] += c
        self.by_stop = [[] for _ in range(self.J)]
        self.minride = [0] * self.J
        self.pos = [dict(zip(s, range(len(s)))) for s in self.stops]
        seen = set()
        self.K = []
        for k in sorted(range(len(routes)), key=self.dur.__getitem__):
            key = tuple(
                (j, d) for j, d in zip(self.stops[k], self.ride[k]) if j < self.J and self.counts[j]
            )
            if not key or key in seen:
                continue
            seen.add(key)
            self.K.append(k)
            for j, d in key:
                self.by_stop[j].append(k)
                if not self.minride[j] or self.minride[j] > d:
                    self.minride[j] = d
        self.base = sum(self.minride[j] * n for j, n in enumerate(self.counts)) * self.R
        self.offset = sum(u * c for u, j, c in self.dem) * self.W
        self.links = [
            [
                (j, (d - self.minride[j]) * self.R)
                for j, d in zip(s, ride)
                if j < self.J and self.counts[j]
            ]
            for s, ride in zip(self.stops, self.ride)
        ]
        self.dmin = min((self.dur[k] for k in self.K), default=1)
        self.fastest = [self.dur[ks[0]] if ks else self.dmin for ks in self.by_stop]
        self.rounds = (self.T - self.start) // self.dmin + 1
        self.spare = self.M * self.rounds * self.C - self.N
        self.tight = self.spare < self.C
        self.scale = math.gcd(self.W, self.R)
        # Price a single increment on the instance's time lattice. Rescaling
        # minutes must not shrink the repair radius or freeze the annealer.
        tick = self.dmin
        ride_tick = 0
        for u in self.A:
            tick = math.gcd(tick, u - self.start)
        for k in self.K:
            tick = math.gcd(tick, self.dur[k])
            for d in self.ride[k]:
                ride_tick = math.gcd(ride_tick, d)
        self.unit = max(tick * self.W, ride_tick * self.R)
        self.density = sum(len(self.links[k]) for k in self.K) / max(
            1, len(self.K) * sum(bool(c) for c in self.counts)
        )
        self.prices = None
        self.priced_all = False
        self.lb = self.base
        self.doms = defaultdict(list)
        self.solved_windows = {}
        self.patterns = None
        self.cut_rows = []
        self.pattern_bound = None
        self.pool_limit = None
        self.repriced = False
        self.tail_price = {}
        self.cut_duals = None
        self.lp_load = Counter()
        self.quantum = None
        self.projected_bound = 0
        # Detect demand near a common fraction of a bus. For a fixed
        # dispatch plan, take a basic optimal transportation flow. Each
        # basic arc is a cut of its basis tree: a signed sum of a subset
        # of demands and whole vehicle capacities. Hence m*y differs
        # from a multiple of C by at most the total rounding error E,
        # even if a batch is split. Keep the exact (unrounded) flows.
        if self.C > 50 and len(self.dem) <= 1200:
            for m in range(1, min(self.C // 5, 24) + 1):
                e = sum(abs(m*q - self.C * ((m*q + self.C//2)//self.C))
                        for _, _, q in self.dem)
                if 8 * e < self.C:
                    self.quantum = m, e
                    break

    def publish(self, trips, expected=None):
        # Board vectors use the original catalogue. Assign vehicles by interval
        # partitioning and check the queues independently of the solver.
        free = []
        used = 0
        remain = [0] * self.J
        h = 0
        val = -self.offset
        out = []
        trips = sorted(trips, key=lambda z: z[0])
        for t, k, b in trips:
            if self.trips is not None and len(out) % 1024 == 0:
                guard(self.end)
            if not 0 <= t <= self.T or len(b) != len(self.stops[k]):
                return
            if free and free[0][0] <= t:
                v = heapq.heappop(free)[1]
            elif used < self.M:
                v = used
                used += 1
            else:
                return
            heapq.heappush(free, (t + self.dur[k], v))
            while h < len(self.dem) and self.dem[h][0] <= t:
                _u, j, c = self.dem[h]
                remain[j] += c
                h += 1
            load = 0
            for j, d, q in zip(self.stops[k], self.ride[k], b):
                if type(q) != int or q < 0 or q > remain[j]:
                    return
                remain[j] -= q
                val += q * (self.W * t + self.R * d)
                load += q
            if not 1 <= load <= self.C:
                return
            out.append({"departure": t, "route": k, "vehicle": v, "board": b})
        if h < len(self.dem) or any(remain) or val >= self.best:
            return
        if expected is not None and expected != val:
            log("rejected move", expected, val)
            return
        if self.output is None:
            # A small projected instance lives only in memory. Never
            # publish its rounded passenger counts to the solution file.
            self.best, self.trips = val, trips
            if self.best <= self.lb:
                raise Finished()
            return
        tmp = self.output + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"trips": out, "objective_value": val}, f, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, self.output)
        if self.trips is None:
            threading.Thread(target=watchdog, args=(self.deadline,), daemon=True).start()
        self.best = val
        self.trips = trips
        log("incumbent", val, len(trips))
        if self.best <= self.lb:
            raise Finished()

    def unpack(self, trips):
        # Disaggregate an anonymous timetable into FIFO batch flows.
        index = [0] * self.J
        rem = [c for t, j, c in self.dem]
        rows = []
        for t, k, b in trips:
            if len(rows) % 1024 == 0:
                guard(self.end)
            row = {}
            for j, q in zip(self.stops[k], b):
                while q:
                    i = self.dest[j][index[j]]
                    take = min(q, rem[i])
                    row[i] = take
                    q -= take
                    rem[i] -= take
                    if rem[i] == 0:
                        index[j] += 1
            rows.append((t, k, row))
        return rows

    def pack(self, flows):
        # Multiple identical simultaneous trips are a single arc in the model.
        trips = []
        for (t, k), quantities in flows.items():
            cap = self.C
            board = [0] * len(self.stops[k])
            for j, q in quantities.items():
                p = self.pos[k][j]
                while q:
                    take = min(q, cap)
                    board[p] += take
                    cap -= take
                    q -= take
                    if not cap:
                        trips.append((t, k, board))
                        if len(trips) % 1024 == 0:
                            guard(self.end)
                        cap = self.C
                        board = [0] * len(board)
            if cap != self.C:
                trips.append((t, k, board))
        return trips

    def direct(self):
        # Zero-wait service on each destination's fastest ride.
        work = defaultdict(Counter)
        fastest = {}
        for t, j, c in self.dem:
            if now() > t0 + 0.45:
                return
            if j not in fastest:
                fastest[j] = min(self.by_stop[j], key=lambda k: (self.ride[k][self.pos[k][j]], self.dur[k]))
            k = fastest[j]
            q = ceildiv(c, self.C)
            if q > self.M:
                return
            work[t, k][j] += c
        self.publish(self.pack(work))

    def seat_bound(self):
        # Relax each bus to C independent seats with the shortest possible
        # round trip. The i-th boarding is no earlier than the i-th release
        # or the return of seat i - M*C. Compute this recursion in batches.
        free = [(self.start, self.M * self.C)]
        wait = 0
        work = 0
        for u in self.A:
            amount = sum(self.dem[i][2] for i in self.releases[u])
            while amount:
                work += 1
                if work % 512 == 0 and (now() >= self.end or work > 150000):
                    return
                t, n = heapq.heappop(free)
                while free and free[0][0] == t:
                    n += heapq.heappop(free)[1]
                q = min(amount, n)
                if n > q:
                    heapq.heappush(free, (t, n - q))
                t = max(u, t)
                heapq.heappush(free, (t + self.dmin, q))
                amount -= q
                wait += q * (t - u)
        self.lb = max(self.lb, self.base + self.W * wait)
        if self.best <= self.lb:
            raise Finished()

    def small_search(self, finish):
        # For small queues, enumerate only FIFO loads. Once trip order and
        # loads are fixed each departure can be advanced to the first time
        # consistent with this order, its riders and the earliest free bus.
        if self.N > 16 or self.J > 80 or len(self.K) * self.N > 450:
            return
        memo = {}
        releases = [[] for _ in self.dest]
        for u, j, c in self.dem:
            releases[j].extend([u] * c)
        plans = []
        for k in self.K:
            partial = [(0, 0, ())]
            for j, d in self.links[k]:
                if now() >= finish or len(partial) > 4000:
                    return
                extra = [(s + q, v + q * d, items + ((j, q),))
                         for s, v, items in partial
                         for q in range(1, min(self.C - s, self.counts[j]) + 1)]
                partial.extend(extra)
            for s, v, items in partial[1:]:
                plans.append((v, -s, k, items))
        plans.sort()
        trips = []

        def visit(counts, free, previous, cost):
            if cost >= self.best:
                return
            if not any(counts):
                self.publish(trips)
                return
            if now() >= finish:
                raise TimeoutError()
            key = counts, free, previous
            if memo.get(key, math.inf) <= cost:
                return
            memo[key] = cost
            minimum = max(previous, free[0])
            if minimum > self.T:
                return
            for h, (v, negsize, k, items) in enumerate(plans):
                if cost + v >= self.best:
                    break
                if h % 256 == 0 and now() >= finish:
                    raise TimeoutError()
                if any(q > counts[j] for j, q in items):
                    continue
                nxt = list(counts)
                t, arrival = minimum, 0
                for j, q in items:
                    first = self.counts[j] - counts[j]
                    t = max(t, releases[j][first + q - 1])
                    arrival += sum(releases[j][first:first + q])
                    nxt[j] -= q
                val = cost + v + self.W * (-negsize * t - arrival)
                if val >= self.best:
                    continue
                board = [0] * len(self.stops[k])
                for j, q in items:
                    board[self.pos[k][j]] = q
                rest = list(free[1:])
                bisect.insort(rest, t + self.dur[k])
                trips.append((t, k, board))
                visit(tuple(nxt), tuple(rest), t, val)
                trips.pop()

        try:
            visit(tuple(self.counts), (self.start,) * min(self.N, self.M), self.start, self.base)
        except TimeoutError:
            return
        if self.trips:
            log("exact FIFO", len(memo))
            raise Finished()

    def greedy(self, power, ride_price, end, noise=0, suffix=None, prefix_size=None):
        # Keep a queue per stop. Score an extra vehicle by useful load per
        # minute of occupation, with a discount for detours.
        free = [self.start] * min(self.M, self.N)
        due = [0] * self.J
        C = self.C
        trips = []
        n = len(self.dem) if prefix_size is None else prefix_size
        h = waiting = t = 0
        rng = self.rand
        # In a large catalogue only routes meeting a changed queue have
        # to be rescored. Use version numbers to invalidate old heap entries.
        incremental = (not noise and len(self.K) * max(n, ceildiv(self.N, C)) > 180000
                       and self.density < 0.35)
        if incremental:
            rank = {k: i for i, k in enumerate(self.K)}
            versions = [0] * len(self.routes)
            scores, dirty, previous = [], set(), False
        # Limit the first scan on very large overlapping catalogues.
        # Include routes to the oldest outstanding stop at every decision
        # so that sampling cannot strand an isolated destination.
        width = len(self.K)
        if not incremental:
            avg_size = sum(len(self.links[k]) for k in self.K) / len(self.K)
            work = max(1, ceildiv(self.N, C), n // 2)
            width = min(width, max(10, int(2600000 / (avg_size * work))))
        oldest = 0
        while h < n or waiting:
            if now() >= end:
                return
            t = max(t, free[0]) if waiting else max(free[0], self.dem[h][0])
            if t > self.T:
                return
            while h < n and self.dem[h][0] <= t:
                _u, j, q = self.dem[h]
                due[j] += q
                waiting += q
                if incremental:
                    dirty.update(self.by_stop[j])
                h += 1
            best = -1
            final = t + self.dmin > self.T
            if incremental and (final != previous or len(scores) > 5 * len(self.K)):
                scores.clear()
                dirty.update(self.K)
                previous = final
            if width < len(self.K):
                while oldest < h and not due[self.dem[oldest][1]]:
                    oldest += 1
                if oldest == h:
                    return
                ks = self.by_stop[self.dem[oldest][1]]
                routes = ks[:4] + rng.sample(self.K, width)
            else:
                routes = dirty if incremental else self.K
            for k in routes:
                if len(self.K) > 512 and k % 256 == 0 and now() >= end:
                    return
                if incremental:
                    versions[k] += 1
                left = C
                extra = 0
                for j, d in self.links[k]:
                    load = min(left, due[j])
                    left -= load
                    extra += d * load
                    if left == 0:
                        break
                if left == C:
                    continue
                score = (C - left) / (1 + ride_price * extra / ((C - left) * self.W * self.dmin))
                if not final:
                    score /= self.dur[k] ** power
                if noise:
                    score *= 1 + rng.random() * noise
                if incremental:
                    heapq.heappush(scores, (-score, rank[k], versions[k], k))
                elif score > best:
                    best = score
                    win = k
            if incremental:
                dirty.clear()
                while scores:
                    score, _, version, k = heapq.heappop(scores)
                    if versions[k] == version:
                        best, win = -score, k
                        break
            if best < 0:
                return
            b = []
            left = C
            for j in self.stops[win]:
                q = min(left, due[j])
                due[j] -= q
                left -= q
                waiting -= q
                b.append(q)
                if q and incremental:
                    dirty.update(self.by_stop[j])
            trips.append((t, win, b))
            heapq.heapreplace(free, t + self.dur[win])
        if suffix:
            trips.extend(suffix)
        self.publish(trips)

    def backward(self, end, power, pace=0, suffix=(), remaining=None, deadlines=None):
        # Reserve seats for the last trains first. Each heap entry is the
        # next already assigned trip on one of the vehicles, in reverse time.
        if remaining is None:
            free = [-self.T - max(self.dur)] * self.M
            left = [c for u, j, c in self.dem]
            index = [len(d) - 1 for d in self.dest]
            total = self.N
        else:
            # Join a partial CP packing to a greedy prefix. The suffix
            # consumed the most recent riders at each stop first.
            free = [-t for t in deadlines.elements()]
            heapq.heapify(free)
            total = sum(remaining)
            left = [0] * len(self.dem)
            index = [-1] * self.J
            for j, count in enumerate(remaining):
                for h, i in enumerate(self.dest[j]):
                    if not count:
                        break
                    left[i] = min(count, self.dem[i][2])
                    count -= left[i]
                    index[j] = h
        last = len(left) - 1
        trips = list(suffix)
        while total:
            if now() >= end:
                return
            while not left[last]:
                last -= 1
            deadline = -free[0]
            latest = self.dem[last][0]
            final = deadline > self.T
            if not final and latest + self.dmin > deadline:
                return
            if pace and any(self.dem[self.dest[j][h]][0] + self.fastest[j] > deadline
                            for j, h in enumerate(index) if h >= 0):
                return
            best = -1
            for rank, k in enumerate(self.K):
                if rank % 128 == 0 and now() >= end:
                    return
                t = min(self.T, deadline - self.dur[k])
                if t < self.start:
                    break
                choices = []
                for j, _ in self.links[k]:
                    q = self.C
                    h = index[j]
                    while h >= 0 and q > 0:
                        i = self.dest[j][h]
                        h -= 1
                        u = self.dem[i][0]
                        if u > t or not left[i]:
                            continue
                        # A short remaining turn can serve only some
                        # destinations. A rider at j needs a return slot
                        # no earlier than release + fastest tour to j.
                        need = u + self.fastest[j] if pace else u
                        choices.append((need, -len(self.by_stop[j]), i))
                        q -= left[i]
                if not choices:
                    continue
                cap = self.C
                score = 0.0
                take = []
                for u, _, i in sorted(choices, reverse=True):
                    q = min(cap, left[i])
                    cap -= q
                    take.append((i, q))
                    if pace:
                        score += q / (1 + pace * (deadline - u) / self.dmin) ** 2
                    else:
                        score += q / (1 + (latest - u) / self.dmin)
                    if not cap:
                        break
                if not final:
                    score /= self.dur[k] ** power
                if score > best:
                    best, win, load, depart = score, k, take, t
            if best < 0:
                return
            b = [0] * len(self.stops[win])
            for i, q in load:
                j = self.dem[i][1]
                b[self.pos[win][j]] += q
                left[i] -= q
                total -= q
                while index[j] >= 0 and not left[self.dest[j][index[j]]]:
                    index[j] -= 1
            trips.append((depart, win, b))
            heapq.heapreplace(free, -depart)
        self.publish(trips)

    def advance(self):
        # Left-shift a right-justified feasibility solution with FIFO riders.
        free = [self.start] * min(self.M, len(self.trips))
        trips = []
        for (_, k, b), (_, _, row) in zip(self.trips, self.unpack(self.trips)):
            t = max(free[0], self.dem[max(row)][0])
            heapq.heapreplace(free, t + self.dur[k])
            trips.append((t, k, b))
        self.publish(trips)

    def train_packing(self, finish):
        # Try a timetable in which every vehicle is free again at each
        # chosen train boundary. Then feasibility decomposes into independent
        # capacitated set covers, even with unequal route durations. First
        # give each train a departure, using the largest common separation
        # that fits every suffix. Otherwise merge trains on the latest grid.
        cap, seats = self.C, self.M * self.C
        n = len(self.A)
        if n <= 1 or now() >= finish:
            return
        step = min((self.T - u) // (n - i - 1) for i, u in enumerate(self.A[:-1]))
        parts = defaultdict(Counter)
        prev = self.start - step
        for u in self.A:
            if now() >= finish:
                return
            if step >= self.dmin:
                prev = max(u, prev + step)
            else:
                prev = self.T - ((self.T - u) // self.dmin) * self.dmin
            for i in self.releases[u]:
                _, j, q = self.dem[i]
                parts[prev][j] += q
            if sum(parts[prev].values()) > seats:
                return

        epochs = list(parts) + [self.T + max(self.dur)]
        result = []
        cache = {}
        for t, end in zip(epochs, epochs[1:]):
            if now() + 0.003 >= finish:
                return
            need = parts[t]
            gap = end - t
            key = (gap, tuple(sorted(need.items())))
            if key in cache:
                result.extend((t, k, b) for _, k, b in cache[key])
                continue
            slack = seats - sum(need.values())
            # A superset can carry any load of its subset, provided both
            # routes meet the same next departure. Keep the maximal sets.
            cover = {}
            for k in self.K:
                if self.dur[k] > gap:
                    break
                if now() >= finish:
                    return
                stops = frozenset(j for j, _ in self.links[k] if j in need)
                if stops and stops not in cover:
                    cover[stops] = k
            model = cp.CpModel()
            orders, arcs = [], []
            rows = defaultdict(list)
            seen = defaultdict(list)
            for stops in sorted(cover, key=len, reverse=True):
                if now() >= finish:
                    return
                available = sum(need[j] for j in stops)
                limit = min(self.M, ceildiv(available, cap), (available + slack) // cap)
                if not limit or any(stops <= s for s in seen[min(stops)]):
                    continue
                x = model.new_int_var(0, limit, "")
                orders.append(x)
                loads = []
                k = cover[stops]
                for j in sorted(stops):
                    seen[j].append(stops)
                    y = model.new_int_var(0, min(need[j], limit * cap), "")
                    if need[j] < cap:
                        model.add(y <= need[j] * x)
                    rows[j].append(y)
                    loads.append(y)
                    arcs.append((k, j, y))
                load = cp.LinearExpr.sum(loads)
                model.add(load <= cap * x)
                model.add(load >= cap * x - min(slack, cap - 1))
            model.add_linear_constraint(cp.LinearExpr.sum(orders),
                                        ceildiv(seats - slack, cap), self.M)
            for j, q in need.items():
                if not rows[j]:
                    return
                model.add(cp.LinearExpr.sum(rows[j]) == q)
            solver = cp.CpSolver()
            p = solver.parameters
            p.num_workers = 1
            p.random_seed = 42
            p.cp_model_presolve = False
            p.cp_model_probing_level = 0
            p.linearization_level = 2
            p.symmetry_level = 0
            p.max_time_in_seconds = max(0.001, min(0.15, finish - now()))
            if solver.solve(model) not in (cp.OPTIMAL, cp.FEASIBLE):
                return
            flows = defaultdict(Counter)
            for k, j, y in arcs:
                if q := solver.value(y):
                    flows[t, k][j] += q
            cache[key] = self.pack(flows)
            result.extend(cache[key])
        self.publish(result)

    def wave_seed(self, finish):
        # Pack a release into the latest available vehicle slots. Sorted
        # return deadlines give nested eligibility sets, so only a few
        # cumulative constraints are needed for matching routes to slots.
        # Unused vehicles keep their deadlines for earlier releases.
        due = [self.T + max(self.dur)] * min(self.M, self.N)
        trips = []
        C = self.C
        next_join = self.T
        for t in reversed(self.A):
            if now() >= finish:
                return
            due.sort(reverse=True)
            need = {self.dem[i][1]: self.dem[i][2] for i in self.releases[t]}
            if sum(need.values()) > len(due) * C:
                return
            # Equal stop sets have identical ability to carry the wave.
            # Use the shortest feasible route for each such set.
            routes = {}
            for j in need:
                if now() >= finish:
                    return
                for k in self.by_stop[j]:
                    if self.dur[k] > due[0] - t:
                        break
                    sel = tuple(sorted(need.keys() & self.pos[k].keys()))
                    if sel not in routes or self.dur[k] < self.dur[routes[sel]]:
                        routes[sel] = k
            if not routes:
                return
            model = cp.CpModel()
            rows, dispatch, boards = defaultdict(list), [], []
            for stops, k in routes.items():
                if now() >= finish:
                    return
                total = sum(need[j] for j in stops)
                x = model.new_int_var(0, min(len(due), ceildiv(total, C)), "")
                dispatch.append((self.dur[k], x))
                terms = []
                for j in stops:
                    y = model.new_int_var(0, need[j], "")
                    rows[j].append(y)
                    terms.append(y)
                    boards.append((k, j, y))
                model.add(cp.LinearExpr.sum(terms) <= min(C, total) * x)
            for j, q in need.items():
                model.add(cp.LinearExpr.sum(rows[j]) == q)
            model.add(cp.LinearExpr.sum([x for d, x in dispatch]) <= len(due))
            for a in sorted(set(due[1:])):
                model.add(cp.LinearExpr.sum([x for d, x in dispatch if d > a - t])
                          <= sum(b > a for b in due))
            model.minimize(cp.LinearExpr.sum([d * x for d, x in dispatch]))
            solver = cp.CpSolver()
            params = solver.parameters
            params.num_workers = 1
            params.random_seed = 42
            params.cp_model_presolve = False
            params.cp_model_probing_level = 0
            params.symmetry_level = 0
            params.linearization_level = 2
            params.max_time_in_seconds = min(0.055, max(0.001, finish - now()))
            if solver.solve(model) not in (cp.FEASIBLE, cp.OPTIMAL):
                return
            f = defaultdict(Counter)
            for k, j, y in boards:
                if q := solver.value(y):
                    f[t, k][j] += q
            loads = sorted(self.pack(f), key=lambda a: -self.dur[a[1]])
            for i, (_, k, b) in enumerate(loads):
                due[i] = min(self.T, due[i] - self.dur[k])
                trips.append((due[i], k, b))
            # Once the last few releases have seats reserved, the easy
            # prefix can often be completed in a single forward pass.
            if t != self.start and t <= next_join and min(due) - t >= self.dmin:
                self.greedy(1, 0, finish, suffix=trips, prefix_size=self.releases[t][0])
                if self.trips:
                    return
                next_join = t - 2 * self.dmin
        self.publish(trips)

    def grouped_round(self, remaining, deadlines, finish, mode, widen=1):
        # Build a group for each distinct passenger availability profile of
        # a route. All later return slots can accept the same load.
        cap = self.C
        ends = sorted(deadlines)
        latest = min(self.T, ends[-1] - self.dmin)
        total = sum(remaining)
        seats = self.M * cap
        target = min(seats, total)
        batches = []
        for j, count in enumerate(remaining):
            if now() >= finish:
                return
            for i in self.dest[j]:
                if count <= 0:
                    break
                u, _, q = self.dem[i]
                q = min(count, q)
                count -= q
                if u > latest:
                    return
                batches.append((u + self.fastest[j] * mode, u, j, q))
        batches.sort(reverse=True)
        picked = 0
        for priority, u, j, q in batches:
            picked += q
            if picked >= target:
                break
        cut = priority
        width = max(1, round(self.dmin * 0.15)) * widen
        available = defaultdict(list)
        minimum = [0] * self.J
        maximum = [0] * self.J
        for priority, u, j, q in batches:
            must = u + self.fastest[j] > latest or priority > cut + width // 2
            if must:
                minimum[j] += q
            if must or priority >= cut - width:
                maximum[j] += q
                available[j].append((u, q))
        spare = target - sum(minimum)
        if spare < 0:
            return
        for j, ls in available.items():
            bound = min(maximum[j], minimum[j] + spare)
            if bound == minimum[j]:
                ls[:] = [
                    (u, q)
                    for u, q in ls
                    if u + self.fastest[j] > latest or u + self.fastest[j] * mode > cut + width // 2
                ]
                maximum[j] = bound

        model = cp.CpModel()
        bydest = defaultdict(list)
        orders = defaultdict(list)
        variables = []
        cost = []
        full = target == seats

        for k in self.K:
            if now() >= finish:
                return
            previous = []
            for ret in ends:
                if now() >= finish:
                    return
                t = min(self.T, ret - self.dur[k])
                if t < self.start:
                    continue
                profile = []
                for j, _ in self.links[k]:
                    q = sum(c for u, c in available.get(j, ()) if u <= t)
                    if q:
                        profile.append((j, q))
                if profile == previous:
                    continue
                previous = profile
                amount = sum(q for j, q in profile)
                ub = min(self.M, amount // cap if full else ceildiv(amount, cap))
                if ub == 0:
                    continue
                x = model.new_int_var(0, ub, "")
                orders[ret].append(x)
                cost.append((self.dur[k] + ((ret - ends[0]) // 2 if widen == 1 else 0)) * x)
                loads = []
                for j, q in profile:
                    y = model.new_int_var(0, min(q, ub * cap), "")
                    bydest[j].append((t, y))
                    if q < cap:
                        model.add(y <= q * x)
                    loads.append(y)
                load = cp.LinearExpr.sum(loads)
                model.add(load == cap * x if full else load <= cap * x)
                variables.append((ret, k, profile, loads))
        # Slot eligibility is nested. These suffix bounds are sufficient
        # for the later greedy matching, regardless of the tie-break.
        left = []
        count = 0
        for ret in reversed(ends):
            count += deadlines[ret]
            left.extend(orders[ret])
            model.add(cp.LinearExpr.sum(left) <= count)
        if full:
            model.add(cp.LinearExpr.sum(left) == self.M)
        for j, ls in available.items():
            if now() >= finish:
                return
            if not ls:
                continue
            low = minimum[j]
            top = maximum[j]
            row = bydest[j]
            selected = cp.LinearExpr.sum([y for _, y in row])
            if not full:
                low = top
            model.add_linear_constraint(selected, low, top)
            after = 0
            for u, c in ls:
                after += c
                early = [y for t, y in row if t < u]
                if early:
                    before = cp.LinearExpr.sum(early)
                    if after <= low:
                        model.add(before <= selected - after)
                    else:
                        z = model.new_bool_var("")
                        model.add(before <= selected - after).only_enforce_if(z)
                        model.add(before == 0).only_enforce_if(~z)
            if low != top:
                cost.append(-selected * max(0, ls[-1][0] + self.fastest[j] - int(cut) + width))
        model.minimize(cp.LinearExpr.sum(cost))
        solver = cp.CpSolver()
        p = solver.parameters
        p.num_workers = 1
        p.random_seed = 42
        p.cp_model_presolve = False
        p.cp_model_probing_level = 0
        p.linearization_level = 2
        p.cut_level = 0
        p.symmetry_level = 0
        p.absolute_gap_limit = max(1, self.M // 4) if widen == 1 else 0
        p.max_time_in_seconds = max(0.001, min(0.18, finish - now()))
        status = solver.solve(model)
        if status not in (cp.FEASIBLE, cp.OPTIMAL):
            return
        f = defaultdict(Counter)
        for ret, k, profile, ys in variables:
            for (j, _), y in zip(profile, ys):
                if q := solver.value(y):
                    f[ret, k][j] += q
        todo = sorted(self.pack(f), reverse=True)
        ready = []
        spread = widen == 2 and mode == 0.5
        result = []
        for end in sorted(deadlines.elements()):
            if now() >= finish:
                return
            while todo and todo[-1][0] <= end:
                _, k, b = todo.pop()
                priority = (self.dur[k], -len(todo))
                if spread:
                    priority = (-self.dur[k], len(todo))
                heapq.heappush(ready, (priority, k, b))
            if not ready:
                continue
            _, k, b = heapq.heappop(ready)
            result.append((min(self.T, end - self.dur[k]), k, b))
        return result

    def grouped_seed(self, finish):
        # When successive rotations are almost full, restrict the eligible
        # batches to a band around the last seat in each rotation. Relax
        # the band or re-pack preceding rotations after a failed matching.
        m = self.M
        stack = [(self.counts.copy(), Counter({self.T + max(self.dur): m}), 0, set())]
        trips = []
        variants = ((0, 1), (0.5, 2), (1, 2), (0, 4))
        while stack and now() + 0.01 < finish:
            remaining, deadlines, attempt, seen = stack[-1]
            if attempt >= len(variants):
                stack.pop()
                if trips:
                    del trips[-m:]
                continue
            stack[-1] = (remaining, deadlines, attempt + 1, seen)
            part = self.grouped_round(remaining, deadlines, finish, *variants[attempt])
            if not part:
                continue
            rem = remaining.copy()
            for t, k, b in part:
                for j, q in zip(self.stops[k], b):
                    rem[j] -= q
            if not any(rem):
                self.publish(trips + part)
                return
            if len(part) != m:
                continue
            ends = Counter(t for t, k, _ in part)
            key = (tuple(rem), tuple(sorted(ends.items())))
            if key in seen:
                continue
            seen.add(key)
            trips.extend(part)
            stack.append((rem, ends, 0, set()))

    def reverse_rounds(self, finish, mode, batch_limit=0.08):
        # Peel one rotation from the end of each shuttle path. The latest
        # remaining release at a stop must go first. For a fixed number of
        # riders selected there, taking them in reverse FIFO order leaves
        # the most flexible residual demand.
        cap, m = self.C, self.M
        remaining = self.counts.copy()
        total = self.N
        longest = max(self.dur[k] for k in self.K)
        deadlines = Counter({self.T + longest: m})
        trips = []
        while total and now() + 0.008 < finish:
            ends = sorted(deadlines)
            latest = min(self.T, ends[-1] - self.dmin)
            if (latest < self.start or
                    len(ends) * sum(1 + len(self.links[k]) for k in self.K) > 100000):
                return
            model = cp.CpModel()
            mandatory = [0] * self.J
            choices = defaultdict(list)
            demand = [0] * self.J
            # The next rotation can leave no later than latest - dmin.
            for j, count in enumerate(remaining):
                if j % 128 == 0 and now() >= finish:
                    return
                for i in self.dest[j]:
                    if count == 0:
                        break
                    u, _, q = self.dem[i]
                    q = min(q, count)
                    count -= q
                    if u > latest:
                        return
                    if u > latest - self.fastest[j]:
                        mandatory[j] += q
                    if u >= ends[0] - 2 * self.dmin - longest or total <= m * cap:
                        choices[j].append((u, q))
                        demand[j] += q
            optional = m * cap - sum(mandatory)
            if optional < 0:
                return
            # Even using all vehicles, no destination can use more than
            # the available optional seats in addition to its required load.
            # Trim the earliest riders before building the rotation model.
            for j, row in choices.items():
                excess = demand[j] - mandatory[j] - optional
                if excess > 0:
                    demand[j] -= excess
                    while excess >= row[0][1]:
                        excess -= row.pop(0)[1]
                        if not row:
                            break
                    if excess:
                        u, q = row[0]
                        row[0] = (u, q - excess)
            terms, boards, all_loads, dispatch = [], [], [], []
            assigned = []
            bydest = defaultdict(list)
            for ret in ends:
                dep = []
                for k in self.K:
                    if now() + 0.005 >= finish:
                        return
                    t = min(self.T, ret - self.dur[k])
                    if t < self.start:
                        continue
                    quantities = []
                    for j, _ in self.links[k]:
                        q = sum(q for u, q in choices[j] if u <= t)
                        if q:
                            quantities.append((j, q))
                    if not quantities:
                        continue
                    available = sum(q for _, q in quantities)
                    if available + optional < cap:
                        continue
                    ub = min(deadlines[ret], ceildiv(available, cap), (available + optional) // cap)
                    x = model.new_int_var(0, ub, "")
                    dep.append(x)
                    dispatch.append((t, x))
                    assigned.append((ret, x))
                    loads = []
                    for j, q in quantities:
                        y = model.new_int_var(0, min(q, cap * ub), "")
                        if q < cap:
                            model.add(y <= q * x)
                        bydest[j].append((t, y))
                        boards.append((t, k, j, y))
                        loads.append(y)
                    load = cp.LinearExpr.sum(loads)
                    all_loads.extend(loads)
                    model.add(load <= cap * x)
                    if optional < cap:
                        model.add(load >= cap * x - optional)
                    else:
                        model.add(load >= x)
                    penalty = (latest - t) * (1 + mode) + (mode and self.rand.randrange(3))
                    # Reward short tours, especially on the vehicles that
                    # already have the earliest return deadlines.
                    terms.append((penalty + 1 + (latest - t) ** 2 // 4) * x)
                model.add(cp.LinearExpr.sum(dep) <= deadlines[ret])
            pending = defaultdict(list)
            for j, q in enumerate(demand):
                if now() >= finish:
                    return
                if not q:
                    continue
                row = bydest[j]
                selected = cp.LinearExpr.sum([y for _, y in row])
                model.add(selected >= mandatory[j])
                model.add(selected <= q)
                after = 0
                for pos in range(len(choices[j]) - 1, -1, -1):
                    u, c = choices[j][pos]
                    early = [y for t, y in row if t < u]
                    after += c
                    if early:
                        # The current rotation takes the latest 'selected'
                        # riders at j. Only max(0, selected - after) of
                        # these are available before this release.
                        before = cp.LinearExpr.sum(early)
                        if after <= mandatory[j]:
                            model.add(before <= selected - after)
                        else:
                            flag = model.new_bool_var("")
                            model.add(before == 0).only_enforce_if(~flag)
                            model.add(before <= selected - after).only_enforce_if(flag)
                    if after > mandatory[j]:
                        z = model.new_int_var(0, after, "")
                        model.add(z >= after - selected)
                        pending[j].append((u + self.fastest[j], z))
                        prev = choices[j][pos - 1][0] if pos else latest - 2 * self.dmin
                        terms.append(z * max(1, u - prev))
            # A deferred passenger must fit on a predecessor. Count usable
            # return slots at each change in the predecessor time envelope.
            for a in sorted({t + 1 for t, _ in dispatch}):
                if now() >= finish:
                    return
                if a <= latest - self.dmin:
                    continue
                left = [next(z for u, z in reversed(row) if u >= a)
                        for row in pending.values() if row[0][0] >= a]
                usable = [x for t, x in dispatch if t >= a]
                if left:
                    model.add(cp.LinearExpr.sum(left) <= cap * cp.LinearExpr.sum(usable))
            target = min(total, m * cap)
            loaded = cp.LinearExpr.sum(all_loads)
            if latest < self.start + self.dmin:
                model.add(loaded == target)
            else:
                terms.append(-loaded * (10 * self.dmin + 1))
            model.minimize(cp.LinearExpr.sum(terms))
            solver = cp.CpSolver()
            params = solver.parameters
            params.num_workers = 1
            params.random_seed = 42 + mode
            params.max_time_in_seconds = max(0.001, min(batch_limit, finish - now()))
            params.cp_model_presolve = False
            params.linearization_level = 2
            if batch_limit < 0.4:
                # This is just a construction score. Save cut generation
                # and a tight objective tolerance for the longer retries.
                params.absolute_gap_limit = 4 * self.dmin
                params.cut_level = 0
                params.cp_model_probing_level = 0
                params.symmetry_level = 0
            if solver.solve(model) not in (cp.OPTIMAL, cp.FEASIBLE):
                return
            f = defaultdict(Counter)
            for t, k, j, y in boards:
                q = solver.value(y)
                if q:
                    f[t, k][j] += q
                    remaining[j] -= q
                    total -= q
            part = self.pack(f)
            if not part:
                return
            trips.extend(part)
            for ret, x in assigned:
                deadlines[ret] -= solver.value(x)
            deadlines += Counter(t for t, _, _ in part)
            if (total and latest == self.T and mode == 0
                    and self.spare > self.N // 6):
                for pace in (1, 3, 0.4):
                    if now() + 0.01 >= finish:
                        return
                    self.backward(finish, 1.0, pace, trips, remaining, deadlines)
                    if self.trips:
                        return
        if not total:
            self.publish(trips)

    def dominance(self):
        # A shuttle with only passengers in S can be replaced by another
        # route serving S faster. Orient ties to prevent cyclic replacements.
        for k in self.K:
            if now() > self.end:
                return
            if len(self.links[k]) < 2:
                continue
            others = set()
            for j, _ in self.links[k]:
                others.update(self.by_stop[j])
            if len(others) * len(self.links[k]) > 50000:
                continue
            subsets = set()
            for l in others:
                if now() >= self.end:
                    return
                if self.dur[l] > self.dur[k] or k == l:
                    continue
                a = frozenset(
                    j
                    for j, _ in self.links[k]
                    if j in self.pos[l]
                    and (self.ride[l][self.pos[l][j]], self.dur[l], l)
                    < (self.ride[k][self.pos[k][j]], self.dur[k], k)
                )
                if a:
                    subsets.add(a)
            for s in sorted(subsets, key=lambda a: -len(a)):
                if not any(s <= s1 for s1 in self.doms[k]):
                    self.doms[k].append(s)

    def grid(self, reverse=False, limit=50000):
        # Left-justifying a schedule leaves starts only at releases and returns.
        # For feasibility alone all trips can instead be right-justified.
        D = sorted({self.dur[k] for k in self.K})
        if self.tight and (self.T - self.start) % self.dmin == 0:
            if self.rounds > limit:
                return None
            return list(range(self.start, self.T + 1, self.dmin))
        heap = [0] if reverse else self.A.copy()
        earliest = {}
        if not reverse:
            # A duration cannot produce its first return until a rider
            # for some route of that duration has actually arrived.
            for k in self.K:
                if now() >= self.end:
                    return None
                d = self.dur[k]
                earliest[d] = min(earliest.get(d, self.T),
                                  min(self.dem[self.dest[j][0]][0] for j, _ in self.links[k]))
        seen = set(heap)
        while heap:
            if len(seen) > limit or now() >= self.end:
                return None
            t = heapq.heappop(heap)
            for d in D:
                u = t + d
                if u > (self.T - self.start if reverse else self.T):
                    break
                if u not in seen and (reverse or t >= earliest[d]):
                    seen.add(u)
                    heapq.heappush(heap, u)
        return sorted(self.T - t for t in seen) if reverse else sorted(seen)

    def possible(self, t, k):
        if not self.tight:
            return True
        # In a saturated timetable every vehicle must make 'rounds' trips.
        before = (t - self.start) // self.dmin
        return before + 1 + max(0, 1 + (self.T - t - self.dur[k]) // self.dmin) >= self.rounds

    def fleet(self, model, deps, fixed=()):
        # Interval clique inequalities, evaluated only at possible starts.
        busy = Counter()
        for t, k, _ in fixed:
            busy[t] += 1
            busy[t + self.dur[k]] -= 1
        active = {}
        remove = defaultdict(list)
        nb = 0
        for t, ls in deps.items():
            guard(self.end)
            for k, x in ls:
                remove[t + self.dur[k]].append((t, k))
        events = sorted(set(deps) | set(busy) | set(remove))
        amount = sum(
            bisect.bisect_left(events, t + self.dur[k]) - bisect.bisect_left(events, t)
            for t, ls in deps.items()
            for k, x in ls
        )
        if amount > 1000000:
            # The number of nonzeros in the interval rows can become
            # quadratic. Use the equivalent event balance in that case.
            variables = {(t, k): x for t, ls in deps.items() for k, x in ls}
            previous = 0
            for t in events:
                guard(self.end)
                nb += busy[t]
                ends = [variables[key] for key in remove[t]]
                leaves = [x for _, x in deps.get(t, ())]
                current = model.new_int_var(0, self.M - nb, "")
                model.add(current == previous + cp.LinearExpr.sum(leaves) - cp.LinearExpr.sum(ends))
                previous = current
            return
        for t in events:
            guard(self.end)
            nb += busy[t]
            for key in remove[t]:
                active.pop(key)
            for k, x in deps.get(t, ()):
                active[t, k] = x
            if active and (t in deps or busy[t] > 0):
                model.add(cp.LinearExpr.sum(list(active.values())) <= self.M - nb)

    def solve_cp(
        self, model, finish, extract, exact=False, first=False, presolve=True, seed=42,
        repair=False
    ):
        if now() + 0.012 > finish:
            return
        solver = cp.CpSolver()
        p = solver.parameters
        p.random_seed = seed
        p.num_workers = 1
        p.relative_gap_limit = 0
        p.absolute_gap_limit = 0
        p.cp_model_presolve = presolve
        p.max_presolve_iterations = 2
        if repair:
            # These windows have nearly complete hints. Spend the short
            # time budget on the LP and branching instead of SAT probing.
            p.cp_model_probing_level = 0
            p.symmetry_level = 0
        p.stop_after_first_solution = first
        p.linearization_level = 0 if first and not presolve and not repair else 2
        p.max_time_in_seconds = max(0.001, finish - now())

        class Reporter(cp.CpSolverSolutionCallback):
            def on_solution_callback(cb):
                try:
                    extract(cb.value)
                except Finished:
                    cb.stop_search()
                if now() >= finish:
                    cb.stop_search()

        status = solver.solve(model, Reporter())
        if self.best <= self.lb:
            raise Finished()
        if status in (cp.OPTIMAL, cp.FEASIBLE):
            extract(solver.value)
            log("CP", solver.status_name(status), solver.objective_value, solver.best_objective_bound)
            if (
                exact
                and self.trips is not None
                and (
                    status == cp.OPTIMAL
                    or solver.objective_value - solver.best_objective_bound
                    <= 1.0e-9 * max(1.0, abs(solver.objective_value))
                )
            ):
                if status == cp.OPTIMAL:
                    self.lb = self.best
                raise Finished()
        else:
            log("CP", solver.status_name(status))
        return status

    def saturated(self, finish, optimize):
        # If the system is fully booked and the queue empties at the end
        # of a round, no load or vehicle decision can cross that boundary.
        # The latest grid is sufficient for feasibility with common durations.
        # It is also exact for cost when there is no slack between rotations.
        grid = list(range(self.T - (self.rounds - 1) * self.dmin, self.T + 1, self.dmin))
        blocks = []
        a = released = h = 0
        for r, t in enumerate(grid):
            if now() >= finish:
                return
            while h < len(self.dem) and self.dem[h][0] <= t:
                released += self.dem[h][2]
                h += 1
            if released == (r + 1) * self.M * self.C:
                blocks.append(grid[a : r + 1])
                a = r + 1
        if len(blocks) < 2:
            return
        results = []
        proved = True
        for i, block in enumerate(blocks):
            if now() >= finish:
                return
            cutoff = finish if not optimize else now() + (finish - now()) / (len(blocks) - i)
            status = self.aggregate(block, cutoff, optimize, results, fast=not optimize)
            if status not in (cp.OPTIMAL, cp.FEASIBLE):
                return
            proved &= status == cp.OPTIMAL
        if not optimize:
            self.publish(results)
        elif proved:
            raise Finished()

    def pack_rounds(self, finish, step):
        # Right-justify trips in slots of length step. If every rider released
        # through t fits through t, later arrivals cannot need these slots.
        # Otherwise add another round to this block and solve it jointly.
        seats = self.M * self.C
        groups = Counter()
        for u, _, q in self.dem:
            groups[self.T - (self.T - u) // step * step] += q
        first = min(groups)
        trips = []
        block = []
        demand = 0
        for t in range(first, self.T + 1, step):
            if now() + 0.005 >= finish:
                return
            if not block and t not in groups:
                continue
            block.append(t)
            demand += groups[t]
            if demand > len(block) * seats:
                continue
            if len(block) * len(self.K) > 12000:
                return
            cutoff = min(finish, now() + 0.12 + 0.04 * len(block))
            status = self.aggregate(block, cutoff, False, trips, fast=True, period=step)
            if status in (cp.OPTIMAL, cp.FEASIBLE):
                block = []
                demand = 0
        if not block:
            self.publish(trips)

    def aggregate(self, grid, finish, optimize, block=None, fast=False, reverse=False,
                  period=None, opened=None):
        # Time-indexed dispatch and anonymous boarding per stop. Demand
        # availability is enforced by sparse queue balances at release events.
        model = cp.CpModel()
        step = period or self.dmin
        avail = [0] * self.J
        if block is None:
            dem, counts = self.dem, self.counts
        else:
            a = bisect.bisect_left(self.dem, (grid[0] - step + 1,))
            b = bisect.bisect_left(self.dem, (grid[-1] + 1,))
            dem = self.dem[a:b]
            counts = Counter()
            for _, j, q in dem:
                counts[j] += q
        uniform = block is not None or (
            (self.tight or all(self.dur[k] == self.dmin for k in self.K))
            and len(grid) == self.rounds
            and all(t == self.T - i * self.dmin for i, t in enumerate(reversed(grid)))
        )
        spare = len(grid) * self.M * self.C - sum(counts.values()) if period else self.spare
        tight = spare < self.C
        reverse = reverse and not uniform
        profile = reverse or (tight and not uniform)
        rounds = defaultdict(list)
        if reverse:
            # For feasibility every vehicle can end at T, with no idle
            # minutes between trips. A predecessor must return exactly at a
            # successor departure. Balance these slots backwards from T.
            successors = set(grid)
            arrivals = defaultdict(list)
        if profile:
            envelope = []
            pos, suffix = 0, self.N
            for a in range(self.T - (self.rounds - 1) * self.dmin,
                           self.T + 1, self.dmin):
                if now() >= finish:
                    return
                while pos < len(dem) and dem[pos][0] <= a:
                    suffix -= dem[pos][2]
                    pos += 1
                waste = (self.T - a) // self.dmin * self.M * self.C - suffix
                if waste < 0:
                    return
                envelope.append((a, waste))
            waste, past, boundary = self.spare, [0] * self.J, 0
        h = 0
        deps = defaultdict(list)
        bydest = [[] for j in range(self.J)]
        arcs = []
        costs = []
        hints = defaultdict(Counter)
        if self.trips:
            for t, k, b in self.trips:
                for j, q in zip(self.stops[k], b):
                    hints[t, k][j] += q
        for n, t in enumerate(grid):
            if now() >= finish:
                return
            if uniform:
                prev = avail.copy()
                carry = sum(avail) + spare - n * self.M * self.C
            if profile:
                while boundary < len(envelope) and envelope[boundary][0] < t:
                    a, waste = envelope[boundary]
                    boundary += 1
                    while h < len(dem) and dem[h][0] <= a:
                        _, j, c = dem[h]
                        avail[j] += c
                        h += 1
                    past = avail.copy()
            while h < len(dem) and dem[h][0] <= t:
                _, j, c = dem[h]
                avail[j] += c
                h += 1
            if uniform and carry < 0:
                return
            pinned = opened is not None and boundary not in opened
            for k in self.K:
                if now() >= finish:
                    return
                if pinned and (t, k) not in hints:
                    continue
                if not self.possible(t, k) or (uniform and t < self.T and self.dur[k] > step):
                    continue
                if reverse and t != self.T and t + self.dur[k] not in successors:
                    continue
                tot = sum(avail[j] for j, d in self.links[k])
                if uniform:
                    tot = min(tot, carry + sum(avail[j] - prev[j] for j, d in self.links[k]))
                ub = (tot + spare) // self.C if tight else ceildiv(tot, self.C)
                if profile:
                    # In a suffix, old riders and unfilled seats together
                    # consume at most its spare capacity. Bound each route
                    # by its newly released passengers plus that allowance.
                    fresh = sum(avail[j] - past[j] for j, d in self.links[k])
                    ub = min(ub, (waste + fresh) // self.C)
                if ub <= 0:
                    continue
                x = model.new_int_var(0, min(self.M, ub), "")
                deps[t].append((k, x))
                if tight and not uniform:
                    rounds[boundary].append(x)
                if reverse and t < self.T:
                    arrivals[t + self.dur[k]].append(x)
                row = []
                if self.trips:
                    copies = ceildiv(sum(hints[t, k].values()), self.C)
                    model.add_hint(x, copies)
                    if pinned:
                        model.add(x == copies)
                for j, d in self.links[k]:
                    bound = min(avail[j], self.M * self.C)
                    if uniform:
                        bound = min(bound, avail[j] - prev[j] + carry)
                    if profile:
                        bound = min(bound, avail[j] - past[j] + waste)
                    if not bound:
                        continue
                    y = model.new_int_var(0, bound, "")
                    if bound < self.C:
                        model.add(y <= bound * x)
                    if self.trips:
                        model.add_hint(y, hints[t, k][j])
                    row.append(y)
                    bydest[j].append((avail[j], y))
                    arcs.append((t, k, j, y))
                    if optimize:
                        costs.append(y * ((self.W * (t - self.start) + d) // self.scale))
                load = cp.LinearExpr.sum(row)
                if spare == 0:
                    model.add(load == self.C * x)
                else:
                    model.add(load <= self.C * x)
                    if tight:
                        model.add(load >= self.C * x - spare)
                    else:
                        model.add(load >= x)
            if uniform:
                used = cp.LinearExpr.sum([x for k, x in deps[t]])
                model.add(used == self.M if tight else used <= self.M)
        # Fewer than C unused seats forces every vehicle to make the
        # maximum number of trips, one in each disjoint rotation interval.
        if tight and not uniform:
            for r in range(self.rounds):
                model.add(cp.LinearExpr.sum(rounds[r]) == self.M)
        for j, seq in enumerate(bydest):
            if now() >= finish:
                return
            if not counts[j]:
                continue
            prev = []
            for i, (a, y) in enumerate(seq):
                prev.append(y)
                if i + 1 == len(seq):
                    # No later arc exists. Even the last aggregate load
                    # must have been released by the time it departs.
                    if a != counts[j]:
                        return
                    model.add(cp.LinearExpr.sum(prev) == counts[j])
                elif a != seq[i + 1][0]:
                    cum = model.new_int_var(0, a, "")
                    model.add(cp.LinearExpr.sum(prev) == cum)
                    prev = [cum]
            if not seq:
                return
        if reverse:
            later = 0
            h, suffix = len(dem), 0
            for idx in range(len(grid) - 1, -1, -1):
                t = grid[idx]
                if now() >= finish:
                    return
                depart = cp.LinearExpr.sum([x for k, x in deps[t]])
                if t == self.T:
                    model.add(depart <= self.M)
                if arrivals[t]:
                    model.add(cp.LinearExpr.sum(arrivals[t]) <= depart)
                cutoff = grid[idx - 1] if idx else self.start - 1
                while h and dem[h - 1][0] > cutoff:
                    h -= 1
                    suffix += dem[h][2]
                ub = self.M * (1 + (self.T - t) // self.dmin)
                count = model.new_int_var(ceildiv(suffix, self.C), ub, "")
                model.add(count == later + depart)
                later = count
        elif not uniform:
            self.fleet(model, deps)
        if optimize:
            model.minimize(cp.LinearExpr.sum(costs))

        def extract(value):
            f = defaultdict(Counter)
            for t, k, j, y in arcs:
                q = value(y)
                if q:
                    f[t, k][j] += q
            part = self.pack(f)
            if block is None:
                self.publish(part)
            elif optimize:
                fixed = [trip for trip in self.trips if not grid[0] <= trip[0] <= grid[-1]]
                self.publish(fixed + part)
            else:
                del block[old:]
                block.extend(part)

        old = len(block) if block is not None else 0
        return self.solve_cp(
            model,
            finish,
            extract,
            exact=optimize and block is None and opened is None,
            first=not optimize,
            presolve=not fast,
            repair=bool(period) or opened is not None,
        )

    def tight_repair(self, grid, finish):
        # All buses must run each rotation. Change times and routes in
        # one or two rotations, allowing every other trip to trade riders.
        before = self.best
        for width in (1, 2):
            for r in range(self.rounds - width, -1, -1):
                if now() + 0.05 >= finish:
                    return
                limit = min(finish, now() + (0.3 if width == 1 else 0.65))
                self.aggregate(grid, limit, True, fast=True, opened=range(r, r + width))
            if self.best == before and self.rounds > 20:
                break
            before = self.best

    def seed(self):
        if not self.N:
            self.publish([])
        self.direct()
        until = min(self.end, t0 + 0.45)
        if len(self.K) * max(len(self.dem), ceildiv(self.N, self.C)) > 250000:
            until = min(self.end, t0 + 1.12)
        for power, ride in ((1, 0.5), (1.5, 0), (1, 0), (0, 0), (1, 1.7), (2.5, 0.3), (0.6, 0.3)):
            if now() >= until:
                break
            self.greedy(power, ride, until)
            if self.trips and now() >= t0 + 0.1:
                break
        self.small_search(min(until, now() + 0.07))
        if self.trips is not None:
            return
        for power in (1.0, 0.0, 1.8):
            if now() >= until:
                break
            self.backward(until, power)
            if self.trips:
                self.advance()
                return
        if self.spare > max(self.C - 1, 0.12 * self.N):
            for _ in range(30):
                if now() >= min(until, t0 + 0.18):
                    break
                self.greedy(self.rand.uniform(0.6, 2), self.rand.uniform(0, 1), until, 0.25)
                if self.trips:
                    return
        load_cp()
        size = sum(1 + len(self.links[k]) for k in self.K)
        if self.spare == 0 and self.rounds * size < 250000:
            self.saturated(min(self.end, t0 + 1.15), False)
            if self.trips:
                self.advance()
                return
        if size < 50000:
            self.train_packing(min(self.end, t0 + 1.72))
            if self.trips:
                self.advance()
                return
        mixed = self.rounds > 1 and any(self.dur[k] > self.dmin for k in self.K)
        if (mixed and size < 15000 and self.spare < 0.65 * self.N
                and self.M <= 3000 and self.rounds * self.J < 500000):
            self.grouped_seed(min(self.end, t0 + 1.74))
            if self.trips:
                self.advance()
                return
        if (not mixed or self.tight) and self.rounds * size < 350000:
            step = (self.T - self.start) // (self.rounds - 1) if mixed else self.dmin
            self.pack_rounds(min(self.end, t0 + 1.68), step)
            if self.trips:
                self.advance()
                return
        use_rounds = mixed and size < 15000
        if use_rounds:
            if not self.tight:
                self.wave_seed(min(self.end, t0 + 1.38))
                if self.trips:
                    self.advance()
                    return
            until = min(self.end, t0 + 1.86)
            for mode in (0, 1, 2, 3, 4):
                if now() + 0.03 >= until:
                    break
                self.reverse_rounds(until, mode, min(0.32, max(0.08, size * 0.00165)))
                if self.trips:
                    self.advance()
                    return
        grid = self.grid(reverse=True, limit=250000 // size)
        for step in (self.dmin, 1):
            if self.trips or now() >= self.end:
                break
            times = grid
            if step > 1 and not self.tight:
                times = (
                    list(range(self.T, self.start - 1, -step))[::-1]
                    if self.rounds * size < 200000
                    else None
                )
            if times:
                self.aggregate(
                    times,
                    min(self.end, t0 + 1.85) if step > 1 else min(self.end, now() + (0.8 if use_rounds else 3)),
                    False,
                    fast=step > 1 and self.tight,
                    reverse=step == 1 or self.tight,
                )
        if not self.trips and use_rounds:
            until = now() + max(0, (self.end - now()) * 0.65)
            for mode in (0, 1, 2, 4, 3, 5):
                if now() + 0.02 >= until:
                    break
                self.reverse_rounds(until, mode, 0.52)
                if self.trips:
                    break
        if not self.trips and grid:
            self.aggregate(grid, self.end, False, reverse=True)
        if not self.trips and not grid:
            # Try a limited set of right-justified rotations. This avoids
            # enumerating a long empty prefix of a very large time horizon.
            limit = max(1, 100000 // size)
            for d in sorted({self.dur[k] for k in self.K}):
                guard(self.end)
                times = sorted(range(self.T, max(self.start - 1, self.T - limit * d), -d))
                self.aggregate(times, min(self.end, now() + 0.65), False, fast=True)
                if self.trips:
                    break
            while not self.trips and now() + 0.02 < self.end:
                self.greedy(self.rand.uniform(0.3, 2), self.rand.uniform(0, 2), self.end, 0.45)
                if not self.trips:
                    self.backward(self.end, self.rand.uniform(0.2, 2))
        if self.trips:
            self.advance()

    def price(self, grid, finish):
        # LP columns are feasible single-shuttle loads of released batches.
        # The subproblem is a bounded fractional knapsack with unit sizes,
        # so sorting by passenger profit also solves the integer pricing problem.
        from ortools.linear_solver import pywraplp

        s = pywraplp.Solver.CreateSolver("GLOP")
        s.SetSolverSpecificParametersAsString("use_preprocessing: false use_scaling: false")
        obj = s.Objective()
        dem = self.dem
        rows = [s.Constraint(c, c) for u, j, c in dem]
        fleet = [s.Constraint(-s.infinity(), self.M) for t in grid]
        ends = {
            d: [bisect.bisect_left(grid, t + d) for t in grid] for d in {self.dur[k] for k in self.K}
        }
        avg = sum(self.dur[k] for k in self.K) / len(self.K)
        penalty = max(2.0, avg * 0.9) * max(1.0, self.R / self.W)
        dummy = []
        for row in rows:
            x = s.NumVar(0, s.infinity(), "")
            row.SetCoefficient(x, 1.0)
            obj.SetCoefficient(x, penalty)
            dummy.append(x)
        durations = {k: ends[self.dur[k]] for k in self.K}
        nnz = 0

        def add(a, k, load):
            nonlocal nnz
            nnz += len(load) + durations[k][a] - a
            if nnz > 1800000:
                return
            x = s.NumVar(0, s.infinity(), "")
            cost = 0
            for i, q, v in load:
                rows[i].SetCoefficient(x, q)
                cost += v * q
            for f in fleet[a : durations[k][a]]:
                f.SetCoefficient(x, 1.0)
            obj.SetCoefficient(x, cost / self.W)

        prices = None
        best_duals = None
        best_bound = -math.inf
        if self.trips:
            for t, k, load in self.unpack(self.trips):
                if now() >= finish or nnz > 1800000:
                    return
                a = bisect.bisect_left(grid, t)
                if a < len(grid) and grid[a] == t:
                    add(
                        a,
                        k,
                        [
                            (
                                i,
                                q,
                                (t - dem[i][0]) * self.W
                                + self.R
                                * (self.ride[k][self.pos[k][dem[i][1]]] - self.minride[dem[i][1]]),
                            )
                            for i, q in load.items()
                        ],
                    )
        links = [(k, self.links[k], durations[k]) for k in self.K]
        for it in range(80):
            if now() + 0.02 >= finish:
                break
            s.SetTimeLimit(max(1, int(1000 * (finish - now()))))
            status = s.Solve()
            if status == s.ABNORMAL and now() + 0.04 < finish:
                # The incremental basis can become ill-conditioned. Allow
                # a fresh presolve, still subject to the same LP budget.
                s.SetSolverSpecificParametersAsString("use_preprocessing: true")
                s.SetTimeLimit(max(1, int(1000 * (finish - now()))))
                status = s.Solve()
            if status != s.OPTIMAL:
                break
            prices = [r.dual_value() * self.W for r in rows]
            lambdas = [max(0.0, -r.dual_value() * self.W) for r in fleet]
            fp = [0.0] + list(accumulate(lambdas))
            value = obj.Value() * self.W + self.base
            fake = any(x.solution_value() > 1e-5 for x in dummy)
            pool = defaultdict(list)
            correction = [0.0] * (len(grid) + 1)
            p = [[] for _ in self.dest]
            i0 = 0
            for a, t in enumerate(grid):
                if now() >= finish:
                    break
                correction[a + 1] = max(correction[a + 1], correction[a])
                w = self.W * t
                while i0 < len(dem) and dem[i0][0] <= t:
                    i = i0
                    i0 += 1
                    u, j, c = dem[i]
                    p[j].append((prices[i] + u * self.W, i, c))
                    p[j].sort(reverse=True)
                for k, stops, until in links:
                    if len(links) > 512 and now() >= finish:
                        break
                    ready = []
                    for j, d in stops:
                        b = d + w
                        left = self.C
                        for v, i, c in p[j]:
                            if v <= b + 1.0e-7:
                                break
                            ready.append((v - b, i, c))
                            left -= c
                            if left <= 0:
                                break
                    if not ready:
                        continue
                    profit = fp[a] - fp[until[a]]
                    left = self.C
                    L = []
                    ready.sort(reverse=True)
                    for v, i, c in ready:
                        q = min(c, left)
                        profit += v * q
                        L.append((i, q, round(prices[i] - v)))
                        left -= q
                        if left == 0:
                            break
                    if profit > 1.0e-6 * self.W:
                        pool[k].append((profit, a, L))
                        end = until[a]
                        correction[end] = max(correction[end], correction[a] + profit)
            if now() >= finish:
                break
            loss = self.M * correction[-1]
            if not pool or value - loss > best_bound:
                best_bound = value - loss
                best_duals = prices, lambdas
                self.priced_all = not pool
            # Avoid tailing off while artificial demand is still present.
            # Only the integer verification below can certify a bound.
            dense = self.density > 0.45
            if not pool or (dense and fake and loss < 0.01 * value):
                if not fake or penalty > 4 * (self.T - self.start + avg):
                    break
                penalty *= 2.0
                for x in dummy:
                    obj.SetCoefficient(x, penalty)
                continue
            if dense and not fake and loss < 0.001 * value:
                break
            if now() >= finish or s.NumVariables() > 75000 or nnz > 1800000:
                break
            for k, lst in pool.items():
                if now() >= finish:
                    break
                cut = max(lst)[0] * 0.67
                for profit, a, L in lst:
                    if profit >= cut:
                        if now() >= finish:
                            break
                        add(a, k, L)
        if prices is not None:
            log("LP", it, round(value, 3), s.NumVariables())
            self.prices = best_duals or (prices, lambdas)

    def candidates(self, grid, max_rc, verify=None, finish=None):
        # Integerize duals. Each underpriced column [a,e) requires a
        # correction z[e]-z[a] >= -rc to the cumulative vehicle prices.
        # Longest paths on the time grid give the smallest total increase
        # and let many overlapping trips share a single correction.
        factor = 1 << 17
        if verify is not None:
            # Duals after adding cuts are not necessarily feasible without
            # the cuts. Here we may omit their nonnegative *column* charges
            # for screening, but may not discard negative reduced costs.
            dual, sums, connection = verify
        elif self.prices:
            prices, lam = self.prices
            dual = [round(v * factor) for v in prices]
            sums = [0] + list(accumulate(max(0, round(z * factor)) for z in lam))
        else:
            dual = [0] * len(self.dem)
            sums = [0] * (len(grid) + 1)
        if finish is None:
            finish = self.end
        occupancy = {}
        cost_dual = sum(v * c for v, (_, _, c) in zip(dual, self.dem)) - self.M * sums[-1]
        big = self.C if self.C > 50 else 1
        limit = max_rc * factor * big
        options = {}
        dem = self.dem
        p = [[] for j in self.dest]
        size = 0
        i0 = 0
        z = [0] * (len(grid) + 1)
        local = [0] * len(grid)
        for a, t in enumerate(grid):
            if now() >= finish:
                return None
            z[a + 1] = max(z[a + 1], z[a])
            while i0 < len(dem) and dem[i0][0] <= t:
                i = i0
                i0 += 1
                u, j, c = dem[i]
                p[j].append((dual[i] + u * self.W * factor, i, c))
                p[j].sort(reverse=True)
            for k in self.K:
                if now() >= finish:
                    return None
                if not self.possible(t, k):
                    continue
                ready = []
                for j, d in self.links[k]:
                    b = (t * self.W + d) * factor
                    for v, i, c in p[j]:
                        if v < b - limit and verify is None:
                            break
                        ready.append((v - b, i, c))
                if not ready:
                    continue
                left = self.C
                e = bisect.bisect_left(grid, t + self.dur[k])
                rc = sums[e] - sums[a]
                if verify is not None:
                    rc -= connection.get(t + self.dur[k], 0)
                    interval = rc
                marginal = 0
                ready.sort(reverse=True)
                for u, i, c in ready:
                    if u <= 0:
                        break
                    q = min(left, c)
                    rc -= q * u
                    left -= q
                    if not left:
                        marginal = u
                        break
                z[e] = max(z[e], z[a] - rc)
                local[a] = max(local[a], -rc)
                if rc > limit:
                    continue
                if verify is not None:
                    # The best load may have arbitrarily negative reduced
                    # cost before adding the cut terms. A forced seat can
                    # lose up to limit - rc relative to that best load.
                    ls = [(0, i, (dual[i] - u) // factor)
                          for u, i, c in ready if rc + max(0, marginal - u) <= limit]
                    if ls:
                        options[t, k] = ls
                        occupancy[t, k] = interval
                        size += len(ls)
                    if size > 190000:
                        return None
                    continue
                # Forcing even one passenger of type i onto the column
                # loses at least the profit of the last displaced seat.
                ls = [
                    (max(0, marginal - u), i, (dual[i] - u) // factor)
                    for u, i, c in ready
                    if max(0, rc) + max(0, marginal - u) <= limit
                ]
                if ls:
                    options[t, k] = a, e, rc, ls
                    size += len(ls)
                if size > 600000:
                    return None
        if verify is not None:
            return options, occupancy
        self.dual = dual
        self.occupancy = occupancy
        # After convergence only roundoff needs covering. Charge it at
        # each departure, so it need not bias the order of route choices
        # at that departure. A column omits the (nonnegative) corrections
        # on later occupied minutes, which only weakens its lower bound.
        cost_dual -= self.M * (sum(local) if self.priced_all else z[-1])
        for key in list(options):
            guard(self.end)
            a, e, rc, ls = options[key]
            shift = local[a] if self.priced_all else z[e] - z[a]
            rc += shift
            row = [(rc // big + v, i, c) for v, i, c in ls if rc + v <= limit]
            if row:
                self.occupancy[key] = sums[e] - sums[a] + shift
                options[key] = row
            else:
                del options[key]
        self.dual_cost = self.base * factor + cost_dual
        self.dual_lb = ceildiv(self.dual_cost, factor)
        self.lb = max(self.lb, self.dual_lb)
        log("lower", self.lb, "arcs", size)
        if self.best <= self.lb:
            raise Finished()
        self.factor = factor
        self.options = options
        self.solved_windows.clear()

        return options

    def enumerate_loads(self, radius, finish, verify=None, pricing=False):
        # The same dual prices used for the arc model give a stronger test
        # on *complete* loads. Charge for the interval once and credit the
        # actual selected seats. Use integers throughout the pricing test.
        denom, cap = self.factor, self.C
        cutoff = int(radius * denom)
        columns = defaultdict(dict)
        work = count = 0
        if verify is None:
            options, occupancy, dual = self.options, self.occupancy, self.dual
        else:
            options, occupancy, dual, surcharge, connection = verify
        for (t, k), row in options.items():
            if now() >= finish:
                return False
            price = occupancy[t, k]
            items = sorted(((dual[i] - v * denom, i, min(self.dem[i][2], cap), v)
                            for rc, i, v in row if rc <= cutoff), reverse=True)
            n = len(items)
            if not n:
                continue
            if n > 40 and pricing:
                items = items[:40]
                n = len(items)
            if n > 40:
                return False
            # Maximum remaining profit for each residual capacity.
            bound = [[0] * (cap + 1) for _ in range(n + 1)]
            for a in range(n - 1, -1, -1):
                p, _, q, _ = items[a]
                if p > 0:
                    for seats in range(1, cap + 1):
                        take = min(q, seats)
                        bound[a][seats] = take * p + bound[a + 1][seats - take]
            candidates = columns[t]
            end = min(self.T + 1, t + self.dur[k])
            stack = [(0, cap, price, 0, ())]
            threshold = cutoff
            while stack:
                a, seats, rc, cost, load = stack.pop()
                work += 1
                if work % 2048 == 0 and (now() >= finish or work > 2500000):
                    return False
                if rc - bound[a][seats] > threshold:
                    continue
                if a == n or seats == 0:
                    if not load:
                        continue
                    # Pareto front for this exact batch combination. Shorter
                    # and cheaper alternatives can replace a trip in place.
                    key = tuple(sorted(load))
                    if verify is not None:
                        rc += surcharge(key, seats)
                        if self.dem[key[-1][0]][0] < t:
                            rc += connection.get(t, 0)
                        if rc > threshold:
                            continue
                        # During LP enrichment we only need an improving
                        # price, but certification must retain every tie.
                        if pricing:
                            threshold = rc - 1
                    existing = candidates.get(key, ())
                    if any(d <= end and v <= cost for d, v, _, _ in existing):
                        continue
                    keep = [(d, v, l, r) for d, v, l, r in existing if d < end or v < cost]
                    keep.append((end, cost, k, rc))
                    candidates[key] = keep
                    count += len(keep) - len(existing)
                    if count > 90000:
                        return False
                    continue
                profit, i, qmax, v = items[a]
                stack.append((a + 1, seats, rc, cost, load))
                for q in range(1, min(seats, qmax) + 1):
                    stack.append((a + 1, seats - q, rc - q * profit, cost + q * v,
                                  load + ((i, q),)))
        log("patterns", count, work, radius)
        if verify is not None:
            return columns
        self.pattern_bound = self.dual_cost
        self.pool_limit = self.dual_cost + cutoff
        self.patterns = {t: [(k, load, cost, rc) for load, front in group.items()
                             for _, cost, k, rc in front] for t, group in columns.items()}
        return True

    def strengthen(self, finish, unit, full_grid=None):
        # The load LP can send fractions of two mutually exclusive trips.
        # Separate rank-one cuts on small connected sets of demand rows,
        # then use the new reduced costs to guide integer neighborhoods.
        # The initial bound applies only up to the pool cutoff. A later
        # exhaustive pricing pass can verify a higher bound.
        import numpy as np
        from ortools.linear_solver import pywraplp

        dem = self.dem
        start = now()
        qty = [q for u, j, q in dem]
        n = len(dem)
        grid = full_grid or sorted(self.patterns)
        cols = []
        active = []
        at = [[] for _ in dem]
        inc, terms, vals = [], [], []
        ends, starts, cost, old = [], [], [], []
        for a, t in enumerate(grid):
            if now() >= finish:
                return False
            for k, load, v, rc in self.patterns.get(t, ()):
                j = len(cols)
                if rc <= unit * self.factor * 0.8:
                    active.append(j)
                cols.append((t, k, load, v))
                starts.append(a)
                old.append(dem[load[-1][0]][0] < t)
                ends.append(bisect.bisect_left(grid, t + self.dur[k]))
                cost.append(v / unit)
                for i, q in load:
                    at[i].append((j, q))
                    inc.append(i)
                    terms.append(j)
                    vals.append(q)
        if not cols or len(inc) > 450000 or now() >= finish:
            return False
        m = len(cols)
        inc, terms, vals, starts, ends, cost = map(np.array, (inc, terms, vals, starts, ends, cost))
        lp = pywraplp.Solver.CreateSolver("GLOP")
        lp.SetSolverSpecificParametersAsString("use_preprocessing: false use_scaling: false")
        obj = lp.Objective()
        rows = [lp.Constraint(q, q) for q in qty]
        fleet = [lp.Constraint(-lp.infinity(), self.M) for _ in grid]
        # A departure boarding only previously released riders must follow
        # a return at exactly this instant, or it could be advanced. For the
        # LP, price this condition as a reward on the predecessor and an
        # equal charge on the delayed trip. Its right-hand side is zero.
        connect = [lp.Constraint(-lp.infinity(), 0) for _ in grid]
        delayed = np.asarray(old, dtype=bool)

        def link(x, t, k, a, b, late):
            if late:
                connect[a].SetCoefficient(x, 1)
            if b < len(grid) and grid[b] == t + self.dur[k]:
                connect[b].SetCoefficient(x, -1)
        for i, row in enumerate(rows):
            x = lp.NumVar(0, lp.infinity(), "")
            row.SetCoefficient(x, 1)
            obj.SetCoefficient(x, self.dual[i] / (unit * self.factor) + 4 * self.dmin)
        var = {}
        cuts, known, cut_keys = [], set(), []
        extra = defaultdict(list)
        nz = 0

        def cut(key, bound, entries):
            nonlocal nz
            r = lp.Constraint(-lp.infinity(), bound)
            ids, coeff = [], []
            for j, q in entries:
                if q:
                    extra[j].append((r, q))
                    if j in var:
                        r.SetCoefficient(var[j], q)
                    ids.append(j)
                    coeff.append(q)
            nz += len(ids)
            cuts.append((r, np.asarray(ids, dtype=int), np.asarray(coeff), bound))
            known.add(key)
            cut_keys.append(key)

        for i, row in enumerate(at):
            if now() >= finish:
                return False
            if qty[i] > 1:
                cut((i, 0), 1, ((j, 1) for j, q in row if q == qty[i] or
                              sum(w for _, w in cols[j][2]) < self.C))
            if qty[i] > 2:
                cut((i, 1), 1, ((j, 1) for j, q in row if q * 2 > qty[i]))

        def separate():
            # For a subset S, let a be the number of riders from S in a
            # load. Sum floor(p*a/d)*x <= floor(p*demand(S)/d) is valid
            # for integer x. Generate subsets only on the current support.
            support = [{} for i in dem]
            graph = [set() for i in dem]
            sol = {}
            for j, x in var.items():
                y = x.solution_value()
                if y < 1e-6:
                    continue
                sol[j] = y
                for i, q in cols[j][2]:
                    support[i][j] = q
                    for h, _ in cols[j][2]:
                        if i != h:
                            graph[i].add(h)
            subs = set()
            for i, adj in enumerate(graph):
                if now() >= finish or len(subs) > 10000:
                    break
                for h in adj:
                    if i < h:
                        subs.add((i, h))
                if len(adj) <= 14:
                    subs.update(tuple(sorted((i, a, b))) for a, b in combinations(adj, 2))
            pending = []
            for S in sorted(subs):
                if now() >= finish:
                    break
                total = sum(qty[i] for i in S)
                weights = Counter()
                for i in S:
                    weights.update(support[i])
                for d, p in ((2, 1), (3, 1), (3, 2)):
                    if not total % d or (S, p, d) in known:
                        continue
                    rhs = p * total // d
                    violation = sum((q * p // d) * sol[j] for j, q in weights.items()) - rhs
                    if violation > 0.0001:
                        pending.append((-violation, (S, p, d), rhs))
            added = 0
            for _, key, rhs in sorted(pending)[:max(30, n // 2)]:
                if now() >= finish or nz >= 450000:
                    break
                S, p, d = key
                weights = Counter()
                for i in S:
                    for j, q in at[i]:
                        weights[j] += q
                cut(key, rhs, ((j, q * p // d) for j, q in weights.items()))
                self.cut_rows.append(key)
                added += 1
            return added

        ranked = None
        passes = 0
        outside = {}
        extra_var = {}
        scale = unit * self.factor
        for it in range(32):
            if now() + 0.012 >= finish or len(var) > 18000 or nz > 650000:
                break
            for j in active:
                if now() >= finish:
                    break
                x = var[j] = lp.NumVar(0, lp.infinity(), "")
                obj.SetCoefficient(x, cost[j])
                for i, q in cols[j][2]:
                    rows[i].SetCoefficient(x, q)
                for r in fleet[starts[j]:ends[j]]:
                    r.SetCoefficient(x, 1)
                link(x, cols[j][0], cols[j][1], starts[j], ends[j], old[j])
                for r, q in extra.get(j, ()):
                    r.SetCoefficient(x, q)
                nz += ends[j] - starts[j]
            if now() + 0.01 >= finish:
                break
            lp.SetTimeLimit(max(1, int((finish - now()) * 1000)))
            if lp.Solve() != lp.OPTIMAL:
                break
            pi = np.asarray([r.dual_value() for r in rows])
            lam = np.cumsum([0.] + [r.dual_value() for r in fleet])
            rc = cost - np.bincount(terms, pi[inc] * vals, minlength=m)
            rc += lam[starts] - lam[ends]
            bonus = np.asarray([max(0., -r.dual_value()) for r in connect] + [0.])
            rc += bonus[starts] * delayed - bonus[ends]
            multipliers = []
            for r, ids, coeff, bound in cuts:
                y = max(0., -r.dual_value())
                multipliers.append(y)
                if y > 1e-8:
                    rc[ids] += y * coeff
            ranked = pi, [-r.dual_value() for r in fleet], multipliers, bonus
            self.lp_load.clear()
            for j, x in var.items():
                if (q := x.solution_value()) > 1.e-6:
                    t, k, L, v = cols[j]
                    self.lp_load[k, L] += q
            for (_, k, L), x in extra_var.items():
                if (q := x.solution_value()) > 1.e-6:
                    self.lp_load[k, L] += q
            active = np.flatnonzero(rc < -1e-5)
            if len(active) > n:
                active = active[np.argsort(rc[active])[:n]]
            active = [int(j) for j in active if j not in var]
            log("cut LP", it, len(var), len(cuts), round(self.base + obj.Value() * unit, 2),
                len(active))
            if not outside and (it >= 2 or len(active) < max(10, n // 10)) and passes < 6:
                passes += 1
                if separate():
                    continue
            if not active:
                if full_grid is None or now() + 0.05 >= finish or len(outside) >= 4200:
                    break
                # Complete the cut relaxation by pricing outside its initial
                # pool. Keep these columns separate from the dense arrays
                # used to score the original pool and freeze the cut list.
                dual = [round(float(v) * scale) for v in pi]
                cum = [0] + list(accumulate(max(0, round(y * scale)) for y in ranked[1]))
                prices = [(k, round(y * scale)) for k, y in zip(cut_keys, multipliers)
                          if round(y * scale)]
                connection = {t: round(float(y) * scale) for t, y in zip(grid, bonus) if y}
                pool = self.price_cuts(grid, finish, 0, dual, cum, prices, connection, pricing=True)
                if not pool:
                    break
                # Very congested LPs can expose many equivalent copies of
                # the same negative column. Admit the best copy of each
                # manifest first, across all epochs and destinations.
                best = {}
                for t, loads in pool.items():
                    if now() >= finish:
                        break
                    for load, front in loads.items():
                        for end, v, k, reduced in front:
                            if reduced < -max(12, scale * 1e-5) and (t,k,load) not in outside:
                                item = (reduced, t, end, v)
                                if (k, load) not in best or item < best[k, load]:
                                    best[k, load] = item
                pool = defaultdict(lambda: defaultdict(list))
                for (k, load), (reduced, t, end, v) in sorted(
                        best.items(), key=lambda item: item[1])[:max(100, n * 2)]:
                    pool[t][load].append((end, v, k, reduced))
                more = 0
                for t, loads in pool.items():
                    if now() >= finish or len(outside) >= 4200 or nz > 650000:
                        break
                    a = bisect.bisect_left(grid, t)
                    for load, front in loads.items():
                        if now() >= finish or len(outside) >= 4200 or nz > 650000:
                            break
                        for end, v, k, reduced in front:
                            if (reduced >= -max(12, scale * 1e-5)
                                    or (t, k, load) in outside):
                                continue
                            b = bisect.bisect_left(grid, end)
                            x = lp.NumVar(0, lp.infinity(), "")
                            obj.SetCoefficient(x, v / unit)
                            for i, q in load:
                                rows[i].SetCoefficient(x, q)
                            for r in fleet[a:b]:
                                r.SetCoefficient(x, 1)
                            link(x, t, k, a, b, dem[load[-1][0]][0] < t)
                            slack = sum(q for _, q in load) < self.C
                            counts = dict(load)
                            coeffs = []
                            for h, key in enumerate(cut_keys):
                                if len(key) == 2:
                                    i, kind = key
                                    q = counts.get(i, 0)
                                    coeff = int(2 * q > qty[i] if kind else
                                                q == qty[i] or (slack and q > 0))
                                else:
                                    S, p, d = key
                                    coeff = sum(counts.get(i, 0) for i in S) * p // d
                                if coeff:
                                    cuts[h][0].SetCoefficient(x, coeff)
                                    coeffs.append((h, coeff))
                            nz += b - a + len(coeffs)
                            outside[t, k, load] = (v, a, b, coeffs)
                            extra_var[t, k, load] = x
                            more += 1
                if not more:
                    break
                log("outside", more)
        if ranked is None or now() > self.end:
            return False
        # Recover a dual with integer arithmetic, including the multipliers
        # of the rounded inequalities. Charge any negative reduced cost
        # left on a column at its start time. The additional charge need
        # only cover the largest such loss among simultaneous alternatives.
        pi, tolls, multipliers, bonus = ranked
        connection = {t: round(float(y) * scale) for t, y in zip(grid, bonus) if y}
        self.connection = connection
        price = [round(float(y) * scale) for y in pi]
        cum = [0] + list(accumulate(max(0, round(y * scale)) for y in tolls))
        value = self.base * self.factor + sum(y * q for y, q in zip(price, qty)) - self.M * cum[-1]
        scores = [0] * len(cols)
        for y, (_, ids, coeff, bound) in zip(multipliers, cuts):
            a = round(y * scale)
            if a:
                value -= a * bound
                for j, q in zip(ids.tolist(), coeff.tolist()):
                    scores[j] += q * a
        self.cut_duals = (price, dict(zip(grid, (b - a for a, b in zip(cum, cum[1:])))),
                          value, [(k, round(y * scale)) for k, y in zip(cut_keys, multipliers)
                                  if round(y * scale)])
        charge = defaultdict(int)
        for j, (t, k, load, v) in enumerate(cols):
            if j % 2048 == 0:
                guard(self.end)
            scores[j] += (v * self.factor + cum[ends[j]] - cum[starts[j]]
                          + (connection.get(t, 0) if old[j] else 0)
                          - connection.get(t + self.dur[k], 0)
                          - sum(price[i] * q for i, q in load))
            if scores[j] < 0:
                charge[t] = max(charge[t], -scores[j])
        value -= sum(charge.values()) * self.M
        patterns = defaultdict(list)
        for j, (t, k, load, v) in enumerate(cols):
            if j % 2048 == 0 and now() >= self.end:
                return False
            patterns[t].append((k, load, v, scores[j] + charge[t]))
        for (t, k, load), (v, a, b, coeffs) in outside.items():
            guard(self.end)
            rc = v * self.factor + cum[b] - cum[a] - sum(price[i] * q for i, q in load)
            rc -= connection.get(t + self.dur[k], 0)
            if dem[load[-1][0]][0] < t:
                rc += connection.get(t, 0)
            rc += sum(round(multipliers[h] * scale) * q for h, q in coeffs)
            # Only the original finite pool is used for the conditional
            # bound. Extra loads can also be used in heuristic windows.
            patterns[t].append((k, load, v, max(0, rc + charge[t])))
        self.patterns = dict(sorted(patterns.items()))
        self.repriced = True
        self.tail_price = dict(zip(grid, tolls))
        self.pattern_bound = value
        self.lb = max(self.lb, ceildiv(min(value, self.pool_limit + 1), self.factor))
        log("repriced", len(cols), len(self.cut_rows), round(now() - start, 3), self.lb)
        if self.best <= self.lb:
            raise Finished()
        return True

    def price_cuts(self, grid, finish, radius, dual, cum, cuts, connection, pricing=False):
        # Reconstruct the integer cut coefficients for each distinct load,
        # independent of its route and time.
        pair = self.candidates(grid, radius, (dual, cum, connection), finish)
        if not pair:
            return False
        qty = [q for _, _, q in self.dem]
        loose, majority = [0] * len(qty), [0] * len(qty)
        rank = [[] for _ in qty]
        for index, (key, y) in enumerate(cuts):
            if len(key) == 2:
                i, kind = key
                (majority if kind else loose)[i] = y
            else:
                subset, p, d = key
                for i in subset:
                    rank[i].append((index, p, d, y))
        cache = {}

        def penalty(load, slack):
            if load in cache:
                return cache[load]
            v = 0
            weight = {}
            for i, q in load:
                if slack or q == qty[i]:
                    v += loose[i]
                if q * 2 > qty[i]:
                    v += majority[i]
                for h, p, d, y in rank[i]:
                    before = weight.get(h, 0)
                    after = weight[h] = before + q * p
                    v += (after // d - before // d) * y
            if len(cache) < 80000:
                cache[load] = v
            return v

        return self.enumerate_loads(radius, finish, (*pair, dual, penalty, connection), pricing)

    def certify_loads(self, grid, finish, max_gap, expand=False):
        # The cut LP was built on a finite pool. Price every possible
        # release/return again with its dual, including departures that
        # disappeared from the pool.
        if self.cut_duals is None or now() + 0.04 >= finish:
            return False
        dual, toll, bound, cuts = self.cut_duals
        factor = self.factor
        gap = (self.best - self.scale) * factor - bound
        if not expand and gap > max_gap * factor:
            return False
        # Include a margin for roundoff and missing negative columns. All
        # computations used for the certificate are on integer costs.
        cutoff = max(0, gap) + max(self.scale * factor // 8, self.unit * factor // 8)
        radius = int(max_gap) if expand else ceildiv(cutoff, factor)
        cum = [0] + list(accumulate(toll.get(t, 0) for t in grid))
        pool = self.price_cuts(grid, finish, radius, dual, cum, cuts, self.connection)
        if pool is False or now() >= finish:
            return False
        # Cover any residual negative columns by the cheapest additional
        # interval tolls. A trip occupies [start,end) including when its
        # return falls after the final possible departure.
        delta = defaultdict(int)
        horizon = self.T + 1
        last = 0
        for t in grid:
            if now() >= finish:
                return False
            last = delta[t] = max(last, delta[t])
            if t not in pool:
                continue
            for frontier in pool[t].values():
                if now() >= finish:
                    return False
                for end, _, _, r in frontier:
                    if r < 0:
                        delta[end] = max(delta[end], last - r)
        delta[horizon] = max(delta[horizon], last)
        value = bound - self.M * delta[horizon]
        target = (self.best - self.scale) * factor
        self.lb = max(self.lb, ceildiv(value, factor))
        log("certified LP", value / factor, "correction", (bound - value) / factor)
        if self.best <= self.lb:
            raise Finished()
        if not expand and target > value + radius * factor:
            return False
        patterns = {}
        size = 0
        for t, loads in pool.items():
            if now() >= finish:
                return False
            row = []
            for load, frontier in loads.items():
                if now() >= finish:
                    return False
                for end, cost, k, r in frontier:
                    rc = r + delta[end] - delta[t]
                    if rc <= (radius * factor if expand else target - value):
                        row.append((k, load, cost, rc))
            if row:
                patterns[t] = row
                size += len(row)
        if expand:
            # On a congested horizon a useful replacement may still have
            # positive reduced cost under the *new* duals. Include all
            # such replacements up to the verified threshold and retain
            # this pool for the next global solve and subsequent windows.
            if not size or value + radius * factor < self.pool_limit:
                return False
            self.patterns = patterns
            self.pattern_bound = value
            self.pool_limit = value + radius * factor
            return True
        if size > 17500 or now() + 0.04 >= finish:
            return False
        # Keep the wider neighborhood for any subsequent heuristic passes.
        save = self.patterns, self.pattern_bound, self.pool_limit
        self.patterns, self.pattern_bound, self.pool_limit = patterns, value, target
        status = self.load_window(radius, finish, exact=True)
        self.patterns, self.pattern_bound, self.pool_limit = save
        return status == cp.OPTIMAL

    def sweep(self, finish, target, radius, seed):
        # Optimize a prefix with an overlapping lookahead. Stop at a train
        # boundary and keep only the trips actually dispatched before it.
        # Unlike a repair around the incumbent, this can change an entire
        # chain of rotations. Beyond the last train in the model, value
        # each occupied vehicle slot at the master LP's marginal price.
        epochs, dem = self.A, self.dem
        times = sorted(self.patterns)
        unit = self.unit
        cum = [0] + list(accumulate(max(0, round(64 * self.tail_price.get(t, 0)))
                                    for t in times))
        remaining = [q for _, _, q in dem]
        plan = []
        hint = Counter()
        a = 0
        step = max(1, round(target * len(epochs) / len(dem)))
        scale = self.factor
        while a < len(epochs):
            if now() + 0.06 >= finish:
                return
            b = min(len(epochs), a + step)
            if len(epochs) - b < step * 0.35:
                b = len(epochs)
            stop = b if b == len(epochs) else a + max(1, round(step * 0.58))
            first = epochs[a]
            cut = epochs[b] if b < len(epochs) else self.T + 1
            commit = epochs[stop] if stop < len(epochs) else self.T + 1
            cutoff = bisect.bisect_left(times, cut)
            req = {i: remaining[i] for i in range(bisect.bisect_left(dem, (cut,)))
                   if remaining[i]}
            m = cp.CpModel()
            entries = []
            costs = []
            deps = defaultdict(list)
            rows, loose, majority = defaultdict(list), defaultdict(list), defaultdict(list)
            used = defaultdict(list)
            fixed = [(t, k, None) for t, k, _ in plan if t + self.dur[k] > first]
            returns = defaultdict(list)
            old = defaultdict(list)
            for t, k, _ in fixed:
                returns[t + self.dur[k]].append(1)
            for h in range(bisect.bisect_left(times, first), len(times)):
                if now() >= finish:
                    return
                t = times[h]
                if t >= cut + 2 * self.dmin:
                    break
                for idx, (k, load, value, rc) in enumerate(self.patterns[t]):
                    if idx % 512 == 0 and now() >= finish:
                        return
                    if rc > radius * scale and (t, k, load) not in hint:
                        continue
                    if dem[load[-1][0]][0] >= cut:
                        continue
                    delayed = dem[load[-1][0]][0] < t
                    if delayed and not returns[t] and (t, k, load) not in hint:
                        continue
                    qmax = min(self.M, min(req.get(i, 0) // q for i, q in load))
                    if not qmax:
                        continue
                    slack = sum(q for i, q in load) < self.C
                    x = m.new_int_var(0, 1 if slack else qmax, "")
                    copies = hint[t, k, load]
                    m.add_hint(x, copies)
                    for i, q in load:
                        rows[i].append(x * q)
                        used[i].append((x, q))
                        if req[i] > 1 and (slack or q == req[i]):
                            loose[i].append(x)
                        if req[i] > 2 and 2 * q > req[i]:
                            majority[i].append(x)
                    deps[t, k].append(x)
                    returns[t + self.dur[k]].append(x)
                    if delayed:
                        old[t].append(x)
                    end = bisect.bisect_left(times, t + self.dur[k])
                    toll = max(0, cum[end] - cum[max(h, cutoff)])
                    cost = round(value * 64 / unit) + toll
                    if cost:
                        costs.append(cost * x)
                    entries.append((t, k, load, x))
            for t, row in old.items():
                m.add(cp.LinearExpr.sum(row) <= cp.LinearExpr.sum(returns[t]))
            carry = {}
            for i, q in req.items():
                u = dem[i][0]
                # Keep recourse if the priced pool is missing an option.
                # A passenger deferred past the next commit stays in the
                # queue and is reconsidered in the subsequent subproblem.
                x = carry[i] = m.new_int_var(0, q, "")
                penalty = (max(self.dual[i] / scale, (min(self.T, cut) - u) * self.W)
                           + 2 * self.dmin * self.W) / unit
                costs.append(x * round(64 * penalty))
                m.add(cp.LinearExpr.sum(rows[i]) + x == q)
                for row in (loose[i], majority[i]):
                    if len(row) > 1:
                        m.add(cp.LinearExpr.sum(row) <= 1)
            self.add_rank_cuts(m, req, used, finish)
            fleet = defaultdict(list)
            for (t, k), row in deps.items():
                fleet[t].append((k, cp.LinearExpr.sum(row)))
            self.fleet(m, fleet, fixed)
            m.minimize(cp.LinearExpr.sum(costs))
            if now() + 0.01 >= finish:
                return
            solver = cp.CpSolver()
            p = solver.parameters
            p.num_workers = 1
            p.random_seed = seed + a
            p.cp_model_presolve = False
            p.cp_model_probing_level = p.symmetry_level = 0
            p.linearization_level = 2
            p.max_time_in_seconds = min(1.4, (finish - now()) * (stop - a) / (len(epochs) - a))
            status = solver.solve(m)
            if status not in (cp.OPTIMAL, cp.FEASIBLE):
                return
            hint.clear()
            for t, k, load, x in entries:
                copies = solver.value(x)
                if not copies:
                    continue
                if t >= commit:
                    hint[t, k, load] = copies
                else:
                    for i, q in load:
                        remaining[i] -= q * copies
                    plan.extend([(t, k, load)] * copies)
            log("sweep", first, commit, cut, len(entries), solver.status_name(status),
                sum(solver.value(x) for x in carry.values()), sum(remaining))
            a = stop
        if now() >= finish:
            return
        # Give residual demand a seat at the end. Re-optimize *all*
        # boardings by flow, so a spare seat can propagate back through
        # many releases without disrupting the timed prefix.
        for i, q in enumerate(remaining):
            if now() >= finish:
                return
            if q:
                j = dem[i][1]
                k = self.by_stop[j][0]
                while q:
                    if now() >= finish:
                        return
                    c = min(q, self.C)
                    plan.append((self.T, k, ((i, c),)))
                    q -= c
        free = [self.start] * min(self.M, len(plan))
        flows = defaultdict(Counter)
        for _, k, load in sorted(plan, key=lambda item: item[0]):
            if now() >= finish:
                return
            t = max(free[0], dem[load[-1][0]][0])
            if t > self.T:
                return
            heapq.heapreplace(free, t + self.dur[k])
            for i, q in load:
                flows[t, k][dem[i][1]] += q
        trips = self.pack(flows)
        self.publish(trips)
        self.advance()
        self.refill(Counter((t, k) for t, k, _ in trips), self.end)

    def add_rank_cuts(self, model, req, index, finish):
        for S, p, d in self.cut_rows:
            if now() >= finish:
                return
            demand = sum(req.get(i, 0) for i in S)
            if not demand % d or sum(i in req for i in S) < 2:
                continue
            sums = Counter()
            for i in S:
                for x, q in index[i]:
                    sums[x] += q
            terms = [x * (q * p // d) for x, q in sums.items() if q * p >= d]
            if terms:
                model.add(cp.LinearExpr.sum(terms) <= demand * p // d)

    def suffix_cost(self, model, hi, tail, back, obj, finish):
        # Chain the incumbent's later trips onto the vehicles. For each
        # chain, precompute how much each possible return time changes
        # the entire chain's waiting cost. The i-th departure as a
        # function of the available time s has the form max(s,b_i)+D_i.
        # Matching chains to vehicles only requires cumulative counts.
        paths = [[] for _ in range(self.M)]
        free = [(self.start, v) for v in range(self.M)]
        for t, k, _ in self.trips:
            if t > hi:
                break
            heapq.heapreplace(free, (t + self.dur[k], free[0][1]))
        hint = {v: max(t, hi + 1) for t, v in free}
        for r, k, b in tail:
            t, v = free[0]
            paths[v].append((r, k, b))
            heapq.heapreplace(free, (max(t, r, hi+1) + self.dur[k], v))
        points = [hi + 1] + sorted(t for t, row in back.items() if row and t > hi+1)
        if len(points) * len(tail) > 150000:
            return None
        prior, chosen = {}, []
        later = [[] for _ in points]
        for v, path in enumerate(paths):
            if not path:
                continue
            if now() >= finish:
                return None
            d, bnd = 0, hi+1
            curve = Counter()
            for r, k, b in path:
                bnd = max(bnd, r-d)
                latest = self.T-d
                curve[bnd] += sum(b)
                d += self.dur[k]
            # Bit j is one when the chain waits past points[j].
            bits = []
            signature = tuple(curve.items()), latest
            for j, (s,t) in enumerate(zip(points, points[1:])):
                if t > latest:
                    break
                z = model.new_bool_var("")
                model.add_hint(z, int(hint[v] > s))
                if bits:
                    model.add(z <= bits[-1])
                if signature in prior:
                    model.add(z >= prior[signature][j])
                bits.append(z)
                later[j].append(z)
                change = sum(q*(max(u,t) - max(u,s)) for u,q in curve.items())
                if change:
                    obj.append(z * (change * self.W // self.scale))
            prior[signature] = bits
            chosen.append((path, bits))
        occupied = []
        for j in range(len(points)-2, -1, -1):
            occupied.extend(back[points[j+1]])
            model.add(cp.LinearExpr.sum(occupied) + len(chosen) <=
                      self.M + cp.LinearExpr.sum(later[j]))
        return points, chosen

    def load_window(self, radius, finish, lo=None, hi=None, exact=False, seed=42, exchange=0,
                    flexible=False):
        # Use whole-trip columns inside the window. Immediately outside,
        # keep the departure slots but reassign seats with integer flows.
        # This lets the repair move riders across either window boundary.
        if now() + 0.015 >= finish:
            return
        fixed, req, hints = [], Counter(), Counter()
        tail = []
        adjacent, slots = defaultdict(Counter), Counter()
        dem, cap = self.dem, self.C
        for trip, (t, k, part) in zip(self.trips, self.unpack(self.trips)):
            if lo is None or lo <= t <= hi:
                hints[t, k, tuple(sorted(part.items()))] += 1
                req.update(part)
            elif flexible and t > hi:
                tail.append((dem[max(part)][0], k, trip[2]))
            elif lo - exchange <= t <= hi + exchange or (
                    exchange and any(lo <= dem[i][0] <= hi for i in part)):
                slots[t, k] += 1
                adjacent[t, k].update(part)
                req.update(part)
            else:
                fixed.append(trip)
        if not req:
            return
        deps = defaultdict(list)
        model = cp.CpModel()
        constraints = defaultdict(list)
        loose, majority = defaultdict(list), defaultdict(list)
        obj, used, seats = [], [], []
        limit = int(radius * self.factor)
        delayed, back = defaultdict(list), defaultdict(list)
        for t, k, _ in fixed:
            back[t + self.dur[k]].append(1)
        forced = {t + self.dur[k] for t, k, _ in hints}
        forced.update(t + self.dur[k] for t, k in slots)
        shifts = {}
        if flexible:
            # Keep the suffix in dispatch order but let its boarding
            # times move. Charge the block for occupying each vehicle
            # beyond the cut at the marginal price of that minute.
            ts = sorted(self.tail_price)
            delta = [0] + list(accumulate(max(0., self.tail_price[t]) if t > hi else 0.
                                           for t in ts))
            first = bisect.bisect_left(ts, lo)
            last = bisect.bisect_right(ts, hi)
            for t, k, load in hints:
                if now() >= finish:
                    return
                a = bisect.bisect_left(ts, t)
                r = dem[load[-1][0]][0]
                n = sum(q for _, q in load)
                cost = sum(q * ((t - dem[i][0]) * self.W + self.R *
                                (self.ride[k][self.pos[k][dem[i][1]]] - self.minride[dem[i][1]]))
                           for i, q in load)
                for s in ts[max(first,a-6):min(last,a+4)]:
                    if s >= r and (s, k, load) not in hints:
                        shifts[s, k, load] = cost + (s - t) * self.W * n
                        forced.add(s + self.dur[k])

        def add(t, k, load, value, hint):
            qty = min(self.M, min(req[i] // q for i, q in load))
            if not qty:
                return
            # A bus carrying only earlier batches can leave a minute
            # sooner unless a vehicle actually returns at this minute.
            # Count whole loads here, so simultaneous new arrivals
            # cannot explain departures of unrelated old batches.
            old = not hint and t != lo and dem[load[-1][0]][0] < t
            if old and t not in back and t not in forced:
                return
            slack = sum(q for i, q in load) < cap
            x = model.new_int_var(0, 1 if slack else qty, "")
            if old:
                delayed[t].append(x)
            back[t + self.dur[k]].append(x)
            model.add_hint(x, min(1, hint) if slack else hint)
            for i, q in load:
                constraints[i].append(x * q)
                if req[i] > 1:
                    if slack or q == req[i]:
                        loose[i].append(x)
                    if q * 2 > req[i]:
                        majority[i].append(x)
            deps[t, k].append(x)
            used.append((t, k, load, x))
            if flexible == 1:
                charge = delta[bisect.bisect_left(ts, t + self.dur[k])]
                obj.append(x * round(64 * (value / self.unit + charge)))
            elif value:
                obj.append(x * (value // self.scale))

        for t, cols in self.patterns.items():
            if lo is not None and not lo <= t <= hi:
                continue
            if now() >= finish:
                return
            for idx, (k, load, value, rc) in enumerate(cols):
                if idx % 512 == 0 and now() >= finish:
                    return
                if rc <= limit:
                    add(t, k, load, value, hints.pop((t, k, load), 0))
                    shifts.pop((t, k, load), None)
        for (t, k, load), value in shifts.items():
            add(t, k, load, value, 0)
        for (t, k, load), h in hints.items():
            cost = 0
            for i, q in load:
                u, j, _ = dem[i]
                cost += q * ((t - u) * self.W +
                             (self.ride[k][self.pos[k][j]] - self.minride[j]) * self.R)
            add(t, k, load, cost, h)
        if slots:
            eligible = defaultdict(list)
            for i in sorted(req):
                eligible[dem[i][1]].append(i)
            for (t, k), copies in slots.items():
                if now() >= finish:
                    return
                hint = adjacent[t, k]
                x = model.new_int_var(0, copies, "")
                model.add_hint(x, ceildiv(sum(hint.values()), cap))
                deps[t, k].append(x)
                back[t + self.dur[k]].append(x)
                ys = []
                for j, premium in self.links[k]:
                    for i in eligible[j]:
                        u = dem[i][0]
                        if u > t:
                            break
                        q = min(req[i], cap * copies)
                        y = model.new_int_var(0, q, "")
                        model.add_hint(y, hint[i])
                        if q < cap:
                            model.add(y <= q * x)
                        constraints[i].append(y)
                        ys.append(y)
                        seats.append((t, k, j, y))
                        cost = ((t - u) * self.W + premium) // self.scale
                        if cost:
                            obj.append(y * cost)
                total = cp.LinearExpr.sum(ys)
                model.add(total <= cap * x)
                model.add(total >= cap * (x - 1) + 1)
        for t, xs in delayed.items():
            model.add(cp.LinearExpr.sum(xs) <= cp.LinearExpr.sum(back[t]))
        for i, q in req.items():
            model.add(cp.LinearExpr.sum(constraints[i]) == q)
            # If two non-full shuttles carry the same batch, move its
            # passengers to the cheaper one until full or the other loses
            # that batch. Repeating leaves at most one such shuttle per batch.
            if len(loose[i]) > 1:
                model.add(cp.LinearExpr.sum(loose[i]) <= 1)
            if len(majority[i]) > 1 and q >= 3:
                model.add(cp.LinearExpr.sum(majority[i]) <= 1)
        if self.cut_rows:
            # Project the same cuts onto the current repair. Omitted seat
            # variables have non-negative rounded coefficients.
            index = defaultdict(list)
            for t, k, load, x in used:
                for i, q in load:
                    index[i].append((x, q))
            self.add_rank_cuts(model, req, index, finish)
        fleet = defaultdict(list)
        for (t, k), row in deps.items():
            fleet[t].append((k, cp.LinearExpr.sum(row)))
        self.fleet(model, fleet, fixed)
        chains = None
        if tail and flexible == 2:
            chains = self.suffix_cost(model, hi, tail, back, obj, finish)
            if not chains:
                return
        model.minimize(cp.LinearExpr.sum(obj))

        def extract(value):
            flows = defaultdict(Counter)
            for t, k, load, x in used:
                copies = value(x)
                if copies:
                    for i, q in load:
                        flows[t, k][dem[i][1]] += q * copies
            for t, k, j, y in seats:
                if q := value(y):
                    flows[t, k][j] += q
            trips = fixed + self.pack(flows)
            if tail:
                if chains:
                    timed = list(trips)
                    points, chosen = chains
                    for path, bits in chosen:
                        u = points[sum(value(z) for z in bits)]
                        for r, k, b in path:
                            t = max(u, r)
                            timed.append((t, k, b))
                            u = t + self.dur[k]
                    self.publish(timed)
                free = [self.start] * self.M
                for t, k, _ in sorted(trips):
                    heapq.heapreplace(free, t + self.dur[k])
                for r, k, b in tail:
                    t = max(free[0], r)
                    if t > self.T:
                        return
                    heapq.heapreplace(free, t + self.dur[k])
                    trips.append((t, k, b))
            self.publish(trips)

        log("loads", lo, hi, radius, len(used), len(req), len(seats))
        status = self.solve_cp(model, finish, extract, exact=exact, seed=seed, presolve=False,
                               repair=lo is not None)
        target = (self.best - self.scale) * self.factor
        if (lo is None and status == cp.OPTIMAL and target <= self.pool_limit
                and target - self.pattern_bound <= limit):
            raise Finished()
        return status

    def rotations(self, radius, finish, pack_only=False, fix=0., seed=42, blend=0.25):
        # Collapse all starts of the same manifest into one covering
        # variable. Timed dispatches only need to know (duration, load
        # size). Two jobs of this class can trade slots at zero cost if
        # both are released. Thus cumulative availability is sufficient,
        # and the assignment back to manifests is a FIFO merge.
        if now() + 0.06 >= finish:
            return
        dem, cap, W, scale = self.dem, self.C, self.W, self.scale
        req = [q for u, j, q in dem]
        jobs, slots = {}, defaultdict(set)
        hints, time_hint = Counter(), Counter()
        limit = radius * self.factor
        times = sorted(self.tail_price)
        toll = [0.] + list(accumulate(max(0., self.tail_price[t]) for t in times))
        for t, group in self.patterns.items():
            if now() >= finish:
                return
            a = bisect.bisect_left(times, t)
            charges = {}
            for k, L, v, rc in group:
                if rc > limit and not self.lp_load[k, L]:
                    continue
                n, d, r = sum(q for i, q in L), self.dur[k], dem[L[-1][0]][0]
                slots[d, n].add(t)
                if d not in charges:
                    b = bisect.bisect_left(times, t + d)
                    charges[d] = (toll[b] - toll[a]) * self.unit
                # In the untimed solve, price a job at its cheapest
                # departure given the dual prices on fleet capacity.
                price = v + charges[d]
                prev = jobs.get((k, L))
                if prev is None or (price, t) < prev[:2]:
                    jobs[k, L] = (price, t, (d, n), r, v - W * n * (t - self.start))
        if len(jobs) > 14000 or now() >= finish:
            return
        for t, k, row in self.unpack(self.trips):
            L = tuple(sorted(row.items()))
            n, d, r = sum(row.values()), self.dur[k], dem[L[-1][0]][0]
            slots[d, n].add(t)
            time_hint[d, n, t] += 1
            hints[k, L] += 1
            if (k, L) not in jobs:
                v = sum(q * ((t - dem[i][0]) * W +
                           (self.ride[k][self.pos[k][dem[i][1]]] - self.minride[dem[i][1]]) * self.R)
                        for i, q in L)
                a, b = bisect.bisect_left(times, t), bisect.bisect_left(times, t + d)
                jobs[k, L] = (v + (toll[b] - toll[a]) * self.unit, t,
                              (d, n), r, v - W * n * (t - self.start))
        m = cp.CpModel()
        rng = random.Random(seed)
        costs = []
        used, loose, majority = defaultdict(list), defaultdict(list), defaultdict(list)
        groups, ready = defaultdict(list), defaultdict(list)
        minutes = defaultdict(list)
        for (k, L), (price, t, typ, r, offset) in jobs.items():
            if now() >= finish:
                return
            slack = typ[1] < cap
            h = hints[k, L]
            support = self.lp_load[k, L]
            ub = 1 if slack else min(req[i] // q for i, q in L)
            freeze = h and support >= h - 0.001 and fix and rng.random() < fix
            x = m.new_int_var(min(h, ub) if freeze else 0, ub, "")
            for i, q in L:
                used[i].append((x, q))
                if req[i] > 1 and (slack or q == req[i]):
                    loose[i].append(x)
                if req[i] > 2 and q * 2 > req[i]:
                    majority[i].append(x)
            groups[typ].append((r, t, k, L, x))
            if pack_only:
                # Use fractional support as a tie breaker on the (often
                # highly degenerate) optimal face of the relaxation.
                minutes[r, typ[0]].append(x)
                immediate = offset + W * (r - self.start) * typ[1]
                cost = round(64 * (blend * price + (1. - blend) * immediate) / self.unit
                             - 12 * min(1., support))
            else:
                m.add_hint(x, min(h, ub))
                ready[r].append(x)
                cost = offset // scale
            if cost:
                costs.append(x * cost)
        for i, q in enumerate(req):
            m.add(cp.LinearExpr.sum([x * n for x, n in used[i]]) == q)
            for ls in (loose[i], majority[i]):
                if len(ls) > 1:
                    m.add(cp.LinearExpr.sum(ls) <= 1)
        self.add_rank_cuts(m, dict(enumerate(req)), used, finish)
        scheduled = defaultdict(list)
        if pack_only:
            # Approximate dispatch delay as the area under the backlog
            # of vehicle work. Each job offers one minute of work per
            # minute from its release until its nominal return. Postponing
            # a job by h shifts d minutes of work by h, adding d*h to
            # this area. Carry excess work forward at full fleet speed.
            backlog = 0
            rate = W * cap / (self.unit * self.dmin)
            checkpoints = sorted(set(self.A) | {r+d for r,d in minutes})
            add, remove = defaultdict(list), defaultdict(list)
            for (r, d), row in minutes.items():
                x = cp.LinearExpr.sum(row)
                add[r].append(x)
                remove[r+d].append(x)
            need = 0
            for u, v in zip(checkpoints, checkpoints[1:]):
                if now() >= finish:
                    return
                x = m.new_int_var(0, self.N, "")
                m.add(x == need + cp.LinearExpr.sum(add[u]) - cp.LinearExpr.sum(remove[u]))
                excess = m.new_int_var(0, self.N * max(self.dur), "")
                m.add(excess >= backlog + (v - u) * (x - self.M))
                weight = max(1, round(12 * rate * (1. - blend) * (v - u)))
                costs.append((excess + backlog) * weight)
                need, backlog = x, excess
        else:
            leaves, back = defaultdict(list), defaultdict(list)
            for (d, n), row in groups.items():
                if now() >= finish:
                    return
                releases = defaultdict(list)
                for r, _, _, _, x in row:
                    releases[r].append(x)
                # One inventory constraint per distinct release. The
                # dispatch variables are shared even by different routes.
                balance = []
                for t in sorted(slots[d, n] | set(releases)):
                    if t in releases:
                        if balance:
                            m.add(cp.LinearExpr.sum(balance) >= 0)
                        balance.extend(releases[t])
                    if t not in slots[d, n]:
                        continue
                    x = m.new_int_var(0, self.M, "")
                    m.add_hint(x, time_hint[d, n, t])
                    balance.append(-x)
                    scheduled[d, n].append((t, x))
                    leaves[t].append(x)
                    back[t + d].append(x)
                    costs.append(x * (n * (t - self.start) * W // scale))
                m.add(cp.LinearExpr.sum(balance) == 0)
            busy = []
            for t in sorted(set(leaves) | set(back)):
                if now() >= finish:
                    return
                if t in back:
                    busy.extend(-x for x in back[t])
                if t in leaves:
                    if len(busy) > 100:
                        count = m.new_int_var(0, self.M, "")
                        m.add_hint(count, sum(a < t < a + self.dur[k] for a, k, _ in self.trips))
                        m.add(count == cp.LinearExpr.sum(busy))
                        busy = [count]
                    busy.extend(leaves[t])
                    m.add(cp.LinearExpr.sum(busy) <= self.M)
                    m.add(cp.LinearExpr.sum(leaves[t]) <= cp.LinearExpr.sum(ready[t] + back[t]))
        m.minimize(cp.LinearExpr.sum(costs))

        def dispatch(plan):
            free = [self.start] * self.M
            trips = []
            for r, t, k, L in plan:
                u = max(free[0], r)
                if u > self.T:
                    return
                heapq.heapreplace(free, u + self.dur[k])
                b = [0] * len(self.stops[k])
                for i, q in L:
                    b[self.pos[k][dem[i][1]]] += q
                trips.append((u, k, b))
            self.publish(trips)

        def extract(value):
            plan = []
            for typ, row in groups.items():
                picks = []
                for r, t, k, L, x in row:
                    if (q := value(x)):
                        picks.extend([(r, t, k, L)] * q)
                if pack_only:
                    plan.extend(picks)
                else:
                    ts = [t for t, x in scheduled[typ] for _ in range(value(x))]
                    for t, (r, _, k, L) in zip(ts, sorted(picks)):
                        plan.append((r, t, k, L))
            if pack_only:
                # List scheduling by weighted shortest processing time,
                # breaking ties using the LP departure priority.
                plan.sort(reverse=True)
                order, available = [], []
                free = [self.start] * self.M
                while plan or available:
                    t = free[0] if available else max(free[0], plan[-1][0])
                    while plan and plan[-1][0] <= t:
                        item = plan.pop()
                        _, u, k, L = item
                        heapq.heappush(available, (self.dur[k] / sum(q for i, q in L), u, item))
                    item = heapq.heappop(available)[2]
                    heapq.heapreplace(free, t + self.dur[item[2]])
                    order.append(item)
                dispatch(order)
                plan = order
            dispatch(sorted(plan, key=lambda z: z[1]))

        log("rotations", pack_only, radius, len(jobs), sum(map(len, scheduled.values())))
        result = self.solve_cp(m, finish, extract, seed=seed, presolve=pack_only, repair=True)
        if now() < finish:
            self.refill(Counter((t, k) for t, k, _ in self.trips), finish)
        return result

    def pattern_search(self, grid, finish, unit, max_rc, many):
        # Generate the pool once. Reduce the price radius if the number of
        # combinations is large, then fall back to the boarding arc model.
        start = now()
        prep = min(finish, start + min(1.6, (finish - start) * 0.25))
        gap = self.best - self.dual_lb
        radius = min(max_rc, 7 * unit, max(unit, gap))
        if not self.enumerate_loads(radius, min(prep, start + 0.62 * (prep - start))):
            radius = min(radius, unit * 4)
            if not self.enumerate_loads(radius, min(prep, start + 0.86 * (prep - start))):
                radius = min(radius, unit * 3)
                if not self.enumerate_loads(radius, prep):
                    return False
        if not many:
            if (now() + 0.4 < finish and
                    sum(rc <= 4 * unit * self.factor for cols in self.patterns.values()
                        for _, _, _, rc in cols) < 2200):
                self.load_window(4 * unit, min(finish, now() + 0.9))
            reinforced = False
            if now() + 0.06 < finish:
                reinforced = self.strengthen(min(finish, now() + 2.1), unit, grid)
            radii = (1, 2.5, 4, 6) if reinforced else (2, 4, 6)
            last_attempt = math.inf
            for r in sorted({min(radius, unit * a) for a in radii} | {radius}):
                if now() + 0.05 > finish:
                    return False
                target = (self.best - self.scale) * self.factor
                needed = target - self.pattern_bound
                exact = target <= self.pool_limit and needed <= (r + unit) * self.factor
                if exact:
                    r = max(0, needed) / self.factor
                count = sum(rc <= int(r * self.factor)
                            for cols in self.patterns.values() for _, _, _, rc in cols)
                if count <= 22000:
                    self.load_window(r, min(finish, now() + (12.0 if exact else 2.4)),
                                     exact=exact)
                if reinforced and self.best < last_attempt and now() + 0.06 < finish:
                    width = min(9 * unit, r + unit)
                    if (self.best - self.scale - width) * self.factor <= self.cut_duals[2]:
                        last_attempt = self.best
                        self.certify_loads(grid, min(finish, now() + 10), width)
                if count > 22000:
                    break
                if exact:
                    break
            return False

        # Reprice the entire horizon before choosing the larger blocks. A
        # trip that looks costly at the fractional load prices may be cheap
        # once mutually exclusive ways of covering the same batch are cut.
        reinforced = False
        if (finish - now() > 5 and len(self.dem) <= 2200
                and sum(map(len, self.patterns.values())) < 72000):
            reinforced = self.strengthen(min(finish, now() + (finish - now()) * 0.22), unit, grid)
        # Tight rotations can couple departures a long way apart. Start
        # with a cheap covering solve in that regime rather than leaving
        # the first large timed model to find all its own substitutions.
        congested = (reinforced and self.dual_lb - self.base > self.N * unit * .85
                     and self.best - self.lb > self.N * unit * .08)
        if congested and now() + 1.0 < finish:
            self.rotations(2.5 * unit, min(finish, now() + min(2.1, (finish - now()) * .20)),
                           pack_only=True, blend=.34)
            self.advance()
        global_solution = False
        if reinforced and not congested and finish - now() > 1.2:
            # A single integer solve on the cheapest loads can coordinate
            # rotations across the entire horizon. Widen once the smaller
            # model has solved, then check all omitted trips for a proof.
            for ratio in (1, 2.5):
                r = ratio * unit
                count = sum(rc <= r * self.factor for cols in self.patterns.values()
                            for _, _, _, rc in cols)
                if count > 10500 or now() + 0.2 >= finish:
                    break
                end = min(finish, now() + min(3, (finish - now()) * 0.17))
                result = self.load_window(r, end)
                if result != cp.OPTIMAL:
                    break
                global_solution = True
                self.certify_loads(grid, min(finish, now() + 5), r + unit)
        if (reinforced and finish - now() > 2.0
                and (self.best - 4 * unit) * self.factor > self.cut_duals[2]):
            if (self.certify_loads(grid, min(finish, now() + 1.6), unit * 6, expand=True)
                    and not congested):
                for ratio in (2, 3, 4):
                    r = ratio * unit
                    count = sum(rc <= r * self.factor for cols in self.patterns.values()
                                for _, _, _, rc in cols)
                    if count > 14000 or now() + 1.0 >= finish:
                        break
                    end = min(finish, now() + min(5.0, (finish - now()) * 0.30))
                    result = self.load_window(r, end)
                    if result == cp.OPTIMAL:
                        global_solution = True
                    elif result != cp.FEASIBLE:
                        break
        if reinforced and finish - now() > 2.0 and not global_solution and not congested:
            self.sweep(min(finish, now() + (finish - now()) * 0.25), 100, 2 * unit, 42)
        # Alternate broad cheap repairs with narrower high-radius searches.
        # A new partition can reconsider trips that straddled the old edges.
        # Scale widths by the number of positive release/destination pairs.
        span = self.trips[-1][0] - self.start + 1
        progress = self.best
        stalled = 0
        passes = (
            (185, 0, 2.5, 0.85), (145, 0.48, 4, 1.2), (105, 0.74, 5, 1.2),
            (85, 0.26, 6, 1.4), (130, 0.65, 3.5, 1.5), (68, 0.9, 8, 1.2),
            (110, 0.3, 5, 1.5), (85, 0.5, 10, 1.8),
        )
        if reinforced:
            passes = (
                (180, 0, 1, 1.3), (150, 0.48, 1.4, 1.2), (140, 0.74, 2.5, 1.5),
                (85, 0.26, 6, 1.4), (190, 0.65, 1.7, 1.7), (110, 0.9, 3.5, 1.5),
                (220, 0.25, 1, 2.2), (85, 0.5, 8, 1.8),
            )
        if congested:
            passes = (
                (102, 0, 1.35, .75), (110, .52, 1.9, .9), (82, .24, 2.6, .85),
                (140, .76, 1.35, 1.5), (92, .42, 3.5, 1.25), (70, .15, 5, 1.05),
                (185, .1, .8, 1.6), (95, .65, 3.2, 1.3),
            )
        for step, (target, offset, ratio, seconds) in enumerate(passes):
            width = min(span, max(2 * self.dmin, round(span * target / len(self.dem))))
            shift = int(width * offset) if width < span else 0
            starts = list(range(self.start - shift, self.start + span, width))
            if step > 1:
                self.rand.shuffle(starts)
            for a in starts:
                if now() + 0.06 >= finish:
                    return True
                lo, hi = max(a, self.start), a + width - 1
                if hi + 1 >= self.start + span:
                    hi = self.T
                if hi - lo + 1 < width * 0.24:
                    continue
                r = min(radius, ratio * unit)
                if lo == self.start and hi == self.T:
                    self.load_window(r, min(finish, now() + seconds), seed=42 + step)
                elif congested and step in (0, 2, 4, 7):
                    self.load_window(r, min(finish, now() + seconds), lo, hi, seed=42 + step,
                                     flexible=2 if step in (2, 7) and self.M <= 100 else 1)
                else:
                    self.load_window(r, min(finish, now() + seconds), lo, hi, seed=42 + step,
                                     exchange=self.dmin * 2 if step and step != 1 else 0)
                self.advance()
            if congested:
                self.refill(Counter((t,k) for t,k,_ in self.trips), finish)
                if step in (1, 4) and finish - now() > 3:
                    # Recombine improved local covers with the fractional
                    # cover, fixing only jobs where both agree.
                    self.rotations(unit * (.25 if step == 1 else .75), min(finish, now()+2.4),
                                   fix=.85, seed=42+step)
            # A narrow relaxation gap and diminishing gains on complete
            # loads make a change of neighborhood more useful than another
            # enumeration pass. Reopen the boarding arcs across the cuts.
            if (step >= 2 and self.best - self.lb <= 0.06 * self.best
                    and progress - self.best <= 0.01 * self.best):
                break
            stalled = stalled + 1 if progress == self.best else 0
            progress = self.best
            if stalled >= 2:
                break
        if reinforced and now() + 0.2 < finish:
            self.certify_loads(grid, min(finish, now() + 5), 6 * unit)
        return True

    def congested_windows(self, grid, finish):
        # The same slow return can hold up many subsequent departures. Rank
        # wider blocks by the actual cost above direct service plus the LP
        # price of an extra vehicle. Overlap high-scoring blocks in successive
        # passes, keeping the incumbent columns even outside the price radius.
        span = self.trips[-1][0] - self.start + 1
        budget = finish - now()
        if budget < 0.4:
            return
        for step, (target, radius, exchange) in enumerate((
            (280, 0.80, 0), (165, 1.65, 1), (135, 2.6, 0), (230, 0.65, 2),
        )):
            if now() + 0.1 >= finish:
                break
            width = min(span, max(3 * self.dmin, round(span * target / len(self.dem))))
            by_time = Counter()
            for t, k, load in self.unpack(self.trips):
                for i, q in load.items():
                    u, j, _ = self.dem[i]
                    d = self.ride[k][self.pos[k][j]] - self.minride[j]
                    by_time[t] += q * ((t - u) * self.W + d * self.R)
            for t, price in zip(grid, self.prices[1]):
                by_time[t] += price
            ts = sorted(by_time)
            prefix = [0] + list(accumulate(by_time[t] for t in ts))
            stride = max(1, width // 7)
            candidates = []
            for lo in range(self.start, self.start + span - width + 1, stride):
                if now() >= finish:
                    return
                a = bisect.bisect_left(ts, lo)
                b = bisect.bisect_left(ts, lo + width)
                candidates.append((prefix[a] - prefix[b], lo))
            done = []
            for _, lo in sorted(candidates):
                if now() + 0.1 > finish:
                    return
                if any(abs(lo - t) < width * 0.8 for t in done):
                    continue
                hi = lo + width - 1
                if hi >= self.trips[-1][0]:
                    hi = self.T
                self.load_window(self.unit * radius, min(finish, now() + 2.3),
                                 lo, hi, seed=72 + step, exchange=exchange * self.dmin)
                self.advance()
                done.append(lo)
                if len(done) >= 2:
                    break

    def core(self, radius, finish, lo=None, hi=None, exact=False, seed=42,
             presolve=True, exchange=0, chain=False, quantize=False):
        # Open a dispatch window. Adjoining trips retain their time and route
        # but can exchange passengers with this window or be cancelled.
        if now() + 0.02 >= finish:
            return
        flows = defaultdict(Counter)
        reserved = Counter()
        req = Counter()
        fixed = []
        parts = self.unpack(self.trips)
        for trip, (t, k, row) in zip(self.trips, parts):
            if lo is None or lo - exchange <= t <= hi + exchange:
                flows[t, k].update(row)
                req.update(row)
                if lo is not None and not lo <= t <= hi:
                    reserved[t, k] += 1
            else:
                fixed.append(trip)
        if not req:
            return
        # An optimal restricted solution can be reused if the available
        # passengers, incumbent support, and outside vehicle use are unchanged.
        cache = self.solved_windows
        check = (lo is not None and (self.factor > 1 or chain) and not exact and
                 len(flows) < 600 and len(req) < 800 and len(fixed) < 4000)
        if check:
            dmax = max(self.dur)
            window = (lo, hi, exchange, chain)
            signature = (
                tuple((k, tuple(row.items())) for k, row in flows.items()),
                tuple(reserved.items()),
                tuple((t, k) for t, k, _ in fixed
                      if t < hi + exchange + dmax and t + self.dur[k] >= lo - exchange),
            )
            if window in cache:
                old, cut = cache[window]
                if old == signature and cut >= radius:
                    return cp.OPTIMAL
        start_cost = self.best
        model = cp.CpModel()
        deps = defaultdict(list)
        arcs = []
        costs = []
        incoming = defaultdict(list)
        dem = self.dem
        C = self.C
        hints = set(flows)
        limit = radius * self.factor
        nvars = 0
        scaled = C > 50
        excess = defaultdict(list)
        by_stop = defaultdict(list)
        returns = defaultdict(list)
        anchor = defaultdict(list)
        bulk = defaultdict(list)
        quantize = quantize and self.quantum and lo is None and not exact
        if quantize:
            m, err = self.quantum

            def rounded(q):
                return (q * m + C // 2) // C
        if chain:
            for t, k, _ in fixed:
                returns[t + self.dur[k]].append(1)
        if scaled or reserved:
            for i in sorted(req):
                by_stop[dem[i][1]].append(i)

        def dispatch(t, k, items, hint, slots=0):
            nonlocal nvars
            total = sum(req[i] for i, v in items)
            ub = min(slots or self.M, ceildiv(total, C))
            x = model.new_int_var(0, ub, "")
            deps[t].append((k, x))
            if chain:
                returns[t + self.dur[k]].append(x)
            used = ceildiv(sum(hint.values()), C) if hint else 0
            model.add_hint(x, used)
            row = []
            chunks = []
            js = set()
            for i, v in items:
                q = min(req[i], ub * C)
                if q == 1 and len(items) == 1:
                    y = x
                else:
                    y = model.new_int_var(0, q, "")
                    model.add_hint(y, hint.get(i, 0) if hint else 0)
                    if len(items) > 1 and q < C and C > 1:
                        model.add(y <= q * x)
                if quantize:
                    # Couple the small integer projection to the original
                    # allocation. Rounding the same basis tree preserves
                    # the flow balances and nonnegative residual capacity.
                    b = rounded(q)
                    if b:
                        z = model.new_int_var(0, b, "")
                        model.add_hint(z, rounded(hint.get(i, 0)) if hint else 0)
                        model.add_linear_constraint(m*y - C*z, -err, err)
                        bulk[i].append(z)
                        chunks.append(z)
                        if b < m:
                            model.add(z <= b*x)
                    else:
                        model.add(m*y <= err)
                if scaled and req[i] > C and req[i] % C:
                    # All subset cuts for a batch b = h*C + r. Any subset
                    # of m trips carries <= min(m*C, b) <= h*(C-r) + r*m.
                    # Summing positive excesses enforces all subsets at once.
                    r = req[i] % C
                    z = model.new_int_var(0, q, "")
                    model.add(z >= y - r * x)
                    extra = max(0, hint.get(i, 0) - r * used) if hint else 0
                    model.add_hint(z, extra)
                    excess[i].append(z)
                incoming[i].append(y)
                if chain and t == dem[i][0]:
                    anchor[t].append(y)
                js.add(dem[i][1])
                arcs.append((t, k, dem[i][1], y))
                row.append(y)
                if v:
                    costs.append((v // self.scale) * y)
            nvars += len(items) + 1
            if chunks:
                model.add(cp.LinearExpr.sum(chunks) <= m * x)
            if len(row) == 1 and total == 1:
                return
            load = cp.LinearExpr.sum(row)
            model.add(load <= min(C, total) * x)
            model.add(load >= C * x - C + 1 if ub > 1 else load >= x)
            if not hint and self.doms[k] and len(js) > 1:
                for s in self.doms[k]:
                    if js.isdisjoint(s):
                        continue
                    model.add(
                        cp.LinearExpr.sum([y for y, (i, v) in zip(row, items) if dem[i][1] not in s])
                        >= x
                    )

        for key, slots in reserved.items():
            t, k = key
            items = []
            for j, d in self.links[k]:
                for i in by_stop[j]:
                    u = dem[i][0]
                    if u > t:
                        break
                    items.append((i, (t - u) * self.W + d))
            dispatch(t, k, items, flows[key], slots)
            hints.discard(key)
            if now() >= finish or nvars > 100000:
                return
        for key, ls in self.options.items():
            t, k = key
            if now() >= finish:
                return
            if lo is not None and (t < lo or t > hi):
                continue
            hint = flows.get(key)
            if chain and not hint and not returns[t] and t not in self.releases:
                continue
            items = [(i, v) for rc, i, v in ls if rc <= limit and i in req]
            if (items or hint) and scaled:
                # Small batches can ride a later shuttle almost for free.
                # A per-seat reduced cost threshold can remove all such arcs.
                known = {i for i, v in items}
                for j, d in self.links[k]:
                    for i in reversed(by_stop[j]):
                        if (i not in known and dem[i][0] <= t
                                and (req[i] * 64 <= C or
                                     (quantize and t - dem[i][0] <= 3*self.dmin))):
                            items.append((i, (t - dem[i][0]) * self.W + d))
            if hint:
                known = {i for i, v in items}
                for i in hint:
                    if i not in known:
                        u, j, _ = dem[i]
                        items.append(
                            (
                                i,
                                (t - u) * self.W
                                + (self.ride[k][self.pos[k][j]] - self.minride[j]) * self.R,
                            )
                        )
                hints.discard(key)
            elif not items or any(all(dem[i][1] in s for i, v in items) for s in self.doms[k]):
                continue
            if chain and not hint and not returns[t] and all(dem[i][0] < t for i, v in items):
                continue
            dispatch(t, k, items, hint)
            if now() >= finish or nvars > 100000:
                return
        for t, k in sorted(hints):
            items = []
            for i in flows[t, k]:
                u, j, _ = dem[i]
                items.append(
                    (i, (t - u) * self.W + (self.ride[k][self.pos[k][j]] - self.minride[j]) * self.R)
                )
            dispatch(t, k, items, flows[t, k])
        for i, q in req.items():
            model.add(cp.LinearExpr.sum(incoming[i]) == q)
            if quantize:
                model.add(cp.LinearExpr.sum(bulk[i]) == rounded(q))
        for i, row in excess.items():
            h, r = divmod(req[i], C)
            model.add(cp.LinearExpr.sum(row) <= h * (C - r))
        if chain:
            # For a left-justified timetable, a departure either carries a
            # newly arrived passenger or uses a vehicle returning right now.
            # Leave outside trips and the incumbent support available even
            # when the preceding return lies beyond the destroyed window.
            for t, row in deps.items():
                if lo is None or lo <= t <= hi:
                    changed = [x for k, x in row if (t, k) not in flows]
                    if changed:
                        model.add(cp.LinearExpr.sum(changed) <= cp.LinearExpr.sum(returns[t] + anchor[t]))
        self.fleet(model, deps, fixed)
        model.minimize(cp.LinearExpr.sum(costs))

        def extract(value):
            f = defaultdict(Counter)
            for t, k, j, y in arcs:
                q = value(y)
                if q:
                    f[t, k][j] += q
            self.publish(fixed + self.pack(f))

        log("core", lo, hi, radius, nvars, len(req))
        status = self.solve_cp(
            model, finish, extract, exact=exact, seed=seed, presolve=presolve
        )
        if check and status == cp.OPTIMAL and self.best == start_cost:
            if len(cache) >= 300:
                cache.clear()
            cache[window] = signature, radius
        return status

    def refill(self, schedule, finish):
        # Solve the unrestricted boarding problem on an integer timetable.
        # Along a destination chain, flow can wait for each successive release.
        # Only the latest release at or before a trip needs a boarding arc.
        from ortools.graph.python.min_cost_flow import SimpleMinCostFlow

        f = SimpleMinCostFlow()
        sink = len(self.dem)
        if self.N * (self.W * (self.T - self.start) + self.R * max(self.dur)) >= 2**58:
            return
        for i, (_, _, q) in enumerate(self.dem):
            f.set_node_supply(i, q)
        f.set_node_supply(sink, -self.N)
        arc = f.add_arc_with_capacity_and_unit_cost
        for group in self.dest:
            for i, h in zip(group, group[1:]):
                arc(i, h, self.N, 0)
        links = []
        last = [-1] * self.J
        h = 0
        for v, ((t, k), n) in enumerate(sorted(schedule.items()), sink + 1):
            if now() >= finish:
                return
            while h < sink and self.dem[h][0] <= t:
                last[self.dem[h][1]] = h
                h += 1
            cap = n * self.C
            arc(v, sink, cap, 0)
            for j, d in self.links[k]:
                if last[j] != -1:
                    c = ((t - self.start) * self.W + d) // self.scale
                    links.append((t, k, j, arc(last[j], v, cap, c)))
        if f.solve() != f.OPTIMAL:
            return
        flows = defaultdict(dict)
        for t, k, j, a in links:
            if q := f.flow(a):
                flows[t, k][j] = q
        self.publish(self.pack(flows))
        self.advance()

    def dispatch_master(self, grid, radius, horizon, finish):
        # Filter *departures* by the best load's reduced cost. A small
        # fraction of a large batch may need a very expensive seat, even
        # on a trip whose other seats are all cheap. Reopen these seats.
        # With integral trip counts, the boarding LP is a transportation
        # problem. Scale it in busloads, then recover exact integer flows.
        from ortools.linear_solver import pywraplp

        if now() + 0.15 > finish:
            return
        solver = pywraplp.Solver.CreateSolver("SCIP")
        if solver is None:
            return
        solver.SetNumThreads(1)
        dem, cap = self.dem, self.C
        hints = defaultdict(Counter)
        for t, k, part in self.unpack(self.trips):
            hints[t, k].update(part)
        obj = solver.Objective()
        row = solver.Constraint
        neg = -solver.infinity()
        demand = [row(q / cap, q / cap) for _, _, q in dem]
        fleet = [row(neg, self.M) for t in grid]
        previous = {t: row(neg, 0) for t in grid}
        excess = {}
        for i, (_, _, q) in enumerate(dem):
            h, r = divmod(q, cap)
            if h and r:
                excess[i] = row(neg, h * (1 - r / cap))
        warm = []
        trips = {}
        limit = radius * self.factor
        arcs = []
        cuts = 0
        keys = list(self.options) + [key for key in hints if key not in self.options]
        for t, k in keys:
            if now() + 0.06 >= finish or len(arcs) > 15000 or cuts > 200000:
                return
            hint = hints.get((t, k), {})
            items = {i: v for rc, i, v in self.options.get((t, k), ()) if rc <= limit or i in hint}
            if not items and not hint:
                continue
            if (not hint and len(self.links[k]) > 3 and
                    any(all(dem[i][1] in sub for i in items) for sub in self.doms[k])):
                continue
            for j, premium in self.links[k]:
                for i in self.dest[j]:
                    u = dem[i][0]
                    if u > t:
                        break
                    if t - u <= horizon or i in hint:
                        items[i] = (t - u) * self.W + premium
            if not hint and any(all(dem[i][1] in sub for i in items) for sub in self.doms[k]):
                continue
            ub = min(self.M, ceildiv(sum(dem[i][2] for i in items), cap))
            x = trips[t, k] = solver.IntVar(0, ub, "")
            copies = ceildiv(sum(hint.values()), cap)
            warm.append((x, copies))
            end = t + self.dur[k]
            a, b = bisect.bisect_left(grid, t), bisect.bisect_left(grid, end)
            cuts += b - a
            for r in fleet[a:b]:
                r.SetCoefficient(x, 1)
            if not hint and all(dem[i][0] < t for i in items):
                previous[t].SetCoefficient(x, 1)
            if end in previous:
                previous[end].SetCoefficient(x, -1)
            load = row(neg, 0)
            load.SetCoefficient(x, -1)
            for i, v in items.items():
                q = dem[i][2]
                y = solver.NumVar(0, min(q / cap, ub), "")
                arcs.append((t, k, dem[i][1], y))
                part = hint.get(i, 0) / cap
                warm.append((y, part))
                obj.SetCoefficient(y, v / self.unit)
                load.SetCoefficient(y, 1)
                demand[i].SetCoefficient(y, 1)
                if q < cap:
                    solver.Add(y <= (q / cap) * x)
                if i in excess:
                    # A batch of h whole loads and a remainder r can
                    # contribute at most h*(1-r) above r on all buses.
                    h, rem = divmod(q, cap)
                    r = rem / cap
                    z = solver.NumVar(0, min(ub, h), "")
                    solver.Add(z >= y - r * x)
                    excess[i].SetCoefficient(z, 1)
                    warm.append((z, max(0, part - r * copies)))
        if now() + 0.05 >= finish or not warm:
            return
        solver.SetHint(*zip(*warm))
        solver.SetTimeLimit(max(1, int(1000 * (finish - now()))))
        status = solver.Solve()
        if status not in (solver.FEASIBLE, solver.OPTIMAL):
            return
        log("dispatch", len(trips), len(arcs), status, round(obj.Value(), 6))
        flows = defaultdict(Counter)
        for t, k, j, y in arcs:
            if q := round(y.solution_value() * cap):
                flows[t, k][j] += q
        self.publish(self.pack(flows))
        plan = {key: n for key, x in trips.items() if (n := round(x.solution_value())) > 0}
        self.refill(plan, self.end)
        return status

    def flow_search(self, finish, ordered=False, pairs=False):
        # Given shuttle paths, the entire boarding problem is an integral
        # min-cost flow. Reuse the demand chains while changing path suffixes.
        import numpy as np
        from ortools.graph.python.min_cost_flow import SimpleMinCostFlow

        rng = self.rand
        src, dst, caps, cost = [], [], [], []
        N, C, M = self.N, self.C, self.M
        sink = len(self.dem)
        W, R = self.W // self.scale, self.R // self.scale
        maxcost = (self.T - self.start + 1) * W + max(self.dur) * R
        if maxcost * N * 10 >= 2**62:
            return
        supplies = np.array([c for u, j, c in self.dem] + [-N], dtype=np.int64)
        nodes = np.arange(sink + 1, dtype=np.int32)
        for d in self.dest:
            if not d:
                continue
            src.extend(d)
            dst.extend(d[1:] + [sink])
            caps.extend([N] * len(d))
            cost.extend([0] * (len(d) - 1) + [maxcost * 4])
        dtype = np.int64
        base = tuple(np.array(a, dtype=dtype) for a in (src, dst, caps, cost))
        old = [-1] * self.J
        available = []
        for a in self.A:
            for i in self.releases[a]:
                old[self.dem[i][1]] = i
            available.append(old.copy())
        cache = {}
        max_cached = max(1, 500000 // max(map(len, self.links)))

        def edges(t, k):
            key = (t, k)
            if key not in cache:
                if len(cache) >= max_cached:
                    cache.clear()
                a = bisect.bisect_right(self.A, t) - 1
                old = available[a]
                cache[key] = [
                    (old[j], (t - self.start) * W + v // self.scale, self.pos[k][j])
                    for j, v in self.links[k]
                    if old[j] != -1
                ]
            return cache[key]

        # Vehicle paths have explicit lower bounds on the departure of
        # each leg, from the list of release epochs.
        def paths():
            prev = [[] for _ in range(M)]
            free = [(self.start, v) for v in range(M)]
            for t, k, b in self.trips:
                _u, v = heapq.heappop(free)
                prev[v].append((bisect.bisect_right(self.A, t) - 1, k))
                heapq.heappush(free, (t + self.dur[k], v))
            return prev

        floor = W * sum((u - self.start) * q for u, j, q in self.dem)
        optcode = SimpleMinCostFlow.OPTIMAL
        # Different vehicle assignments and different release indices often
        # generate the same anonymous timetable. Reuse the exact flow value.
        evaluated = {}
        cache_size = min(32000, 500000 // max(1, len(self.trips)))

        released = list(accumulate(sum(self.dem[i][2] for i in self.releases[a]) for a in self.A))
        epoch = {}
        last = [-1] * sink
        quantities = [c for _, _, c in self.dem]
        for group in self.dest:
            for a, b in zip(group, group[1:]):
                last[b] = a
        prices = None
        savings = {}
        dual_value = 0
        accepted = skipped = solved = 0

        def refresh(f, assign):
            # Recover batch prices from the residual network. A used arc
            # gives equality of endpoint prices up to its cost. On other
            # arcs only the forward inequality applies. Start at zero
            # vehicle tolls and propagate the implied lower bounds.
            nonlocal prices, dual_value
            n = sink + len(assign) + 1
            adj = [[] for _ in range(n)]
            for e, (i, j) in enumerate(zip(src, dst)):
                if j != sink:
                    adj[i].append((j, 0))
                    if f.flow(e):
                        adj[j].append((i, 0))
            for node, (_, _, ix, row) in enumerate(assign, sink + 1):
                for e, (i, c, _) in enumerate(row, ix + 1):
                    adj[i].append((node, -c))
                    if f.flow(e):
                        adj[node].append((i, c))
            todo = deque(range(sink + 1, n))
            active = [False] * (sink + 1) + [True] * len(assign)
            label = [0] * n
            steps = 0
            while todo:
                i = todo.popleft()
                active[i] = False
                for j, d in adj[i]:
                    x = label[i] + d
                    if x > label[j]:
                        label[j] = x
                        if not active[j]:
                            active[j] = True
                            todo.append(j)
                steps += 1
                if steps % 512 == 0 and (now() >= finish or steps > 20 * n):
                    return
            if max(label) > 4 * maxcost:
                return
            prices = label
            savings.clear()
            for t, k, _, row in assign:
                savings[t, k] = C * max(0, max((label[i] - c for i, c, _ in row), default=0))
            dual_value = sum(p * q for p, q in zip(label, quantities)) - floor

        def saving(t, k):
            # Upper bound the credit for adding this trip. Prices are
            # nondecreasing along each stop's chain. Price the best C
            # seats, respecting the size of every batch independently.
            gains = []
            for i, v, _ in edges(t, k):
                left = C
                while i != -1 and prices[i] > v and left > 0:
                    gains.append((prices[i] - v, quantities[i]))
                    left -= quantities[i]
                    i = last[i]
            total = 0
            left = C
            gains.sort(reverse=True)
            for delta, q in gains:
                take = min(left, q)
                total += delta * take
                left -= take
                if not left:
                    break
            savings[t, k] = total
            return total

        def evaluate(plan, score=math.inf, temp=0.0, random_draw=None):
            nonlocal accepted, skipped, solved
            if now() >= finish:
                return math.inf
            timetable = []
            for path in plan:
                u = self.start
                for a, k in path:
                    t = max(u, self.A[a])
                    if t > self.T:
                        break
                    u = t + self.dur[k]
                    timetable.append((t, k))
            key = tuple(sorted(timetable))
            if key in evaluated:
                val = evaluated[key]
                if val <= score or random_draw() < math.exp((score - val) / temp):
                    return val
                return math.inf
            # Ignore destinations and fill the available seats in time
            # order. This bounds the assignment cost, including any overflow
            # penalty. If even this bound fails the annealing acceptance
            # test we can skip solving the flow without changing that test.
            draw = None
            if score < math.inf:
                boarded = earliest = 0
                for t, _ in key:
                    if t not in epoch:
                        epoch[t] = released[bisect.bisect_right(self.A, t) - 1]
                    take = min(C, epoch[t] - boarded)
                    earliest += (t - self.start) * take
                    boarded += take
                lower = self.base + self.scale * (
                    W * earliest + 4 * maxcost * (N - boarded) - floor)
                if prices is not None and lower <= score:
                    bound = dual_value
                    for trip in key:
                        credit = savings.get(trip)
                        bound -= saving(*trip) if credit is None else credit
                    lower = max(lower, self.base + self.scale * bound)
                if lower > score:
                    draw = random_draw()
                    if draw >= math.exp((score - lower) / temp):
                        skipped += 1
                        return math.inf
            assign = []
            f = SimpleMinCostFlow()
            f.add_arcs_with_capacity_and_unit_cost(*base)
            f.set_nodes_supplies(nodes, supplies)
            arc = f.add_arc_with_capacity_and_unit_cost
            for t, k in timetable:
                if len(assign) % 128 == 0 and now() >= finish:
                    return math.inf
                idx = len(assign) + sink + 1
                ix = arc(idx, sink, C, 0)
                ed = edges(t, k)
                for i, val, z in ed:
                    arc(i, idx, C, val)
                assign.append((t, k, ix, ed))
            if f.solve() != optcode:
                return math.inf
            solved += 1
            val = (f.optimal_cost() - floor) * self.scale + self.base
            if len(evaluated) >= cache_size:
                evaluated.clear()
            evaluated[key] = val
            if val < self.best:
                trips = []
                for t, k, ix, ed in assign:
                    if f.flow(ix):
                        b = [0] * len(self.stops[k])
                        for d, (i, _, z) in enumerate(ed):
                            b[z] = f.flow(ix + 1 + d)
                        trips.append((t, k, b))
                self.publish(trips, expected=val)
            if val > score:
                if draw is None:
                    draw = random_draw()
                if draw >= math.exp((score - val) / temp):
                    return math.inf
            accepted += 1
            # Both the ordered mutations and the vehicle-path moves use
            # the same anonymous timetable bound. Refresh on improving
            # or periodically accepted states, never on rejected moves.
            if (val <= self.best or accepted % 5 == 1) and now() < finish:
                refresh(f, assign)
            return val

        if pairs:
            self.exchange_routes(evaluate, finish)
            log("exchanges", solved, "bounded", skipped)
            return
        if ordered:
            self.order_search(evaluate, finish)
            log("flow", solved, "accepted", accepted, "bounded", skipped)
            return

        def normalize(path):
            u = self.start
            for h, (a, k) in enumerate(path):
                t = max(u, self.A[a])
                if t > self.T:
                    del path[h:]
                    return
                path[h] = (bisect.bisect_right(self.A, t) - 1, k)
                u = t + self.dur[k]
            if u <= self.T and len(path) < len(self.trips) + 1:
                path.append((bisect.bisect_right(self.A, u) - 1, rng.choice(self.K)))

        niter = 0
        temp0 = self.unit * min(C, N / max(1, len(self.trips)))
        choose, rand = rng.choice, rng.random
        stalled = 0
        while now() < finish and stalled < 5:
            old_cost = self.best
            plan = paths()
            for path in plan:
                normalize(path)
            score = evaluate(plan)
            length = min(10000, max(3500, 190 * len(self.trips)))
            temp = temp0 * (1.6 if niter == 0 else rng.uniform(0.25, 1.6))
            for it in range(length):
                if now() >= finish:
                    break
                niter += 1
                prop = list(plan)
                v = rng.randrange(M)
                pv = prop[v] = plan[v].copy()
                i = rng.randrange(len(pv))
                a, k = pv[i]
                r = rand()
                if r < 0.44:
                    l = (
                        choose(self.K)
                        if rand() < 0.62
                        else choose(self.by_stop[choose(self.links[k])[0]])
                    )
                    if k == l:
                        continue
                    pv[i] = (a, l)
                elif r < 0.61:
                    b = max(0, min(len(self.A) - 1, a + choose((-1, 1))))
                    if a == b:
                        continue
                    pv[i] = (b, k)
                elif r < 0.72:
                    if rand() < 0.5:
                        pv.pop(i)
                    else:
                        pv.insert(i, (max(0, a - rng.randrange(2)), choose(self.K)))
                else:
                    w = rng.randrange(M)
                    pw = pv if w == v else plan[w].copy()
                    prop[w] = pw
                    j = rng.randrange(len(pw))
                    b, l = pw[j]
                    if r < 0.87 or w == v:
                        pv[i], pw[j] = (a, l), (b, k)
                    else:
                        pv[i:], pw[j:] = pw[j:], pv[i:]
                    if v != w:
                        normalize(pw)
                normalize(pv)
                if prop == plan:
                    continue
                s = evaluate(prop, score, temp * 0.004 ** (it / length), rand)
                if s < math.inf:
                    plan, score = prop, s
            stalled = stalled + 1 if old_cost == self.best else 0
        log("flow moves", niter, "solves", solved, "bounded", skipped)

    def exchange_routes(self, evaluate, finish):
        # For a small dense timetable, the available passenger arcs of
        # even one promising dispatch can be numerous. Select route pairs
        # using trip reduced costs, then optimize ALL passenger arcs by
        # flow, even very expensive individual seats. The second change
        # may use a vehicle brought back earlier by the first.
        prices = defaultdict(list)
        unit = self.factor * self.unit
        for (t, k), row in self.options.items():
            if now() >= finish:
                return
            v = min(arc[0] for arc in row)
            if v <= 10 * unit:
                prices[t].append((v / unit, k))
        for row in prices.values():
            row.sort()
        width = max(3, min(10, 130 // len(self.trips)))
        for cycle in range(6):
            if now() >= finish:
                return
            before = self.best
            # The priority list releases a shuttle when it is free or
            # the preceding train has arrived, whichever comes last.
            seq = [(bisect.bisect_right(self.A, t)-1, k) for t,k,b in self.trips]
            order = list(range(len(seq)))
            if cycle % 2:
                order.reverse()

            def make_plan(i=-1, first=None, j=-1, second=None):
                free = [(self.start, v) for v in range(self.M)]
                plan = [[] for _ in free]
                starts = []
                for a, pair in enumerate(seq):
                    h, k = first if a == i else second if a == j else pair
                    t, v = free[0]
                    u = max(t, self.A[h])
                    if u > self.T:
                        return None, ()
                    starts.append(u)
                    plan[v].append((h, k))
                    heapq.heapreplace(free, (u + self.dur[k], v))
                return plan, starts

            def alternatives(j, t):
                a, k = seq[j]
                for rc, l in prices.get(t, ())[:width]:
                    if k != l and rc <= (2.5 if cycle == 0 else 7):
                        yield a, l
                if a and t == self.A[a]:
                    yield a-1, k
                if a+1 < len(self.A) and t < self.A[a+1]:
                    yield a+1, k

            def cutoff():
                return .99

            initial, ts = make_plan()
            if initial is None:
                return
            evaluate(initial)
            # Cyclic permutations keep the route multiset and move
            # capacity between trains without an intermediate shortage.
            if len(seq) <= 46:
                for i, j, h in combinations(order, 3):
                    if now() >= finish:
                        return
                    (a, k), (b, l), (c, r) = seq[i], seq[j], seq[h]
                    if k == l or l == r or r == k:
                        continue
                    for one, two, three in ((r, k, l), (l, r, k)):
                        seq[i], seq[j], seq[h] = (a, one), (b, two), (c, three)
                        trial, _ = make_plan()
                        if trial is not None:
                            evaluate(trial, self.best, .01, cutoff)
                    seq[i], seq[j], seq[h] = (a, k), (b, l), (c, r)
            for i in order:
                if now() >= finish:
                    return
                for p in alternatives(i, ts[i]):
                    if now() >= finish:
                        return
                    plan, starts = make_plan(i, p)
                    if plan is None:
                        continue
                    evaluate(plan, self.best, .01, cutoff)
                    for j in range(i+1, len(seq)):
                        if now() >= finish:
                            return
                        if starts[j] - ts[i] > 2 * max(self.dur) and starts[j] == ts[j]:
                            break
                        for q in alternatives(j, starts[j]):
                            if now() >= finish:
                                return
                            new, _ = make_plan(i, p, j, q)
                            if new is not None:
                                evaluate(new, self.best, .01, cutoff)
            self.advance()
            if self.best == before and cycle:
                break

    def order_search(self, evaluate, finish):
        # Reassign vehicles after every change to the dispatch order. A
        # different duration can swap the order of several later returns.
        # Keep only a release index and a route in each priority-list entry.
        rng = random.Random(42)
        M = self.M

        def schedule(seq):
            paths = [[] for _ in range(M)]
            free = [(self.start, v) for v in range(M)]
            for a, k in seq:
                u, v = free[0]
                t = max(u, self.A[a])
                if t > self.T:
                    continue
                paths[v].append((a, k))
                heapq.heapreplace(free, (t + self.dur[k], v))
            return paths

        moves = 0
        stalled = 0
        while now() < finish and stalled < 3:
            old_cost = self.best
            seq = [(bisect.bisect_right(self.A, t) - 1, k) for t, k, _ in self.trips]
            score = self.best
            temp = self.unit * min(self.C, self.N / len(seq)) * rng.uniform(0.25, 1.3)
            length = max(4000, 80 * len(seq))
            for it in range(length):
                if now() >= finish:
                    break
                moves += 1
                prop = seq.copy()
                i = rng.randrange(len(seq))
                a, k = seq[i]
                r = rng.random()
                if r < 0.38:
                    prop[i] = (a, rng.choice(self.K))
                elif r < 0.55:
                    b = max(0, min(len(self.A) - 1, a + rng.choice((-1, 1))))
                    prop[i] = (b, k)
                elif r < 0.92:
                    j = rng.randrange(len(seq))
                    b, other = seq[j]
                    prop[i], prop[j] = (a, other), (b, k)
                elif r < 0.96:
                    if len(seq) <= 1:
                        continue
                    prop.pop(i)
                else:
                    prop.insert(i, (a, rng.choice(self.K)))
                if prop == seq:
                    continue
                s = evaluate(schedule(prop), score, temp * 0.004 ** (it / length), rng.random)
                if s < math.inf:
                    seq, score = prop, s
            stalled = stalled + 1 if old_cost == self.best else 0
        log("order moves", moves)

    def return_search(self, grid, finish):
        # A unit of flow can range from a single rider to several busloads.
        # Use the cost of moving the smaller of a batch and a fraction of a
        # bus to select alternatives. The objective still uses exact costs.
        cycle = sorted(self.dur[k] for k in self.K)[len(self.K) // 2]
        span = self.T - self.start + 1
        unit = max(self.W, self.R)
        self.factor = 1
        self.options = {}
        active = [[] for _ in self.dest]
        cursor = 0
        for t in grid:
            if now() >= finish:
                return
            while cursor < len(self.dem) and self.dem[cursor][0] <= t:
                active[self.dem[cursor][1]].append(cursor)
                cursor += 1
            for k in self.K:
                if now() >= finish:
                    return
                if not self.possible(t, k):
                    continue
                row = []
                for j, extra in self.links[k]:
                    for i in active[j]:
                        u, _, q = self.dem[i]
                        cost = (t - u) * self.W + extra
                        key = min(cost, ceildiv(cost * q * 16, self.C))
                        if key <= unit * cycle * 3:
                            row.append((key, i, cost))
                if row:
                    self.options[t, k] = row

        # Snap both ends of the repair to train arrivals, including the
        # shared departure in BOTH models. A change of route before a busy
        # train often only pays off if its first departures can also change.
        width = 2 * cycle
        reach = span if len(self.dem) * len(self.trips) * self.density < 3500 else width
        stalled = 0
        for step, (stretch, offset, delay) in enumerate((
                (1.0, 0, 0.5), (1.0, 0.5, 0.65), (1.3, 0, 0.9),
                (1.0, 0.25, 1.3), (1.15, 0.7, 1.6), (1.4, 0, 2.5))):
            before = self.best
            size = min(span, max(1, round(width * stretch)), max(width, 90 * span // len(self.dem)))
            starts = [self.start]
            for at in range(self.start + size - round(offset * size), self.A[-1], size):
                if now() >= finish:
                    return
                i = bisect.bisect_left(self.A, at)
                t = min(self.A[i - 1:i + 1], key=lambda u: abs(u - at))
                if t > starts[-1] and self.A[-1] - t >= size * 0.35:
                    starts.append(t)
            for idx, lo in enumerate(starts):
                if now() + 0.08 >= finish:
                    return
                # Late windows already have many choices for the earlier
                # small batches. Begin with shorter waits there.
                fraction = 1 - 0.45 * (lo - self.start) / span if step == 0 else 1
                limit = max(1, round(cycle * delay * fraction))
                hi = (starts[idx + 1] if idx + 1 < len(starts) else
                      min(self.T, max(self.trips[-1][0], self.A[-1] + limit)))
                self.core(limit * unit, min(finish, now() + 1.5), lo, hi,
                          exchange=reach, seed=42 + step,
                          presolve=False, chain=True)
            stalled = stalled + 1 if before - self.best <= self.C * unit // 200 else 0
            if stalled >= 2:
                break

    def windows(self, finish, unit, step=0, patience=None, chain=False):
        # Overlap successive partitions so that a changed rotation can keep
        # propagating through the timetable. Allocate more time to hard blocks.
        count = len(self.dem)
        span = self.T - self.start + 1
        stalled = 0
        while now() + 0.08 < finish:
            before = self.best
            target = (85, 95, 68, 95, 120, 80)[step % 6]
            # Once the initial overlapping partitions have settled, change
            # both their boundaries and the size of the reduced-cost core.
            if step >= 12:
                target = (135, 60, 100, 150, 75, 65)[step % 6]
            span_goal = max(1, round(span * target / count))
            if self.C > 50 or self.density > 0.45:
                span_goal = min(span_goal, max(1, span * 2 // 5))
            width = max(self.dmin * 2, span_goal)
            width = min(span, width)
            shift = int(width * (0, 0.5, 0.23, 0.73, 0.4, 0.9)[step % 6])
            if step >= 12:
                shift = self.rand.randrange(width)
            starts = list(range(self.start - shift, self.T + 1, width))
            if step % 2:
                starts.reverse()
            if step > 1:
                self.rand.shuffle(starts)
            ratio = (1.0, 1.05, 1.6, 1.0, 0.72, 2.0)[step % 6]
            if step >= 12:
                ratio = (0.72, 2.5, 1.3, 0.9, 1.5, 3.0)[step % 6]
            if self.C > 50:
                ratio *= 4
            seconds = (0.6, 0.75, 1.0, 1.4, 1.6, 1.35)[step % 6]
            if step > 4:
                seconds += 0.7
            for a in starts:
                if now() + 0.05 > finish:
                    return
                lo, hi = max(self.start, a), min(a + width - 1, self.T)
                if hi - lo < width * 0.32:
                    continue
                self.core(
                    unit * ratio,
                    min(finish, now() + seconds),
                    lo,
                    hi,
                    seed=42 + step,
                    presolve=(step % 3 == 1),
                    exchange=self.dmin * 2 if step >= 1 and step % 3 != 2 else 0,
                    chain=chain,
                )
            step += 1
            if (patience and self.best - self.lb <= 0.06 * self.best
                    and before - self.best <= unit):
                break
            stalled = stalled + 1 if self.best == before else 0
            if patience and stalled >= patience:
                break

    def local_dispatch(self):
        # Oversized time grid. Construct a new sparse neighborhood directly
        # from local arrival, departure and vehicle return events.
        self.factor = 1
        epochs = sorted({t for t, _, _ in self.trips} | set(self.A))
        jobs = sorted(self.trips, key=lambda trip: trip[0])
        width = max(1, min(len(epochs), 70 * len(epochs) // len(self.dem)))
        while now() + 0.12 < self.end:
            guard(self.end)
            pivot = self.rand.randrange(len(epochs))
            i = min(pivot, len(epochs) - width)
            lo = epochs[i]
            hi = epochs[i + width] - 1 if i + width < len(epochs) else self.T
            slots = set(epochs[i : i + width])
            local = set()
            for t, k, b in jobs:
                if t > hi:
                    break
                if t >= lo:
                    slots.add(t)
                    local.add(k)
                if lo <= t + self.dur[k] <= hi:
                    slots.add(t + self.dur[k])
            if not local:
                continue
            options = defaultdict(list)
            nvars = 0
            for t, k, row in self.unpack(self.trips):
                if not lo <= t <= hi:
                    continue
                for j0 in row:
                    u, j, _c = self.dem[j0]
                    routes = self.by_stop[j]
                    if len(routes) > 22:
                        routes = routes[:8] + self.rand.sample(routes, 14)
                    for r in routes:
                        for a in slots:
                            if a >= u:
                                d = self.ride[r][self.pos[r][j]] - self.minride[j]
                                options[a, r].append((0, j0, (a - u) * self.W + d * self.R))
                                nvars += 1
                    if nvars > 3000:
                        break
                if nvars > 3000 or now() >= self.end:
                    break
            self.options = {key: sorted(set(row)) for key, row in options.items()}
            self.core(0, min(self.end, now() + 1.3), lo, hi, seed=self.rand.randint(1, 5000))
            jobs = self.trips

    def project_loads(self, finish):
        # Use the small integer projection to find promising dispatches,
        # then restore the original batches. Only the original problem's
        # queue replay and costs can accept a lifted solution.
        m, err = self.quantum
        arrivals = []
        for t in self.A:
            if now() >= finish:
                return
            counts = [0] * self.J
            for i in self.releases[t]:
                _, j, q = self.dem[i]
                counts[j] = (q * m + self.C // 2) // self.C
            arrivals.append({"time": t, "counts": counts})
        p = Problem(dict(routes=self.routes, arrivals=arrivals, capacity=m, fleet_size=self.M,
                         last_departure=self.T, ride_weight=self.R, wait_weight=self.W),
                    None, self.deadline)
        p.end = finish
        if not p.N:
            return
        try:
            for power, ride in ((1, 0.5), (1.5, 0), (0, 0)):
                p.greedy(power, ride, finish)
            if not p.trips:
                p.backward(finish, 1)
                if p.trips:
                    p.advance()
            if p.trips:
                p.improve()
        except Finished:
            pass
        if not p.trips:
            return
        log("projected", m, err, p.best)
        # For a fixed dispatch choose a basic optimal flow. Removing a
        # basic edge separates a tree, so the net amount crossing it is a
        # sum of supplies on one side. Replacing each demand by its rounded
        # projection and C by m changes m*y to C*z within err, including
        # on unused capacity edges. Since err < C, integer z is nonnegative
        # and the same basis is feasible in the projection. On every arc
        # m*y >= (C-err)*z. All passenger costs (including wait) are >= 0.
        self.projected_bound = ceildiv((self.C - err) * p.lb, m)
        self.lb = max(self.lb, self.projected_bound)
        if self.best <= self.lb:
            raise Finished()
        if not err:
            self.publish([(t, k, [q * self.C // m for q in b]) for t, k, b in p.trips])
            if p.best <= p.lb:
                self.lb = max(self.lb, ceildiv(p.best * self.C, m))
                if self.best <= self.lb:
                    raise Finished()
            return
        plan = Counter((t, k) for t, k, _ in p.trips)
        self.refill(plan, self.end)
        # Allocate complete chunks first. Reserve a small tail of trips
        # for any indivisible remainders before optimizing all seats by
        # flow, including exchanges between trains.
        free = [self.start] * self.M
        remaining = [0] * self.J
        h = 0
        for t, k, b in p.trips:
            if now() >= self.end:
                return
            heapq.heapreplace(free, t + self.dur[k])
            while h < len(self.dem) and self.dem[h][0] <= t:
                _, j, c = self.dem[h]
                remaining[j] += c
                h += 1
            left = self.C
            for j, q in zip(self.stops[k], b):
                take = min(left, remaining[j], ceildiv(q*self.C, m))
                remaining[j] -= take
                left -= take
            if left:
                for j in self.stops[k]:
                    take = min(left, remaining[j])
                    remaining[j] -= take
                    left -= take
        for _, j, c in self.dem[h:]:
            remaining[j] += c
        for j in sorted(range(self.J), key=remaining.__getitem__, reverse=True):
            while remaining[j]:
                if now() >= self.end:
                    return
                t = max(self.dem[self.dest[j][-1]][0], free[0])
                if t > self.T:
                    return
                k = min(self.by_stop[j], key=lambda r: (self.dur[r], self.ride[r][self.pos[r][j]]))
                heapq.heapreplace(free, t + self.dur[k])
                remaining[j] = max(0, remaining[j] - self.C)
                plan[t, k] += 1
        self.refill(plan, self.end)

    def improve(self):
        self.seat_bound()
        load_cp()
        size = sum(1 + len(self.links[k]) for k in self.K)
        grid = self.grid(limit=min(50000, 500000 // size))
        if self.spare == 0 and (self.T - self.start) % self.dmin == 0 and grid:
            self.saturated(self.end, True)
        if grid and (len(grid) * size <= 450 or (self.tight and len(grid) * size <= 20000)):
            if self.tight and len(grid) > self.rounds and len(grid) * size > 1000:
                self.tight_repair(grid, now() + 0.25 * (self.end - now()))
            self.aggregate(grid, self.end, True)
            return
        self.dominance()
        budget = self.end - now()
        dense = self.density > 0.45 and self.C > 2
        large_counts = self.C > 50 and self.N > 1000
        many = len(self.dem) > 175
        use_flow = (
            (dense or large_counts or grid is None)
            and self.M <= 200
            and len(self.trips) < 350
            and len(self.A) * self.J < 5000000
            and len(self.trips) * max(map(len, self.links)) < 250000
            and self.N * (self.W * self.T + self.R * max(self.dur)) < 2**58
        )
        rescaled = large_counts and not dense and not many and grid is not None
        if rescaled and len(grid) * sum(len(self.by_stop[j]) for _, j, _ in self.dem) < 250000:
            # On sparse catalogues with large batches the expensive discrete
            # decision is whether to send a bus, not how many seats to sell.
            # Start with a system-wide integer master on promising departures.
            master = False
            projected = (use_flow and self.quantum and self.quantum[0] <= 12 and
                         len(self.A) * self.J <= 200000 and budget > 3)
            if projected:
                self.project_loads(min(self.end, now() + min(3.5, budget * 0.18)))
                self.return_search(grid, min(self.end, now() + min(2.5, budget * 0.11)))
                budget = max(0, self.end - now())
            if (use_flow and budget > 4 and len(grid) * size <= 150000
                    and len(grid) ** 2 * len(self.K) <= 30000000):
                self.price(grid, min(self.end, now() + 0.045 * budget))
                if self.prices and self.candidates(grid, 6 * self.unit) is not None:
                    master = True
                    if projected:
                        self.core(self.unit * 0.4, min(self.end, now() + budget * 0.065),
                                  presolve=False)
                        if self.best - self.projected_bound <= .005 * self.best:
                            # The remaining gap is on the scale of rounding
                            # errors. Reopen a wider set of dispatches and
                            # let even single passengers travel between them.
                            before = self.best
                            sat = self.core(1.8 * self.unit, min(self.end, now()+2.5),
                                            presolve=False, chain=True)
                            mip = self.dispatch_master(grid, .65*self.unit, 7*self.dmin,
                                                       min(self.end, now()+2.5))
                            if sat == cp.OPTIMAL and mip == 0 and self.best == before:
                                # Stagnation on the restricted models only.
                                return
                        else:
                            self.core(self.unit * 1.15, min(self.end, now() + min(2, budget * 0.09)),
                                      chain=True, quantize=True)
                        self.refill(Counter((t, k) for t, k, _ in self.trips), self.end)
                    for radius, share in ((0.05, 0.09), (0.30, 0.12)):
                        guard(self.end)
                        self.dispatch_master(grid, radius * self.unit, 5 * self.dmin,
                                             min(self.end, now() + share * budget))
                    self.refill(Counter((t, k) for t, k, _ in self.trips), self.end)
                    budget = max(0, self.end - now())
            start_cost = self.best
            # Large batches are cheap in min-cost flow. A route change can
            # move a whole chain of later departures outside a CP window.
            if use_flow:
                self.flow_search(min(self.end, now() + (0.08 if projected else 0.17) * budget),
                                 ordered=True)
                self.flow_search(min(self.end, now() + (0.09 if projected else 0.16) * budget))
            self.return_search(grid, min(self.end, now() + 0.33 * budget) if use_flow else self.end)
            if use_flow and now() < self.end:
                # Reopen cheap route-time choices across the whole horizon.
                # This also catches small residual loads that can cross
                # several window boundaries after the rotations settle.
                limit = min(self.end, now() + 0.16 * budget)
                if (limit - now() > 0.4 and len(grid) * size <= 150000
                        and len(grid) ** 2 * len(self.K) <= 30000000):
                    if not master:
                        self.price(grid, min(limit, now() + 0.035 * budget))
                    if self.prices and self.candidates(grid, 2 * self.unit) is not None:
                        for ratio, seconds in ((0.4, 1.6), (1.2, 3.6), (1.8, 4.0)):
                            if now() + 0.1 >= limit:
                                break
                            self.core(ratio * self.unit, min(limit, now() + seconds),
                                      presolve=False)
                        if master and self.end - now() > 1.0:
                            self.dispatch_master(grid, 0.65 * self.unit, 7 * self.dmin,
                                                 min(self.end, now() + 0.09 * budget))
                            self.refill(Counter((t, k) for t, k, _ in self.trips), self.end)
                            # The priority-list search restarts with the same
                            # seed. If all repairs left the schedule unchanged,
                            # it would exactly repeat its previous moves.
                            if self.best == start_cost:
                                return
                self.flow_search(min(self.end, now() + 0.12 * budget), ordered=True)
                self.flow_search(self.end)
            return
        if use_flow:
            self.flow_search(min(self.end, now() + budget * (0.18 if dense else 0.39)), ordered=dense)
        guard(self.end)
        if not grid:
            if use_flow:
                self.flow_search(self.end)
            else:
                self.local_dispatch()
            return
        # Continuous master and integer restricted models share the same
        # route-time arcs. Expand the reduced-cost radius between solves.
        if (
            len(self.dem) < 10000
            and len(grid) * size <= 180000
            and len(grid) * len(grid) * len(self.K) <= 30000000
        ):
            self.price(grid, min(self.end, now() + min(5.0, 0.21 * budget)))
        guard(self.end)
        unit = self.unit
        max_rc = min(max(self.best - self.base, unit), unit * (10 if many else 36))
        if self.candidates(grid, max_rc) is None:
            if use_flow:
                self.flow_search(self.end)
            else:
                self.local_dispatch()
            return
        patterns = False
        if use_flow and dense and self.prices and len(self.trips) <= 100:
            self.flow_search(min(self.end, now() + budget * .16), pairs=True)
        if self.C <= 12 and not dense and self.prices is not None:
            patterns = self.pattern_search(
                grid, min(self.end, now() + (0.68 if many else 0.64) * budget), unit, max_rc, many
            )
        guard(self.end)
        if many:
            if patterns:
                if self.repriced:
                    self.congested_windows(grid, min(self.end, now() + 0.22 * budget))
                self.windows(self.end, unit, step=3, patience=3, chain=True)
            else:
                self.windows(self.end, unit)
            return
        if use_flow:
            if dense:
                before = self.best
                narrow = self.core(0.55 * unit, min(self.end, now() + min(3.0, 0.1 * budget)),
                                   presolve=False, chain=True)
                wide = self.core(1.55 * unit, min(self.end, now() + min(5.0, 0.12 * budget)),
                                 presolve=False, chain=True)
                # Only the two neighborhoods have been proved optimal.
                # Use stagnation here as a heuristic time-saving criterion.
                if (self.best == before and narrow == wide == cp.OPTIMAL
                        and self.best - self.lb <= 0.08 * self.best):
                    return
            else:
                self.windows(min(self.end, now() + 0.18 * budget), unit)
            guard(self.end)
            self.flow_search(min(self.end, now() + 0.27 * budget))
            guard(self.end)
            if dense:
                self.core(3 * unit, min(self.end, now() + 0.12 * budget), presolve=False)
            else:
                self.windows(min(self.end, now() + 0.13 * budget), unit, step=3)
            guard(self.end)
            self.flow_search(self.end)
            return
        # A lower bound rounded up to an integer gives a safe cutoff for
        # improving schedules. A trip costing more in reduced cost on its own
        # cannot be part of such a schedule.
        for ratio, seconds in ((1.6, 2.5), (3, 4.0), (6, 6.0), (12, 8.0), (22, 9.0)):
            guard(self.end)
            gap = self.best - self.dual_lb
            if gap <= max_rc and (
                gap <= ratio * unit
                or (
                    ratio >= 3
                    and sum(
                        rc <= gap * self.factor for row in self.options.values() for rc, _, _ in row
                    )
                    < 3000
                )
            ):
                break
            self.core(min(max_rc, ratio * unit), min(self.end, now() + seconds), presolve=False)
        while now() + 0.08 < self.end:
            gap = self.best - self.dual_lb
            radius = min(max_rc, gap)
            exact = radius >= gap
            if (
                not exact
                and len(grid) * size < 7000
                and not dense
                and self.candidates(grid, gap) is not None
            ):
                radius = gap
                exact = True
            before = now()
            status = self.core(
                radius,
                min(self.end, now() + 14.0),
                exact=exact,
                presolve=False,
                seed=self.rand.randrange(100000),
            )
            if status == cp.OPTIMAL or now() - before < 0.1:
                break
            if now() + 0.3 < self.end:
                self.windows(min(self.end, now() + 4.0), unit, step=2)


def load_cp():
    global cp
    from ortools.sat.python import cp_model as cp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-limit", type=float, required=True)
    args = parser.parse_args()
    deadline = t0 + args.time_limit - max(3.5, 0.08 * args.time_limit)
    with open(args.instance) as f:
        data = json.load(f)
    p = Problem(data, args.output, deadline)
    p.seed()
    if not p.trips:
        return
    guard(p.end)
    try:
        p.improve()
    except Finished:
        pass
    except (ArithmeticError, MemoryError, RuntimeError, ValueError) as exc:
        log(type(exc), repr(exc))


if __name__ == "__main__":
    try:
        main()
    except Finished:
        pass
