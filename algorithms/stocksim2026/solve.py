import time

t0 = time.monotonic()

import argparse
import itertools
import json
import math
import os
import random
import statistics
import threading
from types import SimpleNamespace

# The chronological construction and subtree changes supply both the
# initial plan and opportunity prices. The inventory network consumes
# those prices when screening a large LP. Fractional network solutions
# return to the same history cache for rounding and joint order repairs.
# Use one-based heap indices throughout, reserving row zero for no order.
now = time.monotonic
INF = float("inf")
deadline = INF

# Only the worker loads native solvers. Larger temporary networks may be
# built for pricing but must be screened before entering HiGHS.
LP_COLS = 52000
LP_ROWS = 60000
MAX_NNZ = 530000
MIP_COLS = 18500
MIP_INTS = 5800


class EndSearch(Exception):
    pass


def check_time(reserve=0.28):
    if now() + reserve >= deadline:
        raise EndSearch


def watchdog():
    time.sleep(max(0.0, deadline + 0.5 - now()))
    os._exit(0)


def replay(data, reg, exp):
    """Independent chronological replay. Heap indices are one-based internally."""
    items = data["items"]
    ns = len(data["suppliers"])
    T = data["days"]
    end = 1 << T
    score = 0
    stack = [(1, [p["initial"][:] for p in items], 0)]
    while stack:
        b, stock, used = stack.pop()
        if not (b & 127):
            check_time(0.22)
        t = b.bit_length() - 1
        r, e = reg[b], exp[b]
        fee = vol = rv = ev = 0
        counts = [0] * ns
        if any(e):
            fee = data["express_fee"]
            used += 1
            if used > data["express_days"]:
                return None
        for j, p in enumerate(items):
            q, f = r[j], e[j]
            if q < 0 or f < 0 or (q and (q < p["minimum"] or t + p["lead"] >= T)):
                return None
            counts[p["supplier"]] += q
            fee += q * p["regular"] + f * p["express"]
            pv = p["pack"] * p["volume"]
            rv += pv * q
            ev += pv * f
            a = b >> p["lead"]
            stock[j][-1] += p["pack"] * (f + (reg[a][j] if a else 0))
            vol += sum(stock[j]) * p["volume"]
        if (
            rv > data["regular_capacity"][t]
            or ev > data["express_capacity"][t]
            or vol > data["cold_capacity"]
        ):
            return None
        for s, n in enumerate(counts):
            if n:
                supp = data["suppliers"][s]
                fee += supp["fee"] - (n * supp["rebate"] if n >= supp["threshold"] else 0)
        score += fee * (end >> t)
        for c in (2 * b, 2 * b + 1):
            cost = 0
            next_stock = []
            for j, d in enumerate(data["demand"][c - 2]):
                p = items[j]
                v = stock[j].copy()
                for l, u in enumerate(v):
                    if d <= u:
                        v[l] -= d
                        d = 0
                        break
                    v[l] = 0
                    d -= u
                rest = sum(v) - v[0]
                cost += d * p["lost"] + v[0] * p["expire"] + rest * p["hold"]
                if c >= end:
                    cost += rest * p["expire"]
                else:
                    next_stock.append(v[1:] + [0])
            score += cost * (end >> (t + 1))
            if c < end:
                stack.append((c, next_stock, used))
    return score


class Problem:
    def __init__(self, data, output):
        self.data = data
        self.output = output
        self.T = T = data["days"]
        self.N = n = len(data["items"])
        self.end = end = 1 << T
        self.B = end - 1
        self.ef = data["express_fee"]
        self.quota = min(T, data["express_days"])
        self.rc = data["regular_capacity"]
        self.ec = data["express_capacity"]
        self.items = [SimpleNamespace(**p) for p in data["items"]]
        self.sups = [SimpleNamespace(**s) for s in data["suppliers"]]
        self.groups = [[] for _ in self.sups]
        for j, p in enumerate(self.items):
            p.h = len(p.initial)
            p.pv = p.pack * p.volume
            p.minimum = max(1, p.minimum)
            self.groups[p.supplier].append(j)
        self.groups = [tuple(g) for g in self.groups if g]
        self.best = INF
        self.relaxation = None
        self.shadow = {}
        self.centers = {}
        self.day = [b.bit_length() - 1 for b in range(end)]
        self.w = [0] + [1 << (T - self.day[b]) for b in range(1, end)]
        self.empty = [[0] * n] * end
        self.room = [data["cold_capacity"]] * end
        self.dem = [None, None] + data["demand"].copy()
        # Initial lots are older than all orders. Their sales and expiry
        # therefore do not depend on the replenishment policy.
        # Value all demand as lost, then credit only initial-stock sales.
        # Once those lots run out a whole subtree can be skipped.
        prices = [p.lost for p in self.items]
        dot = getattr(math, "sumprod", None)
        if dot is None:
            from operator import mul
            def dot(row, costs):
                return sum(map(mul, row, costs))
        total = sum((self.w[c >> 1] // 2) * dot(self.dem[c], prices)
                    for c in range(2, 2 * end))
        if not T:
            total = sum(sum(p.initial) * p.expire for p in self.items)
        for j, p in enumerate(self.items):
            if not any(p.initial) or not T:
                continue
            stack = [(1, p.initial)]
            while stack:
                b, lots = stack.pop()
                self.room[b] -= sum(lots) * p.volume
                for c in (2 * b, 2 * b + 1):
                    d = self.dem[c][j]
                    cost = 0
                    left = []
                    if lots:
                        cost += max(lots[0] - d, 0) * p.expire
                        d = max(d - lots[0], 0)
                        for u in lots[1:]:
                            left.append(max(u - d, 0))
                            d = max(d - u, 0)
                        if d != self.dem[c][j]:
                            cost -= (self.dem[c][j] - d) * p.lost
                            if self.dem[c] is data["demand"][c - 2]:
                                self.dem[c] = self.dem[c].copy()
                            self.dem[c][j] = d
                        cost += sum(left) * (p.hold + (p.expire if c >= end else 0))
                    total += cost * (self.w[b] // 2)
                    if c < end and any(left):
                        stack.append((c, left))
        self.base = total
        self.save(self.empty, self.empty, total)

    def save(self, reg, exp, cost=None):
        if cost is None:
            check_time(0.22)
            cost = replay(self.data, reg, exp)
        if cost is None or cost >= self.best:
            return False
        if self.output:
            if self.best != INF:
                check_time(0.18 + 1.2e-6 * self.B * self.N)
            tmp = self.output + ".tmp"
            with open(tmp, "w") as f:
                if reg is self.empty and exp is self.empty:
                    # A shared zero row avoids converting millions of
                    # identical values before the first checkpoint.
                    row = json.dumps(reg[0], allow_nan=False, separators=(",", ":"))
                    zeros = "[" + ",".join([row] * self.B) + "]"
                    f.write('{"regular":' + zeros + ',"express":' + zeros)
                    f.write(',"objective_value":' + str(cost) + '}')
                else:
                    # The C encoder is substantially faster on large trees.
                    f.write(json.dumps(
                        {"regular": reg[1:], "express": exp[1:], "objective_value": cost},
                        allow_nan=False,
                        separators=(",", ":"),
                    ))
            os.replace(tmp, self.output)
            if self.best == INF:
                threading.Thread(target=watchdog, daemon=True).start()
        self.best = cost
        # Search histories copy the immutable zero rows before editing
        # them. Keep their shared representation for worker startup.
        self.reg = self.empty if reg is self.empty else [a[:] for a in reg]
        self.exp = self.empty if exp is self.empty else [a[:] for a in exp]
        return True

    def near_bound(self):
        """Use a shorter stall limit below half a typical pack per path."""
        if self.relaxation is None:
            return False
        gap = self.best - self.relaxation
        pack = statistics.median(p.regular for p in self.items)
        return 0 <= gap <= min(0.002 * abs(self.best), 0.5 * self.end * pack)

    def gains(self, b, j, regular):
        """Gross standalone savings by order size, less variable purchase cost."""
        p = self.items[j]
        day = self.day[b]
        lead = p.lead if regular else 0
        at = day + lead
        if at >= self.T or (not regular and self.quota == 0):
            return {0: 0}
        cap = self.rc[day] if regular else self.ec[day]
        lo = p.minimum if regular else 1
        first, stop = b << lead, (b + 1) << lead
        hi = min(cap, min(self.room[first:stop])) // p.pv if p.pv else None
        if hi is not None and hi < lo:
            return {0: 0}
        cost = p.regular if regular else p.express
        s = self.sups[p.supplier]
        rebate = s.rebate if regular else 0
        # For each path, the k-th unit sells if cumulative demand before
        # expiry reaches k. Holding is charged at every preceding night.
        span = min(self.T - at, p.h)
        levels = [0] * (stop - first)
        keep = []
        for k in range(span):
            if k > 6:
                check_time()
            first *= 2
            levels = [v + self.dem[first + i][j] for i, v in enumerate(x for u in levels for x in (u, u))]
            if k + 1 < p.h:
                keep.append(levels)
        if hi is None or (cost >= rebate and min(p.lost, p.hold, p.expire) >= 0):
            useful = max(lo, (max(levels) + p.pack - 1) // p.pack, s.threshold if regular and rebate else 0)
            hi = useful if hi is None else min(hi, useful)
        if self.bounds is not None:
            self.bounds[b, j, regular] = hi
        w = self.w[b]
        res = {0: 0}
        if hi - lo > 256:
            self.complete = False
            # Include breakpoints of the expected sales and holding terms.
            points = [s.threshold, sum(levels) // (len(levels) * p.pack), max(levels) // p.pack]
            for lv in keep + [levels]:
                values = sorted(lv)
                points.extend(d // p.pack for d in values[:: max(1, len(lv) // 12)])
            center = self.centers.get((b, j, regular))
            if center is not None:
                points += [center, center - 3, center + 3]
                for k in (10, 30, 100, 300):
                    step = max(1, center // k)
                    points += [center - step, center + step]
            quantities = grid(lo, hi, points)
        else:
            quantities = range(lo, hi + 1)
        # Cumulative demand profiles can be very long near the root.
        # Prefix sums avoid a scan of every path per trial quantity.
        profiles = None
        if len(levels) * len(quantities) >= 2048:
            profiles = sales_profiles(w, levels, keep)
        best = -INF
        for q in quantities:
            check_time()
            units = q * p.pack
            if profiles:
                sold, held = profiles(units)
            else:
                sold = sum(min(units, d) for d in levels) * (w // len(levels))
                held = sum(sum(max(0, units - d) for d in lv) * (w // len(lv)) for lv in keep)
            net = sold * (p.lost + p.expire) - p.hold * held - w * (p.expire * units + cost * q)
            val = net + w * rebate * q
            # An earlier/smaller order might lose a supplier discount. Only
            # compare directly when the smaller one already earns it.
            if regular and rebate and q <= max(lo, s.threshold):
                if net + w * rebate * (q + max(0, s.threshold - 1)) > 0:
                    res[q] = net
                if q >= s.threshold:
                    best = val
            elif val > best and (
                val > 0 or (regular and rebate and val + w * rebate * max(0, s.threshold - 1) > 0)
            ):
                res[q] = net
                best = val
        return res


def sales_profiles(w, last, nights):
    from bisect import bisect_left

    def make(lv):
        check_time()
        xs = sorted(lv)
        prefix = list(itertools.accumulate(xs, initial=0))
        factor = w // len(xs)

        def leftover(units):
            k = bisect_left(xs, units)
            return factor * (k * units - prefix[k])

        return leftover

    end = make(last)
    hold = [make(lv) for lv in nights]
    return lambda u: (w * u - end(u), sum(f(u) for f in hold))


def grid(lo, hi, points):
    g = {lo, hi}
    x = lo
    while x < hi:
        g.add(x)
        x += max(1, x // 5)
    for point in points:
        g.update(q for q in range(point - 2, point + 3) if lo <= q <= hi)
    return sorted(g)


def discount(s, count):
    if not count:
        return 0
    return (s.rebate * count if count >= s.threshold else 0) - s.fee


def prepare(a):
    a.complete = True
    prep_stop = now() + max(0.6, 0.22*(deadline-now()))
    a.bounds = {} if a.B * a.N <= 20000 else None
    # Hash-cons demand subtrees. Sibling outcomes with identical incoming
    # demand and identical future trees have interchangeable continuations.
    sig = [0] * (a.end * 2)
    known = {}
    for c in range(2 * a.end - 1, 1, -1):
        if not (c & 255):
            check_time()
        key = (tuple(a.data["demand"][c - 2]), tuple(sig[c * 2 : c * 2 + 2]))
        sig[c] = known.setdefault(key, len(known) + 1)
    a.rep = [0, 1] + [0] * (a.end - 2)
    for b in range(2, a.end):
        a.rep[b] = a.rep[b // 2] * 2 + int(b % 2 and sig[b] != sig[b - 1])
    del known, sig
    a.R = [None] * a.end
    a.E = [None] * a.end
    a.menus = [[] for _ in range(a.end)]
    storage = 0
    for b in range(1, a.end):
        check_time()
        if now() >= prep_stop:
            raise TooBig
        if a.rep[b] != b:
            u = a.rep[b]
            a.R[b], a.E[b], a.menus[b] = a.R[u], a.E[u], a.menus[u]
            continue
        w = a.w[b]
        rc = a.rc[a.day[b]]
        a.R[b] = R = [a.gains(b, j, True) for j in range(a.N)]
        a.E[b] = [a.gains(b, j, False) for j in range(a.N)]
        storage += sum(map(len, R)) + sum(map(len, a.E[b]))
        for g in a.groups:
            if not any(len(R[j]) > 1 for j in g):
                continue
            s = a.sups[a.items[g[0]].supplier]
            # Group menu, pruned by componentwise dominance. In any other
            # context increasing one order sells at most as many extra units
            # and holds them for at least as long as in the empty system.
            if math.prod(len(R[j]) for j in g) > 3000:
                # Keep the decisions separate for many-product suppliers.
                for j in g:
                    if len(R[j]) > 1:
                        a.menus[b].append(
                            (
                                (j,),
                                [(v + w * q * s.rebate, q * a.items[j].pv, (q,)) for q, v in R[j].items()],
                                True,
                            )
                        )
                continue
            # Prefix maxima on the product of the pack-count lists give
            # all componentwise dominance tests in one pass.
            opts = []
            prefix = {}
            prev = [dict(zip(list(R[j])[1:], R[j])) for j in g]
            for num, qs in enumerate(itertools.product(*(R[j] for j in g))):
                if num & 63 == 0:
                    check_time()
                vol = sum(q * a.items[j].pv for q, j in zip(qs, g))
                if vol > rc:
                    continue
                v = sum(R[j][q] for j, q in zip(g, qs)) + w * discount(s, sum(qs))
                best = max(
                    (prefix[qs[:k] + (prev[k][q],) + qs[k + 1 :]] for k, q in enumerate(qs) if q),
                    default=-INF,
                )
                prefix[qs] = max(v, best)
                if v > best:
                    opts.append((v, vol, qs))
            for i, j in enumerate(g):
                keep = {x[i] for _, _, x in opts}
                R[j] = {q: v for q, v in R[j].items() if q in keep}
            if len(opts) > 1:
                a.menus[b].append((g, opts, False))
                storage += len(opts) * (3 + len(g))
        # Keep room for the perishable states, trajectory deltas, and
        # the solver. A wide grid can dwarf the input itself.
        if storage > 5500000:
            raise TooBig


def after(state, fresh, d, h):
    """State contains (life,units) pairs in increasing order of life."""
    left = []
    expired = held = 0
    for k, x in state:
        if x > d:
            if k == 1:
                expired += x - d
            else:
                left.append((k - 1, x - d))
                held += x - d
            d = 0
        else:
            d -= x
    if fresh > d:
        if h == 1:
            expired += fresh - d
        else:
            left.append((h - 1, fresh - d))
            held += fresh - d
        d = 0
    else:
        d -= fresh
    return tuple(left), held, expired, d


def price_filter(menus, cap, prices=None, key=None):
    """Tighten a wide multi-choice knapsack before the integer DP.

    Use the break slope of the upper hulls to price volume. Any feasible
    packing gives a lower bound. An option whose loss at this price
    exceeds the entire gap cannot be needed, even with integer packs.
    """
    slopes = []
    for j, opts in enumerate(menus):
        check_time()
        hull = []
        for _, v, w in opts:
            while len(hull) > 1:
                x, y = hull[-2]
                z, t = hull[-1]
                if (z - x) * (w - t) > (v - z) * (t - y):
                    break
                hull.pop()
            hull.append((v, w))
        for (v, w), (x, y) in zip(hull, hull[1:]):
            slopes.append(((v - x) / (y - w), j, x, y, x - v, y - w))
    slopes.sort()
    room = cap
    chosen = [(0, 0)] * len(menus)
    for _, j, v, w, num, den in slopes:
        if den > room:
            break
        chosen[j] = v, w
        room -= den
    else:
        return menus
    if prices is not None:
        prices[key] = num / den
    # Use the remaining space for the best single feasible upgrade.
    upgrade = 0
    terms = []
    bound = cap * num
    for (v, w), opts in zip(chosen, menus):
        best = 0
        for _, x, y in opts:
            best = max(best, x * den - num * y)
            if y <= w + room:
                upgrade = max(upgrade, x - v)
        terms.append(best)
        bound += best - den * v
    gap = bound - upgrade * den
    return [[q for q in opts if best - q[1] * den + num * q[2] <= gap]
            for best, opts in zip(terms, menus)]


def knapsack(lists, cap, prices=None, key=None):
    """Multiple-choice knapsack using an undominated frontier."""
    menus = []
    for opts in lists:
        check_time()
        choices = []
        best = -INF
        for i in sorted(range(len(opts)), key=lambda i: (opts[i][1], -opts[i][0])):
            v, vol = opts[i][:2]
            if vol <= cap and v > best:
                best = v
                choices.append((i, v, vol))
        menus.append(choices)
    if prices is not None:
        prices[key] = 0.
    if sum(m[-1][2] for m in menus) <= cap:
        return [m[-1][0] for m in menus]
    if prices is not None or ((cap >= 4096 or len(menus) >= 36)
                              and cap * sum(map(len, menus)) >= 12000):
        menus = price_filter(menus, cap, prices, key)
    answer = [m[0][0] for m in menus]
    active = [j for j, m in enumerate(menus) if len(m) > 1]
    cap -= sum(m[0][2] for m in menus)
    dp = {0: (0, ())}
    for j in active:
        choices = menus[j]
        layer = {}
        for i, v, vol in choices:
            check_time()
            vol -= choices[0][2]
            for k, (profit, qs) in dp.items():
                y = k + vol
                if y <= cap and (y not in layer or profit + v > layer[y][0]):
                    layer[y] = profit + v, qs + (i,)
            # With incommensurate pack sizes there may be almost no
            # collisions in the volume keys. Bound storage even before
            # completing this layer of the heuristic knapsack.
            if len(layer) > min(100000, 10000000//(len(active)+1) + 4000):
                frontier = []
                best = -INF
                for k in sorted(layer):
                    if layer[k][0] > best:
                        frontier.append((k, layer[k]))
                        best = layer[k][0]
                layer = dict(frontier[::max(1, (len(frontier)+3999)//4000)] + [frontier[-1]])
        dp = {}
        best = -INF
        for k in sorted(layer):
            if layer[k][0] > best:
                dp[k] = layer[k]
                best = layer[k][0]
        if len(dp) > 2000:
            pairs = list(dp.items())
            dp = dict(pairs[:: (len(pairs) + 1999) // 2000] + [pairs[-1]])
    for j, k in zip(active, max(dp.values())[1]):
        answer[j] = k
    return answer


class Search:
    """Exact marginal replays for changes to one order occasion."""

    def __init__(self, a, reg=None, exp=None):
        self.a = a
        self.r = [r[:] for r in (reg or a.reg)]
        self.e = [e[:] for e in (exp or a.exp)]
        self.stock = [[()] * a.N for _ in range(a.end)]
        self.room = a.room[:]
        if reg is not a.empty or exp is not a.empty:
            self.rebuild()

    def rebuild(self):
        a = self.a
        self.stock[1] = [()] * a.N
        for b in range(1, a.end):
            check_time()
            self.room[b] = a.room[b]
            for j, p in enumerate(a.items):
                s = self.stock[b][j]
                x = (self.e[b][j] + self.r[b >> p.lead][j]) * p.pack
                self.room[b] -= (x + sum(v for k, v in s)) * p.volume
                if b * 2 < a.end:
                    for c in (2 * b, 2 * b + 1):
                        self.stock[c][j] = after(s, x, a.dem[c][j], p.h)[0]

    def effect(self, j, b, reg, q, update=False, footprint=False):
        # Recompute only the affected subtree. End a branch as soon as
        # the two histories agree again, including all unexpired lots.
        a = self.a
        p = a.items[j]
        m = p.lead if reg else 0
        delta = q - (self.r if reg else self.e)[b][j]
        change = (p.regular if reg else p.express) * delta * a.w[b]
        space = {}
        for root in range(b << m, (b + 1) << m):
            if not (root & 255):
                check_time()
            stack = [(root, self.stock[root][j])]
            while stack:
                v, s = stack.pop()
                if not (v & 255):
                    check_time()
                old = self.stock[v][j]
                if update:
                    self.stock[v][j] = s
                before = (self.e[v][j] + self.r[v >> p.lead][j]) * p.pack
                x = before + (p.pack * delta if v == root else 0)
                diff = p.volume * (x - before + sum(u for _, u in s) - sum(u for _, u in old))
                if diff or (footprint and (x != before or s != old)):
                    space[v] = diff
                    if update:
                        self.room[v] -= diff
                w = a.w[v] // 2
                for c in (v * 2, v * 2 + 1):
                    d = a.dem[c][j]
                    u, h, z, l = after(s, x, d, p.h)
                    _, hh, zz, ll = after(old, before, d, p.h)
                    change += w * (
                        (l - ll) * p.lost
                        + (z - zz) * p.expire
                        + (h - hh) * (p.hold + (p.expire if c >= a.end else 0))
                    )
                    if c < a.end and u != self.stock[c][j]:
                        stack.append((c, u))
        return -change, space

    def synchronize(self, nodes, old):
        """Update cached lots after a multi-order repair and check its delta
        against the independently replayed objective before reusing them.
        """
        a = self.a
        gain = 0
        for b in sorted(nodes):
            check_time()
            price = (int(any(self.e[b])) - int(any(a.exp[b]))) * a.ef
            if self.r[b] != a.reg[b]:
                for g in a.groups:
                    s = a.sups[a.items[g[0]].supplier]
                    price += discount(s, sum(a.reg[b][j] for j in g))
                    price -= discount(s, sum(self.r[b][j] for j in g))
            gain += a.w[b] * price
            for reg, source, target in ((True, self.r, a.reg), (False, self.e, a.exp)):
                for j, q in enumerate(target[b]):
                    if source[b][j] != q:
                        gain += self.effect(j, b, reg, q, True)[0]
                        source[b][j] = q
        if old - gain != a.best:
            self.r, self.e = [r[:] for r in a.reg], [r[:] for r in a.exp]
            self.rebuild()

    def optimize(self, b, reg, apply=True):
        a = self.a
        x = (self.r if reg else self.e)[b]
        w = a.w[b]
        cap = (a.rc if reg else a.ec)[a.day[b]]
        grps = (
            a.menus[b]
            if reg
            else [
                ((j,), [(v, a.items[j].pv * q, (q,)) for q, v in opts.items()], False)
                for j, opts in enumerate(a.E[b])
                if len(opts) > 1
            ]
        )
        if not grps:
            return 0, x[:]
        if not reg:
            # Every express pack occupies space on this same morning.
            cap = min(cap, self.room[b] + sum(p.pv*q for q, p in zip(x, a.items)))
        gain = {}
        lists = []
        old_value = 0
        for g, opts, split in grps:
            check_time()
            s = a.sups[a.items[g[0]].supplier]
            curr = tuple(x[j] for j in g)
            for j in g:
                gain[j] = {x[j]: (0, {})}
                for q in (a.R if reg else a.E)[b][j]:
                    if q != x[j]:
                        gain[j][q] = self.effect(j, b, reg, q)
            offset = sum(gain[j][0][0] for j in g)
            vals = []
            for i, (_, vol, qs) in enumerate(opts):
                if not (i & 127):
                    check_time()
                value = -offset
                room = {}
                for j, q in zip(g, qs):
                    dv, use = gain[j][q]
                    value += dv
                    for v, delta in use.items():
                        room[v] = room.get(v, 0) + delta
                if reg:
                    value += w * (s.rebate * sum(qs) if split else discount(s, sum(qs)))
                if qs == curr:
                    old_value += value
                vals.append((value, vol, qs, room))
            lists.append(vals)
        # In wide trees we will need a price for scarce order capacity
        # before an extensive-form LP can fit. Reuse the break slopes
        # from these conditional, replay-based knapsacks.
        price = a.shadow if a.B*a.N > 3200 else None
        picks = list(knapsack(lists, cap, price, (b, reg)))
        # Repair local storage conflicts. Decreasing a component cannot
        # increase stock anywhere, so the all-zero choice always suffices.
        used = {}
        for opts, i in zip(lists, picks):
            for v, d in opts[i][3].items():
                used[v] = used.get(v, 0) + d
        while True:
            check_time()
            bad = {v: k - self.room[v] for v, k in used.items() if k > self.room[v]}
            if not bad:
                break
            best = None
            for m, (opts, i) in enumerate(zip(lists, picks)):
                if not (m & 31):
                    check_time()
                if not i:
                    continue
                val, _, qs, room = opts[i]
                for h, (y, _, sub, occ) in enumerate(opts):
                    if h == i or any(z > u for z, u in zip(sub, qs)):
                        continue
                    freed = sum(min(err, room.get(v, 0) - occ.get(v, 0)) for v, err in bad.items())
                    if freed > 0:
                        choice = ((val - y) / freed, val - y, m, h)
                        if best is None or choice < best:
                            best = choice
            if not best:
                return 0, x[:]
            _, _, m, h = best
            for v, d in lists[m][picks[m]][3].items():
                used[v] -= d
            for v, d in lists[m][h][3].items():
                used[v] = used.get(v, 0) + d
            picks[m] = h
        new = x[:]
        value = 0
        for (g, _, _), opts, i in zip(grps, lists, picks):
            value += opts[i][0]
            for j, q in zip(g, opts[i][2]):
                new[j] = q
        net = value - old_value
        if reg and any(split for _, _, split in grps):
            # Knapsack prices for a supplier too large to enumerate
            # assume a full rebate. Restore the exact fee and discount
            # before accepting the move.
            split_ids = {a.items[g[0]].supplier for g, _, split in grps if split}
            for group in a.groups:
                sid = a.items[group[0]].supplier
                if sid in split_ids:
                    s = a.sups[sid]
                    r = sum(new[j] for j in group)
                    q = sum(x[j] for j in group)
                    net += w * (discount(s, r) - discount(s, q) - s.rebate * (r - q))
        if not reg:
            net -= w * a.ef * (int(any(new)) - int(any(x)))
            if any(new) and value <= w * a.ef:
                new = [0] * a.N
                net = w * a.ef * int(any(x)) - old_value
        if net > 0 and apply:
            for j, q in enumerate(new):
                if q != x[j]:
                    self.effect(j, b, reg, q, True)
                    x[j] = q
        return net, new

    def express_plan(self, alternatives=False):
        a = self.a
        if a.quota == 0:
            return
        # Optimize the timing with a tree DP. Benefits are measured with
        # existing regular deliveries and no other express orders.
        self.e = [r[:] for r in a.empty]
        self.rebuild()
        dp = [[0] * (a.quota + 1) for _ in range(2 * a.end)]
        take = [[False] * (a.quota + 1) for _ in range(a.end)]
        gains = [0] * a.end
        for b in range(a.B, 0, -1):
            check_time()
            gain, _ = self.optimize(b, False, False)
            gains[b] = gain
            for q in range(1, a.quota + 1):
                skip = dp[2 * b][q] + dp[2 * b + 1][q]
                yes = dp[2 * b][q - 1] + dp[2 * b + 1][q - 1] + gain
                dp[b][q] = max(skip, yes)
                take[b][q] = yes > skip
        if alternatives:
            # Keep openings whose own gain is competitive with the loss
            # from spending a quota unit here. The prefix calculation
            # lets a new opening displace any ancestor, not just its parent.
            mask = {a.rep[b] for b in range(1, a.end) if any(a.exp[b])}
            prefix = {1: {a.quota: 0}}
            for b in range(1, a.end):
                check_time()
                l, r = 2*b, 2*b+1
                children = {}
                for k, prev in prefix.pop(b).items():
                    total = prev + dp[b][k]
                    skip = total - dp[l][k] - dp[r][k]
                    use = total - gains[b] - dp[l][k-1] - dp[r][k-1]
                    if gains[b] > 0 and 2 * use <= gains[b]:
                        mask.add(a.rep[b])
                    children[k] = min(skip, children.get(k, INF))
                    if k > 1:
                        children[k-1] = min(use, children.get(k-1, INF))
                if l < a.end:
                    prefix[l] = prefix[r] = children
            return mask
        left = [a.quota] * (a.end * 2)
        for b in range(1, a.end):
            u = left[b]
            if take[b][u]:
                self.optimize(b, False)
                u -= int(any(self.e[b]))
            left[2 * b] = left[2 * b + 1] = u

    def sweep(self, rev=False, use=True, exp_first=False):
        a = self.a
        seq = range(a.B, 0, -1) if rev else range(1, a.end)
        changed = False
        stamp = now()
        for b in seq:
            if now() - stamp > 3.0 and changed:
                a.save(self.r, self.e)
                stamp = now()
            for reg in (False, True) if exp_first else (True, False):
                if (reg and a.menus[b]) or (not reg and use and any(self.e[b])):
                    val, _ = self.optimize(b, reg)
                    changed |= val > 0
        a.save(self.r, self.e)
        return changed

    def relocate(self, rank, stop):
        """Destroy one antichain of express decisions and insert another.

        A change at b only affects the descendants of b. In particular,
        gains on an antichain add exactly, even if a fixed regular delivery
        follows one of the insertions. Other express occasions stay fixed.
        """
        a = self.a
        used = [0]*a.end
        removed = {}
        loss = 0
        for b in range(1,a.end):
            check_time()
            if now() >= stop:
                return False
            used[b] = used[b//2] + int(any(self.e[b]))
            if used[b] != rank or not any(self.e[b]):
                continue
            row = self.e[b][:]
            value = -a.w[b]*a.ef
            for j,q in enumerate(row):
                if q:
                    value -= self.effect(j,b,False,0,True)[0]
                    self.e[b][j] = 0
            removed[b] = (value,row)
            loss += value
        # Compute the largest number of *other* activations along any
        # root-leaf path passing through each prospective insertion.
        for b in range(1,a.end):
            used[b] = used[b//2] + int(any(self.e[b]))
        dp = [0]*(2*a.end)
        take = {}
        for b in range(a.B,0,-1):
            check_time()
            if now() >= stop:
                return False
            l = 2*b
            if l < a.end:
                used[b] = max(used[l],used[l+1])
            dp[b] = dp[l]+dp[l+1]
            if used[b] >= a.quota or any(self.e[b]):
                continue
            gain,row = self.optimize(b,False,False)
            if b in removed and removed[b][0] > gain:
                gain,row = removed[b]
            if gain > dp[b]:
                dp[b] = gain
                take[b] = row
        if dp[1] < loss:
            return False
        stack = [1]
        while stack:
            check_time()
            b = stack.pop()
            if b in take:
                for j,q in enumerate(take[b]):
                    if q:
                        self.effect(j,b,False,q,True)
                        self.e[b][j] = q
            elif 2*b < a.end:
                stack.extend((2*b,2*b+1))
        before = a.best
        actual = replay(a.data,self.r,self.e)
        if actual != before + loss - dp[1]:
            return False
        a.save(self.r,self.e,actual)
        return True


def calendar_repair(a, stop, iteration):
    """Rotate the relaxed occurrence, then rebalance the inbound orders."""
    if not a.quota or now()+0.25 >= stop:
        return
    rank = a.quota-iteration%a.quota
    h = Search(a)
    if not h.relocate(rank,stop):
        return
    for rev in (bool(iteration%2),not bool(iteration%2)):
        old = a.best
        for b in (range(a.B,0,-1) if rev else range(1,a.end)):
            if now() >= stop:
                break
            if a.menus[b]:
                h.optimize(b,True)
            if any(h.e[b]):
                h.optimize(b,False)
        a.save(h.r,h.e)
        if a.best >= old:
            break


def construct(a, wide=False):
    for express_first in (False, True):
        h = Search(a, a.empty, a.empty)
        if not express_first:
            h.sweep()
        h.express_plan()
        a.save(h.r, h.e)
        for it in range(4):
            if not h.sweep((it % 2 == 0) != express_first):
                break
        if wide or not a.quota or now() - t0 > (deadline - t0) * 0.12:
            break


class TooBig(Exception):
    pass


def gross(a, j, b, s, pipe, qs):
    """Marginal value profile conditional on stock and transit at release."""
    p = a.items[j]
    w = a.w[b]
    rem = a.T - a.day[b]
    frontier = [(b, s, 0)]
    levels = []
    for i in range(min(rem, len(pipe) + p.h)):
        if i >= 6:
            check_time()
        nxt = []
        x = pipe[i] * p.pack if i < len(pipe) else 0
        for v, u, acc in frontier:
            for c in (v * 2, v * 2 + 1):
                d = a.dem[c][j]
                if u or x:
                    child, _, _, d = after(u, x, d, p.h)
                else:
                    child = ()
                nxt.append((c, child, acc + d if i >= len(pipe) else 0))
        frontier = nxt
        if i >= len(pipe):
            levels.append([z for _, _, z in frontier])
    last = levels[-1]
    if len(levels) == p.h:
        levels.pop()
    gain = {}
    profiles = sales_profiles(w, last, levels) if len(last) * len(qs) >= 2048 else None
    for q in qs:
        units = q * p.pack
        if profiles:
            sold, held = profiles(units)
        else:
            sold = sum(min(units, d) for d in last) * (w // len(last))
            held = sum(sum(max(0, units - d) for d in lv) * (w // len(lv)) for lv in levels)
        gain[q] = sold * (p.lost + p.expire) - held * p.hold - w * p.expire * units
    return gain


def canonical_lots(lots, guaranteed, fresh, pack):
    """Return the equivalent old lots and whole packs due immediately.

    If every continuation consumes a prefix by its expiry, postponing
    that expiry to the next lot's date has no effect. Later receipts
    are always younger. Group ages beyond the horizon together, leaving
    lots that expire ON the last day separate (different holding cost).
    """
    old = []
    total = pool = 0
    for life, units in lots:
        total += units
        pool += units
        if life < fresh and total > guaranteed[life]:
            old.append((life, pool))
            pool = 0
    whole, rest = divmod(pool, pack)
    if rest:
        old.append((fresh, rest))
    return tuple(old), whole


def integer_prices(costs):
    """Compress a common large scale without losing low-order tie breaks.

    Write c = place*h + r with signed, nearest-multiple remainders.
    Between two integer policies each variable changes by at most one,
    so the entire remainder difference is bounded by sum(abs(r)).
    If that is smaller than place, compare h first and r second. The
    smallest safe multiplier for h preserves that ordering in one MIP.
    This transformation is never used for LP bounds or reduced costs.
    """
    largest = max(map(abs, costs))
    if largest <= 1000000:
        return costs
    div = math.gcd(*costs)
    best = [c // div for c in costs]
    size = largest // div
    if size <= 1000000:
        return best
    place = 10 ** (len(str(largest)) - 1)
    while place > 1:
        check_time()
        span = 0
        hi, lo = [], []
        for c in costs:
            h = (c + place//2) // place
            r = c - place*h
            span += abs(r)
            if span >= place:
                break
            hi.append(h)
            lo.append(r)
        if 0 < span < place:
            f, g = math.gcd(*hi), math.gcd(*lo)
            radix = span // g + 1
            packed = [h//f * radix + r//g for h, r in zip(hi, lo)]
            if max(map(abs, packed)) < size:
                best = packed
                size = max(map(abs, best))
                if size <= 1000000:
                    break
        place //= 10
    return best


class Model:
    """Sparse scenario tree with a separate inventory flow for each item.

    Only the order decisions need to be integer. One unit of flow at a
    morning is copied to BOTH children. Tying the receipt marginals to the
    order indicators makes every inventory transition deterministic once
    the orders are integral.
    """

    on_receipt = False

    def __init__(self, a, expmask=None, free=None, maxcols=90000, window=None):
        self.a = a
        self.cap = maxcols
        self.cost, self.integer, self.start = [], [], []
        self.mip_cost = None
        self.lo, self.hi, self.begin, self.index, self.values = [], [], [0], [], []
        self.rdec = []
        self.edec = []
        self.penalties = {}
        self.penalty_budget = 6 * maxcols
        self.rcv = {}
        self.cold = [[] for b in range(a.end)]
        self.urgent = [[] for b in range(a.end)]
        self.E = a.E
        self.menus = a.menus
        self.layers = {}
        self.root = 1
        self.window = window
        self.restricted = expmask is not None
        self.converged = False
        self.locked = set()
        self.partial = free is not None or window is not None
        self.rep = a.rep if not self.partial else range(a.end)
        if window:
            # One connected repair region may change orders from every
            # supplier. Keep all other actions, even those below it.
            self.history, self.root, opened_nodes = window
            depth = a.T - a.day[self.root]
            self.nodes = [b for t in range(depth)
                          for b in range(self.root << t, (self.root + 1) << t)]
            self.locked = set(self.nodes) - opened_nodes
        else:
            self.nodes = [b for b in range(1, a.end) if self.rep[b] == b]
        self.mult = [0] * a.end
        for b in range(1, a.end):
            self.mult[self.rep[b]] += 1
        self.shift = [0]*a.N
        self.active = list(range(a.N)) if free is None else sorted(free)
        self.members = set(self.active)
        self.room = a.room[:]
        self.rc = [a.rc[a.day[b]] for b in range(a.end)]
        self.ec = [a.ec[a.day[b]] for b in range(a.end)]
        opened = set()
        if window:
            self.fixed_r = a.reg[:]
            self.fixed_e = a.exp[:]
            for b in opened_nodes:
                self.fixed_r[b] = self.fixed_e[b] = a.empty[0]
            opened = {b for b in range(1, a.end) if b not in opened_nodes and any(a.exp[b])}
        elif self.partial:
            # Freeze entire suppliers. Subtract their deterministic
            # resource use separately at each history.
            self.fixed_r = [row[:] for row in a.reg]
            self.fixed_e = [row[:] for row in a.exp]
            for j, p in enumerate(a.items):
                check_time()
                if j in self.members:
                    for b in range(1, a.end):
                        self.fixed_r[b][j] = self.fixed_e[b][j] = 0
                    continue
                states = {1: ()}
                for b in range(1, a.end):
                    if b & 255 == 0:
                        check_time()
                    state = states.pop(b)
                    x = a.exp[b][j]
                    if x:
                        opened.add(b)
                    self.rc[b] -= p.pv * a.reg[b][j]
                    self.ec[b] -= p.pv * x
                    fresh = p.pack * (x + a.reg[b >> p.lead][j])
                    self.room[b] -= p.volume * (fresh + sum(u for _, u in state))
                    if 2 * b < a.end:
                        for c in (2 * b, 2 * b + 1):
                            states[c] = after(state, fresh, a.dem[c][j], p.h)[0]
        else:
            self.fixed_r = self.fixed_e = a.empty
        # If any path below a node has used its entire quota on locked
        # dates, suppress the express transitions at that node entirely.
        self.opened = opened
        forbidden = set()
        if opened:
            for b in self.nodes:
                if b * 2 < a.end:
                    continue
                if not b & 255:
                    check_time()
                anc = [b >> k for k in range(a.T)]
                if sum(u in opened for u in anc) >= a.quota:
                    forbidden.update(u for u in anc if u not in opened)
        self.y = {}
        for b in self.nodes:
            check_time()
            if b in self.locked:
                continue
            self.factor = self.mult[b]
            if (b not in forbidden and (expmask is None or b in expmask)
                    and any(len(self.E[b][j]) > 1 for j in self.active)):
                self.y[b] = self.var(0 if b in opened else a.w[b] * a.ef, True, any(a.exp[b]))
            self.order(b)
        for b in self.nodes:
            if 2 * b < a.end:
                continue
            anc = [b >> k for k in range(a.T)]
            quota = a.quota - sum(u in opened for u in anc)
            path = [(self.y[u], 1) for u in anc if u in self.y and u not in opened]
            if len(path) > quota:
                self.row(path, -INF, quota)
        for j in self.active:
            self.flow(j)
        for b in self.nodes:
            check_time()
            if b in self.y:
                self.row(self.urgent[b] + [(self.y[b], -self.ec[b])], -INF, 0, True)
            self.row(self.cold[b], -INF, self.room[b], True)
        self.offset = a.base
        if self.partial:
            self.offset = a.best - sum(x * c for x, c in zip(self.start, self.cost))

    def var(self, c, integer=False, seed=0):
        i = len(self.cost)
        if not (i & 1023):
            check_time()
            if len(self.index) > 3500000:
                raise TooBig
        if i >= self.cap:
            raise TooBig
        self.integer.append(int(integer))
        self.cost.append(c * self.factor)
        self.start.append(int(seed))
        return i

    def row(self, terms, lo, hi, scale=False):
        if not terms and lo <= 0 <= hi:
            return
        if scale and terms:
            f = math.gcd(*(abs(t) for _, t in terms)) or 1
            if lo != -INF:
                lo = -(-lo // f)
            if hi != INF:
                hi = hi // f
        else:
            f = 1
        for i, v in terms:
            if v:
                self.index.append(i)
                self.values.append(v // f)
        self.begin.append(len(self.index))
        self.lo.append(lo)
        self.hi.append(hi)

    def order(self, b):
        a = self.a
        w = a.w[b]
        use = []
        bysup = {}
        for g, opts, split in self.menus[b]:
            if g[0] not in self.members:
                continue
            menu = []
            s = a.sups[a.items[g[0]].supplier]
            for _, vol, qs in opts:
                if not any(qs):
                    continue
                c = sum(a.items[j].regular * q for j, q in zip(g, qs))
                if not split:
                    c -= discount(s, sum(qs))
                start = all(a.reg[b][j] == q for j, q in zip(g, qs))
                i = self.var(c * w, True, start)
                self.rdec.append((i, b, g, qs))
                use.append((i, vol))
                menu.append((i, 1))
                for j, q in zip(g, qs):
                    if q:
                        self.rcv.setdefault((b, j), {}).setdefault(q, []).append(i)
                if split:
                    bysup.setdefault(a.items[g[0]].supplier, []).append((i, sum(qs)))
            if not split and self.penalty_budget:
                for l, j in enumerate(g):
                    check_time()
                    counts = {}
                    for _, _, qs in opts:
                        counts.setdefault(qs[l], set()).add(sum(qs) - qs[l])
                    # Omitting this optional dominance test keeps all arcs.
                    # Bound its quadratic table on very large pack grids.
                    work = len(counts) * (len(counts) - 1) // 2
                    if 0 < work <= self.penalty_budget:
                        self.penalty_budget -= work
                        self.penalties[b, j] = {
                            q: [
                                (k, w * min(discount(s, c + k) - discount(s, c + q) for c in others))
                                for k in counts
                                if k < q
                            ]
                            for q, others in counts.items()
                            if q
                        }
            if len(menu) > 1:
                self.row(menu, -INF, 1)
        if use:
            self.row(use, -INF, self.rc[b], True)
        for sid, terms in bysup.items():
            s = a.sups[sid]
            count = sum(a.reg[b][j] for j, p in enumerate(a.items) if p.supplier == sid)
            v = self.var(s.fee * w, True, count > 0)
            self.row(terms + [(v, -1)], 0, INF)
            for i, q in terms:
                self.row([(i, 1), (v, -1)], -INF, 0)
            if s.rebate:
                threshold = max(1, s.threshold)
                M = sum(q for _, q in terms)
                z = self.var(0, True, count >= threshold)
                self.row(terms + [(z, -threshold)], 0, INF)
                self.row(terms + [(z, -M)], -INF, threshold - 1)
                for i, q in terms:
                    y = self.var(-w * q * s.rebate, False, self.start[i] and self.start[z])
                    self.row([(y, 1), (i, -1)], -INF, 0)
                    self.row([(y, 1), (z, -1)], -INF, 0)
                    self.row([(y, 1), (i, -1), (z, -1)], -1, INF)

    def finish_item(self, j, root, state):
        """Fold a deterministic continuation into its incoming arc.

        When no decisions remain for an item, only its holding, disposal,
        lost sales and occupancy matter. Sibling incoming arcs can reuse
        this exact replay. Costs are relative to the empty policy.
        """
        a = self.a
        p = a.items[j]
        price, space = 0, []
        stock, pipe = state
        if not stock and not any(pipe):
            return 0, space
        todo = [(root, stock, 0)]
        while todo:
            v, lots, k = todo.pop()
            if not v & 255:
                check_time()
            packs = pipe[k] if k < len(pipe) else 0
            fresh = packs * p.pack
            if not (lots or fresh or any(pipe[k+1:])):
                continue
            vol = (sum(u for _, u in lots) + fresh) * p.volume
            if vol:
                space.append((v, vol))
            final = 2*v >= a.end
            for c in (2*v, 2*v+1):
                d = a.dem[c][j]
                s, h, z, l = after(lots, fresh, d, p.h)
                price += (a.w[v]//2) * (p.lost*(l-d) + h*p.hold + p.expire*(z + (h if final else 0)))
                if not final:
                    todo.append((c, s, k+1))
        return price, space

    def flow(self, j):
        a = self.a
        p = a.items[j]
        length = min(p.lead, a.T)
        init = ((), (0,) * length)
        root = self.root
        first = init
        if self.window:
            # Read the incoming age distribution from the cached replay.
            # In-transit quantities are the corresponding ancestor orders.
            first = self.history.stock[root][j], tuple(
                a.reg[root >> k][j] for k in range(length, 0, -1)
            )
        states = {root: {first: []}}
        warm = {root: first}
        # Minimum cumulative demand on a path of each possible length.
        floor = {}
        if p.h > 1:
            for b in reversed(self.nodes):
                check_time()
                l, r = 2*b, self.rep[2*b+1] if 2*b < a.end else 2*b+1
                left = floor.get(l, (0,))
                right = floor.get(r, (0,))
                dl, dr = a.dem[2*b][j], a.dem[2*b+1][j]
                floor[b] = [0] + [min(dl+x, dr+y) for x, y in zip(left[:p.h-1], right)]
        layers = []
        self.layers[j] = layers
        # Retain all decisions, but bypass rows of pure propagation.
        # Bound the fan-out so a long lead cannot create dense columns.
        live = None
        if not self.partial and len(self.nodes) == a.B and a.T >= 3:
            live = set()
            for b in reversed(self.nodes):
                if not b & 255:
                    check_time()
                if (b*2 in live or b*2+1 in live or (b,j) in self.rcv
                        or (b in self.y and len(self.E[b][j]) > 1)
                        or a.w[b] > 16):
                    live.add(b)
        for b in self.nodes:
            check_time()
            if live is not None and b not in live:
                continue
            self.factor = self.mult[b]
            st = states.pop(b)
            left = b * 2
            final = left >= a.end
            w = a.w[b]
            locked = b in self.locked
            start = (a.reg[b][j], a.exp[b][j])
            rvars = self.rcv.get((b, j), {})
            rv = {q: [] for q in rvars}
            ev = {}
            if b in self.y:
                ev = {q: [] for q in self.E[b][j] if q}
            if not final:
                states[left] = {}
                states[left + 1] = {}
            if not rv and not ev and len(st) == 1 and init in st and not (locked and any(start)):
                if not final:
                    states[left][init] = []
                    states[left + 1][init] = []
                    warm[left] = warm[left + 1] = init
                continue
            total = []
            arcs = []
            layers.append((b, arcs))
            penalties = self.penalties.get((b, j), {})
            cache = {}
            tails = {}
            for state, ins in st.items():
                check_time()
                src = (b, state)
                s, pipe = state
                m = pipe[0]
                old = sum(v for _, v in s)
                out = []
                ee = [start[1] if locked else 0]
                if ev:
                    eg = gross(a, j, b, s, (), [e + m for e in (0, *ev)]) if s or m else None
                    best = eg[m] if eg else 0
                    for e in ev:
                        if eg:
                            v = eg[e + m] - w * p.express * e
                            if v <= best and not (state == warm.get(b) and e == start[1]):
                                continue
                            best = max(v, best)
                        ee.append(e)
                for e in ee:
                    vol = old * p.volume + (m + e) * p.pv
                    if vol > self.room[b]:
                        continue
                    key = s, m + e, pipe[1:]
                    if key not in cache:
                        c = 0
                        dest = []
                        for k in (left, left + 1):
                            d = a.dem[k][j]
                            u, h, z, l = after(s, (m + e) * p.pack, d, p.h)
                            c += p.hold * h + p.expire * (z + (h if final else 0)) + p.lost * (l - d)
                            if not final:
                                if u:
                                    fresh = min(p.h, a.T - a.day[b])
                                    dest.append(canonical_lots(u, floor[self.rep[k]], fresh, p.pack))
                                else:
                                    dest.append(((), 0))
                        qq = [start[0] if locked else 0]
                        if rv:
                            if (old or m + e or any(pipe)) and (length < p.h or any(pipe[1:])):
                                val = gross(a, j, b, s, (m + e,) + pipe[1:], [0, *rv])
                                for q in rv:
                                    val[q] -= w * p.regular * q
                                for q in rv:
                                    if (state == warm.get(b) and q == start[0] and e == start[1]) or all(
                                        val[q] - val[k] > diff for k, diff in penalties.get(q, ())
                                    ):
                                        qq.append(q)
                            else:
                                qq.extend(rv)
                        cache[key] = c * (w // 2), dest, qq
                    c, dest, qq = cache[key]
                    for q in qq:
                        active = state == warm.get(b) and (q, e) == start
                        i = self.var(c + w * p.express * e, False, active)
                        out.append((i, 1))
                        if vol:
                            self.cold[b].append((i, vol))
                        if q and not locked:
                            rv[q].append((i, 1))
                        if e and not locked:
                            ev[e].append((i, 1))
                        children = []
                        for k, (u, extra) in enumerate(dest, left):
                            if self.rep[k] != k:
                                children.append(None)
                                continue
                            following = pipe[1:] + (q,)
                            if extra:
                                following = (following[0] + extra,) + following[1:]
                            child = (u, following)
                            if live is not None and k not in live:
                                key2 = (k, child)
                                if key2 not in tails:
                                    tails[key2] = self.finish_item(j, k, child)
                                extra_cost, space = tails[key2]
                                self.cost[i] += extra_cost
                                for node, occupied in space:
                                    self.cold[node].append((i, occupied))
                                children.append(None)
                                continue
                            states[k].setdefault(child, []).append((i, -1))
                            if active:
                                warm[k] = child
                            children.append((k, child))
                        arcs.append((i, src, *(children or (None, None)),
                                     0 if locked else q, 0 if locked else e))
                if len(st) > 1:
                    self.row(ins + out, 0, 0)
                total.extend(out)
            if len(st) == 1:
                self.row(total, 1, 1)
            for q, cols in rv.items():
                self.row(cols + [(i, -1) for i in rvars[q]], 0, 0)
            if ev:
                used = []
                for e, cols in ev.items():
                    if not cols:
                        continue
                    i = self.var(0, True, a.exp[b][j] == e)
                    self.edec.append((i, b, j, e))
                    self.row(cols + [(i, -1)], 0, 0)
                    used.append((i, 1))
                    self.urgent[b].append((i, p.pv * e))
                if used:
                    self.row(used + [(self.y[b], -1)], -INF, 0)

    def reprice(self, target=None):
        """Push the single-item optimal continuation value up the tree.

        Move a regular pack's discounted price from its supplier menu to
        the corresponding transition. A potential for each inventory
        state then cancels between its incoming arc and its chosen exit.
        This centers the objective using integers before HiGHS scaling.

        When the LP would be too large, apply the same prefix pricing as
        in policy_core before the first LP, using this inventory DP in
        place of LP reduced costs. Each incumbent transition is a fresh
        starting point. This also keeps the old policy in the model.
        """
        if self.partial:
            return
        a = self.a
        costs = self.cost
        prices = [p.regular - a.sups[p.supplier].rebate for p in a.items]
        for i, b, g, qs in self.rdec:
            if not (i & 1023):
                check_time()
            costs[i] -= a.w[b] * self.mult[b] * sum(prices[j]*q for j, q in zip(g, qs))
        rank = [0.0] * len(costs) if target is not None else None
        for j, layers in self.layers.items():
            p = a.items[j]
            value = {}
            priced = {}
            for b, arcs in reversed(layers):
                check_time()
                unit = prices[j] * a.w[b] * self.mult[b]
                if rank is not None:
                    # Blend the construction's pack values with the
                    # inventory DP. Keep these prices out of the actual
                    # optimization objective and its lower bound.
                    src = b >> self.shift[j]
                    pr = 0.60*p.pv*self.mult[b]*a.shadow.get((src, True), 0.)
                    if src != b and src:
                        pr *= a.w[b] / a.w[src]
                    pe = 0.60*p.pv*self.mult[b]*a.shadow.get((b, False), 0.)
                for i, u, l, r, q, e in arcs:
                    if rank is not None:
                        estimate = (costs[i] + (unit+pr)*q + pe*e
                                    + priced.get(l, 0.) + priced.get(r, 0.))
                        rank[i] = estimate
                        if estimate < priced.get(u, INF):
                            priced[u] = estimate
                    c = costs[i] + unit*q + value.get(l, 0) + value.get(r, 0)
                    costs[i] = c
                    if c < value.get(u, INF):
                        value[u] = c
                for i, u, l, r, q, e in arcs:
                    costs[i] -= value[u]
                    # The zero policy has one such transition per layer
                    # and its cost before the transformation was zero.
                    if not (q or e or u[1][0] or any(u[1][1])):
                        self.offset -= costs[i]
            if rank is None:
                continue
            prefix = {}
            for b, arcs in layers:
                check_time()
                weight = max(p.regular, 1) * a.w[b] * self.mult[b]
                for i, u, l, r, q, e in arcs:
                    # Rank exits by accumulated cost on the way to them,
                    # resetting at incumbent transitions. A free no-order
                    # alternative at every state can multiply the number
                    # of tied prefixes even when skipping is expensive.
                    val = 0.0 if self.start[i] else prefix.get(u, 0.)
                    if not self.start[i]:
                        penalty = (rank[i] - priced[u]) / weight
                        if not (q or e):
                            penalty *= 0.20
                        val += penalty
                    rank[i] = val
                    if l and val < prefix.get(l, INF):
                        prefix[l] = val
                    if r and val < prefix.get(r, INF):
                        prefix[r] = val
        if rank is not None and target < len(costs):
            check_time(0.6)
            import numpy as np
            # Keep whole ties at the selection boundary, plus the
            # supplier menu, mode indicators and all seed transitions.
            cutoff = np.partition(np.asarray(rank), target)[target]
            if cutoff < max(rank):
                self.restricted = True
                self.filter_arcs([v <= cutoff for v in rank])

    def filter_arcs(self, keep):
        """Fix excluded flow variables to zero before building the LP."""
        import numpy as np

        check_time(0.5)
        live = np.asarray(keep, dtype=bool)
        mapping = (np.cumsum(live, dtype=np.int32)-1).tolist()
        idx = np.asarray(self.index, np.int32)
        visible = live[idx]
        prefix = np.empty(len(visible)+1, dtype=np.int32)
        prefix[0] = 0
        np.cumsum(visible, out=prefix[1:])
        # Remove conservation rows made vacuous by the filtering.
        starts = prefix[np.asarray(self.begin, np.int32)]
        lo, hi = np.asarray(self.lo, float), np.asarray(self.hi, float)
        rows = (starts[1:] != starts[:-1]) | (lo > 0) | (hi < 0)
        self.lo, self.hi = lo[rows], hi[rows]
        self.begin = np.concatenate((starts[:1], starts[1:][rows]))
        self.index = np.asarray(mapping, np.int32)[idx[visible]]
        self.values = np.asarray(self.values, float)[visible]
        self.integer = list(itertools.compress(self.integer, keep))
        self.cost = list(itertools.compress(self.cost, keep))
        self.start = list(itertools.compress(self.start, keep))
        self.rdec = [(mapping[i], b, g, q) for i, b, g, q in self.rdec]
        self.edec = [(mapping[i], b, j, e) for i, b, j, e in self.edec]
        self.y = {b: mapping[i] for b, i in self.y.items()}
        for table in self.rcv.values():
            for cols in table.values():
                cols[:] = [mapping[i] for i in cols]
        for layers in self.layers.values():
            check_time()
            for _, arcs in layers:
                arcs[:] = [(mapping[i], u, l, r, q, e) for i, u, l, r, q, e in arcs if keep[i]]

    def margins(self, duals):
        """Lower bound on LP degradation of choosing each transition.

        Propagate reduced costs over the inventory tree, first for the two
        child subtrees, then for the complementary part of the policy.
        A negative reduced cost at an upper bound penalizes its omission.
        """
        result = [max(0.0, d) for d in duals]
        ed = {(b, j, e): i for i, b, j, e in self.edec}
        neg = {}
        for i, b, j, e in self.edec:
            neg[b, j] = neg.get((b, j), 0.0) - min(0.0, duals[i])
        groupcost = {}
        for i, b, g, qs in self.rdec:
            groupcost[b, g] = groupcost.get((b, g), 0.0) - min(0.0, duals[i])
        penalties = {}
        for j, layers in self.layers.items():
            check_time()
            below = {}
            above = {}
            for b, arcs in reversed(layers):
                check_time()
                offset = neg.get((b, j), 0.0) - sum(min(0.0, duals[i]) for i, *_ in arcs)
                for i, u, v, z, q, e in arcs:
                    d = duals[i] + offset + (duals[ed[b, j, e]] if e else 0.0)
                    d += below.get(v, 0.0) + below.get(z, 0.0)
                    result[i] = d
                    if d < below.get(u, INF):
                        below[u] = d
            for b, arcs in layers:
                check_time()
                source = b >> self.shift[j]
                local = {} if self.shift[j] else penalties
                for i, u, v, z, q, e in arcs:
                    d = result[i] + above.get(u, 0.0)
                    result[i] = d
                    for child in (v, z):
                        if child and d - below.get(child, 0.0) < above.get(child, INF):
                            above[child] = d - below.get(child, 0.0)
                    if q:
                        k = (source, j, q)
                        if d < local.get(k, INF):
                            local[k] = d
                if self.shift[j]:
                    # An integer release must have support at every
                    # arrival history. Their cheapest full policies may
                    # overlap above the delivery, so take the maximum.
                    for k, value in local.items():
                        penalties[k] = max(penalties.get(k,0.), value)
        for i, b, g, qs in self.rdec:
            result[i] = duals[i] + groupcost[b, g] + sum(penalties.get((b, j, q), 0.0) for j, q in zip(g, qs))
        return result

    def express_schedule(self, x):
        """Choose a path-feasible set of openings supported by the relaxation."""
        a = self.a
        if not self.y:
            return set()
        if a.quota == a.T:
            return set(self.y)
        # Project fractional openings onto a policy. A quota unit spent
        # at b is unavailable in BOTH branches. Frozen suppliers may
        # already require an opening, irrespective of the active items.
        dp = [[0.0] * (a.quota + 1) for _ in range(2 * a.end)]
        take = [0] * a.end
        for b in range(a.B, 0, -1):
            if b & 255 == 0:
                check_time()
            u = self.rep[b]
            l, r = dp[2 * b], dp[2 * b + 1]
            forced = u in self.opened
            value = a.w[b] * x[self.y[u]] if u in self.y else 0.0
            for k in range(a.quota + 1):
                skip = -INF if forced else l[k] + r[k]
                use = value + l[k - 1] + r[k - 1] if k and (forced or value > 1e-6) else -INF
                if use > skip:
                    take[b] |= 1 << k
                dp[b][k] = max(use, skip)
        selected = set()
        left = [a.quota] * (2 * a.end)
        for b in range(1, a.end):
            k = left[b]
            if take[b] & (1 << k):
                selected.add(self.rep[b])
                k -= 1
            left[2 * b] = left[2 * b + 1] = k
        return selected

    def policy_core(self, dual, margin, mask, seed, radius, eps):
        """Heuristic screening. Measure each extra cost per path at its source.

        An expensive early release may have a whole subtree of nearly
        forced receipts. Dividing its cost by each descendant's smaller
        weight would discard these continuations. Instead, compute the
        cost of deviating from the best continuation at each state, then
        accumulate the normalized deviations along the route to it.
        """
        a = self.a
        keep = [True] * len(dual)
        for b, i in self.y.items():
            keep[i] = b in mask
        for i, b, _, _ in self.rdec:
            keep[i] = seed[i] > 0.5 or margin[i] <= radius * a.w[b] * self.mult[b] + eps
        allowed = {
            (b, j, q) for (b, j), qs in self.rcv.items() for q, cols in qs.items()
            if any(keep[i] for i in cols)
        }
        ed = {}
        for i, b, j, e in self.edec:
            ed[b, j, e] = i
            keep[i] = False
        cost = [INF] * len(dual)
        for j, layers in self.layers.items():
            below, prefix = {}, {}
            for b, arcs in reversed(layers):
                check_time()
                for i, u, v, z, _, e in arcs:
                    if e and b not in mask:
                        continue
                    d = dual[i] + (dual[ed[b, j, e]] if e else 0.0)
                    d += below.get(v, 0.0) + below.get(z, 0.0)
                    cost[i] = d
                    if d < below.get(u, INF):
                        below[u] = d
            for b, arcs in layers:
                check_time()
                w = a.w[b] * self.mult[b]
                source = b >> self.shift[j]
                for i, u, v, z, q, e in arcs:
                    d = prefix.get(u, 0.0) + max(0.0, cost[i] - below.get(u, 0.0)) / w
                    keep[i] = seed[i] > 0.5 or (d <= radius + eps / w and (not q or (source, j, q) in allowed))
                    if not keep[i]:
                        d = INF
                    elif e:
                        keep[ed[b, j, e]] = True
                    for child in (v, z):
                        if child and (child not in prefix or d < prefix[child]):
                            prefix[child] = d
        return keep

    def decode(self, x):
        a = self.a
        reg = [r[:] for r in self.fixed_r]
        exp = [r[:] for r in self.fixed_e]
        for i, b, g, qs in self.rdec:
            if x[i] > 0.5:
                for j, q in zip(g, qs):
                    reg[b][j] = q
        for i, b, j, e in self.edec:
            if x[i] > 0.5:
                exp[b][j] = e
        for b in range(1, a.end):
            u = self.rep[b]
            if b != u:
                reg[b] = reg[u][:]
                exp[b] = exp[u][:]
        return reg, exp

    def solve(self, limit, relax=False, log=False, keep=None, seed=None):
        check_time(0.25)
        start = now()
        import highspy as hp
        import numpy as np

        n = len(self.cost)
        if not n:
            return True, None
        if not hasattr(self, "_matrix"):
            self._matrix = (np.asarray(self.begin, np.int32), np.asarray(self.index, np.int32),
                            np.asarray(self.values, float), np.asarray(self.lo, float),
                            np.asarray(self.hi, float), np.asarray(self.integer, np.int32))
        begin, index, values, lower, upper, integer = self._matrix
        # Fixing a transition to zero is frequent in the repair models.
        # Actually remove it, and its newly empty rows, before presolve.
        # All pricing and history bookkeeping still use the original IDs.
        cols = slice(None)
        if keep is not None:
            active = np.asarray(keep, dtype=bool)
            cols = np.flatnonzero(active)
            if not len(cols) or len(cols) > (LP_COLS if relax else MIP_COLS):
                return False, None
            map_col = np.cumsum(active, dtype=np.int32)-1
            present = active[index]
            counts = np.empty(len(index)+1, np.int32)
            counts[0] = 0
            np.cumsum(present, out=counts[1:])
            ptr = counts[begin]
            rows = ptr[1:] != ptr[:-1]
            if np.any((~rows) & ((lower > 0) | (upper < 0))):
                return False, None
            begin = np.append(ptr[:-1][rows], ptr[-1])
            index, values = map_col[index[present]], values[present]
            lower, upper, integer = lower[rows], upper[rows], integer[cols]
        size = len(integer)
        m = len(upper)
        if (m > LP_ROWS or len(index) > MAX_NNZ or size > LP_COLS or
                (not relax and (size > MIP_COLS or integer.sum() > MIP_INTS))):
            return False, None
        check_time(0.4)
        if start + limit <= now():
            return False, None
        h = hp.Highs()
        h.setOptionValue("output_flag", log)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 37)
        batch_cap = 5.0 if relax else 3.8
        until = min(start + min(batch_cap, limit), deadline - 0.4)
        h.setOptionValue("time_limit", max(0.0, until - now()))
        if relax:
            # Dual simplex is especially effective with few permitted
            # express dates. The simplex solution also gives sparse hints.
            if size < 32000 or len(self.y) * 3 <= len(self.nodes):
                h.setOptionValue("solver", "simplex")
                h.setOptionValue("simplex_strategy", 1)
            else:
                h.setOptionValue("solver", "ipm")
                h.setOptionValue("run_crossover", "off")
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", 0.0)
        h.setOptionValue("mip_feasibility_tolerance", 1e-7)
        if not relax and self.mip_cost is None:
            self.mip_cost = integer_prices(self.cost)
        objective = np.asarray(self.cost if relax else self.mip_cost, float)[cols]
        sc = max(1.0, np.max(np.abs(objective)) / (100000.0 if relax else 1000000.0))
        if hasattr(self, "upper"):
            ub = np.asarray(self.upper, dtype=float)[cols]
        else:
            ub = np.ones(size)
        def expand(v, fill=0.0):
            if keep is None:
                return v
            out = np.full(n, fill)
            out[cols] = v
            return out.tolist()

        code = h.passModel(
            size,
            m,
            len(index),
            2,
            1,
            0.0,
            objective / sc,
            np.zeros(size),
            ub,
            lower,
            upper,
            begin,
            index,
            values,
            np.zeros(size, np.int32) if relax else integer,
        )
        if code == hp.HighsStatus.kError:
            return False, None
        if not relax:
            hint = self.start if seed is None else seed
            # A new day mask can exclude the old policy. HiGHS rejects
            # a starting point with even one nonzero on a fixed column.
            if keep is None or all(k or x < 0.5 for k, x in zip(keep, hint)):
                h.setSolution(size, np.arange(size, dtype=np.int32), np.asarray(hint, float)[cols])

            def incumbent(event):
                if now() + 0.15 < deadline:
                    try:
                        self.a.save(*self.decode(expand(event.data_out.mip_solution)))
                    except EndSearch:
                        pass

            h.cbMipImprovingSolution.subscribe(incumbent)
        check_time(0.25)
        reserve = 0.85 if n > 10000 or hasattr(self, "upper") else 0.54
        until = min(until, deadline - reserve)
        remaining = until - now()
        if remaining <= 0:
            return False, None
        if not relax:
            # Solver-side time checks can be infrequent in a long
            # branch-and-cut pass. Check the shared clock as well.
            def interrupt(event):
                if now() >= until:
                    event.interrupt()

            h.cbMipInterrupt.subscribe(interrupt)
        h.setOptionValue("time_limit", remaining)
        h.run()
        info = h.getInfo()
        sol = h.getSolution()
        if not sol.value_valid or (not relax and info.primal_solution_status != hp.SolutionStatus.kSolutionStatusFeasible):
            return False, None
        x = expand(sol.col_value)
        if not relax:
            reg, exp = self.decode(x)
            cost = replay(self.a.data, reg, exp)
            if cost is None:
                return False, None
            self.a.save(reg, exp, cost)
            total = self.offset + sum(c * round(v) for c, v in zip(self.cost, x) if v > 0.5)
            return info.mip_gap <= 1e-9 and total == cost, (x, None, cost)
        opt = h.getModelStatus() == hp.HighsModelStatus.kOptimal
        return opt, (x, expand([float(d * sc) for d in sol.col_dual], 1.e60),
                     self.offset + float(sc * info.objective_function_value))


class ReceiptModel(Model):
    """Link a supplier choice directly to each possible day of receipt.

    Instead of carrying a vector of pending orders through every state,
    a flow only remembers closing lots. At each history the marginal for
    receiving q packs equals the *same* indicator at the release ancestor.
    The fractional relaxation can mix histories more freely. For integer
    orders the incoming stock, delivery and transition are unique by
    induction. Use this version for large unrestricted trees.
    """

    on_receipt = True

    def flow(self, j):
        a = self.a
        p = a.items[j]
        # Carrying the pipeline gives a tighter relaxation and can itself
        # prune future receipts. Switch only if the lead spans several
        # selling opportunities compared with the product's life.
        if p.lead < 2 or p.lead < p.h or p.lead >= a.T:
            return super().flow(j)
        self.shift[j] = p.lead
        layers = self.layers[j] = []
        floor = {}
        if p.h > 1:
            for b in reversed(self.nodes):
                if b & 127 == 0:
                    check_time()
                l = 2*b
                r = self.rep[l+1] if l < a.end else l+1
                d, f = a.dem[l][j], a.dem[l+1][j]
                floor[b] = [0]+[min(d+x, f+y) for x,y in
                                zip(floor.get(l,(0,))[:p.h-1],floor.get(r,(0,)))]
        empty = ((), (0,))
        states = {1: {empty: []}}
        warm = {1: empty}
        for b in self.nodes:
            check_time()
            self.factor = self.mult[b]
            incoming = states.pop(b)
            l = 2*b
            last = l >= a.end
            children = () if last else tuple(c for c in (l,l+1) if self.rep[c] == c)
            for c in children:
                states[c] = {}
            source = b >> p.lead
            releases = self.rcv.get((source,j), {})
            received = {q: [] for q in releases}
            express = {e: [] for e in self.E[b][j] if e} if b in self.y else {}
            if not received and not express and len(incoming) == 1 and empty in incoming:
                for c in children:
                    states[c][empty] = []
                    warm[c] = empty
                continue
            arcs = []
            layers.append((b,arcs))
            w = a.w[b]
            bill = p.hold + (p.expire if last else 0)
            fresh = min(p.h,a.T-a.day[b])
            old_q, old_e = a.reg[source][j], a.exp[b][j]
            qset = (0, *received)
            eset = (0, *express)
            if len(qset)*len(eset) > 20000:
                raise TooBig
            amounts = sorted({q+e for q in qset for e in eset})
            for state, cols in incoming.items():
                check_time()
                lots, (extra,) = state
                vol0 = sum(x for k,x in lots)*p.volume + extra*p.pv
                src = b, state
                active = state == warm.get(b)
                # The two delivery modes enter the same lot. Compute
                # both child states only once per combined quantity.
                values = {}
                for n in amounts:
                    v = vol0+n*p.pv
                    if v > self.room[b]:
                        break
                    dest = [None,None]
                    cost = 0
                    for c in (l,l+1):
                        d = a.dem[c][j]
                        u,h,z,miss = after(lots,(n+extra)*p.pack,d,p.h)
                        cost += p.lost*(miss-d) + bill*h + p.expire*z
                        if c in children:
                            child = empty
                            if u:
                                rem,qty = canonical_lots(u,floor[c],fresh,p.pack)
                                child = rem,(qty,)
                            dest[c-l] = (c,child)
                    values[n] = v, cost*(w//2), dest
                benefit = None
                if express and (lots or extra or received):
                    benefit = gross(a,j,b,lots,(),[n+extra for n in amounts])
                for q in qset:
                    check_time()
                    best = -INF
                    for e in eset:
                        if q+e not in values:
                            break
                        start = active and q == old_q and e == old_e
                        if benefit:
                            gain = benefit[q+e+extra] - w*p.express*e
                            if gain <= best and not start:
                                continue
                            best = max(best,gain)
                        v,cost,dest = values[q+e]
                        i = self.var(cost + w*e*p.express, False, start)
                        cols.append((i,1))
                        if v:
                            self.cold[b].append((i,v))
                        if q:
                            received[q].append((i,1))
                        if e:
                            express[e].append((i,1))
                        for target in dest:
                            if target:
                                c,child = target
                                states[c].setdefault(child,[]).append((i,-1))
                                if start:
                                    warm[c] = child
                        arcs.append((i,src,*dest,q,e))
                if len(incoming) == 1:
                    self.row([(i,1) for i,k in cols if k>0],1,1)
                else:
                    self.row(cols,0,0)
            for q,cols in received.items():
                self.row(cols+[(i,-1) for i in releases[q]],0,0)
            used = []
            for e,cols in express.items():
                if cols:
                    i = self.var(0,True,old_e==e)
                    self.edec.append((i,b,j,e))
                    self.row(cols+[(i,-1)],0,0)
                    used.append((i,1))
                    self.urgent[b].append((i,e*p.pv))
            if used:
                self.row(used+[(self.y[b],-1)],-INF,0)


class DeltaModel(Model):
    """Pack compatible deviations from a fully replayed policy.

    A move's support is the set of item/morning pairs at which its
    delivery or its incoming age vector differs from the incumbent.
    At most one selected move may touch each pair. By induction down
    the tree the new history at every pair is then either the old one
    or exactly one of the simulated histories. Gain and cold volume
    deltas add, even if several releases are in transit simultaneously.
    Supplier discounts and express openings are still priced jointly.
    """

    def __init__(self, history, nodes, mask, stop, cap=42000):
        a = self.a = history.a
        self.nodes = nodes
        self.rep = range(a.end)
        self.factor = 1
        self.cap = cap
        self.cost, self.integer, self.start = [], [], []
        self.mip_cost = None
        self.lo, self.hi, self.begin, self.index, self.values = [], [], [0], [], []
        self.edec, self.rdec = [], []
        self.fixed_r, self.fixed_e = a.reg[:], a.exp[:]
        self.rc = [a.rc[t] for t in a.day]
        self.rcv, self.y = {}, {}
        self.members = range(a.N)
        self.menus = a.menus
        self.penalty_budget = 0
        space, touched = {}, {}
        changed = set(nodes)
        opened = {b for b in range(1, a.end) if any(a.exp[b])}
        forced = opened - changed
        self.by_node = []
        nnz = 0

        def move(j, b, reg, q, i):
            nonlocal nnz
            gain, used = history.effect(j, b, reg, q, footprint=True)
            if reg:
                # The pack price is already on the supplier menu.
                gain += a.w[b] * (q - a.reg[b][j]) * a.items[j].regular
            self.cost[i] -= gain
            nnz += len(used)
            if nnz > 900000:
                raise TooBig
            for v, diff in used.items():
                touched.setdefault((v, j), []).append(i)
                if diff:
                    row = space.setdefault(v, {})
                    row[i] = row.get(i, 0) + diff

        for b in nodes:
            check_time()
            if now() >= stop:
                raise TooBig
            begin = len(self.cost)
            self.fixed_r[b] = self.fixed_e[b] = a.empty[0]
            self.order(b)
            for j, p in enumerate(a.items):
                cur = a.reg[b][j]
                bycount = self.rcv.get((b, j))
                if cur and (not bycount or cur not in bycount):
                    raise TooBig  # The grid changed since the last repair.
                if not bycount:
                    continue
                if cur:
                    zero = self.var(0)
                    terms = [(i, 1) for cols in bycount.values() for i in cols]
                    self.row(terms + [(zero, 1)], 1, 1)
                    move(j, b, True, 0, zero)
                for q, cols in bycount.items():
                    if q == cur:
                        continue
                    if len(cols) == 1:
                        col = cols[0]
                    else:
                        col = self.var(0)
                        self.row([(i, 1) for i in cols] + [(col, -1)], 0, 0)
                    move(j, b, True, q, col)
            if (b in opened or mask is None or b in mask) and any(len(d) > 1 for d in a.E[b]):
                y = self.y[b] = self.var(a.w[b]*a.ef, True, b in opened)
                volume = []
                for j, options in enumerate(a.E[b]):
                    cur = a.exp[b][j]
                    choices = []
                    for q in options:
                        if not q:
                            continue
                        col = self.var(0, True, q == cur)
                        choices.append((col, 1))
                        self.edec.append((col, b, j, q))
                        volume.append((col, a.items[j].pv * q))
                        if q != cur:
                            move(j, b, False, q, col)
                    if choices:
                        self.row(choices + [(y, -1)], -INF, 0)
                    if cur:
                        if cur not in options:
                            raise TooBig
                        zero = self.var(0)
                        self.row(choices + [(zero, 1)], 1, 1)
                        move(j, b, False, 0, zero)
                self.row(volume + [(y, -a.ec[a.day[b]])], -INF, 0, True)
                self.row([(i, 1) for i, _ in volume] + [(y, -1)], 0, INF)
            elif b in opened:
                raise TooBig
            self.by_node.append((begin, len(self.cost), b))
        if a.quota < a.T and self.y:
            seen = {}
            for leaf in range(a.end//2, a.end):
                if not leaf & 255:
                    check_time()
                path = [leaf >> t for t in range(a.T)]
                left = a.quota - sum(u in forced for u in path)
                key = tuple(self.y[u] for u in path if u in self.y)
                if len(key) > left:
                    seen[key] = min(left, seen.get(key, a.quota))
            for key, left in seen.items():
                self.row([(i, 1) for i in key], -INF, left)
        for v, terms in space.items():
            check_time()
            if sum(max(0, d) for d in terms.values()) > history.room[v]:
                self.row(list(terms.items()), -INF, history.room[v], True)
        for ids in touched.values():
            if len(ids) > 1:
                self.row([(i, 1) for i in ids], -INF, 1)
        self.offset = a.best - sum(c for c, x in zip(self.cost, self.start) if x)

    def repair(self, stop):
        """Use the LP and its small reduced costs to seed the repair MIP."""
        a = self.a
        n = len(self.cost)
        if not n or stop <= now() + 0.12:
            return
        seed = self.start
        if n > 1800 and stop > now() + 0.45:
            ok, lp = self.solve(min(2.5, 0.26*(stop-now())), relax=True)
            if ok and lp:
                x, dual, lb = lp
                if all(not k or abs(v-round(v)) < 1e-6 for k, v in zip(self.integer, x)):
                    a.save(*self.decode(x))
                    return
                unit = max(1., statistics.median(p.regular for p in a.items))
                keep = [True] * n
                for first, end, b in self.by_node:
                    cutoff = 0.10 * unit * a.w[b]
                    for i in range(first, end):
                        if self.integer[i] and not seed[i] and x[i] < 1.e-7 and dual[i] > cutoff:
                            keep[i] = False
                if sum(keep) < 0.93*n and now() + 0.2 < stop:
                    _, sol = self.solve(min(1.3, 0.55*(stop-now())), keep=keep)
                    if sol:
                        seed = sol[0]
                    if a.best - lb < 1.e-4 or n > 10000:
                        return
        if now() + 0.15 < stop:
            self.solve(min(2.0, stop-now()), seed=seed)


class QuantityModel(Model):
    """Exact alternative when enumerating pack counts is too expensive.

    Each inventory variable is the unsold part of a prefix of lots,
    sorted by expiration date. FEFO gives positive_part(prefix - demand)
    for every prefix. Subtract the prefix expiring today before copying
    the survivors into tomorrow. The number of variables is independent
    of the pack-count domains, even if construction used a sparse grid.
    """

    def col(self, upper, seed, price=0, integer=True):
        self.upper.append(upper)
        return self.var(price, integer, seed)

    def __init__(self, a, nodes):
        self.a = a
        self.cap = MIP_COLS
        self.factor = 1
        self.cost, self.integer, self.start, self.upper = [], [], [], []
        self.lo, self.hi, self.begin, self.index, self.values = [], [], [0], [], []
        self.rep, self.nodes = a.rep, nodes
        self.rdec, self.edec = [], []
        self.fixed_r = self.fixed_e = a.empty
        self.offset = a.base
        self.y = {}
        reg, exp = {}, {}
        mult = [0] * a.end
        for b in range(1, a.end):
            mult[a.rep[b]] += 1
        for b in nodes:
            check_time()
            t = a.day[b]
            w = mult[b] * a.w[b]
            rv, ev, bysupplier = [], [], {}
            for j, p in enumerate(a.items):
                r = a.bounds.get((b, j, True), 0)
                e = a.bounds.get((b, j, False), 0)
                if r:
                    x = reg[b, j] = self.col(r, a.reg[b][j], w * p.regular)
                    self.rdec.append((x, b, (j,), (1,)))
                    bysupplier.setdefault(p.supplier, []).append((x, j))
                    rv.append((x, p.pv))
                if e:
                    if b not in self.y:
                        self.y[b] = self.col(1, any(a.exp[b]), w * a.ef)
                    x = exp[b, j] = self.col(e, a.exp[b][j], w * p.express)
                    self.edec.append((x, b, j, 1))
                    self.row([(x, 1), (self.y[b], -e)], -INF, 0)
                    ev.append((x, p.pv))
            self.row(rv, -INF, a.rc[t], True)
            if ev:
                y = self.y[b]
                self.row(ev + [(y, -a.ec[t])], -INF, 0, True)
                self.row([(x, 1) for x, _ in ev] + [(y, -1)], 0, INF)
            for sid, orders in bysupplier.items():
                s = a.sups[sid]
                total = sum(self.start[i] for i, _ in orders)
                on = self.col(1, total > 0, w * s.fee)
                terms = [(i, 1) for i, _ in orders]
                self.row(terms + [(on, -1)], 0, INF)
                for x, j in orders:
                    low = a.items[j].minimum
                    flag = on
                    if low > 1 and len(orders) > 1:
                        flag = self.col(1, self.start[x] > 0)
                        self.row([(flag, 1), (on, -1)], -INF, 0)
                    if low > 1:
                        self.row([(x, 1), (flag, -low)], 0, INF)
                    self.row([(x, 1), (flag, -self.upper[x])], -INF, 0)
                hi = sum(self.upper[i] for i, _ in orders)
                volume = min(a.items[j].pv for _, j in orders)
                if volume:
                    hi = min(hi, a.rc[t] // volume)
                threshold = max(1, s.threshold)
                if s.rebate and threshold <= hi:
                    # Split total into discounted and undiscounted packs.
                    z = self.col(1, total >= threshold)
                    u = self.col(hi, total if self.start[z] else 0, -w * s.rebate, False)
                    self.row([(u, 1), (z, -hi)], -INF, 0)
                    self.row([(u, 1), (z, -threshold)], 0, INF)
                    self.row(terms + [(u, -1)], 0, INF)
                    self.row(terms + [(u, -1), (z, threshold-1)], -INF, threshold-1)
        for b in nodes:
            if b * 2 >= a.end:
                path = [(self.y[b >> k], 1) for k in range(a.T) if b >> k in self.y]
                if len(path) > a.quota:
                    self.row(path, -INF, a.quota)

        cold = {b: [] for b in nodes}
        for j, p in enumerate(a.items):
            check_time()
            unit = p.pack
            for b in nodes:
                unit = math.gcd(unit, a.dem[2*b][j], a.dem[2*b+1][j])
                if unit == 1:
                    break
            pack = p.pack // unit
            space = p.volume * unit
            # Each triple stores the expiration day of the last lot
            # in the prefix, its linear expression, and an upper bound.
            incoming = {1: []}
            for b in nodes:
                check_time()
                t = a.day[b]
                prefix = incoming.pop(b)
                fresh = [(x, pack) for x in (reg.get((b >> p.lead, j)), exp.get((b, j)))
                         if x is not None]
                if fresh:
                    end = min(a.T, t + p.h - 1)
                    old, hi = prefix[-1][1:] if prefix else ([], 0)
                    if prefix and prefix[-1][0] == end:
                        prefix.pop()
                    hi += sum(self.upper[x] * k for x, k in fresh)
                    prefix.append((end, old + fresh, hi))
                if prefix:
                    cold[b].extend((i, k * space) for i, k in prefix[-1][1])
                weight = mult[b] * (a.w[b] // 2) * unit
                terminal = t + 1 == a.T
                for c in (2*b, 2*b+1):
                    dest = []
                    if not terminal and a.rep[c] == c:
                        incoming[c] = dest
                    if not prefix:
                        continue
                    demand = a.dem[c][j] // unit
                    expired = last = prev = None
                    for idx, (end, expr, hi) in enumerate(prefix):
                        if terminal and end > t and idx + 1 < len(prefix):
                            continue
                        if space:
                            hi = min(hi, a.room[b] // space)
                        if hi <= demand:
                            continue
                        remain = max(0, sum(self.start[i]*k for i, k in expr) - demand)
                        last = self.col(hi - demand, remain, integer=False)
                        row = [(i, -k) for i, k in expr] + [(last, 1)]
                        if demand == 0:
                            self.row(row, 0, 0)
                        else:
                            z = self.col(1, remain > 0)
                            self.row(row, -demand, INF)
                            self.row(row + [(z, demand)], -INF, 0)
                            self.row([(last, 1), (z, demand-hi)], -INF, 0)
                            if prev is not None:
                                self.row([(prev, 1), (z, -1)], -INF, 0)
                            prev = z
                        if end == t:
                            expired = last
                        elif not terminal:
                            nxt = [(last, 1)]
                            if expired is not None:
                                nxt.append((expired, -1))
                            dest.append((end, nxt, hi-demand))
                    for i, k in prefix[-1][1]:
                        self.cost[i] -= weight * p.lost * k
                    carry = p.hold + (p.expire if terminal else 0)
                    if last is not None:
                        self.cost[last] += weight * (p.lost + carry)
                    if expired is not None:
                        self.cost[expired] += weight * (p.expire - carry)
        for b in nodes:
            check_time()
            self.row(cold[b], -INF, a.room[b], True)
        factor = math.gcd(*self.cost) or 1
        self.mip_cost = [x // factor for x in self.cost]

    def decode(self, x):
        a = self.a
        reg = [r[:] for r in a.empty]
        exp = [r[:] for r in a.empty]
        for i, b, (j,), _ in self.rdec:
            reg[b][j] = round(x[i])
        for i, b, j, _ in self.edec:
            exp[b][j] = round(x[i])
        for b in range(1, a.end):
            if self.rep[b] != b:
                reg[b] = reg[self.rep[b]][:]
                exp[b] = exp[self.rep[b]][:]
        return reg, exp


def paired_prices(m, dual, margin, cutoff, stop, mask):
    """Compute stronger transition bounds in the product of two networks.

    For a pair of items from one supplier, column reduced costs are additive
    over their inventory arcs, express decisions and shared supplier menu.
    Charge negative reduced costs for omitting variables at their upper
    bounds. Every cost is then nonnegative. Combine only transitions with
    compatible menu quantities, propagating the remaining express quota.
    """
    a = m.a
    result = margin[:]
    priority = [INF] * len(m.cost)
    ed = {(b, j, e): i for i, b, j, e in m.edec}
    menus = {}
    for i, b, g, q in m.rdec:
        menus.setdefault((g, b), {})[q] = i
    total_bound = 0.
    charged = {}
    # Bound the total work, and avoid spending the budget on one product
    # network if there are several smaller suppliers still to process.
    budget = 1100000
    visits = 0
    size = {j: sum(len(arcs) for _, arcs in ls) for j, ls in m.layers.items()}
    groups = []
    for g in a.groups:
        if g[0] not in m.members:
            continue
        # For larger suppliers avoid a multiway state product. Price the
        # items separately and leave their shared order cost in the master.
        if len(g) > 2 or (len(g) == 2 and any(((j,), b) in menus for j in g for b in m.nodes)):
            groups.extend(((j,), True) for j in g)
        else:
            groups.append((g, False))
    groups.sort(key=lambda pair: math.prod(size[j] for j in pair[0]))
    for g, separate in groups:
        if now() >= stop or visits > budget:
            break
        check_time()
        layers = []
        variables = set()
        for j in g:
            trans = {}
            for b, arcs in m.layers[j]:
                check_time()
                offset = -sum(min(0., dual[i]) for i, *_ in arcs)
                offset -= sum(min(0., dual[ed[b, j, e]]) for e in a.E[b][j] if (b, j, e) in ed)
                bysrc = {}
                trans[b] = bysrc
                for i, u, v, z, q, e in arcs:
                    ie = ed.get((b, j, e))
                    variables.add(i)
                    if ie is not None:
                        variables.add(ie)
                    choices = bysrc.setdefault(u, [])
                    if margin[i] <= cutoff and (not e or mask is None or b in mask):
                        price = dual[i] + offset + (dual[ie] if ie is not None else 0.)
                        choices.append((i, ie, v, z, q, e, max(0., price)))
            layers.append(trans)
        if len(layers) == 1:
            layers.append({})
        menu = {}
        for b in m.nodes:
            tbl = menus.get((g, b), {})
            if separate and not tbl:
                menu[b] = None
                continue
            fee = -sum(min(0., dual[i]) for i in tbl.values())
            menu[b] = {(0, 0): (None, fee)}
            for qs, i in tbl.items():
                variables.add(i)
                if margin[i] <= cutoff:
                    menu[b][qs if len(qs) == 2 else (qs[0], 0)] = (i, max(0., dual[i] + fee))
        dummy = [(None, None, None, None, 0, 0, 0.)]

        def choices(j, b, u):
            layer = layers[j].get(b)
            if layer is None:
                return dummy
            if u is None:
                return next(iter(layer.values()), ())
            return layer.get(u, ())

        # One state per pair of morning inventories and remaining quota.
        # Flow copies to both descendants with the updated quota.
        root = (None, None, a.quota)
        network = {1: {root: []}}
        cap = min(budget, visits + 155000)
        overflow = False
        for b in m.nodes:
            if not (b & 15):
                check_time()
            left = 2 * b
            nonterminal = left < a.end
            if nonterminal:
                network[left] = L = {}
                both = m.rep[left + 1] == left + 1
                if both:
                    network[left + 1] = R = {}
            for num, ((u, v, k), out) in enumerate(network[b].items()):
                if not num & 1023:
                    check_time()
                second = choices(1, b, v)
                for i, ei, li, ri, q, e, c in choices(0, b, u):
                    visits += len(second)
                    if visits > cap:
                        overflow = True
                        break
                    for j, ej, lj, rj, r, f, d in second:
                        if not k and (e or f):
                            continue
                        mode = menu[b].get((q, r)) if menu[b] is not None else (None, 0.)
                        if mode is None:
                            continue
                        order, cost = mode
                        price = c + d + cost
                        if price > cutoff:
                            continue
                        l = z = None
                        if nonterminal:
                            rem = min(k - int(bool(e or f)), a.T - a.day[b] - 1)
                            l = (li, lj, rem)
                            L.setdefault(l, [])
                            if both:
                                z = (ri, rj, rem)
                                R.setdefault(z, [])
                        out.append((price, l, z, (i, ei, j, ej, order)))
                if overflow:
                    break
            if overflow or now() >= stop:
                overflow = True
                break
        if overflow:
            continue
        down = {}
        for b in reversed(m.nodes):
            check_time()
            future = down[b] = {}
            for num, (state, out) in enumerate(network[b].items()):
                if not num & 1023:
                    check_time()
                val = INF
                for price, l, z, ids in out:
                    if l:
                        price += down[2 * b][l]
                    if z:
                        price += down[2 * b + 1][z]
                    val = min(val, price)
                future[state] = val
        base = down[1][root]
        if base >= cutoff:
            continue
        total_bound += base
        above = {b: {} for b in m.nodes}
        above[1][root] = 0.
        path = {b: {} for b in m.nodes}
        path[1][root] = 0.
        best = dict.fromkeys(variables, INF)
        for b in m.nodes:
            check_time()
            for num, (state, out) in enumerate(network[b].items()):
                if not num & 1023:
                    check_time()
                if state not in above[b]:
                    continue
                before = above[b][state]
                prefix = path[b][state]
                for price, l, z, ids in out:
                    full = before + price
                    if l:
                        full += down[2 * b][l]
                    if z:
                        full += down[2 * b + 1][z]
                    if full > cutoff:
                        continue
                    # An expensive change higher up can force different
                    # stock at every descendant. Rank these continuations
                    # by their own incremental loss, inheriting the largest
                    # loss per path along the prefix.
                    bump = max(prefix, (full - before - down[b][state]) / (a.w[b] * m.mult[b]))
                    for i in ids:
                        if i is not None:
                            if full < best[i]:
                                best[i] = full
                            if bump < priority[i]:
                                priority[i] = bump
                    if l:
                        side = above[2 * b]
                        side[l] = min(side.get(l, INF), full - down[2 * b][l])
                        route = path[2 * b]
                        route[l] = min(route.get(l, INF), bump)
                    if z:
                        side = above[2 * b + 1]
                        side[z] = min(side.get(z, INF), full - down[2 * b + 1][z])
                        route = path[2 * b + 1]
                        route[z] = min(route.get(z, INF), bump)
        for i, d in best.items():
            result[i] = max(margin[i], d)
            charged[i] = base
    return [d - charged.get(i, 0.) for i, d in enumerate(result)], total_bound, priority


def rounded_dates(m, x):
    """Project fractional express days onto the path quotas.

    Rounding orders independently can change the quota in many subtrees.
    A tree knapsack minimizes path-weighted squared distance on the
    opening indicators. Each child gets its own copy of the remainder.
    """
    a = m.a
    if not m.y:
        return set()
    dp = {}
    choices = {}
    empty = [0.0] * (a.quota + 1)
    for b in reversed(m.nodes):
        if not b & 127:
            check_time()
        left, right = dp.get(2*b, empty), dp.get(2*b+1, empty)
        v = [l+r for l, r in zip(left, right)]
        pick = [False] * len(v)
        if b in m.y:
            profit = (2.0 * x[m.y[b]] - 1.0) * a.w[b] * m.mult[b]
            if profit > 0:
                for k in range(a.quota, 0, -1):
                    if profit + v[k-1] > v[k]:
                        v[k] = profit + v[k-1]
                        pick[k] = True
        dp[b] = v
        choices[b] = pick
    dates = set()
    rem = {1: a.quota}
    for b in m.nodes:
        k = rem[b]
        if choices[b][k]:
            dates.add(b)
            k -= 1
        rem[2*b] = rem[2*b+1] = k
    return dates


def round_orders(m, x, stop):
    """Convert fractional inventory policies to a feasible order plan.

    Project the express schedule first. Project regular quantities in
    supplier groups, respecting the volume budget at each release.
    Orders on the LP support can nevertheless overflow storage when
    rounded. Reduce fresh deliveries at the first overfull morning,
    charging for all affected scenarios, then recompute the local menus.
    """
    a = m.a
    dates = m.express_schedule(x)
    dist = {}
    for i, b, g, qs in m.rdec:
        if x[i] > 1e-6:
            dist.setdefault((b, True, g), []).append((qs, x[i]))
    for i, b, j, q in m.edec:
        if b in dates and x[i] > 1e-6:
            prob = x[i] / max(x[m.y[b]], x[i])
            dist.setdefault((b, False, (j,)), []).append(((q,), prob))
    reg = [r[:] for r in a.empty]
    exp = [r[:] for r in a.empty]
    groups = {}
    fixed = {}
    for (b, ordinary, g), actions in dist.items():
        check_time()
        if len(actions) == 1 and actions[0][1] >= 0.999999:
            # Integral decisions belong to the support on every path.
            qs = actions[0][0]
            row = (reg if ordinary else exp)[b]
            for j, q in zip(g, qs):
                row[j] = q
            v = sum(q*a.items[j].pv for q, j in zip(qs, g))
            fixed[b, ordinary] = fixed.get((b, ordinary), 0) + v
            continue
        groups.setdefault((b, ordinary), []).append(g)
        mean = [sum(qs[k]*prob for qs, prob in actions) for k in range(len(g))]
        prices = [a.items[j].pack * (a.items[j].lost + a.items[j].expire) for j in g]
        opts = [(0, 0, (0,)*len(g))]
        for qs, prob in actions:
            vol = sum(q*a.items[j].pv for q, j in zip(qs, g))
            # Encourage the quantities near the fractional allocation
            # without dropping small positive fractions wholesale.
            val = sum(c*(z*z - (q-z)**2 + 0.30*min(q,z))
                      for q, z, c in zip(qs, mean, prices))
            opts.append((round(1.e4*val), vol, qs))
        dist[b, ordinary, g] = opts
    for (b, ordinary), gs in groups.items():
        if now() > stop:
            return
        menus = [dist[b, ordinary, g] for g in gs]
        cap = (a.rc if ordinary else a.ec)[a.day[b]] - fixed.get((b, ordinary), 0)
        if cap < 0:
            return
        row = (reg if ordinary else exp)[b]
        for g, menu, choice in zip(gs, menus, knapsack(menus, cap)):
            for j, q in zip(g, menu[choice][2]):
                row[j] = q
    for b in range(1, a.end):
        u = m.rep[b]
        if b != u:
            reg[b], exp[b] = reg[u][:], exp[u][:]
    h = Search(a, reg, exp)
    for b in range(1, a.end):
        while h.room[b] < 0:
            if now() >= stop:
                return
            check_time()
            best = None
            for j, p in enumerate(a.items):
                if not p.pv:
                    continue
                for ordinary, v, matrix in ((False, b, h.e), (True, b >> p.lead, h.r)):
                    prev = matrix[v][j]
                    if not prev:
                        continue
                    amount = min(prev, (-h.room[b]+p.pv-1)//p.pv)
                    left = prev-amount
                    if ordinary and left < p.minimum:
                        left = 0
                    gain, _ = h.effect(j, v, ordinary, left)
                    if ordinary:
                        count = sum(q for k,q in enumerate(matrix[v])
                                    if a.items[k].supplier == p.supplier)
                        s = a.sups[p.supplier]
                        gain += a.w[v]*(discount(s,count-prev+left)-discount(s,count))
                    elif not left and sum(matrix[v]) == prev:
                        gain += a.ef*a.w[v]
                    key = (-gain/min(-h.room[b], (prev-left)*p.pv), -gain, j, v, ordinary, left)
                    if best is None or key < best:
                        best = key
            if best is None:
                return
            _, _, j, v, ordinary, q = best
            h.effect(j, v, ordinary, q, True)
            (h.r if ordinary else h.e)[v][j] = q
    a.save(h.r, h.e)
    # Refill any space left over by the projection. The day mask is
    # path feasible even if an initially empty express row is opened.
    for b in range(a.B, 0, -1):
        if now() >= stop:
            break
        if b in dates:
            h.optimize(b, False)
        if a.menus[b]:
            h.optimize(b, True)
    a.save(h.r, h.e)


def encode_policy(m):
    """Recover all selected inventory transitions for a fresh MIP start."""
    import numpy as np

    a = m.a
    z = [0] * len(m.cost)
    for b, i in m.y.items():
        z[i] = int(any(a.exp[b]))
    for i,b,g,qs in m.rdec:
        z[i] = int(all(a.reg[b][j] == q for j,q in zip(g,qs)))
    for i,b,j,e in m.edec:
        z[i] = int(a.exp[b][j] == e)
    for j,layers in m.layers.items():
        check_time()
        state = {}
        for b,arcs in layers:
            src = state.pop(b, None)
            source = b >> m.shift[j]
            q0, e0 = a.reg[source][j], a.exp[b][j]
            for i,u,l,r,q,e in arcs:
                if q0 == q and e0 == e and (src is None or u == src):
                    z[i] = 1
                    if l:
                        state[2*b] = l
                    if r:
                        state[2*b+1] = r
                    break
            else:
                return None
    # Split supplier indicators and a changed pack grid can prevent a
    # complete encoding. In that case do not offer the start to HiGHS.
    if m.offset + sum(c for c,v in zip(m.cost,z) if v) != a.best:
        return None
    ptr,idx,val,lo,hi,_ = m._matrix
    sums = np.empty(len(idx)+1)
    sums[0] = 0.
    np.cumsum(np.asarray(z)[idx]*val, out=sums[1:])
    activity = np.diff(sums[ptr])
    return z if np.all((lo <= activity) & (activity <= hi)) else None


def restrict_flow(m, keep, openings):
    """Remove inventory states unreachable after the date and order fixings."""
    for b,i in m.y.items():
        if b not in openings:
            keep[i] = False
    exp = {}
    for i,b,j,e in m.edec:
        if not keep[m.y[b]]:
            keep[i] = False
        if keep[i]:
            exp[b,j,e] = i
    regular = set()
    for i,b,g,qs in m.rdec:
        if keep[i]:
            regular.update((b,j,q) for j,q in zip(g,qs) if q)
    used_r = set()
    used_e = set()
    for j,layers in m.layers.items():
        reach = {}
        # A choice must have a continuation in BOTH demand branches.
        # Closing a date can remove every exit from an inventory state.
        # Trace that loss back to the releases before computing forward
        # reachability. An omitted propagation layer is unconstrained.
        viable = {}
        for b,arcs in reversed(layers):
            check_time()
            source = b >> m.shift[j]
            for i,u,l,r,q,e in arcs:
                ok = (keep[i] and (not e or (b,j,e) in exp)
                      and (not q or (source,j,q) in regular)
                      and viable.get(l,True) and viable.get(r,True))
                keep[i] = ok
                viable[u] = ok or viable.get(u,False)
        for b,arcs in layers:
            check_time()
            source = b >> m.shift[j]
            for i,u,l,r,q,e in arcs:
                ok = keep[i] and reach.get(u, True)
                keep[i] = ok
                if ok:
                    if q:
                        used_r.add((source,j,q))
                    if e:
                        used_e.add((b,j,e))
                if l:
                    reach[l] = ok or reach.get(l, False)
                if r:
                    reach[r] = ok or reach.get(r, False)
    for key,i in exp.items():
        if key not in used_e:
            keep[i] = False
    for i,b,g,qs in m.rdec:
        if keep[i] and any(q and (b,j,q) not in used_r for j,q in zip(g,qs)):
            keep[i] = False
    return keep


def schedule_lns(m, lp, margin, weight, unit, eps, stop):
    """Adaptive fix-and-optimize around the fractional and incumbent schedules.

    First price the network conditional on one feasible express calendar.
    Reopen competing dates in connected subtrees, allowing all upstream
    suppliers to reschedule their deliveries. Alternate with unrestricted
    dates and adapt the reduced-cost radius to progress and solve effort.
    """
    a = m.a
    x, _, lb = lp
    n = len(x)
    rng = random.Random(8723)
    all_days = set(m.y)
    dates = m.express_schedule(x)
    seed = encode_policy(m)
    stalls = 0
    # Scale each cutoff by the number of paths affected by the order.
    # Keep the incumbent and LP support even outside that neighborhood.
    def repair(opened, point, prices, radius, bound, budget, ranks=None):
        nonlocal seed, stalls
        check_time(0.6)
        if stop - now() < 0.25:
            return False, False
        start = a.best
        compatible = seed is not None and all(not seed[i] or b in opened for b,i in m.y.items())
        gap = max(0., start-bound)+eps
        mask = [
            v > 1.e-6 or (compatible and seed[i] > 0.5) or
            d <= min(gap, radius*unit*w+eps)
            for i,(v,d,w) in enumerate(zip(point,prices,weight))
        ]
        if ranks is not None:
            # A high-weight release may also determine the dispositions
            # of many much lower-weight arrivals. Protect whole chains.
            mask = [k or (r <= radius*unit+eps and d <= gap)
                    for k,r,d in zip(mask,ranks,prices)]
        exact = (ranks is None and opened == all_days and
                 all(k or d > gap for k,d in zip(mask,prices)))
        restrict_flow(m,mask,opened)
        size = sum(mask)
        if size > MIP_COLS or sum(k and z for k,z in zip(mask,m.integer)) > MIP_INTS:
            return False, False
        solved, sol = m.solve(min(budget, stop-now()), keep=mask, seed=seed if compatible else None)
        if sol and sol[2] == a.best:
            seed = sol[0]
        elif a.best < start:
            seed = encode_policy(m)
        stalls = 0 if a.best < start else stalls + 1
        return solved, (exact and solved) or a.best-lb+eps < 1

    priced_dive = False
    if dates and dates != all_days and stop-now() > 0.6:
        # Closing unsupported dates can make downstream states unreachable.
        # Recalculate opportunity costs in this smaller LP.
        live = restrict_flow(m,[True]*n,dates)
        ok, result = m.solve(min(2.6, 0.24*(stop-now())), relax=True, keep=live)
        if ok and result:
            y, prices, fixed_lb = result
            if all(not i or abs(v-round(v)) < 1.e-6 for i,v in zip(m.integer,y)):
                if a.save(*m.decode(y)):
                    seed = y
                if a.best-lb+eps < 1:
                    return True
            else:
                conditional = m.margins(prices)
                ranks = None
                # Price the two inventory flows of a supplier jointly on
                # the projected calendar. These conditional prices never
                # enter the stopping bound or constrain later calendars.
                if (not m.on_receipt and stop-now() > 0.9 and
                        a.best > fixed_lb + 1-eps and sum(live) <= 28000):
                    until = now()+min(.52,.17*(stop-now()))
                    conditional, _, ranks = paired_prices(
                        m, prices, conditional, min(4*unit*a.end,a.best-fixed_lb)+eps,
                        until, dates)
                for radius in ((0.20,0.48,1.0) if ranks else (0.16,0.52,1.12)):
                    if stop-now() < 0.45 or a.best-fixed_lb+eps < 1:
                        break
                    done, proven = repair(dates,y,conditional,radius,fixed_lb,0.85+radius,ranks)
                    if proven:
                        return True
                    if done and ranks and 0 <= a.best-fixed_lb <= .55*unit*a.end+eps:
                        priced_dive = True
                        break
                    if not done or stalls >= 2:
                        break
    # Relax the calendar at points where its LP and discrete policies
    # disagree. Roots at different depths give overlapping repairs.
    priority = [0.0]*a.end
    for b,i in m.y.items():
        priority[b] = a.w[b]*m.mult[b]*(0.04+abs(x[i]-bool(any(a.exp[b]))))
    for b in reversed(m.nodes):
        priority[b>>1] += priority[b]
    roots = [b for b in m.nodes if b > 1 and 2*b < a.end and priority[b] > 0]
    roots.sort(key=lambda b: -priority[b]*(0.8+0.4*rng.random()))
    radius = 0.225 if priced_dive else 0.18
    stalls = 0
    trials = 0
    for trial in range(10):
        if stop-now() < 0.48:
            break
        check_time(0.6)
        opened = all_days
        local = roots and trial % 3 != 0
        if local:
            root = roots.pop(0)
            opened = {b for b in m.y if any(a.exp[b]) or
                      (a.day[b]>=a.day[root] and b >> (a.day[b]-a.day[root]) == root)}
        old = a.best
        done, proven = repair(opened,x,margin,radius,lb,1.25 if local else 1.8)
        trials += 1
        if proven:
            return True
        if done:
            radius = min(1.5, radius*(1.8 if old == a.best else 1.25))
        else:
            radius = max(0.025, radius*0.6)
        # The unrestricted LP supplies a global gap even though a dive
        # by itself only optimizes a restricted set of supplier paths.
        if (stalls >= 3 or (priced_dive and not local and done and stalls)) and a.near_bound():
            m.converged = True
            break
        if (stalls >= 5 or (trials >= 3 and radius <= 0.04)) and old == a.best:
            break
    return False


def joint_repair(m, x, dual, margin, seed, weight, unit, lb, eps, stop):
    """Repair the LP date pattern with both products of a supplier free.

    Price entire policies, including changes in the pipeline below an
    order. Widen the core first by total loss over the tree and then
    by cost per affected path. Re-open all dates in the outer search.
    """
    a = m.a
    supported = m.express_schedule(x)
    dates = rounded_dates(m, x)
    if not dates or dates <= supported:
        dates = supported or {b for i, b, _, _ in m.edec if seed[i] > 0.5}
    mask = dates if dates and len(dates) < len(m.y) else None
    budget = unit * math.sqrt(a.end)
    # A loose initial solution can make the product networks prohibitively
    # wide. Only this heuristic neighborhood uses the smaller price limit.
    gap = min(max(0., a.best - lb), 3.5 * budget) + eps
    until = now() + min(2.0, 0.24 * (stop - now()))
    regret, base, rank = paired_prices(m, dual, margin, gap, until, mask)
    size = 0
    compatible = mask is None or all(b in mask or seed[i] < 0.5 for i, b, _, _ in m.edec)
    # On a reasonably compact model start directly with a joint repair.
    # On a wide one obtain a cheap feasible rounding first.
    steps = [(0.65, 0.), (0.95, 0.15), (1.30, 0.30)]
    if len(m.cost) > 40000 or a.best - lb > 0.025 * abs(a.best):
        steps.insert(0, (0.18, 0.))
    for scale, width in steps:
        check_time(0.5)
        left = stop - now()
        if left < 0.48:
            break
        cap = min(max(0., a.best - lb - base) + eps, scale * budget + eps)
        limit = unit * width
        # Keep compatible incumbent paths when the prices move. If the
        # date pattern has changed the old seed is no longer a feasible
        # completion, and its decisions can crowd out useful alternatives.
        choices = [
            (compatible and s > 0.5) or d <= cap or (width > 0 and (r <= limit or d <= limit * w * 0.7))
            for d, r, w, s in zip(regret, rank, weight, seed)
        ]
        if not width and scale >= 0.5:
            # A low aggregate regret on a late day can still represent
            # many bad purchases on the few paths reaching that day.
            # Require a cheap prefix in either of the two pricing DPs.
            path_limit = 0.2 * unit
            opening_set = mask if mask is not None else set(m.y)
            prefix = m.policy_core(dual, margin, opening_set, seed, path_limit, eps)
            choices = [ok and (pre or r <= path_limit or d <= eps)
                       for ok, pre, r, d in zip(choices, prefix, rank, regret)]
        if width:
            # When the paired networks overflow, or an LP opening is
            # ambiguous, include low-cost continuations from the
            # single-item policy search. They can run through a different
            # opening pattern than the closest-integer quota schedule.
            opened = supported | dates | {b for b, i in m.y.items() if seed[i] > 0.5}
            if width >= 0.3:
                opened.update(b for b, i in m.y.items() if x[i] > 1e-6)
            extra = m.policy_core(dual, margin, opened, seed, limit, eps)
            choices = [u or v for u, v in zip(choices, extra)]
            compatible = True
        else:
            opened = mask
        if opened is not None:
            for b, i in m.y.items():
                choices[i] = b in opened
        count = sum(choices)
        if count <= size:
            continue
        size = count
        old = a.best
        opt, solution = m.solve(min(left * 0.52, 0.75 + 2.2 * scale), keep=choices, seed=seed)
        if solution and (a.best < old or solution[2] <= a.best + eps):
            seed = solution[0]
            compatible = True
        if a.best - lb + eps < 1:
            break
        # Only a stopping criterion for the heuristic. An LP with
        # dates or inventory transitions removed is not a global bound.
        if (opt and solution and scale >= 0.5 and a.complete and len(m.cost) >= 14000
                and 0 <= a.best - lb <= min(0.001 * abs(a.best), 0.5 * unit * a.end)):
            m.converged = True
            break
        if width and old == a.best and a.near_bound():
            break
    return seed


def solve_model(m, stop, global_model):
    """Solve an extensive form outright or grow a core from its relaxation."""
    a = m.a
    n = len(m.cost)
    if n == 0:
        return True
    left = stop - now()
    if left < 0.25:
        return False
    if not m.partial:
        # Allow a larger temporary network than the one passed to
        # HiGHS. Cut on complete history prices before the LP when
        # transitions are the bottleneck, leaving small models exact.
        # Many item-node pairs require at least one state and a few
        # associated columns even in the seed. Budget the alternatives
        # separately so a wide tree is not fixed to the incumbent.
        fixed = len(m.rdec) + len(m.edec) + sum(map(len, m.layers.values()))
        # Coarse budgets keep millisecond variation in construction
        # from changing the order alternatives in the LP.
        allowance = 2000 * round((fixed + 10100 * math.sqrt(left))/2000)
        # Big unconditioned networks have very degenerate LP bases. Reserve
        # time for pricing with the rounded schedule and for tree repairs.
        limit = min(30000, max(16000, allowance))
        screen = not global_model or n > 32000 or n > 6500 * left
        m.reprice(limit if screen and n > limit else None)
        n = len(m.cost)
    if n < 3600 and sum(m.integer) < 360:
        seed = None
        if not m.on_receipt and not m.partial and not m.restricted and len(m.nodes) < a.B and left > 1.5:
            # Repeated scenarios give many tied plans. Find a starting
            # solution on low-regret supplier paths, then expose the
            # (implicitly integral) state transitions to MIP branching.
            opt, lp = m.solve(min(1., left * 0.15), relax=True)
            if opt and lp:
                x, dual, lb = lp
                eps = max(0.001, abs(lb)*1e-7)
                if all(not k or min(abs(v), abs(v-1)) < 1e-6 for k, v in zip(m.integer, x)):
                    a.save(*m.decode(x))
                    if a.best - lb < eps:
                        return True
                gap = max(0., a.best - lb) + eps
                margin = m.margins(dual)
                radius = 2 * max(1, statistics.median(p.regular for p in a.items)) * math.sqrt(a.end)
                regret, _, _ = paired_prices(m, dual, margin, gap, min(stop, now()+0.25), None)
                keep = [d <= min(radius, gap) for d in regret]
                if not all(keep) and now()+0.5 < stop:
                    _, sol = m.solve(min(0.5, (stop-now())*0.25), keep=keep)
                    if sol:
                        seed = sol[0]
            m.integer = [1]*n
            if hasattr(m, "_matrix"):
                del m._matrix
        return m.solve(min(stop - now(), 12.0), seed=seed)[0]
    # On a restricted neighborhood do not spend most of the available
    # time on a relaxation which might be larger than the next one.
    share = 0.74 if global_model and n > 25000 else 0.52
    lp_time = min(left * share, max(1.0, 0.00025 * n))
    opt, lp = m.solve(lp_time, relax=True)
    if not opt or not lp:
        if n < 14500 and stop > now() + 0.5:
            return m.solve(min(stop - now(), 12.0))[0]
        return False
    x, dual, lb = lp
    eps = max(0.001, abs(lb) * 1e-7, max(map(abs, m.cost)) * 1e-6)
    if global_model and not m.restricted and a.complete:
        a.relaxation = lb - eps
    if all(not k or min(abs(v), abs(v - 1)) < 1e-6 for k, v in zip(m.integer, x)):
        a.save(*m.decode(x))
        if a.best - lb < eps:
            return True
    if (not m.partial and n >= 3200 and a.best - lb > 0.001*abs(a.best)
            and now() + 0.5 < stop):
        before_round = a.best
        round_orders(m, x, min(stop - 0.3, now() + min(1.4, 0.21*(stop-now()))))
        # The rounded incumbent can use inventory transitions which were
        # screened out of the first LP. Rebuild around the new calendar
        # so those policies can compete on all histories simultaneously.
        if (global_model and m.restricted and a.best < before_round and
                0 < a.quota < a.T and stop-now() > 2.2 and
                sum(any(a.exp[b]) for b in m.nodes) < .8*len(m.y)):
            cap = min(m.cap, max(2*n, int(14000*(stop-now()))))
            until = now()+min(4.5, .48*(stop-now()))
            if price_calendar(a,type(m),m.nodes,cap,until):
                return False
        if a.best - lb + eps < 1:
            return True
    margin = m.margins(dual)
    # Relative to typical pack cost, allow more absolute deviation near
    # the root, where one order supplies many paths.
    unit = max(1.0, statistics.median(a.items[j].regular for j in m.active))
    weight = [1] * n
    for layers in m.layers.values():
        for b, arcs in layers:
            check_time()
            for i, *_ in arcs:
                weight[i] = a.w[b] * m.mult[b]
    for i, b, _, _ in itertools.chain(m.rdec, m.edec):
        weight[i] = a.w[b] * m.mult[b]
    for b, i in m.y.items():
        weight[i] = a.w[b] * m.mult[b]
    seed = m.start
    last = -1
    stale = 0
    if not m.partial and n >= 3200 and stop-now() > 0.65:
        until = min(stop, now()+min(10.,0.66*(stop-now())))
        if schedule_lns(m,lp,margin,weight,unit,eps,until):
            return True
        if m.converged:
            return False
        seed = encode_policy(m) or seed
    # A small positive reduced cost is a heuristic cutoff. The entire gap
    # to the incumbent is a safe cutoff for the final branch and bound.
    pair_search = not m.on_receipt and not m.partial and stop - now() >= 1.3 and n >= 7000
    if pair_search and abs(a.best - lb) > 0.1 * unit:
        seed = joint_repair(m, x, dual, margin, seed, weight, unit, lb, eps, stop)
        if a.best - lb + eps < 1:
            return True
        if m.converged:
            return False
    # Keep the fine steps of the single-product search. A tight first
    # neighborhood cheaply determines whether the LP support is usable.
    steps = (0.05, 0.17, 0.36, 0.85) if n > 15000 else (0.13, 0.55)
    if abs(a.best - lb) <= 0.1 * unit:
        steps = ()
    # For the intermediate solves include whole chains of cheap
    # transitions. A pure absolute reduced-cost filter can remove
    # descendants of an early release solely because they have less
    # probability mass than the ancestor. This extra set only widens
    # the neighborhood. The final solve uses the unnormalized bounds.
    openings = m.express_schedule(x) if steps else set()
    for stage, f in enumerate((*steps, INF)):
        check_time(0.5)
        left = stop - now()
        if left < 0.35:
            break
        gap = max(0.0, a.best - lb) + eps
        keep = [
            d <= min(gap, f * unit * w + eps) or s > 0.5 or v > 1e-5
            for d, w, s, v in zip(margin, weight, seed, x)
        ]
        if f != INF:
            openings.update(b for b, i in m.y.items() if seed[i] > 0.5)
            if stage:
                openings.update(b for b, i in m.y.items() if x[i] > 1e-6)
            if stage >= 2:
                openings.update(m.y)
            chains = m.policy_core(dual, margin, openings, seed, f * unit, eps)
            keep = [k or (chain and d <= gap) for k, chain, d in zip(keep, chains, margin)]
        exact = f == INF or all(k or d > gap for k, d in zip(keep, margin))
        if not exact and sum(keep) <= last:
            continue
        last = sum(keep)
        if not exact and stale >= 2 and global_model and a.near_bound():
            break
        if exact:
            batch = min(left, 12.0)
            if global_model and stale and a.near_bound():
                batch = min(left, max(2., 0.065 * (deadline - t0)))
        else:
            batch = min(left * 0.35, (1.1 + f * 5.5) if global_model else 1.5)
        previous = a.best
        opt, sol = m.solve(batch, keep=keep, seed=seed)
        if sol:
            seed = sol[0]
        if opt and exact:
            return True
        if a.best - lb + eps < 1:
            return True
        stale = stale + 1 if a.best == previous else 0
    return False


def refine_grid(a):
    # Very large pack-count ranges are sampled. With an incumbent in
    # hand, add much finer alternatives around its order quantities.
    for _ in range(3):
        check_time(0.75)
        prev = a.best
        for b in range(1, a.end):
            for j in range(a.N):
                for reg, plan in ((True, a.reg), (False, a.exp)):
                    if plan[b][j]:
                        a.centers[b, j, reg] = plan[b][j]
        prepare(a)
        try:
            m = Model(a, maxcols=45000)
            solve_model(m, min(now() + 8, deadline - 0.45), False)
        except TooBig:
            break
        if a.best == prev:
            break


def terminal_regions(a, target):
    """Partition the tree at a frontier with manageable continuation MIPs.

    Once the prefix is fixed, these subtrees share no capacities, even
    when the quota is binding. Include all suppliers and opening dates
    together in each region. Split a difficult branch independently of
    its sibling, according to the number of remaining release choices.
    """
    work = [0] * (2*a.end)
    for b in range(a.B, 0, -1):
        check_time()
        own = sum(len(menu)-1 for _, menu, _ in a.menus[b])
        own += sum(len(options)-1 for options in a.E[b])
        work[b] = own + work[2*b] + work[2*b+1]
    frontier = [1]
    roots = []
    while frontier:
        check_time()
        b = frontier.pop()
        if not work[b]:
            continue
        if (work[b] > target or b == 1) and 2*b < a.end:
            frontier.extend((2*b, 2*b+1))
        else:
            roots.append(b)
    # First explore high-probability regions where some, but not all,
    # express days are still available. They offer the most date swaps.
    def priority(b):
        depth = a.T - a.day[b]
        used = sum(any(a.exp[b >> k]) for k in range(1, a.day[b]+1))
        flexible = 0 < a.quota-used < depth
        return (flexible, a.w[b], work[b])
    roots.sort(key=priority, reverse=True)
    return roots


def tree_repair(a, stop, rng, iteration, tight, retime=False, partition=False):
    """Destroy connected decision sets, retaining the rest of the policy.

    Near the root, concentrate on switching a date with its children.
    Deeper regions can include more layers. Alternate between re-timing
    express and holding the date pattern while rebalancing regular orders.
    """
    history = Search(a)
    roots = [b for b in range(1, a.end // 2)
             if a.rep[b] == b and (a.menus[b] or any(a.exp[b]))]
    target = 700 if tight else 950
    if partition:
        roots = terminal_regions(a, target * (1 + iteration % 3))
    elif retime:
        # Focus on moving the last express opportunity one day either
        # way. The alternative children can allocate it independently.
        roots = [b for b in roots if bool(any(a.exp[b])) != bool(any(a.exp[b*2]) or any(a.exp[b*2+1]))]
        roots.sort(key=lambda b: -a.w[b])
    elif iteration:
        rng.shuffle(roots)
        roots.sort(key=lambda b: -(a.w[b] ** 0.55) * (0.25 + rng.random()))
    else:
        roots.sort(key=lambda b: (not any(a.exp[b]), -a.w[b]))
    quiet = 0
    for root in roots:
        if now() + 0.48 >= stop:
            break
        check_time(0.6)
        mask = None
        if not partition and iteration % 3 == 1:
            mask = {b for b in range(1, a.end) if any(a.exp[b])}
        region = set()
        actions = 0
        for t in range(a.T - a.day[root]):
            if retime and t >= 2:
                break
            band = range(root << t, (root + 1) << t)
            count = sum(len(opts) - 1 for b in band for _, opts, _ in a.menus[b])
            count += sum(len(v) - 1 for b in band if mask is None or b in mask for v in a.E[b])
            if not partition and t >= 2 and actions + count > target:
                break
            actions += count
            region.update(band)
        if not actions or actions > 7000 or now() + .32 >= stop:
            continue
        # Avoid a repeat of the unrestricted model at the root.
        if len(region) == a.B and mask is None and a.T > 2:
            region = {b for b in region if b * 2 < a.end}
        try:
            m = Model(a, expmask=mask, maxcols=18000, window=(history, root, region))
        except TooBig:
            target = max(180, int(target * 0.6))
            continue
        size = len(m.cost)
        if size > 14000:
            target = max(180, int(target * 0.72))
        elif size < 4000:
            target = min(2500, int(target * 1.3))
        old = a.best
        batch = min(2.0 if partition else 3.5, 0.65 + size / 4000)
        solved = solve_model(m, min(stop, now() + batch), False)
        if solved and mask is None and len(region) == a.B and a.complete:
            return True
        del m
        if a.best != old:
            quiet = 0
            history.synchronize(region, old)
        else:
            quiet += 1
        if quiet >= 3 and a.near_bound():
            break
    return False


def stream_orders(a):
    """Construct in breadth-first order without storing action menus.

    For exceptionally large instances, rank orders by the two demand
    outcomes on each possible morning of receipt. Before committing,
    propagate the change through every affected subtree. This needs only
    one order's storage profile at a time.
    """
    h = Search(a, a.empty, a.empty)
    quotas = [a.quota] * a.end
    reserve = 0.5 + a.B * a.N * 0.000005
    checkpoint = now()
    dirty = False
    for b in range(1, a.end):
        if now() + reserve >= deadline:
            break
        t = a.day[b]
        for reg in (False, True):
            if (not reg and not quotas[b]) or (reg and t+1 == a.T):
                continue
            cap = a.rc[t] if reg else min(a.ec[t], h.room[b])
            if cap <= 0:
                continue
            offers = []
            for j, p in enumerate(a.items):
                if not j & 127:
                    check_time()
                lag = p.lead if reg else 0
                low = p.minimum if reg else 1
                if t + lag >= a.T or low * p.pv > cap:
                    continue
                first, stop = b << lag, (b+1) << lag
                d = sum(a.dem[k][j] for k in range(first*2, stop*2))
                if not d:
                    continue
                # Approximate the amount that will be sold immediately.
                mean = d / (2*(stop-first))
                if not reg:
                    mean -= p.pack * h.r[b >> p.lead][j] + sum(v for _, v in h.stock[b][j])
                if mean <= 0:
                    continue
                q = max(low, round(mean / p.pack))
                price = (p.regular - a.sups[p.supplier].rebate) if reg else p.express
                value = min(q*p.pack, mean)*p.lost - price*q
                offers.append((-value / max(1, q*p.pv), j, q, low))
            used = {}
            row = (h.r if reg else h.e)[b]
            savings = 0
            for _, j, q, low in sorted(offers):
                check_time()
                p = a.items[j]
                if p.pv:
                    q = min(q, cap // p.pv)
                if q < low:
                    continue
                sup = a.sups[p.supplier]
                prev = used.get(p.supplier, 0)
                for size in (q, low) if q > low else (q,):
                    gain, room = h.effect(j, b, reg, size)
                    if reg:
                        gain += a.w[b] * (discount(sup, prev+size) - discount(sup, prev))
                    if gain <= 0 or any(v > h.room[k] for k, v in room.items()):
                        continue
                    h.effect(j, b, reg, size, True)
                    row[j] = size
                    cap -= size*p.pv
                    used[p.supplier] = prev+size
                    savings += gain
                    break
                if cap == 0:
                    break
            if not reg and savings:
                if savings <= a.w[b] * a.ef:
                    for j, q in enumerate(row):
                        if q:
                            h.effect(j, b, False, 0, True)
                            row[j] = 0
                    continue
                quotas[b] -= 1
            dirty |= savings > 0
        if 2*b < a.end:
            quotas[2*b] = quotas[2*b+1] = quotas[b]
        if dirty and now() - checkpoint > max(3., reserve):
            a.save(h.r, h.e)
            checkpoint = now()
            dirty = False
    if dirty:
        a.save(h.r, h.e)


def cross_repair(a, mask, stop, rng, sweep=0):
    """Recombine the incumbent with single-release deviations across dates.

    Work in blocks on broad trees. Rotating the blocks and updating the
    cached history after a success lets later passes visit overlapping
    deviations that cannot be selected in the same packing.
    """
    if stop - now() < 0.6:
        return
    history = Search(a)
    order = list(range(1, a.end))
    if sweep:
        rng.shuffle(order)
        order.sort(key=lambda b: -a.w[b]**0.6 * (0.25 + rng.random()))
    left = stop - now()
    budget = min(9000, max(1600, 500 * round(6 * math.sqrt(left))))
    k = 0
    while k < len(order) and now() + 0.42 < stop:
        check_time(0.55)
        region, total = [], 0
        while k < len(order) and total < budget:
            b = order[k]
            k += 1
            if not k & 127:
                check_time()
            size = sum(len(opts)-1 for _, opts, _ in a.menus[b])
            if mask is None or b in mask or any(a.exp[b]):
                size += sum(len(menu)-1 for menu in a.E[b])
            if size:
                region.append(b)
                total += size
        if total == 0:
            break
        old = a.best
        try:
            m = DeltaModel(history, region, mask, stop - 0.2)
            m.repair(stop)
            del m
        except TooBig:
            budget = max(500, budget // 2)
        if a.best < old and k < len(order):
            history.synchronize(region, old)


def price_calendar(a, network, nodes, limit, stop):
    """Rebalance all suppliers on the constructed express calendar.

    This smaller LP gives the upstream releases a look at competing
    replenishments across the entire tree, before the local repairs.
    The objective is only a guide once the calendar has been fixed.
    """
    dates = {b for b in nodes if any(a.exp[b])}
    if not dates or len(dates) == len(nodes):
        return False
    fixed = sum(len(v)-1 for b in dates for v in a.E[b])
    for b in nodes:
        check_time()
        fixed += sum(len(opts)-1 for _,opts,_ in a.menus[b])
    if fixed >= LP_COLS * .60 or now()+.7 >= stop:
        return False
    try:
        m = network(a, expmask=dates, maxcols=limit)
        check_time(.7)
        if now()+.45 >= stop:
            return False
        # Conditioning on a path-feasible schedule eliminates the quota
        # conflicts. Even fairly wide networks usually presolve well.
        target = min(46000, int(.87*LP_ROWS*len(m.cost)/max(1,len(m.hi))))
        m.reprice(target if len(m.cost) > target else None)
        if now()+.40 >= stop:
            return False
        ok, lp = m.solve(min(3.4,.73*(stop-now())),relax=True)
        if not ok or not lp:
            return False
        start = a.best
        if all(not flag or abs(x-round(x))<1.e-6 for flag,x in zip(m.integer,lp[0])):
            a.save(*m.decode(lp[0]))
        elif lp[2] < start:
            round_orders(m,lp[0],stop)
        return a.best < start
    except TooBig:
        return False


def improve(a):
    cells = a.B * a.N
    if cells > min(320000, 11200 * (deadline - now())):
        stream_orders(a)
        return
    try:
        prepare(a)
    except TooBig:
        a.R = a.E = a.menus = None
        stream_orders(a)
        return
    if a.complete and not any(a.menus) and not any(len(v) > 1 for r in a.E[1:] for v in r):
        return
    nodes = [b for b in range(1, a.end) if a.rep[b] == b]
    count = sum(len(opts) - 1 for b in nodes for _, opts, _ in a.menus[b])
    count += sum(len(v) - 1 for b in nodes for v in a.E[b])
    # The realized state count depends on demand sparsity, storage
    # tightness and shelf life. Bound it during network construction.
    slots = max(1, len(nodes) * a.N)
    density = sum(d > 0 for b in nodes for c in (2*b, 2*b+1) for d in a.dem[c]) / (2*slots)
    avg_load = sum((a.rc[a.day[b]] + a.ec[a.day[b]]) for b in nodes) / len(nodes)
    tight = avg_load > statistics.median(a.room[b] for b in nodes)
    wide = count * (1 + density) > 3500
    construct(a, wide)
    # With no carry and no ordinary orders the quota recursion is exact
    # when one DP layer fits without any thinning of the frontier.
    if (a.complete and not any(a.menus) and (a.T == 1 or all(p.h == 1 for p in a.items))
            and max(a.ec) < 2000 and all(p.pv > 0 for p in a.items)):
        return
    check_time(0.5)
    left = deadline - now()
    sizes = (len(opts) for b in nodes for mode in (a.R, a.E) for opts in mode[b])
    if a.bounds is not None and left > 0.65 and (
        not a.complete or sum(k*k for k in sizes) > 120 * slots
    ):
        # Enumerating pairs of wide release domains creates a much
        # larger model than representing quantities directly.
        try:
            compact = QuantityModel(a, nodes)
            if compact.solve(min(12., 0.6 * left))[0]:
                return
            del compact
        except TooBig:
            pass
        check_time(0.6)
        left = deadline - now()
    limit = min(140000, int(32500 * math.sqrt(max(1.0, left))))
    tried_full = False
    rng = random.Random(923)
    alternatives = None
    # Reserve a first repair for state spaces likely to overflow. A
    # long pipeline can multiply the number of reachable inventories
    # without increasing the number of individual release options.
    lag = sum(min(a.T, p.lead) for p in a.items) / a.N
    projected = count * (2. + lag) * (2.0 + density)
    network = Model
    if (projected > LP_COLS or lag >= 3) and any(
            max(2,p.h) <= p.lead < a.T for p in a.items):
        network = ReceiptModel
    guided = False
    # A fixed-date relaxation often fits when a branching pipeline with
    # all dates would reach the native budget even after screening.
    if (wide and 0 < a.quota < a.T and projected > 1.5*LP_COLS and
            slots < LP_ROWS and left > 3.2):
        guided = price_calendar(a,network,nodes, min(140000, int(20000*left)),
                                now()+min(7.2,0.54*left))
        left = deadline - now()
    if wide and a.quota and projected > LP_COLS and left > 2.5:
        stop = now()+min(2.8,0.10*left)
        for k in range(min(3,a.quota)):
            calendar_repair(a,stop,k)
        left = deadline - now()
    if (wide and projected > 1.35*LP_COLS and 0 < a.quota < a.T
            and slots < LP_ROWS and count < limit and left > 2.5):
        alternatives = Search(a, a.reg, a.empty).express_plan(alternatives=True)
        left = deadline - now()
    if (wide and not guided and left > 2. and
            (projected > limit or slots >= LP_ROWS)):
        cross_repair(a, alternatives, now()+min(3.5, 0.2*left), rng)
        left = deadline - now()
    # Search the best quota schedules together, allowing every supplier
    # to adjust its pipeline when a date changes. This avoids generating
    # large numbers of perishable states for unlikely openings.
    if alternatives and left > 2.5 and (not guided or left > 8):
        mask = alternatives
        if mask and len(mask) < 0.75 * len(nodes):
            try:
                m = network(a, expmask=mask, maxcols=limit)
                before = a.best
                stop = min(deadline - 0.5, now() + min(9.0,0.48 * (deadline - now())))
                solve_model(m, stop, False)
                tried_full = a.best < before
                del m
            except TooBig:
                pass
    check_time(0.5)
    if (count * 2 < limit and slots < LP_ROWS and count < LP_COLS
            and (not guided or projected < limit or deadline-now() > 12.)):
        try:
            m = network(a, maxcols=limit)
            if len(m.cost) < 15000 or deadline - now() < 21.0:
                stop = deadline - 0.42
            else:
                stop = now() + 0.78 * (deadline - now())
            tried_full = True
            if solve_model(m, stop, True) and not m.restricted:
                if not a.complete:
                    refine_grid(a)
                return
            if m.converged and not m.restricted:
                return
            del m
        except TooBig:
            pass

    # On wide trees a cut at a frontier yields independent continuations.
    # Let each continuation revise the calendar before locking any dates.
    large = projected > limit or slots > LP_ROWS // 2
    if wide and large and a.T > 2 and slots < 180000 and now() + 1.6 < deadline:
        stop = now() + min(7.5, 0.38*(deadline-now()))
        tree_repair(a, stop, rng, 0, tight, partition=True)

    # When the unrestricted network is too wide, keeping only the
    # incumbent express days can substantially reduce its state space.
    if wide and not a.near_bound() and now() + 2.0 < deadline:
        cross_repair(a, None, now() + min(4., 0.18*(deadline-now())), rng, 1)
    if (not tried_full or a.relaxation is None) and a.quota and slots < 60000 and now() + 3.0 < deadline:
        if a.T > 2 and a.quota < a.T and now() + 7.0 < deadline:
            # Repair the schedule before freezing it for a global round.
            until = now() + min(4., 0.12 * (deadline - now()))
            if tree_repair(a, until, rng, 0, tight, retime=True):
                return
        mask = {b for b in range(1, a.end) if any(a.exp[b])}
        if mask and len(mask) < a.B:
            try:
                m = network(a, expmask=mask, maxcols=limit)
                solve_model(m, now() + 0.55 * (deadline - now()), False)
                del m
            except TooBig:
                pass

    # Re-optimize groups of complete suppliers so thresholds and fees
    # remain exact inside each block. Other supplier orders are frozen.
    groups = a.groups[:]
    block_size = 850 / (0.65 + 0.4 * density + 0.25 * tight)
    portion = min(1.0, max(1 / len(groups), block_size / max(1, count)))
    iterations = 0
    while now() + 0.9 < deadline:
        check_time(0.7)
        rng.shuffle(groups)
        index = 0
        progress = a.best
        if wide and not a.near_bound():
            calendar_repair(a, now()+min(2.8,0.13*(deadline-now())), iterations)
        if wide and iterations and not a.near_bound():
            mask = alternatives if iterations % 2 else None
            cross_repair(a, mask, now()+min(3., 0.15*(deadline-now())), rng, iterations+1)
        if a.T > 1 and len(groups) > 1 and slots < 180000:
            portion_time = 0.23 if a.near_bound() else 0.42
            stop = min(deadline - 0.5, now() + portion_time * (deadline - now()))
            if tree_repair(a, stop, rng, iterations, tight, partition=large and iterations%2 == 1):
                return
            if a.near_bound() and a.best == progress:
                break
        while index < len(groups) and now() + 0.9 < deadline:
            check_time(0.7)
            take = max(1, round(portion * len(groups)))
            free = {j for g in groups[index : index + take] for j in g}
            index += take
            mask = None
            if iterations % 3 != 1:
                mask = {b for b in range(1, a.end) if any(a.exp[b])}
            try:
                m = Model(a, expmask=mask, free=free, maxcols=26000)
                size = len(m.cost)
                if size < 3000:
                    portion = min(1.0, portion * 1.4)
                if size > 12000:
                    portion = max(1 / len(groups), portion * 0.68)
                stop = min(deadline - 0.45, now() + min(6.0, 0.95 + size / 3200))
                solved = solve_model(m, stop, False)
                if solved and mask is None and len(free) == a.N:
                    return
                del m
            except TooBig:
                portion = max(1 / len(groups), portion * 0.5)
        iterations += 1
        if a.best == progress and a.near_bound():
            break
        if a.best == progress and iterations >= 3 and (len(groups) == 1 or not wide):
            break
        if a.best == progress and now() + 1.0 < deadline:
            h = Search(a)
            if a.quota and iterations % 2 == 0:
                h.express_plan()
            h.sweep(rev=iterations % 2 == 0, exp_first=True)


def enumerate_small(a):
    """Exact backward induction when even the unpruned action tree is tiny."""
    effort = 0
    paths = 1
    domains = []
    for t in range(a.T):
        check_time()
        choices = []
        for p in a.items:
            if not p.pv:
                return False
            r = min(a.rc[t], a.data["cold_capacity"]) // p.pv if t+p.lead < a.T else 0
            e = min(a.ec[t], a.data["cold_capacity"]) // p.pv if a.quota else 0
            paths *= (1+max(0, r+1-p.minimum))*(1+e)
            if paths * (1 << t) * a.N > 16000:
                return False
            choices.append([(q, f) for q in itertools.chain([0], range(p.minimum, r+1))
                            for f in range(e+1)])
        effort += paths * (1 << t) * a.N
        if effort > 16000:
            return False
        domains.append(choices)
    orders = []
    for t, choices in enumerate(domains):
        level = []
        for actions in itertools.product(*choices):
            check_time()
            r, e = map(list, zip(*actions))
            if sum(q*p.pv for q, p in zip(r, a.items)) > a.rc[t]:
                continue
            if sum(q*p.pv for q, p in zip(e, a.items)) > a.ec[t]:
                continue
            fee = a.ef * any(e)
            fee += sum(p.regular*q+p.express*f for (q,f),p in zip(actions,a.items))
            for g in a.groups:
                fee -= discount(a.sups[a.items[g[0]].supplier], sum(r[j] for j in g))
            level.append((r,e,int(any(e)),fee))
        orders.append(level)
    releases = a.empty[:]

    def visit(b, state, quota):
        check_time()
        t, w = a.day[b], a.w[b]
        best, plan = INF, []
        received = [releases[b >> p.lead][j] for j,p in enumerate(a.items)]
        old = sum(p.volume*sum(x for _,x in s) for p,s in zip(a.items,state))
        for r,e,used,fee in orders[t]:
            if used > quota:
                continue
            fresh = [(f+q)*p.pack for f,q,p in zip(e,received,a.items)]
            if old + sum(q*p.volume for q,p in zip(fresh,a.items)) > a.room[b]:
                continue
            cost = fee*w
            releases[b] = r
            proposal = [(b,r,e)]
            for c in (2*b,2*b+1):
                nxt = []
                for p,s,q,d in zip(a.items,state,fresh,a.dem[c]):
                    u,h,z,l = after(s,q,d,p.h)
                    cost += (w//2)*((l-d)*p.lost+h*p.hold+(z+(h if c>=a.end else 0))*p.expire)
                    nxt.append(u)
                if c < a.end:
                    value, part = visit(c,nxt,quota-used)
                    cost += value
                    proposal.extend(part)
                if cost == INF:
                    break
            if cost < best:
                best, plan = cost, proposal
        return best, plan

    cost, plan = visit(1,[()]*a.N,a.quota)
    r, e = a.empty[:], a.empty[:]
    for b,row,exp in plan:
        r[b], e[b] = row,exp
    a.save(r,e)
    return a.best == cost + a.base


def worker(a, origin, stop):
    global t0, deadline
    t0, deadline = origin, stop
    try:
        check_time()
        improve(a)
    except (EndSearch, MemoryError, TooBig):
        pass
    except Exception as error:
        print(type(error).__name__, str(error)[:240], flush=True)


def supervise(a):
    # The parent has already published the zero policy and armed the
    # watchdog. It never calls the native solver, even for the first LP.
    import multiprocessing

    span = deadline - t0
    hard_stop = deadline - min(1.15, max(0.35, 0.021*span))
    worker_stop = hard_stop - min(0.9, 0.025*span)
    if now() + 0.4 >= worker_stop:
        return
    proc = multiprocessing.get_context("spawn").Process(
        target=worker, args=(a, t0, worker_stop), daemon=True
    )
    proc.start()
    try:
        proc.join(max(0., hard_stop - now()))
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(0.15)
            if proc.is_alive():
                os._exit(0)
        proc.close()


def main():
    global deadline
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-limit", type=float, required=True)
    args = parser.parse_args()
    deadline = t0 + args.time_limit - max(3.5, 0.08 * args.time_limit)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with open(args.instance) as f:
        data = json.load(f)
    # Expiry dates strictly beyond the horizon are interchangeable.
    # Keep lots expiring ON the last day separate for its holding charge.
    T = data["days"]
    for p in data["items"]:
        lots = p["initial"]
        if len(lots) > T + 1:
            p["initial"] = lots[:T] + [sum(lots[T:])]
    a = Problem(data, args.output)
    try:
        check_time()
        if a.T and a.N and not enumerate_small(a):
            supervise(a)
    except (EndSearch, MemoryError):
        pass
    except Exception as error:  # noqa: BLE001
        # Preserve the last independently verified plan if a native solve
        # or a numerical conversion cannot be completed.
        print(type(error).__name__, str(error)[:240], flush=True)


if __name__ == "__main__":
    main()
