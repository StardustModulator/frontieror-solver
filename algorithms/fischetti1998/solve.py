import time
t0 = time.monotonic()

import argparse
import heapq
import json
import math
import mmap
import os
import re
import sys
import threading

now = time.monotonic
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"


def watchdog():
    time.sleep(max(0., deadline + .5 - now()))
    os._exit(0)


class Finished(Exception):
    pass


def check_time():
    if now() >= stop:
        raise Finished


def log(*args):
    if verbose:
        print(round(now()-t0, 3), *args, file=sys.stderr, flush=True)


class Incumbent:
    def __init__(self, prizes, budget, path, ids):
        self.prizes = prizes
        self.budget = budget
        self.path = path
        self.ids = ids
        self.value = -1
        self.cost = math.inf
        self.route = []
        self.d = None

    def offer(self, route, early_edges=None):
        # Internal representation has depot 0 first, return edge implicit.
        route = list(map(int, route))
        if len(route) < 3 or route[0] or len(set(route)) != len(route):
            return
        value = sum(self.prizes[i] for i in route)
        if value < self.value:
            return
        links = list(zip(route, route[1:] + [0]))
        if early_edges is not None:
            cost = sum(early_edges[min(i, j), max(i, j)] for i, j in links)
        else:
            cost = sum(int(self.d[i, j]) for i, j in links)
        if cost > self.budget or (value == self.value and cost >= self.cost):
            return
        self.route = route
        self.cost = cost
        if value == self.value:
            return
        ids = self.ids
        tour = [ids[i] for i in route]
        obj = dict(visited_nodes=tour, edges=[[ids[i], ids[j]] for i, j in links],
                   tour=tour + [ids[0]], objective_value=value)
        with open(self.path + ".tmp", "w") as f:
            json.dump(obj, f, allow_nan=False, separators=(",", ":"))
        os.replace(self.path + ".tmp", self.path)
        if self.value < 0:
            threading.Thread(target=watchdog, daemon=True).start()
        self.value = value
        log('prize', value, 'length', cost, 'cities', len(route))


def read_data(args):
    global np, best
    # Read the large flat edge dictionary in chunks to avoid millions of
    # Python strings and tuples. Its keys and values are all integers.
    with open(args.instance, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        def field(name):
            return re.search(b'"' + name + rb'"\s*:\s*', buf).end()
        def integer(name):
            offset = field(name)
            return int(buf[offset:offset+32].split(b',')[0].split(b'}')[0])
        n = integer(b'n')
        root = integer(b'depot')
        b = integer(b't0')
        a = field(b'prizes')
        pd = json.loads(buf[a:buf.find(b'}', a)+1])
        ids = list(range(1, n+1))
        ids[0], ids[root-1] = root, 1
        prizes = [int(pd.get(str(i), 0)) for i in ids]
        best = Incumbent(prizes, b, args.output, ids)
        if n < 3:
            return
        a = field(b'travel_times') + 1
        end = buf.find(b'}', a)
        # For especially large files look for a triangle before decoding
        # the full table, trying edges incident to the depot first.
        if end-a > 8_000_000:
            pat = re.compile(rb'"\(\s*(\d+)\s*,\s*(\d+)\s*\)"\s*:\s*(\d+)')
            sample = {}
            near = {}
            def index(i):
                return 0 if i == root else root-1 if i == 1 else i-1
            for m in pat.finditer(buf, a, min(end, a+2_000_000)):
                i, j, c = map(int, m.groups())
                i, j = sorted((index(i), index(j)))
                if i == 0:
                    near[j] = c
                elif i in near and j in near and c + near[i] + near[j] <= b:
                    sample[0, i], sample[0, j], sample[i, j] = near[i], near[j], c
                    best.offer([0, i, j], sample)
                    break
                if now()-t0 > .35:
                    break
        import numpy as np
        d = np.full((n, n), b+1, dtype=np.int64)
        np.fill_diagonal(d, 0)
        trans = bytes.maketrans(b',:', b'  ')
        while a < end:
            if best.route:
                check_time()
            q = min(a + 4_000_000, end)
            if q < end:
                q = buf.rfind(b'"(', a, q)
                if q <= a:
                    q = end
            raw = buf[a:q].translate(trans, b' \n\r\t()"')
            edges = np.fromstring(raw, sep=' ', dtype=np.int64).reshape(-1, 3)
            i, j, c = edges.T
            d[i-1, j-1] = c
            d[j-1, i-1] = c
            a = q
        if root != 1:
            d[[root-1, 0]] = d[[0, root-1]]
            d[:, [root-1, 0]] = d[:, [0, root-1]]
        best.d = d


def initial_cycle(d, p, b):
    n = len(p)
    # A cheap triangle with a good prize to cost ratio.
    near = np.argsort(d[0, 1:]) + 1
    i = near[:min(64, n-1)]
    length = d[i, 0, None] + d[np.ix_(i, i)] + d[0, i]
    gain = p[i, None] + p[i]
    ratio = gain / np.maximum(0.25, length)
    ratio[length > b] = -1
    np.fill_diagonal(ratio, -1)
    u, v = np.unravel_index(ratio.argmax(), ratio.shape)
    if ratio[u, v] >= 0:
        best.offer([0, i[u], i[v]])
    if best.route:
        return
    # Multi-source Dijkstra on V minus the depot. Each source starts with
    # its direct distance from 0. Join paths with different first edges.
    dist = d[0].copy()
    label = np.arange(n)
    pred = np.zeros(n, dtype=int)
    done = np.zeros(n, dtype=bool)
    done[0] = True
    def path(k):
        r = []
        while k:
            r.append(k)
            k = pred[k]
        return r
    for _ in range(1, n):
        if now() > stop and now()-t0 > 1.5:
            break
        i = np.where(done, np.iinfo(np.int64).max, dist).argmin()
        done[i] = True
        alt = dist[i] + d[i]
        meet = (label != label[i]) & (alt + dist <= b)
        meet[0] = False
        if meet.any():
            j = meet.argmax()
            best.offer([0] + path(i)[::-1] + path(j))
            if best.route:
                return
        improve = (~done) & (alt < dist)
        dist[improve] = alt[improve]
        pred[improve] = i
        label[improve] = label[i]


def length_of(route):
    return sum(int(D[x, route[i-1]]) for i, x in enumerate(route))


def top_tour(nodes, until):
    # Try to attain the cardinality bound directly. When there are many
    # equal short links, grow a path on the highest-prize vertices and
    # rotate its end about an earlier vertex when the path is stuck.
    k = len(nodes)
    best.offer(nodes)
    if best.value >= upper or k <= 3:
        return
    cutoff = B//k
    sample = nodes[::max(1, k//64)]
    ave = (D[sample[:, None], nodes] <= cutoff).sum()/len(sample) - 1
    if ave < 4:
        return
    adj = np.empty((k, k), dtype=bool)
    for i in range(0, k, 128):
        if now() >= until:
            return
        adj[i:i+128] = D[nodes[i:i+128, None], nodes] <= cutoff
    np.fill_diagonal(adj, False)
    degree = adj.sum(axis=1)
    difficult = (degree < 2).sum()
    for attempt in range(1 if difficult else 4):
        if now() >= until:
            break
        free = np.ones(k, bool)
        available = degree + rng.random(k)
        path = [int(available.argmin())]
        free[path[-1]] = False
        available -= adj[path[-1]]
        rotations = 0
        while len(path) < k:
            if now() >= until:
                return
            v = path[-1]
            candidates = np.flatnonzero(free & adj[v])
            if candidates.size:
                w = int(candidates[available[candidates].argmin()])
            else:
                pivot = np.flatnonzero(adj[v, path[:-2]])
                if len(pivot) and rotations < 8:
                    start = int(pivot[rng.integers(len(pivot))])+1
                    path[start:] = path[start:][::-1]
                    rotations += 1
                    continue
                candidates = np.flatnonzero(free)
                w = int(candidates[D[nodes[v], nodes[candidates]].argmin()])
            rotations = 0
            path.append(w)
            free[w] = False
            available -= adj[w]
        for _ in range(80):
            if adj[path[-1], path[0]] or now() >= until:
                break
            pivot = np.flatnonzero(adj[path[-1], path[:-2]])
            if not len(pivot):
                break
            ok = np.flatnonzero(adj[path[0], np.asarray(path)[pivot+1]])
            start = int(pivot[ok[0] if len(ok) else rng.integers(len(pivot))])+1
            path[start:] = path[start:][::-1]
        r = nodes[path]
        r = np.roll(r, -path.index(0))
        length = D[r, np.roll(r, -1)]
        if int(length.sum()) <= B:
            best.offer(r)
            return
        # Retain the longest feasible prefix even if a few links
        # exceeded the target length.
        fit = np.flatnonzero(np.r_[0, length[:-1].cumsum()] + D[r, 0] <= B)
        if len(fit):
            best.offer(r[:fit[-1]+1])
        if len(r) <= 1500 and now() < until:
            repair(r.tolist(), until)


def reduce_leaves():
    # If i is a leaf of j, a tour using i can always visit j for free.
    # Removing i then saves exactly twice d_ij, whatever its neighbours.
    # Preserve the parents and charge the leaf cost in the budget row.
    global parent, leaves
    n = len(P)
    parent = np.arange(n)
    for i in range(1, n):
        if i % 64 == 0:
            check_time()
        j = int(D[i].argmin())
        if j == i:
            j = int(np.argpartition(D[i], 1)[1])
        if j == 0 or j == i:
            continue
        if D[i, j] == 0 and j > i:
            continue
        if D[i, 0] != D[j, 0]+D[i, j]:
            continue
        if np.count_nonzero(D[i] != D[j]+D[i, j]) == int(D[i, j] != 0):
            parent[i] = j
    # Keep one level. Do not collapse a potentially improving tour into
    # a two-city circuit, which the simple graph formulation excludes.
    keep = np.unique(parent)
    parent[keep] = keep
    total = np.zeros(n, dtype=np.int64)
    np.add.at(total, parent, P)
    restore = total[parent] + P[0] >= best.value
    parent[restore] = np.flatnonzero(restore)
    # A repeated parent can be shortcut only when the triangle inequality
    # through that particular vertex holds. Check it, even on nonmetrics.
    until = min(stop, now()+.25)
    for j in np.unique(parent[parent != np.arange(n)]):
        for a in range(0, n, 128):
            if now() >= until or np.any(D[a:a+128] > D[j, a:a+128, None]+D[j]):
                group = np.flatnonzero(parent == j)
                parent[group] = group
                break
    leaves = np.flatnonzero(parent != np.arange(n))
    if len(leaves):
        log("leaf reductions", len(leaves))


def project(route):
    if not len(leaves):
        return route
    return list(dict.fromkeys(parent[route].tolist()))


def expanded(route, chosen):
    children = {}
    for i in chosen:
        children.setdefault(parent[i], []).append(i)
    r = []
    for i in route:
        r.append(i)
        if i in children:
            r.extend(children[i])
    return r


def insert(route, until, weight=None):
    # Best insertion per edge. Only the new edges and stale winners
    # need to be recomputed after each move.
    if weight is None:
        weight = P
    n = len(P)
    used = np.zeros(n, bool)
    used[route] = True
    cost = length_of(route)
    heap = []
    def update(i, j):
        delta = D[i] + D[j] - D[i, j]
        rank = weight / np.maximum(delta.astype(float), .20)
        rank -= np.minimum(0, delta) * bonus
        rank[used | (delta > B-cost)] = -1
        k = int(rank.argmax())
        if rank[k] > 0:
            heapq.heappush(heap, (-float(rank[k]), i, j, k, int(delta[k])))
    bonus = 10 * float(weight.max()) + 1
    for t, j in enumerate(route):
        if t % 64 == 0 and now() >= until:
            return route
        update(route[t-1], j)
    steps = 0
    while heap and now() < until:
        _, i, j, k, delta = heapq.heappop(heap)
        if used[k] or delta + cost > B:
            update(i, j)
            continue
        used[k] = True
        cost += delta
        route.insert(route.index(i)+1, k)
        steps += 1
        if steps % 32 == 0:
            best.offer(route)
        update(i, k)
        update(k, j)
    best.offer(route)
    return route


def repair(r, until, improve=True):
    # Shorten by 2-opt. If over budget, bypass a low-prize subpath.
    cost = length_of(r)
    if len(r) < 3:
        return
    k = len(r)
    if k*k <= 3_000_000:
        for _ in range(12 if improve else 2):
            if now() >= until:
                break
            a = np.asarray(r)
            z = np.roll(a, -1)
            old = D[a, z]
            delta = D[a[:, None], a] + D[z[:, None], z] - old[:, None] - old
            np.fill_diagonal(delta, 0)
            i, j = divmod(int(delta.argmin()), k)
            if delta[i, j] >= 0:
                break
            cost += int(delta[i, j])
            if i > j:
                i, j = j, i
            r[i+1:j+1] = reversed(r[i+1:j+1])
    while cost > B and len(r) > 3 and now() < until:
        a = np.asarray(r+[0])
        pref = np.r_[0, D[a[:-1], a[1:]].cumsum()]
        prizes = np.r_[0, P[a].cumsum()]
        choice = None
        score = math.inf
        for m in range(1, len(r)-2):
            if m > 12 and choice is not None or now() >= until:
                break
            save = pref[m+1:] - pref[:-m-1] - D[a[:-m-1], a[m+1:]]
            loss = prizes[m+1:-1] - prizes[1:-m-1]
            val = loss / np.maximum(1, np.minimum(save, cost-B))
            val[save <= 0] = np.inf
            i = int(val.argmin())
            if val[i] < score:
                score = val[i]
                choice = i+1, m, int(save[i])
        if choice is None:
            return
        i, m, save = choice
        del r[i:i+m]
        cost -= save
    if cost <= B:
        best.offer(r)
        if improve and cost < B and now() < until:
            insert(r, until)


def cycles_to_route(cycles, until):
    # Splice cycles by exchanging an edge of each. Test both orientations.
    r = cycles[0].copy()
    for c in sorted(cycles[1:], key=len, reverse=True):
        if now() >= until:
            return
        x = np.asarray(r)
        y = np.asarray(c)
        u = np.roll(x, -1)
        v = np.roll(y, -1)
        cost = D[x, u, None] + D[y, v]
        fwd = D[x[:, None], v] + D[u[:, None], y] - cost
        rev = D[x[:, None], y] + D[u[:, None], v] - cost
        if fwd.min() <= rev.min():
            i, j = divmod(int(fwd.argmin()), len(c))
            add = c[j+1:]+c[:j+1]
        else:
            i, j = divmod(int(rev.argmin()), len(c))
            add = (c[j+1:]+c[:j+1])[::-1]
        r[i+1:i+1] = add
    if len(cycles) == 1:
        best.offer(r)
    else:
        repair(r, until)


class Neighborhood:
    """Destroy and repair small tour segments, with fixed endpoints."""
    def __init__(self):
        self.stall = 0
        self.record = -1
        self.reward = np.ones(3)
        self.scale = max(1., float(P.mean()))

    def advance(self, until, y=None):
        while now() < until:
            if best.value >= upper:
                raise Finished
            if self.record != best.value or self.stall >= 80:
                self.r = best.route.copy()
                self.value, self.cost = best.value, best.cost
                self.record = best.value
                self.stall = 0
            self.stall += 1
            r = self.r
            w = min(44, len(r)-1)
            start = int(rng.integers(1, len(r)-w+1))
            seg = np.array(r[start-1:start+w] + [r[(start+w) % len(r)]])
            op = rng.choice(3, p=self.reward/self.reward.sum())
            count = int(rng.integers(1, min(w, 6+self.stall//6)+1))
            anchor = int(rng.integers(1, w+1))
            old = D[seg[:-1], seg[1:]]
            if op == 0:
                left = max(1, min(w-count+1, anchor-count//2))
                drop = np.arange(left, left+count)
            elif op == 1:
                score = D[seg[anchor], seg[1:-1]]
                drop = 1+np.argsort(score)[:count]
            else:
                saving = old[:-1]+old[1:]-D[seg[:-2], seg[2:]]
                rank = (P[seg[1:-1]]+.1*self.scale)*rng.random(w)
                drop = 1+np.argsort(rank/np.maximum(1, saving))[:count]
            path = np.delete(seg, drop)
            cost = self.cost - int(old.sum()) + int(D[path[1:], path[:-1]].sum())
            gain = self.value - int(P[seg[drop]].sum())
            used = np.zeros(len(P), bool)
            used[r] = True
            used[seg[drop]] = False
            outside = np.flatnonzero(~used)
            if len(outside) > 192:
                seeds = seg[[anchor, drop[0], drop[-1], 0, -1]]
                near = D[seeds[:, None], outside]
                chosen = outside[np.argpartition(near, 48, axis=1)[:, :48]]
                outside = np.unique(np.r_[chosen.ravel(), seg[drop]])
            weight = P[outside] * rng.uniform(.78, 1.22, len(outside))
            if y is not None:
                weight *= 1 + rng.uniform(0., .6)*y[outside]
            # Only two new columns of insertion costs per step. Randomly
            # vary the regret bonus and the preference for high prizes.
            regret = rng.uniform(0., .45)
            mult = .15 + .22*max(1., B/len(r))*rng.random()
            for _ in range(3):
                if now() >= until:
                    return
                # Internal 2-opt with fixed endpoints.
                for _ in range(4):
                    a, b = path[:-1], path[1:]
                    old = D[a, b]
                    change = D[a[:, None], a]+D[b[:, None], b]-old[:, None]-old
                    np.fill_diagonal(change, 0)
                    i, j = divmod(int(change.argmin()), len(a))
                    if change[i, j] >= 0:
                        break
                    if i > j:
                        i, j = j, i
                    cost += int(change[i, j])
                    path[i+1:j+1] = path[i+1:j+1][::-1]
                a, b = path[:-1], path[1:]
                delta = D[outside[:, None], a]+D[outside[:, None], b]-D[a, b]
                while len(path) < w+count+12 and len(outside) and now() < until:
                    order = np.partition(delta, min(1, len(path)-2), axis=1)
                    extra = order[:, 0]
                    second = order[:, min(1, len(path)-2)]
                    rank = weight/(mult+np.maximum(extra, 0))
                    rank *= 1+regret*np.minimum(2., (second-extra)/(mult+np.maximum(extra, 0)))
                    rank[used[outside] | (extra > B-cost)] = -1
                    t = int(rank.argmax())
                    if rank[t] <= 0:
                        break
                    v = outside[t]
                    e = int(delta[t].argmin())
                    i, j = path[e:e+2]
                    path = np.insert(path, e+1, v)
                    used[v] = True
                    cost += int(extra[t])
                    gain += int(P[v])
                    new = D[outside, v]
                    delta[:, e] = D[outside, i]+new-D[i, v]
                    delta = np.column_stack((delta[:, :e+1], new+D[outside, j]-D[v, j],
                                             delta[:, e+1:]))
                if len(path) <= 2 or not len(outside):
                    break
                # Best feasible one-for-one exchange within the segment.
                a, v, b = path[:-2], path[1:-1], path[2:]
                extra = D[outside[:, None], a]+D[outside[:, None], b]-D[a, v]-D[v, b]
                diff = P[outside, None]-P[v]
                score = diff.astype(float) - .1*self.scale*extra/max(1., B/len(r))
                score[(extra > B-cost) | (diff < 0)] = -1
                score[used[outside]] = -1
                t, e = divmod(int(score.argmax()), len(v))
                if score[t, e] <= 0:
                    break
                cost += int(extra[t, e])
                gain += int(diff[t, e])
                used[outside[t]] = True
                used[v[e]] = False
                path[e+1] = outside[t]
            if cost > B or len(r)-w+len(path)-2 < 3:
                continue
            temp = self.scale*(.03+.25*(self.stall % 20)/20)
            if gain < self.value - temp*rng.exponential():
                continue
            self.r = r[:start] + path[1:-1].tolist() + r[start+w:]
            self.cost, self.value = cost, gain
            if gain >= best.value:
                best.offer(self.r)
            self.reward[op] = .95*self.reward[op] + .05 + .4*(gain > self.record)


def connected_groups(edges, n):
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    active = set()
    for i, j in edges:
        active.add(i)
        active.add(j)
        a, b = root(i), root(j)
        if a != b:
            parent[b] = a
    groups = {}
    for i in active:
        groups.setdefault(root(i), []).append(i)
    return groups.values()


def decompose(edges):
    adj = {}
    for i, j in edges:
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    if 0 not in adj or any(len(t) != 2 for t in adj.values()):
        return []
    cycles = []
    start = 0
    while adj:
        r = []
        i = start
        prev = -1
        while i in adj:
            r.append(i)
            a, b = adj.pop(i)
            prev, i = i, a if a != prev else b
        if i != start:
            return []
        cycles.append(r)
        if adj:
            start = next(iter(adj))
    return cycles


def round_lp(y, edges, until, noise=0.):
    # Round fractional links to disjoint paths, then concatenate
    # endpoints. Score the LP support before any of the other links.
    n = len(y)
    if noise:
        select = y > rng.random(n)
    else:
        select = y >= .5
    select[0] = True
    select[leaves] = False
    nodes = np.flatnonzero(select)
    if len(nodes) < 3 or len(nodes) > 2400 or now() >= until:
        return
    other = list(range(n))
    deg = [0]*n
    links = []
    def add(i, j):
        a, b = other[i], other[j]
        if deg[i] == 2 or deg[j] == 2 or a == j:
            return
        deg[i] += 1
        deg[j] += 1
        other[a] = b
        other[b] = a
        links.append((i, j))
    if noise:
        edges = [(i, j, x+noise*z) for (i, j, x), z in zip(edges, rng.random(len(edges)))]
    for i, j, x in sorted(edges, key=lambda t: -t[2]):
        if select[i] and select[j]:
            add(i, j)
    ends = np.array([i for i in nodes if deg[i] < 2], dtype=int)
    if len(ends) > 2:
        i, j = np.triu_indices(len(ends), 1)
        a, b = ends[i], ends[j]
        order = np.argsort(D[a, b], kind='stable')
        for idx, k in enumerate(order):
            if idx % 1024 == 0 and now() >= until:
                return
            add(int(a[k]), int(b[k]))
            if len(links) == len(nodes)-1:
                break
    ends = [int(i) for i in nodes if deg[i] == 1]
    if len(ends) == 2:
        links.append(tuple(ends))
        cycles = decompose(links)
        if len(cycles) == 1:
            repair(cycles[0], until)


class Model:
    """Undirected optional 2-factor, with dynamically separated valid rows."""
    def __init__(self, prob, idx, integer=False, radius=None):
        n = prob.n
        self.n = n
        self.idx = idx
        self.i, self.j = i, j = prob.i[idx], prob.j[idx]
        m = len(i)
        h = self.h = hs.Highs()
        h.silent()
        h.setOptionValue('threads', 1)
        h.setOptionValue('random_seed', 27)
        h.setMaximize()
        if not integer:
            h.setOptionValue("presolve", "off")
            h.setOptionValue("solver", "simplex")
        else:
            h.setOptionValue("mip_rel_gap", 0.)
            h.setOptionValue("mip_abs_gap", 1e-9)
            h.setOptionValue("mip_detect_symmetry", False)
        h.addRows(n+1, np.r_[np.zeros(n), -hs.kHighsInf],
                  np.r_[np.zeros(n), B], 0, [], [], [])
        lo = np.zeros(n+m)
        hi = np.ones(n+m)
        lo[0] = 1.
        if integer:
            # Any improvement attainable inside this dual bound must
            # respect these variable fixings. Keep the warm start too.
            a = np.zeros(n+m)
            a[best.route] = 1.
            a[project(best.route)] = 1.
            a[n:] = prob.incumbent_edges[idx]
            rc = np.r_[prob.rc_y, prob.rc[idx]]
            lo[(rc > radius) & (a > .5)] = 1.
            hi[(rc < -radius) & (a < .5)] = 0.
        rows = np.arange(n)
        rows[leaves] = n
        coefs = np.full(n, -2.)
        coefs[leaves] = 2*D[leaves, parent[leaves]]
        h.addCols(n, P.astype(float), lo[:n], hi[:n], n, np.arange(n), rows, coefs)
        if len(leaves):
            l = len(leaves)
            h.addRows(l, np.full(l, -hs.kHighsInf), np.zeros(l), 2*l,
                      2*np.arange(l), np.column_stack((leaves, parent[leaves])).ravel(),
                      np.tile([1., -1.], l))
        mat = np.column_stack((i, j, np.full(m, n))).astype(np.int32)
        vals = np.column_stack((np.ones((m, 2)), D[i, j]))
        h.addCols(m, np.zeros(m), lo[n:], hi[n:], 3*m,
                  np.arange(0, 3*m, 3), mat.ravel(), vals.ravel())
        self.numcuts = 0
        self.add_cuts(prob.cuts)
        if integer:
            var = np.arange(n+m, dtype=np.int32)
            h.changeColsIntegrality(n+m, var, np.ones(n+m, dtype=np.uint8))
            h.setSolution(n+m, var, a)

    def add_cuts(self, cuts):
        # A record (S, k, F) represents
        # x(E(S)) - sum_{i in S} y_i + y_k <= 0             (connectivity)
        # x(E(S)) - sum_{i in S} y_i + x(F) <= floor(|F|/2) (odd cut)
        n = self.n
        idx = self.idx
        mask = np.zeros(n, bool)
        for S, k, F in cuts[self.numcuts:]:
            if self.numcuts % 32 == 0:
                check_time()
            self.numcuts += 1
            if len(S) > 1:
                mask[list(S)] = True
                internal = n + np.flatnonzero(mask[self.i] & mask[self.j])
                mask[list(S)] = False
            else:
                internal = np.empty(0, int)
            v = [u for u in S if u != k]
            if F:
                f = np.array(F)
                z = np.searchsorted(idx, f)
                ok = z < len(idx)
                z = z[ok]
                z = z[idx[z] == f[ok]]
                internal = np.concatenate((internal, n+z))
            if not len(internal):
                continue
            row = np.concatenate((v, internal)).astype(np.int32)
            vals = np.ones(len(row))
            vals[:len(v)] = -1
            self.h.addRow(-hs.kHighsInf, len(F)//2, len(row), row, vals)


class Problem:
    def __init__(self, i, j, exact, start_mask, nodes):
        self.n = n = len(P)
        self.i, self.j = i, j
        self.cost = D[i, j]
        self.exact = exact
        self.nodes = nodes
        self.cover = math.inf if exact else -math.inf
        self.cuts = []
        self.seen = set()
        self.update_tour()
        self.active = start_mask | self.incumbent_edges
        self.lp = None
        self.bound = math.inf
        self.scale = max(1., float(P.mean()))
        self.iter = 0

    def update_tour(self):
        r = project(best.route)
        next_city = np.full(self.n, -1)
        next_city[r] = r[1:] + [0]
        self.incumbent_edges = ((next_city[self.i] == self.j) |
                                (next_city[self.j] == self.i))
        if not self.exact and hasattr(self, 'rc') and self.incumbent_edges.sum() < len(r):
            have = set(zip(self.i[self.incumbent_edges].tolist(),
                           self.j[self.incumbent_edges].tolist()))
            missing = [tuple(sorted((r[k-1], j))) for k, j in enumerate(r)]
            missing = [e for e in missing if e not in have]
            a, b = np.asarray(missing).T
            self.i = np.concatenate((self.i, a))
            self.j = np.concatenate((self.j, b))
            self.cost = np.concatenate((self.cost, D[a, b]))
            self.rc = np.r_[self.rc, np.zeros(len(a))]
            self.active = np.r_[self.active, np.ones(len(a), bool)]
            self.incumbent_edges = np.r_[self.incumbent_edges, np.ones(len(a), bool)]
            self.lp = None

    def cut(self, S, k=-1, F=()):
        c = tuple(sorted(S)), k, tuple(sorted(F))
        if c not in self.seen:
            self.cuts.append(c)
            self.seen.add(c)

    def separate(self, y, idx, x):
        n = self.n
        nz = np.flatnonzero(x > 1.e-7)
        ids = idx[nz]
        edges = list(zip(self.i[ids].tolist(), self.j[ids].tolist(),
                         x[nz].tolist(), ids.tolist()))
        adj = [[] for _ in range(n)]
        # x_ij <= y_i is the singleton odd-cut inequality.
        for a, b, t, e in edges:
            adj[a].append((b, t, e))
            adj[b].append((a, t, e))
            if t > y[a]+1e-6:
                self.cut([a], F=(e,))
            if t > y[b]+1e-6:
                self.cut([b], F=(e,))
        tested = set()

        def test(S):
            if len(S) < 2:
                return
            S = frozenset(S)
            if S in tested:
                return
            tested.add(S)
            cap = residual = 0.
            F = []
            for a in S:
                for b, t, e in adj[a]:
                    if b not in S:
                        cap += t
                        if t > .5:
                            residual += 1-t
                            F.append(e)
                        else:
                            residual += t
            if residual < 1.-1.e-6 and len(F) % 2:
                self.cut(S, F=F)
            if 0 not in S and cap < 2.-1.e-6:
                k = max(S, key=lambda a: (y[a], P[a]))
                if cap < 2*y[k]-1.e-6:
                    self.cut(S, k)

        # Shrink support at different levels, including components of
        # fractional edges for separating the parity of boundary edges.
        groups = [[(a, b) for a, b, t, _ in edges],
                  [(a, b) for a, b, t, _ in edges if t < 1-1e-7]]
        if len(groups[1]):
            for cutoff in (.999999, .5, .2, .8):
                groups.append([(a, b) for a, b, t, _ in edges if t >= cutoff])
            for cutoff in (.05, .2, .35):
                groups.append([(a, b) for a, b, t, _ in edges if cutoff <= t <= 1-cutoff])
        for g in groups:
            for S in connected_groups(g, n):
                test(S)
        self.support = [(a, b, t) for a, b, t, _ in edges]
        self.y = y

    def relax(self, until, passes):
        n = self.n
        for _ in range(passes):
            if now() >= until:
                break
            if self.lp is None:
                if self.active.sum() > 300000:
                    break
                self.lp = Model(self, np.flatnonzero(self.active))
            model = self.lp
            model.add_cuts(self.cuts)
            h = model.h
            h.setOptionValue('time_limit', max(.01, until-now()))
            h.run()
            if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
                break
            self.iter += 1
            sol = h.getSolution()
            v = np.asarray(sol.col_value)
            dual = np.asarray(sol.row_dual)
            # All additional rows have nonnegative edge coefficients
            # and nonnegative multipliers. Omitting them gives an upper
            # bound on reduced profit of each inactive column.
            rc = -dual[self.i] - dual[self.j] - max(0., dual[n])*self.cost
            inactive = ~self.active
            add = (rc > 1e-7) & inactive
            if add.any():
                self.active |= add
                self.lp = None
                continue
            cd = np.asarray(sol.col_dual)
            rc[model.idx] = cd[n:]
            self.rc = rc
            self.rc_y = cd[:n]
            self.obj = h.getObjectiveValue()
            self.dual = dual
            if not self.exact:
                self.cover = -math.inf
            self.tol = 1.e-5 + 1.e-9*abs(self.obj) + float(np.maximum(0, rc[inactive]).sum())
            if self.exact:
                self.bound = min(self.bound, self.obj + self.tol)
                if self.bound < best.value+unit:
                    raise Finished
            before = len(self.cuts)
            self.separate(v[:n], model.idx, v[n:])
            if verbose and (self.iter <= 5 or self.iter % 10 == 0):
                log('LP', self.iter, round(self.obj, 3), 'cols', len(model.idx),
                    'cuts', len(self.cuts), 'frac', int(((v>1e-6)&(v<.999999)).sum()))
            if len(self.cuts) == before:
                break
        return hasattr(self, 'rc')

    def price_blocks(self, until, width):
        # The master need not store a quadratic number of columns even
        # to certify a bound. Scan blocks for the most profitable missing
        # edges and add them to the sparse pool without renumbering cuts.
        if self.exact or self.cover >= width or now() >= until:
            return False
        n = self.n
        prices = np.full(n, -np.inf)
        prices[self.nodes] = -self.dual[self.nodes]
        time_price = max(0., self.dual[n])
        start = 0
        ai, aj, gains = [], [], []
        peak = -math.inf
        gap = self.obj+self.tol-best.value-unit
        threshold = -min(width, gap+.001) if gap >= 0 else 1.e-7
        for a in range(0, n, 96):
            if now() >= until:
                return False
            b = min(n, a+96)
            profit = prices[a:b, None]+prices[None, a:] - time_price*D[a:b, a:]
            profit[np.tril_indices(b-a)] = -np.inf
            present = (self.i >= a) & (self.i < b)
            profit[self.i[present]-a, self.j[present]-a] = -np.inf
            peak = max(peak, float(profit.max()))
            u, v = np.where(profit > threshold)
            if len(u):
                start += len(u)
                if start > max(30000, 10*n):
                    return False
                ai.append(u+a)
                aj.append(v+a)
                gains.append(profit[u, v])
        log('priced remaining columns', start, 'max', round(peak, 5))
        if peak <= 1.e-7:
            self.tol += n*max(0., peak)
            self.bound = min(self.bound, self.obj+self.tol)
            self.cover = max(0., -peak)
            if self.bound < best.value+unit:
                raise Finished
        if not start:
            return False
        self.i = np.concatenate([self.i]+ai)
        self.j = np.concatenate([self.j]+aj)
        self.cost = D[self.i, self.j]
        add = np.concatenate(gains)
        self.rc = np.r_[self.rc, np.minimum(0., add)]
        self.active = np.r_[self.active, add > 1.e-7]
        self.lp = None
        if peak <= 1.e-7:
            self.cover = max(0., -threshold)
            return False
        return True

    def primal(self, until):
        if all(x > .999999 for a, b, x in self.support):
            cycles = decompose([(a, b) for a, b, x in self.support])
            if cycles:
                cycles_to_route(cycles, until)
                if len(leaves) and len(cycles) == 1:
                    insert(cycles[0], until)
        else:
            round_lp(self.y, self.support, until)
        if self.bound < best.value+unit:
            raise Finished

    def mip(self, radius, until):
        self.update_tour()
        idx = np.flatnonzero((self.rc >= -radius) | self.incumbent_edges)
        model = Model(self, idx, True, radius)
        h = model.h
        before = len(self.cuts)
        processed = set()
        patches = []
        def process(a):
            # Use only a checked, integral single tour as an incumbent.
            x = np.asarray(a)[self.n:]
            if len(x) != len(idx):
                return
            z = np.flatnonzero(x > .5)
            chosen = leaves[np.asarray(a)[leaves] > .5]
            signature = (z.tobytes(), chosen.tobytes())
            if signature in processed:
                return
            processed.add(signature)
            tours = decompose(zip(model.i[z].tolist(), model.j[z].tolist()))
            if len(tours) == 1:
                best.offer(expanded(tours[0], chosen) if len(chosen) else tours[0])
            elif tours:
                for S in tours[1:]:
                    self.cut(S, max(S, key=lambda k: P[k]))
                patches.append(tours)

        def incumbent(event):
            process(event.data_out.mip_solution)

        h.cbMipImprovingSolution.subscribe(incumbent)
        if now() >= until:
            return False, False
        h.setOptionValue("time_limit", max(.01, until-now()))
        h.run()
        h.cbMipImprovingSolution.unsubscribe(incumbent)
        sol = h.getSolution()
        if sol.value_valid:
            process(sol.col_value)
        info = h.getInfo()
        proven = h.getModelStatus() == hs.HighsModelStatus.kOptimal and info.mip_gap <= 1e-9
        bound = info.mip_dual_bound
        if proven:
            bound = info.objective_function_value
        log('MIP', round(radius, 3), len(idx), 'primal', info.objective_function_value,
            'bound', bound, 'cuts+', len(self.cuts)-before, 'nodes', info.mip_node_count)
        if self.cover >= 0 and sol.value_valid and math.isfinite(bound):
            # Any solution outside this core loses more than radius
            # relative to the LP optimum.
            covered = min(radius, self.cover)
            self.bound = min(self.bound, max(bound+self.tol, self.obj+self.tol-covered))
            if self.bound < best.value+unit:
                raise Finished
        for tours in patches[-3:][::-1]:
            if now() >= stop:
                break
            cycles_to_route(tours, min(stop, now()+.08))
        if self.bound < best.value+unit:
            raise Finished
        return proven, len(self.cuts) != before


def make_problem():
    n = len(P)
    # Shortest distances give safe round-trip and edge tests even for
    # a nonmetric matrix. Do not assume that direct links are shortest.
    dist = D[0].copy()
    done = np.zeros(n, dtype=bool)
    for _ in range(n):
        check_time()
        i = int(np.where(done, np.iinfo(np.int64).max, dist).argmin())
        if dist[i] > B//2:
            break
        done[i] = True
        np.minimum(dist, dist[i]+D[i], out=dist)
    # Generate a sparse LP with only the cheapest links initially.
    done[leaves] = False
    nodes = np.flatnonzero(done)
    size = len(nodes)
    exact = size*(size-1)//2 <= 2_500_000
    width = min(size-1, max(6, int(math.log2(size))))
    near = np.zeros(n, dtype=D.dtype)
    rows, cols = [], []
    for u, a in enumerate(nodes):
        if u % 32 == 0:
            check_time()
        near[a] = np.partition(D[a, nodes], width)[width]
        if exact:
            rest = nodes[u+1:]
            j = rest[dist[a] + D[a, rest] + dist[rest] <= B]
        else:
            count = min(size-1, 2*width)
            pref = D[a, nodes] - .2*P[nodes]/max(1, int(P.max()))
            other = nodes[np.argpartition(pref, count)[:count+1]]
            j = other[(a != other) & (dist[a]+D[a, other]+dist[other] <= B)]
        rows.append(np.full(len(j), a, dtype=np.int32))
        cols.append(j.astype(np.int32))
    i, j = np.concatenate(rows), np.concatenate(cols)
    if not exact:
        r = np.asarray(project(best.route))
        i = np.r_[i, r]
        j = np.r_[j, np.roll(r, -1)]
        keys = np.unique(np.minimum(i,j)*n + np.maximum(i,j))
        i, j = keys//n, keys%n
    mask = D[i, j] <= np.maximum(near[i], near[j])
    if mask.sum() > max(4000, 40*size):
        # Widespread ties. Limit the initial LP only, then price all
        # remaining columns, including the tied ones.
        rank = (D[i, j].astype(float) - (P[i]+P[j])/(4.*max(1, int(P.max()))))
        mask.fill(False)
        mask[np.argpartition(rank, 20*size)[:20*size]] = True
    log('model', n, size, len(i), 'initial', int(mask.sum()), 'exact', exact)
    return Problem(i, j, exact, mask, nodes)


def search(prob):
    remaining = stop-now()
    local = Neighborhood()
    if not prob.relax(now()+.4*remaining, 70):
        local.advance(stop)
        return
    log('LP root', prob.iter, prob.obj, len(prob.cuts))
    prob.primal(min(stop, now()+.3))
    width = max(prob.scale*.028, .5*unit)
    batch = .55
    laps = 0
    while now() < stop-.08:
        if prob.bound < best.value+unit or best.value == upper:
            raise Finished
        if not prob.exact and laps < 5:
            until = min(stop, now()+min(2., (stop-now())*.3))
            if prob.price_blocks(until, width):
                prev = prob.obj
                prob.relax(until, 15)
                prob.primal(min(stop, now()+.1))
                if prob.obj != prev:
                    laps += 1
                    continue
        gap = max(prob.tol, prob.obj-best.value-unit+2*prob.tol)
        radius = min(width, gap)
        if len(prob.i) < 1000 and prob.exact:
            radius = gap
        count = int((prob.rc >= -radius).sum())
        if count > 50000:
            radius = max(prob.tol, float(np.partition(-prob.rc, 49999)[49999])-1.e-6)
            if (prob.rc >= -radius).sum() > 90000:
                break
        until = min(stop-.01, now()+batch)
        proven, cut = prob.mip(radius, until)
        laps += 1
        if cut and stop-now() > .08:
            if not prob.relax(min(stop, now()+1.0), 20):
                return
            prob.primal(min(stop, now()+.08))
        if proven and not cut:
            width *= 2.5
            if (not prob.exact and radius >= gap) or count > 50000:
                break
        elif not proven:
            batch = min(8., 1.9*batch)
            if radius < gap and laps % 2 == 0:
                width *= 1.6
        if now() < stop and laps % 3 == 0:
            round_lp(prob.y, prob.support, min(stop, now()+.08), .3)
        if not proven or not prob.exact:
            local.advance(min(stop, now()+min(.5, .09*batch)), prob.y)
    if best.value < upper and prob.bound >= best.value+unit:
        local.advance(stop, prob.y)


def solve(args):
    global D, P, B, unit, rng, hs, upper
    read_data(args)
    if best.d is None:
        return
    D, P, B = best.d, np.asarray(best.prizes, dtype=np.int64), best.budget
    initial_cycle(D, P, B)
    if not best.route:
        return
    check_time()
    rng = np.random.default_rng(347)
    unit = max(1, math.gcd(*best.prizes[1:]))
    total = sum(best.prizes)
    if best.value == total:
        return
    # Degree bound on how many nondepot prizes can be collected.
    cheap = np.empty(len(P), dtype=np.int64)
    for k in range(0, len(P), 256):
        check_time()
        cheap[k:k+256] = np.partition(D[k:k+256], 2, axis=1)[:, 1:3].sum(axis=1)
    m = int(np.searchsorted(np.sort(cheap[1:]).cumsum(), 2*B-cheap[0], side="right"))
    top = np.r_[0, 1+np.argsort(-P[1:], kind='stable')[:m]]
    upper = sum(best.prizes[i] for i in top)
    if best.value == upper:
        return
    top_tour(top, min(stop, now()+.55))
    if best.value == upper:
        return
    insert(best.route.copy(), min(stop, now()+.4))
    if best.value == upper:
        return
    repair(best.route.copy(), min(stop, now()+.12))
    check_time()
    if best.value == upper:
        return
    reduce_leaves()
    import highspy as hs
    prob = make_problem()
    search(prob)


def main():
    global deadline, stop, verbose
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', required=True)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--time-limit', required=True, type=float)
    args = parser.parse_args()
    deadline = t0 + args.time_limit - max(3.5, .08*args.time_limit)
    stop = deadline - .20
    verbose = bool(os.environ.get("OR_DEBUG"))
    try:
        solve(args)
    except Finished:
        log("done", best.value)
    except Exception:
        if verbose or 'best' not in globals() or not best.route:
            import traceback
            traceback.print_exc()
    if 'best' in globals() and best.route:
        os._exit(0)


if __name__ == "__main__":
    main()
