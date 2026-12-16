"""Orienteering Problem (fischetti1998) baseline: greedy insertion + iterated local search.

Pipeline
  1. parse the instance into a dense numpy travel-time matrix D (n x n) and prize vector P;
  2. write a safe fallback early (best-prize feasible triangle depot-a-b);
  3. construct by randomized ratio insertion (prize / insertion cost), shortening the tour with 2-opt and or-opt;
  4. iterated local search until the deadline: ruin (segment / random / worst-ratio removal) and recreate
     (randomized greedy insertion), local search = 2-opt + or-opt (shorten) -> insertion (add) -> replace moves
     (swap a visited node for a better unvisited one) until no improvement; simulated-annealing-like acceptance
     on the prize, restarts from the best; lexicographic objective (prize max, then travel time min).
The best solution is written atomically whenever it improves (throttled) and at the end.
"""
import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402

EPS = 1e-9


def log(*a):
    import sys
    print("[%.2f]" % (time.time() - T0), *a, file=sys.stderr, flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="fischetti1998")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=12345)
    return ap.parse_args()


class Writer:
    def __init__(self, path, ids, P):
        self.path = path
        self.ids = ids  # internal index -> city id
        self.P = P
        self.best_prize = -1.0
        self.best_len = float("inf")
        self.pending = None
        self.last_write = 0.0

    def offer(self, tour, length, prize, force=False):
        """tour: list of internal indices starting with depot (cycle, depot not repeated)."""
        if prize > self.best_prize + EPS or (abs(prize - self.best_prize) <= EPS and length < self.best_len - EPS):
            self.best_prize, self.best_len = prize, length
            self.pending = list(tour)
        if self.pending is not None and (force or time.time() - self.last_write > 1.0):
            self.flush()

    def flush(self):
        if self.pending is None:
            return
        t = self.pending
        ids = self.ids
        cyc = [int(ids[v]) for v in t] + [int(ids[t[0]])]
        obj = float(sum(int(round(self.P[v])) if float(self.P[v]).is_integer() else self.P[v] for v in t))
        sol = {
            "objective_value": obj,
            "visited_nodes": [int(ids[v]) for v in t],
            "edges": [[cyc[i], cyc[i + 1]] for i in range(len(t))],
            "tour": cyc,
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(sol, f)
        os.replace(tmp, self.path)
        self.pending = None
        self.last_write = time.time()


class OP:
    def __init__(self, D, P, depot, t0, rng, deadline):
        self.D = D
        self.P = P
        self.n = len(P)
        self.depot = depot
        self.t0 = float(t0)
        self.rng = rng
        self.deadline = deadline

    # ------------------------------------------------------------------ basics
    def length(self, t):
        ta = np.asarray(t)
        return float(self.D[ta, np.roll(ta, -1)].sum())

    def prize(self, t):
        return float(self.P[np.asarray(t)].sum())

    def rotate(self, t):
        k = t.index(self.depot)
        return t[k:] + t[:k]

    # ------------------------------------------------------------------ shortening
    def two_opt(self, t, L):
        """Best-improvement 2-opt on the cycle t (list). Returns (t, L)."""
        D = self.D
        m = len(t)
        if m < 4:
            return t, L
        ta = np.array(t)
        iu = np.triu_indices(m, 2)
        mask = np.zeros((m, m), dtype=bool)
        mask[iu] = True
        mask[0, m - 1] = False
        it = 0
        while it < 10 * m:
            it += 1
            na = np.roll(ta, -1)
            dcur = D[ta, na]
            G = dcur[:, None] + dcur[None, :] - D[np.ix_(ta, ta)] - D[np.ix_(na, na)]
            G[~mask] = 0.0
            k = int(np.argmax(G))
            i, j = divmod(k, m)
            g = G[i, j]
            if g <= EPS:
                break
            ta[i + 1:j + 1] = ta[i + 1:j + 1][::-1].copy()
            L -= g
        return ta.tolist(), L

    def or_opt(self, t, L, maxseg=3):
        """Move segments of 1..maxseg nodes (possibly reversed) to their best position. First improvement per pass."""
        D = self.D
        improved = True
        guard = 0
        while improved and guard < 50:
            guard += 1
            improved = False
            for s in range(1, maxseg + 1):
                m = len(t)
                if m < s + 3:
                    continue
                ta = np.array(t)
                na = np.roll(ta, -1)
                ecost = D[ta, na]
                idx = np.arange(m)
                first = ta
                last = ta[(idx + s - 1) % m]
                prev = ta[(idx - 1) % m]
                nxt = ta[(idx + s) % m]
                rem = D[prev, first] + D[last, nxt] - D[prev, nxt]  # saving for removing segment starting at i
                # insertion of segment i into edge e=(ta[e], na[e])
                c1 = D[np.ix_(first, ta)] + D[np.ix_(last, na)]  # orientation: ta[e] -> last ... first -> na[e]? no
                # orientation A: ta[e] -> first ... last -> na[e]
                cA = D[np.ix_(first, ta)] + D[np.ix_(last, na)]
                # orientation B (reversed): ta[e] -> last ... first -> na[e]
                cB = D[np.ix_(last, ta)] + D[np.ix_(first, na)]
                del c1
                ins = np.minimum(cA, cB) - ecost[None, :]
                gain = rem[:, None] - ins
                # invalid edges: e in {i-1, ..., i+s-1} (mod m)
                for d in range(-1, s):
                    gain[idx, (idx + d) % m] = -np.inf
                k = int(np.argmax(gain))
                i, e = divmod(k, m)
                if gain[i, e] > EPS:
                    seg_idx = [(i + q) % m for q in range(s)]
                    seg = [t[q] for q in seg_idx]
                    rev = cB[i, e] < cA[i, e]
                    a_node, b_node = t[e], t[(e + 1) % m]
                    segset = set(seg_idx)
                    rest = [t[q] for q in range(m) if q not in segset]
                    # find position of edge (a_node, b_node) in rest
                    pos = rest.index(a_node)
                    if rest[(pos + 1) % len(rest)] != b_node:
                        continue  # should not happen
                    ins_seg = seg[::-1] if rev else seg
                    t = rest[:pos + 1] + ins_seg + rest[pos + 1:]
                    L -= gain[i, e]
                    improved = True
        return self.rotate(t), L

    def shorten(self, t, L):
        for _ in range(5):
            L0 = L
            t, L = self.two_opt(t, L)
            t, L = self.or_opt(t, L)
            if L > L0 - EPS:
                break
        return t, L

    # ------------------------------------------------------------------ insertion
    def insert_greedy(self, t, L, intour, alpha=1.0, noise=0.0, beta=0.5):
        D, P, t0, rng = self.D, self.P, self.t0, self.rng
        while True:
            U = np.flatnonzero(~intour)
            if U.size == 0:
                break
            ta = np.array(t)
            na = np.roll(ta, -1)
            DU = D[U]
            cost = DU[:, ta] + DU[:, na] - D[ta, na][None, :]
            pos = cost.argmin(1)
            c = cost[np.arange(U.size), pos]
            feas = L + c <= t0 + EPS
            if not feas.any():
                break
            score = P[U] / np.power(np.maximum(c, 0.0) + beta, alpha)
            if noise > 0:
                score = score * (1.0 + noise * np.asarray([rng.random() for _ in range(U.size)]))
            score[~feas] = -np.inf
            k = int(np.argmax(score))
            u = int(U[k])
            p = int(pos[k])
            t.insert(p + 1, u)
            intour[u] = True
            L += float(c[k])
        return t, L

    # ------------------------------------------------------------------ replace moves
    def replace_moves(self, t, L, intour):
        """Swap visited v (not depot) for unvisited u when prize improves (or same prize, shorter)."""
        D, P, t0 = self.D, self.P, self.t0
        guard = 0
        while guard < 200:
            guard += 1
            m = len(t)
            U = np.flatnonzero(~intour)
            if U.size == 0 or m < 3:
                break
            ta = np.array(t)
            pa = np.roll(ta, 1)
            na = np.roll(ta, -1)
            vi = np.arange(1, m)  # positions of non-depot
            v = ta[vi]
            p_ = pa[vi]
            n_ = na[vi]
            DU = D[U]  # |U| x n
            # in-place replacement cost delta: D[p,u]+D[u,n]-D[p,v]-D[v,n]
            inplace = (DU[:, p_] + DU[:, n_]).T - (D[p_, v] + D[v, n_])[:, None]  # (m-1) x |U|
            # remove v elsewhere + insert u in best edge of current tour (edge not touching v)
            if m >= 4:
                sv = D[p_, v] + D[v, n_] - D[p_, n_]
                cost = DU[:, ta] + DU[:, na] - D[ta, na][None, :]  # |U| x m (edge e = ta[e]->na[e])
                # best and second best edge for each u (so we can avoid edges adjacent to v)
                order = np.argsort(cost, axis=1)[:, :3]
                cbest = np.take_along_axis(cost, order, 1)
                # for position i (1..m-1) adjacent edges are i-1 and i
                el = np.full((m - 1, U.size), np.inf)
                for r in range(3):
                    e = order[:, r]
                    ok = (e[None, :] != (vi - 1)[:, None]) & (e[None, :] != vi[:, None])
                    cand = np.where(ok, cbest[:, r][None, :], np.inf)
                    el = np.where(np.isinf(el), cand, el)
                elsewhere = el - sv[:, None]
                delta = np.minimum(inplace, elsewhere)
            else:
                delta = inplace
            newL = L + delta
            dp = P[U][None, :] - P[v][:, None]
            feas = newL <= t0 + EPS
            better = feas & ((dp > EPS) | ((np.abs(dp) <= EPS) & (delta < -EPS)))
            if not better.any():
                break
            score = np.where(better, dp * 1e6 - delta, -np.inf)
            k = int(np.argmax(score))
            i, j = divmod(k, U.size)
            pos = int(vi[i])
            u = int(U[j])
            vv = t[pos]
            if inplace[i, j] <= delta[i, j] + EPS:
                t[pos] = u
                L += float(inplace[i, j])
            else:
                del t[pos]
                ta2 = np.array(t)
                na2 = np.roll(ta2, -1)
                c2 = D[u, ta2] + D[u, na2] - D[ta2, na2]
                e = int(np.argmin(c2))
                t.insert(e + 1, u)
                L = self.length(t)
                if L > t0 + EPS:  # safety (should not happen); undo
                    t.remove(u)
                    t.insert(pos, vv)
                    L = self.length(t)
                    break
            intour[vv] = False
            intour[u] = True
        return t, L

    # ------------------------------------------------------------------ local search
    def local_search(self, t, L, intour, alpha=1.0, noise=0.0):
        best_key = None
        for _ in range(20):
            t, L = self.shorten(t, L)
            t, L = self.insert_greedy(t, L, intour, alpha, noise)
            t, L = self.replace_moves(t, L, intour)
            t, L = self.shorten(t, L)
            t, L = self.insert_greedy(t, L, intour, alpha, 0.0)
            key = (self.prize(t), -L)
            if best_key is not None and key <= best_key:
                break
            best_key = key
            if time.time() > self.deadline:
                break
        return t, L

    # ------------------------------------------------------------------ perturbation
    def ruin(self, t, intour, k):
        D, P, rng = self.D, self.P, self.rng
        m = len(t)
        k = max(1, min(k, m - 3))
        if k <= 0:
            return t
        mode = rng.random()
        if mode < 0.4:  # contiguous segment (not depot)
            start = rng.randrange(1, m)
            rem = set()
            q = start
            while len(rem) < k:
                if q != 0:
                    rem.add(q)
                q = (q + 1) % m
        elif mode < 0.7:  # random nodes
            rem = set(rng.sample(range(1, m), k))
        else:  # worst prize / saving ratio, with noise
            ta = np.array(t)
            pa = np.roll(ta, 1)
            na = np.roll(ta, -1)
            sv = D[pa, ta] + D[ta, na] - D[pa, na]
            r = P[ta] / (sv + 0.5)
            r = r * np.asarray([0.5 + rng.random() for _ in range(m)])
            r[0] = np.inf
            rem = set(np.argsort(r)[:k].tolist())
        newt = []
        for q in range(m):
            if q in rem:
                intour[t[q]] = False
            else:
                newt.append(t[q])
        return newt


# ---------------------------------------------------------------------- tour helpers
def cycles_from_edges(n, edges):
    """edges: list of (i, j). Returns list of cycles (lists of nodes) of the 2-regular support graph."""
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    seen = [False] * n
    cycles = []
    for s in range(n):
        if seen[s] or not adj[s]:
            continue
        cyc = [s]
        seen[s] = True
        prev, cur = -1, s
        while True:
            nb = [w for w in adj[cur] if w != prev]
            if not nb:
                break
            nxt = nb[0]
            if nxt == s or seen[nxt]:
                break
            cyc.append(nxt)
            seen[nxt] = True
            prev, cur = cur, nxt
        cycles.append(cyc)
    return cycles


def merge_subtours(op, main, others, force=False):
    """Splice other cycles into main (best 2-exchange). Without force only while the budget allows."""
    D, t0 = op.D, op.t0
    L = op.length(main)
    others = sorted(others, key=lambda c: -op.prize(c))
    for C in others:
        if len(C) < 2:
            continue
        ma = np.array(main)
        mn = np.roll(ma, -1)
        ca = np.array(C)
        cn = np.roll(ca, -1)
        LC = float(D[ca, cn].sum())
        base = L + LC - D[ma, mn][:, None] - D[ca, cn][None, :]
        o1 = base + D[np.ix_(ma, ca)] + D[np.ix_(mn, cn)]
        o2 = base + D[np.ix_(ma, cn)] + D[np.ix_(mn, ca)]
        k1 = int(np.argmin(o1))
        k2 = int(np.argmin(o2))
        best = min(o1.flat[k1], o2.flat[k2])
        if best > t0 + EPS and not force:
            continue
        m = len(C)
        if o1.flat[k1] <= o2.flat[k2]:
            i, j = divmod(k1, m)
            # a=main[i] -> C[j] -> C[j-1] -> ... -> C[j+1] -> b=main[i+1]
            seg = [C[(j - q) % m] for q in range(m)]
        else:
            i, j = divmod(k2, m)
            # a -> C[j+1] -> C[j+2] ... -> C[j] -> b
            seg = [C[(j + 1 + q) % m] for q in range(m)]
        main = main[:i + 1] + seg + main[i + 1:]
        L = op.length(main)
    return op.rotate(main), L


def repair(op, cycles, ls=True):
    """Turn a set of disjoint cycles (MIP solution with subtours) into a feasible tour."""
    D, P, t0, depot = op.D, op.P, op.t0, op.depot
    main = [c for c in cycles if depot in c]
    rest = [c for c in cycles if depot not in c]
    if not main or len(main[0]) < 3:
        return None, None
    t = op.rotate(main[0])
    if rest:
        t, L = merge_subtours(op, t, rest, force=True)
    L = op.length(t)
    t, L = op.shorten(t, L)
    guard = 0
    while L > t0 + EPS and len(t) > 3 and guard < 10 * op.n:
        guard += 1
        ta = np.array(t)
        pa = np.roll(ta, 1)
        na = np.roll(ta, -1)
        sv = D[pa, ta] + D[ta, na] - D[pa, na]
        r = P[ta] / np.maximum(sv, 1e-6)
        r[0] = np.inf
        r[sv <= EPS] = np.inf
        q = int(np.argmin(r))
        if not np.isfinite(r[q]):
            q = int(np.argmax(np.where(np.arange(len(t)) > 0, sv, -np.inf)))
        del t[q]
        L -= float(sv[q])
        if guard % 10 == 0:
            t, L = op.shorten(t, op.length(t))
    L = op.length(t)
    if L > t0 + EPS or len(t) < 3:
        return None, None
    if ls:
        intour = np.zeros(op.n, dtype=bool)
        intour[t] = True
        t, L = op.insert_greedy(t, L, intour)
        t, L = op.replace_moves(t, L, intour)
        t, L = op.shorten(t, L)
        t, L = op.insert_greedy(t, L, intour)
    return op.rotate(t), L


# ---------------------------------------------------------------------- MIP (HiGHS, cutting-plane loop)
class MIP:
    def __init__(self, op, cand_edges, integral_prizes):
        import highspy
        self.hp = highspy
        self.op = op
        n = op.n
        self.n = n
        EI = np.array([e[0] for e in cand_edges], dtype=np.int64)
        EJ = np.array([e[1] for e in cand_edges], dtype=np.int64)
        self.EI, self.EJ = EI, EJ
        m = len(EI)
        self.m = m
        self.eindex = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(EI, EJ))}
        EC = op.D[EI, EJ]
        h = highspy.Highs()
        h.silent()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 0)
        if integral_prizes:
            h.setOptionValue("mip_rel_gap", 0.0)
            h.setOptionValue("mip_abs_gap", 0.999)
        self.h = h
        inf = highspy.kHighsInf
        self.inf = inf
        lb = np.zeros(m + n)
        ub = np.ones(m + n)
        lb[m + op.depot] = 1.0
        cost = np.concatenate([np.zeros(m), -op.P])
        h.addCols(m + n, cost, lb, ub, 0, np.array([], dtype=np.int32), np.array([], dtype=np.int32),
                  np.array([], dtype=np.float64))
        rows = [(-inf, op.t0, np.arange(m), EC)]
        inc = [[] for _ in range(n)]
        for e in range(m):
            inc[EI[e]].append(e)
            inc[EJ[e]].append(e)
        for v in range(n):
            idx = np.array(inc[v] + [m + v])
            val = np.ones(len(idx))
            val[-1] = -2.0
            rows.append((0.0, 0.0, idx, val))
        for e in range(m):
            rows.append((-inf, 0.0, np.array([e, m + EI[e]]), np.array([1.0, -1.0])))
            rows.append((-inf, 0.0, np.array([e, m + EJ[e]]), np.array([1.0, -1.0])))
        self.addrows(rows)
        self.ncuts = 0
        self.seen_cuts = set()
        self.collected = []

        def on_sol(e):
            try:
                if len(self.collected) < 40:
                    self.collected.append(np.array(e.data_out.mip_solution, dtype=np.float64))
            except Exception:
                pass
        try:
            h.cbMipImprovingSolution.subscribe(on_sol)
            h.enableCallbacks() if hasattr(h, "enableCallbacks") else None
        except Exception:
            pass

    def addrows(self, rows):
        if not rows:
            return
        lo = np.array([r[0] for r in rows], dtype=np.float64)
        hi = np.array([r[1] for r in rows], dtype=np.float64)
        starts = np.zeros(len(rows), dtype=np.int32)
        s = 0
        for k, r in enumerate(rows):
            starts[k] = s
            s += len(r[2])
        idx = np.concatenate([np.asarray(r[2], dtype=np.int32) for r in rows])
        val = np.concatenate([np.asarray(r[3], dtype=np.float64) for r in rows])
        self.h.addRows(len(rows), lo, hi, len(idx), starts, idx, val)

    def cuts(self, x, y, thr, per_comp=3):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n, m, EI, EJ = self.n, self.m, self.EI, self.EJ
        s = x > thr
        g = coo_matrix((np.ones(int(s.sum())), (EI[s], EJ[s])), shape=(n, n))
        nc, lab = connected_components(g, directed=False)
        out = []
        dl = lab[self.op.depot]
        for comp in range(nc):
            if comp == dl:
                continue
            C = np.flatnonzero(lab == comp)
            if y[C].max() < 1e-6:
                continue
            inC = np.zeros(n, dtype=bool)
            inC[C] = True
            cut = np.flatnonzero(inC[EI] != inC[EJ])
            xs = float(x[cut].sum())
            vs = C[np.argsort(-y[C], kind="stable")][:per_comp]
            ckey = tuple(C.tolist())
            for v in vs:
                if (ckey, int(v)) in self.seen_cuts:
                    continue
                if y[v] > 1e-6 and xs < 2.0 * y[v] - 1e-6:
                    self.seen_cuts.add((ckey, int(v)))
                    idx = np.concatenate([cut, [m + v]])
                    val = np.ones(len(idx))
                    val[-1] = -2.0
                    out.append((0.0, self.inf, idx, val))
        self.ncuts += len(out)
        return out

    def solution_vector(self, tour):
        n, m = self.n, self.m
        col = np.zeros(m + n)
        k = len(tour)
        for q in range(k):
            a, b = tour[q], tour[(q + 1) % k]
            e = self.eindex.get((min(a, b), max(a, b)))
            if e is None:
                return None
            col[e] = 1.0
        col[m + np.array(tour)] = 1.0
        return col

    def lp_rounds(self, deadline, max_rounds=50):
        h = self.h
        for _ in range(max_rounds):
            rem = deadline - time.time()
            if rem < 1.0:
                return False
            h.setOptionValue("time_limit", float(rem))
            h.run()
            sol = h.getSolution()
            xv = np.array(sol.col_value)
            x, y = xv[:self.m], xv[self.m:]
            cs = []
            for thr in (1e-6, 0.3, 0.6, 0.9):
                cs += self.cuts(x, y, thr)
            if not cs:
                return True
            self.addrows(cs)
        return True

    def set_integral(self):
        N = self.m + self.n
        self.h.changeColsIntegrality(N, np.arange(N, dtype=np.int32), np.ones(N, dtype=np.uint8))

    def mip_round(self, deadline, incumbent=None):
        """Solve the MIP once. Returns (status_str, edges list or None, is_optimal)."""
        h = self.h
        rem = deadline - time.time()
        if rem < 0.5:
            return "time", None, False
        h.setOptionValue("time_limit", float(rem))
        if incumbent is not None:
            col = self.solution_vector(incumbent)
            if col is not None:
                try:
                    h.setSolution(len(col), np.arange(len(col), dtype=np.int32), col)
                except Exception:
                    pass
        self.collected = []
        h.run()
        st = h.modelStatusToString(h.getModelStatus())
        info = h.getInfo()
        if info.primal_solution_status != 2:
            return st, None, False
        xv = np.array(h.getSolution().col_value)
        x = xv[:self.m]
        sel = np.flatnonzero(x > 0.5)
        edges = [(int(self.EI[e]), int(self.EJ[e])) for e in sel]
        return st, edges, h.getModelStatus() == self.hp.HighsModelStatus.kOptimal


def candidate_edges(D, k=10, cap=40000):
    n = D.shape[0]
    if n <= 80:
        iu, ju = np.triu_indices(n, 1)
        return set(zip(iu.tolist(), ju.tolist()))
    while True:
        Dm = D.copy()
        np.fill_diagonal(Dm, np.inf)
        kk = min(k, n - 1)
        kth = np.partition(Dm, kk - 1, axis=1)[:, kk - 1]
        ok = (Dm <= kth[:, None] + EPS) | (Dm <= kth[None, :] + EPS)
        ok = np.triu(ok, 1)
        cnt = int(ok.sum())
        if cnt <= cap or k <= 3:
            break
        k = max(3, k * 2 // 3)
    iu, ju = np.nonzero(ok)
    if cnt > cap:  # heavy ties: keep the cheapest cap edges
        c = D[iu, ju]
        o = np.argsort(c, kind="stable")[:cap]
        iu, ju = iu[o], ju[o]
    return set(zip(iu.tolist(), ju.tolist()))


def solve(args):
    with open(args.instance) as f:
        data = json.load(f)
    n = int(data["n"])
    depot_id = int(data["depot"])
    t0 = float(data["t0"])
    ids = list(range(1, n + 1))
    pos_of = {c: i for i, c in enumerate(ids)}
    P = np.zeros(n)
    for k, v in data["prizes"].items():
        c = int(k)
        if c in pos_of:
            P[pos_of[c]] = float(v)
    BIG = 1e12
    D = np.full((n, n), BIG)
    np.fill_diagonal(D, 0.0)
    for k, v in data["travel_times"].items():
        a, b = k.strip().strip("()").split(",")
        i, j = pos_of[int(a)], pos_of[int(b)]
        D[i, j] = D[j, i] = float(v)
    del data
    depot = pos_of[depot_id]
    integral_prizes = bool(np.all(P == np.round(P)))

    tl = float(args.time_limit)
    deadline = T0 + tl - max(3.0, 0.07 * tl)
    rng = random.Random(args.seed)
    writer = Writer(args.output, ids, P)

    # ---------------- fallback: best-prize feasible triangle
    others = np.array([v for v in range(n) if v != depot])
    sub = D[np.ix_(others, others)]
    tri = D[depot, others][:, None] + sub + D[others, depot][None, :]
    np.fill_diagonal(tri, np.inf)
    feas = tri <= t0 + EPS
    if feas.any():
        score = np.where(feas, (P[others][:, None] + P[others][None, :]) * 1e6 - tri, -np.inf)
    else:
        score = -tri
    ia, ib = np.unravel_index(int(np.argmax(score)), score.shape)
    t = [depot, int(others[ia]), int(others[ib])]
    op = OP(D, P, depot, t0, rng, deadline)
    L = op.length(t)
    writer.offer(t, L, op.prize(t), force=True)
    if not feas.any():
        return  # no feasible tour with >= 3 cities exists
    best = list(t)
    bestL, bestP = L, op.prize(t)
    upper = float(P.sum())

    def consider(tt, LL):
        nonlocal best, bestL, bestP
        if LL > t0 + EPS or len(tt) < 3:
            return
        pz = op.prize(tt)
        if (pz, -LL) > (bestP, -bestL):
            best, bestL, bestP = list(tt), LL, pz
            writer.offer(best, bestL, bestP, force=True)

    # ---------------- quick heuristic construction
    try:
        tt = list(t)
        intour = np.zeros(n, dtype=bool)
        intour[tt] = True
        tt, LL = op.insert_greedy(tt, op.length(tt), intour, alpha=1.0)
        consider(tt, LL)
        op.deadline = min(deadline, time.time() + max(1.0, 0.05 * tl))
        tt, LL = op.local_search(tt, LL, intour, alpha=1.0)
        consider(tt, LL)
        op.deadline = deadline
    except Exception:
        import traceback
        traceback.print_exc()

    # ---------------- MIP with cutting planes on a candidate edge set
    proven = False
    try:
        if bestP < upper - EPS:
            cand = candidate_edges(D)
            k = len(best)
            for q in range(k):
                a, b = best[q], best[(q + 1) % k]
                cand.add((min(a, b), max(a, b)))
            cand = sorted(cand)
            mip = MIP(op, cand, integral_prizes)
            mip_deadline = deadline - 0.5
            log("cand edges", len(cand), "heur", bestP)
            mip.lp_rounds(mip_deadline)
            log("lp done cuts", mip.ncuts)
            mip.set_integral()
            while time.time() < mip_deadline:
                st, edges, opt = mip.mip_round(mip_deadline, incumbent=best)
                sols = list(mip.collected)
                log("mip round", st, "edges", None if edges is None else len(edges), "best", bestP,
                    "collected", len(sols))
                if edges is None:
                    break
                cyc = cycles_from_edges(n, edges)
                single = len(cyc) == 1 and depot in cyc[0]
                if single:
                    tt = op.rotate(cyc[0])
                    consider(tt, op.length(tt))
                    if opt:
                        proven = True
                    log("single tour", op.prize(tt), "opt", opt)
                    break
                # cuts from the final and all intermediate incumbents
                cs = []
                xv = np.zeros(mip.m + n)
                for (a, b) in edges:
                    xv[mip.eindex[(a, b)]] = 1.0
                    xv[mip.m + a] = xv[mip.m + b] = 1.0
                for vec in [xv] + sols:
                    if len(vec) != mip.m + n:
                        continue
                    cs += mip.cuts(vec[:mip.m], vec[mip.m:], 0.5, per_comp=5)
                # repair the final solution into a feasible tour (incumbent for the next round)
                if time.time() < mip_deadline - 1.0:
                    rt, rL = repair(op, cyc)
                    if rt is not None:
                        consider(rt, rL)
                if not cs:
                    log("no cuts found")
                    break
                mip.addrows(cs)
    except Exception:
        import traceback
        traceback.print_exc()

    # ---------------- ILS with the remaining time (if not proven optimal)
    if not proven and time.time() < deadline - 0.5:
        try:
            cur, curL, curP = list(best), bestL, bestP
            intour = np.zeros(n, dtype=bool)
            intour[cur] = True
            it = 0
            since_best = 0
            start = time.time()
            total = max(deadline - start, 1e-6)
            while time.time() < deadline:
                it += 1
                frac = min(1.0, (time.time() - start) / total)
                temp = max(0.0, 0.02 * (1.0 - frac))
                m = len(cur)
                kmax = max(2, int(0.15 * m))
                k = 1 + int(rng.random() ** 2 * kmax)
                tt = list(cur)
                it_in = intour.copy()
                tt = op.ruin(tt, it_in, k)
                tt = op.rotate(tt) if op.depot in tt else tt
                LL = op.length(tt)
                alpha = rng.choice((0.5, 1.0, 1.0, 1.5, 2.0))
                tt, LL = op.local_search(tt, LL, it_in, alpha=alpha, noise=0.3 * rng.random())
                if LL > t0 + EPS:
                    continue
                pz = op.prize(tt)
                if (pz, -LL) > (bestP, -bestL):
                    consider(tt, LL)
                    since_best = 0
                else:
                    since_best += 1
                if pz > curP + EPS or (abs(pz - curP) <= EPS and LL <= curL + EPS) or \
                        (temp > 0 and pz >= curP * (1.0 - temp * rng.random())):
                    cur, curL, curP, intour = tt, LL, pz, it_in
                if since_best > 0 and since_best % 150 == 0:
                    cur, curL, curP = list(best), bestL, bestP
                    intour = np.zeros(n, dtype=bool)
                    intour[cur] = True
        except Exception:
            import traceback
            traceback.print_exc()
    writer.flush()
    log("final", writer.best_prize, writer.best_len)


def main():
    args = parse_args()
    solve(args)


if __name__ == "__main__":
    main()
