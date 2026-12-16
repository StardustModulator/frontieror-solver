#!/usr/bin/env python3
"""Orienteering problem (fischetti1998): maximize collected prize on a depot tour with length <= t0.

Ruin-and-recreate ILS: greedy prize/cost insertion, 2-opt + or-opt (neighbor lists, queue-driven),
replace (swap visited<->unvisited) moves, segment / spatial / random ruin, SA-style acceptance.
"""
import time

T_START = time.time()

import argparse
import json
import math
import os
import random
import sys
from collections import deque

import numpy as np

BIGC = 10 ** 15
LOG = bool(os.environ.get("FO_LOG"))
PRM = {"TS": 0.5, "TE": 0.02, "RS": 600, "KF": 0.15, "OF": 0.4, "FP": 0.65, "EP": 300, "CN": 0.5, "NP": 2, "SEED": 12345,
       "MIP": 1, "KN": 8}
for _k in list(PRM):
    if ("FO_" + _k) in os.environ:
        PRM[_k] = type(PRM[_k])(float(os.environ["FO_" + _k]))


# ----------------------------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="fischetti1998")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    return ap.parse_args()


def load(path):
    with open(path) as f:
        data = json.load(f)
    n = int(data["n"])
    depot = int(data.get("depot", 1))
    t0 = data["t0"]
    prizes_raw = data.get("prizes", {})
    prize = [0] * n
    for k, v in prizes_raw.items():
        c = int(str(k).strip().strip("()")) - 1
        if 0 <= c < n:
            prize[c] = v
    BIG = 10 ** 15
    D = np.full((n, n), BIG, dtype=np.int64)
    np.fill_diagonal(D, 0)
    tt = data.get("travel_times", {})
    I = np.empty(len(tt), dtype=np.int64)
    J = np.empty(len(tt), dtype=np.int64)
    V = np.empty(len(tt), dtype=np.float64)
    idx = 0
    for k, v in tt.items():
        s = k.strip().strip("()")
        a, b = s.split(",")
        I[idx] = int(a) - 1
        J[idx] = int(b) - 1
        V[idx] = v
        idx += 1
    I = I[:idx]; J = J[:idx]; V = V[:idx]
    ok = (I >= 0) & (I < n) & (J >= 0) & (J < n)
    I = I[ok]; J = J[ok]; V = V[ok]
    isint = bool(np.all(V == np.round(V)))
    if not isint:
        # scale to keep exact-ish integer arithmetic; feasibility rechecked with original floats
        pass
    D[I, J] = np.round(V).astype(np.int64) if isint else np.ceil(V * 1000).astype(np.int64)
    D[J, I] = D[I, J]
    raw = {}
    if not isint:
        for a, b, v in zip(I.tolist(), J.tolist(), V.tolist()):
            raw[(min(a, b), max(a, b))] = v
    tl = t0 if isint else int(math.floor(t0 * 1000))
    return n, depot - 1, int(tl), prize, D, isint, raw, t0


# ----------------------------------------------------------------------------------------------
class Solver:
    def __init__(self, n, depot, t0, prize, D, deadline, seed=12345):
        self.n = n
        self.dep = depot
        self.t0 = t0
        self.prize = prize
        self.D = D
        self.Dl = D.tolist()
        self.deadline = deadline
        self.rng = random.Random(seed)
        self.nrng = np.random.default_rng(seed)
        mx = int(D.max())
        if mx < 4 * 10 ** 8:
            self.Dm = D.astype(np.int32)
            self.BIGV = 2 * 10 ** 9 - 1
        else:
            self.Dm = D
            self.BIGV = BIGC
        self.parr = np.array(prize, dtype=np.float64)
        K = min(12, n - 1)
        if K > 0:
            Dm = D.astype(np.float64).copy()
            np.fill_diagonal(Dm, np.inf)
            nb = np.argpartition(Dm, K - 1, axis=1)[:, :K] if K < n - 1 else np.argsort(Dm, axis=1)[:, :K]
            rows = np.arange(n)[:, None]
            order = np.argsort(Dm[rows, nb], axis=1)
            nb = nb[rows, order]
            self.neigh = nb.tolist()
        else:
            self.neigh = [[] for _ in range(n)]
        # spatial ruin ordering (lazy)
        self.cand_mask = np.array([(prize[i] > 0 and i != depot) for i in range(n)], dtype=bool)
        # nodes that can be reached at all
        reach = (D[depot] + D[:, depot]) <= t0
        self.cand_mask &= reach

    # ---------------------------------------------------------------- basic
    def length(self, t):
        Dl = self.Dl
        m = len(t)
        if m <= 1:
            return 0
        s = 0
        for i in range(m):
            s += Dl[t[i - 1]][t[i]]
        return s

    def score(self, t):
        p = self.prize
        return sum(p[v] for v in t)

    def build_pos(self, t):
        pos = [-1] * self.n
        for i, v in enumerate(t):
            pos[v] = i
        return pos

    # ---------------------------------------------------------------- length LS
    def ls_length(self, t, pos, queue):
        """Queue-driven 2-opt + or-opt on cyclic list t (in-place). Returns length delta (<=0)."""
        m = len(t)
        if m < 5:
            return 0
        Dl = self.Dl
        neigh = self.neigh
        total = 0
        inq = set()
        dq = deque()
        for v in queue:
            if pos[v] >= 0 and v not in inq:
                inq.add(v); dq.append(v)
        guard = 0
        while dq:
            guard += 1
            if guard & 255 == 0 and time.time() > self.deadline:
                break
            a = dq.popleft()
            inq.discard(a)
            i = pos[a]
            if i < 0:
                continue
            Da = Dl[a]
            moved = None
            # ---------------- 2-opt, successor direction
            b = t[(i + 1) % m]
            dab = Da[b]
            for c in neigh[a]:
                j = pos[c]
                if j < 0:
                    continue
                dac = Da[c]
                if dac >= dab:
                    break
                d = t[(j + 1) % m]
                if c == b or d == a:
                    continue
                delta = dac + Dl[b][d] - dab - Dl[c][d]
                if delta < 0:
                    # reverse b..c  (indices i+1 .. j cyclic)
                    self._rev(t, pos, (i + 1) % m, j)
                    total += delta
                    moved = (a, b, c, d)
                    break
            if moved is None:
                # ---------------- 2-opt, predecessor direction
                b = t[i - 1]
                dab = Da[b]
                for c in neigh[a]:
                    j = pos[c]
                    if j < 0:
                        continue
                    dac = Da[c]
                    if dac >= dab:
                        break
                    d = t[j - 1]
                    if c == b or d == a:
                        continue
                    delta = dac + Dl[b][d] - dab - Dl[c][d]
                    if delta < 0:
                        # reverse a..d (indices i .. j-1 cyclic)
                        self._rev(t, pos, i, (j - 1) % m)
                        total += delta
                        moved = (a, b, c, d)
                        break
            if moved is None:
                r = self._oropt(t, pos, a)
                if r is not None:
                    delta, nodes = r
                    total += delta
                    moved = nodes
                    t_new_len = len(t)
                    assert t_new_len == m
            if moved is not None:
                for v in moved:
                    if v not in inq:
                        inq.add(v); dq.append(v)
                if a not in inq:
                    inq.add(a); dq.append(a)
        return total

    def _rev(self, t, pos, i1, j1):
        m = len(t)
        if i1 <= j1:
            lo, hi = i1, j1
        else:
            lo, hi = j1 + 1, i1 - 1
            if lo > hi:
                return
        # reverse shorter? (both give same cycle) - choose the shorter for speed
        seglen = hi - lo + 1
        if seglen * 2 > m:
            # reverse the complement instead: indices hi+1 .. lo-1 cyclic
            # do via rotation-free approach: complement may wrap; just reverse the segment
            pass
        t[lo:hi + 1] = t[lo:hi + 1][::-1]
        for k in range(lo, hi + 1):
            pos[t[k]] = k

    def _oropt(self, t, pos, a):
        m = len(t)
        Dl = self.Dl
        neigh = self.neigh
        i = pos[a]
        for k in (1, 2, 3):
            if m < k + 3:
                break
            seg = [t[(i + q) % m] for q in range(k)]
            s1 = seg[0]; sk = seg[-1]
            p = t[i - 1]
            nx = t[(i + k) % m]
            gain = Dl[p][s1] + Dl[sk][nx] - Dl[p][nx]
            if gain <= 0:
                continue
            segset = set(seg)
            best = None
            bestd = 0
            for end in ((s1, sk) if k > 1 else (s1,)):
                for c in neigh[end]:
                    jc = pos[c]
                    if jc < 0 or c in segset:
                        continue
                    if Dl[end][c] >= gain:
                        break
                    for v in (t[(jc + 1) % m], t[jc - 1]):
                        if v in segset:
                            continue
                        u = c
                        if (u == p and v == nx) or (u == nx and v == p):
                            continue
                        duv = Dl[u][v]
                        # orientation u-s1..sk-v
                        c1 = Dl[u][s1] + Dl[sk][v] - duv
                        c2 = Dl[u][sk] + Dl[s1][v] - duv
                        if c1 <= c2:
                            d = c1 - gain; orient = 0
                        else:
                            d = c2 - gain; orient = 1
                        if d < bestd:
                            bestd = d; best = (u, v, orient)
            if best is not None:
                u, v, orient = best
                r = t[i:] + t[:i]
                rest = r[k:]
                iu = rest.index(u)
                L = len(rest)
                if rest[(iu + 1) % L] == v:
                    ins = seg if orient == 0 else seg[::-1]
                    newt = rest[:iu + 1] + ins + rest[iu + 1:]
                else:
                    iv = rest.index(v)
                    # v precedes u: v, X, u  where X oriented so v-end ... u-end
                    ins = seg[::-1] if orient == 0 else seg
                    newt = rest[:iv + 1] + ins + rest[iv + 1:]
                t[:] = newt
                for q, w in enumerate(t):
                    pos[w] = q
                return bestd, (p, nx, u, v, s1, sk)
        return None

    # ---------------------------------------------------------------- insertion
    def _cmat(self, tt, nb, cand):
        Dm = self.Dm
        e = Dm[tt, nb]
        return Dm[tt][:, cand] + Dm[nb][:, cand] - e[:, None]

    def insert_phase(self, t, pos, L, unv, noise=0.0, alpha=1.0, touched=None, budget=None, maxadd=None):
        """Greedy insertion of unvisited candidates (boolean mask unv, updated in place)."""
        Dm = self.Dm
        Dl = self.Dl
        t0 = self.t0 if budget is None else budget
        cand = np.nonzero(unv)[0]
        U = len(cand)
        if U == 0:
            return L, 0
        tt = np.array(t, dtype=np.int64)
        nb = np.empty_like(tt)
        nb[:-1] = tt[1:]
        nb[-1] = tt[0]
        m = len(t)
        cap = m + min(U, 32)
        C = np.empty((cap, U), dtype=Dm.dtype)
        C[:m] = self._cmat(tt, nb, cand)
        tail = list(t)
        nrows = m
        ar = np.arange(U)
        pc = self.parr[cand]
        if alpha != 1.0:
            pc = pc ** alpha
        added = 0
        BIGV = self.BIGV
        dead = np.zeros(U, dtype=bool)
        while True:
            slack = min(t0 - L, BIGV - 1)
            rows = C[:nrows].argmin(axis=0)
            cost = C[rows, ar]
            feas = cost <= slack
            if not feas.any():
                break
            sc = pc / (np.maximum(cost, 0) + 1.0)
            if noise > 0:
                sc = sc * (1.0 + noise * (self.nrng.random(U) - 0.5) * 2)
            sc[~feas] = -1.0
            j = int(sc.argmax())
            r = int(rows[j])
            x = int(cand[j])
            L += int(cost[j])
            a = tail[r]
            i = pos[a]
            b = t[(i + 1) % len(t)]
            t.insert(i + 1, x)
            for q in range(i + 1, len(t)):
                pos[t[q]] = q
            unv[x] = False
            added += 1
            if touched is not None:
                touched.extend((a, b, x))
            if maxadd is not None and added >= maxadd:
                break
            C[:nrows, j] = BIGV
            if nrows + 1 > cap:
                C2 = np.empty((cap * 2, U), dtype=Dm.dtype)
                C2[:nrows] = C[:nrows]
                C = C2
                cap *= 2
            Da = Dm[a]; Dx = Dm[x]; Db = Dm[b]
            C[r] = Da[cand] + Dx[cand] - Dl[a][x]
            C[nrows] = Dx[cand] + Db[cand] - Dl[x][b]
            dead[j] = True
            C[r, dead] = BIGV
            C[nrows, dead] = BIGV
            tail.append(x)
            nrows += 1
        return L, added

    def drop_phase(self, t, pos, L, unv, noise=0.0, touched=None):
        """Remove min prize/saving nodes until length <= t0."""
        D = self.D
        dep = self.dep
        while L > self.t0 and len(t) > 1:
            tt = np.array(t, dtype=np.int64)
            nb = np.concatenate((tt[1:], tt[:1]))
            pv = np.concatenate((tt[-1:], tt[:-1]))
            sv = D[pv, tt] + D[tt, nb] - D[pv, nb]
            sc = self.parr[tt] / (np.maximum(sv, 0) + 1.0)
            if noise > 0:
                sc = sc * (1.0 + noise * (self.nrng.random(len(sc)) - 0.5) * 2)
            sc[tt == dep] = np.inf
            i = int(sc.argmin())
            v = t[i]
            p = t[i - 1]; nx = t[(i + 1) % len(t)]
            L -= int(sv[i])
            del t[i]
            pos[v] = -1
            for q in range(i, len(t)):
                pos[t[q]] = q
            unv[v] = bool(self.cand_mask[v])
            if touched is not None:
                touched.extend((p, nx))
        return L

    # ---------------------------------------------------------------- replace
    def replace_phase(self, t, pos, L, unv, touched=None, max_tries=30):
        """Swap one visited node out and one unvisited node in, improving (prize, -length)."""
        D = self.D
        Dl = self.Dl
        t0 = self.t0
        prize = self.prize
        dep = self.dep
        m = len(t)
        if m < 3:
            return L, False
        cand = np.nonzero(unv)[0]
        if len(cand) == 0:
            return L, False
        tt = np.array(t, dtype=np.int64)
        nb = np.concatenate((tt[1:], tt[:1]))
        pv = np.concatenate((tt[-1:], tt[:-1]))
        C = self._cmat(tt, nb, cand)
        rows = C.argmin(axis=0)
        cu = C[rows, np.arange(len(cand))].astype(np.int64)
        sv = (D[pv, tt] + D[tt, nb] - D[pv, nb]).astype(np.int64)  # removal savings
        isdep = tt == dep
        sv = np.where(isdep, -BIGC, sv)
        slack = t0 - L
        smax = int(sv.max())
        uf = np.nonzero(cu - smax <= slack)[0]
        if len(uf) == 0:
            return L, False
        cmin = int(cu[uf].min())
        vf = np.nonzero(sv >= cmin - slack)[0]
        if len(vf) == 0:
            return L, False
        cu_f = cu[uf]
        sv_f = sv[vf]
        newL = L - sv_f[:, None] + cu_f[None, :]
        dp = self.parr[cand[uf]][None, :] - self.parr[tt[vf]][:, None]
        okm = (newL <= t0) & ((dp > 0) | ((dp == 0) & (newL < L)))
        if not okm.any():
            return L, False
        key = np.where(okm, dp * 1e9 + (L - newL), -np.inf)
        flat = key.ravel()
        nn = min(max_tries, int(okm.sum()))
        idxs = np.argpartition(-flat, nn - 1)[:nn]
        idxs = idxs[np.argsort(-flat[idxs])]
        nuf = len(uf)
        idxs = [int(vf[f // nuf]) * len(cand) + int(uf[f % nuf]) for f in idxs.tolist()]
        mrows = len(t)
        for fi in idxs:
            vi, ui = divmod(fi, len(cand))
            v = t[vi]
            u = int(cand[ui])
            p = t[vi - 1]; nx = t[(vi + 1) % m]
            sv_ = Dl[p][v] + Dl[v][nx] - Dl[p][nx]
            col = C[:, ui].copy()
            col[vi - 1] = self.BIGV
            col[vi] = self.BIGV
            q = int(col.argmin())
            bc = int(col[q])
            alt = Dl[p][u] + Dl[u][nx] - Dl[p][nx]
            if alt < bc:
                bc = alt; q = -1
            L2 = L - sv_ + bc
            if L2 > t0:
                continue
            dpr = prize[u] - prize[v]
            if dpr > 0 or (dpr == 0 and L2 < L):
                if q == -1:
                    a, b = p, nx
                    t[vi] = u
                    pos[v] = -1
                    pos[u] = vi
                else:
                    a = t[q]; b = t[(q + 1) % m]
                    t.insert(q + 1, u)
                    t.remove(v)
                    pos[v] = -1
                    for qq, w in enumerate(t):
                        pos[w] = qq
                unv[u] = False
                unv[v] = bool(self.cand_mask[v])
                if touched is not None:
                    touched.extend((p, nx, a, b, u))
                return L2, True
        return L, False

    # ---------------------------------------------------------------- full local search
    def local_search(self, t, pos, L, unv, touched, noise=0.0, alpha=1.0):
        it = 0
        while True:
            it += 1
            if touched:
                L += self.ls_length(t, pos, touched)
            touched = []
            L, added = self.insert_phase(t, pos, L, unv, noise=noise, alpha=alpha, touched=touched)
            if added:
                L += self.ls_length(t, pos, touched)
                touched = []
                L, added2 = self.insert_phase(t, pos, L, unv, noise=0.0, touched=touched)
            changed_any = False
            for _ in range(50):
                L, ch = self.replace_phase(t, pos, L, unv, touched=touched)
                if not ch:
                    break
                changed_any = True
            if not changed_any and not touched:
                break
            if not changed_any:
                # touched only from insert; run LS and one more insert attempt
                L += self.ls_length(t, pos, touched)
                touched = []
                L, a3 = self.insert_phase(t, pos, L, unv, touched=touched)
                if not a3:
                    break
            if time.time() > self.deadline or it > 20:
                break
        return L


# ----------------------------------------------------------------------------------------------
class Writer:
    def __init__(self, path, n, depot, prize, D, t0, isint, raw, t0_raw):
        self.path = path
        self.n = n
        self.dep = depot
        self.prize = prize
        self.D = D
        self.t0 = t0
        self.isint = isint
        self.raw = raw
        self.t0_raw = t0_raw
        self.best_key = None

    def fix_small(self, t):
        """Ensure tour has >=3 nodes (depot + 2). Returns tour or None."""
        dep = self.dep
        D = self.D
        t = list(t)
        if dep in t:
            i = t.index(dep)
            t = t[i:] + t[:i]
        else:
            t = [dep] + t
        if len(t) >= 3:
            return t
        n = self.n
        p = np.array(self.prize, dtype=np.float64)
        best = None
        if len(t) == 2:
            u = t[1]
            c = D[dep, u] + D[u] + D[:, dep] - D[dep, u] * 0  # dep->u->v->dep
            c = D[dep, u] + D[u, :] + D[:, dep]
            ok = c <= self.t0
            ok[dep] = False; ok[u] = False
            if ok.any():
                sc = np.where(ok, p, -1)
                v = int(sc.argmax())
                return [dep, u, v]
        # best pair
        c = D[dep][:, None] + D + D[:, dep][None, :]
        ok = c <= self.t0
        ok[dep, :] = False; ok[:, dep] = False
        np.fill_diagonal(ok, False)
        if ok.any():
            sc = np.where(ok, p[:, None] + p[None, :], -1)
            f = int(sc.argmax())
            u, v = divmod(f, n)
            return [dep, u, v]
        # infeasible instance: return something anyway
        others = [v for v in range(n) if v != dep]
        if len(others) >= 2:
            o = sorted(others, key=lambda v: D[dep, v])
            return [dep, o[0], o[1]]
        return t

    def write(self, t, force=False):
        t = self.fix_small(t)
        if t is None:
            return False
        prize = self.prize
        obj = sum(prize[v] for v in t)
        L = sum(int(self.D[t[i - 1], t[i]]) for i in range(len(t)))
        if not self.isint:
            Lr = sum(self.raw.get((min(t[i - 1], t[i]), max(t[i - 1], t[i])), 1e18) for i in range(len(t)))
            if Lr > self.t0_raw + 1e-7:
                return False
        key = (L <= self.t0, obj, -L)
        if not force and self.best_key is not None and key <= self.best_key:
            return False
        self.best_key = key
        cities = [v + 1 for v in t]
        edges = [[cities[i], cities[(i + 1) % len(cities)]] for i in range(len(cities))]
        sol = {
            "objective_value": float(obj),
            "visited_nodes": cities,
            "edges": edges,
            "tour": cities + [cities[0]],
        }
        d = os.path.dirname(os.path.abspath(self.path))
        tmp = os.path.join(d, ".tmp_sol_%d.json" % os.getpid())
        try:
            with open(tmp, "w") as f:
                json.dump(sol, f)
            os.replace(tmp, self.path)
        except Exception:
            with open(self.path, "w") as f:
                json.dump(sol, f)
        return True


# ----------------------------------------------------------------------------------------------
def run(args):
    limit = float(args.time_limit)
    deadline = T_START + limit - max(3.5, 0.075 * limit)
    n, dep, t0, prize, D, isint, raw, t0_raw = load(args.instance)
    W = Writer(args.output, n, dep, prize, D, t0, isint, raw, t0_raw)
    # trivial first solution
    try:
        W.write([dep], force=True)
    except Exception:
        pass
    S = Solver(n, dep, t0, prize, D, deadline, seed=PRM["SEED"])
    # ---- construction
    t = [dep]
    pos = S.build_pos(t)
    unv = S.cand_mask.copy()
    S.local_search(t, pos, 0, unv, [])
    W.write(t)
    if PRM["MIP"] > 0 and n >= 4 and deadline - time.time() > 2.0:
        try:
            if hybrid(S, t, deadline, W, n, dep, t0, prize, D):
                return
        except Exception:
            import traceback
            traceback.print_exc()
    nproc = int(PRM["NP"])
    if nproc > 1 and n > 30 and deadline - time.time() > 3.0:
        try:
            got = parallel_search(S, t, deadline, W, nproc)
            if got > 0:
                return
        except Exception:
            import traceback
            traceback.print_exc()
    if time.time() < deadline:
        best = search(S, t, deadline, W.write)
        W.write(best)


# ----------------------------------------------------------------------------------------------
# Hybrid: ILS worker process + HiGHS MIP (sparse edge set, subtour cuts) in the main process
def _worker2(S, t, deadline, seed, conn, inconn):
    try:
        S.rng = random.Random(seed)
        S.nrng = np.random.default_rng(seed)

        def report(tt):
            try:
                conn.send(list(tt))
            except Exception:
                pass

        def inbox():
            got = None
            try:
                while inconn.poll(0):
                    got = inconn.recv()
            except Exception:
                return None
            return got
        best = search(S, t, deadline, report, inbox=inbox)
        conn.send(list(best))
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        try:
            conn.send(None)
            conn.close()
        except Exception:
            pass


def make_repair(S, best_obj):
    D = S.D
    prize = S.prize

    def repair(cyc):
        tot = sum(prize[v] for c in cyc for v in c)
        if tot <= best_obj():
            return None
        t = list(cyc[0])
        subs = sorted(cyc[1:], key=lambda c: -sum(prize[v] for v in c))
        for c in subs:
            if len(c) < 2 or len(t) < 2:
                t.extend(c)
                continue
            ta = np.array(t); tb = np.roll(ta, -1)
            ca = np.array(c); cb = np.roll(ca, -1)
            base = D[ta, tb][:, None] + D[ca, cb][None, :]
            d1 = D[ta][:, ca] + D[tb][:, cb] - base
            d2 = D[ta][:, cb] + D[tb][:, ca] - base
            i1 = int(d1.argmin()); i2 = int(d2.argmin())
            k = len(c)
            if d1.flat[i1] <= d2.flat[i2]:
                i, j = divmod(i1, k)
                seg = [c[(j - q) % k] for q in range(k)]
            else:
                i, j = divmod(i2, k)
                seg = [c[(j + 1 + q) % k] for q in range(k)]
            t = t[:i + 1] + seg + t[i + 1:]
        pos = S.build_pos(t)
        unv = S.cand_mask.copy()
        for v in t:
            unv[v] = False
        L = S.length(t)
        L += S.ls_length(t, pos, list(t))
        L = S.drop_phase(t, pos, L, unv)
        L = S.local_search(t, pos, L, unv, list(t))
        L = S.length(t)
        if L <= S.t0 and len(t) >= 3:
            return t
        return None
    return repair


def hybrid(S, t, deadline, W, n, dep, t0, prize, D):
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    r_up, w_up = ctx.Pipe(duplex=False)
    r_dn, w_dn = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_worker2, args=(S, t, deadline, PRM["SEED"], w_up, r_dn), daemon=True)
    p.start()
    w_up.close()
    r_dn.close()
    st = {"alive": True, "latest": None}

    def drain():
        if not st["alive"]:
            return
        try:
            while r_up.poll(0):
                msg = r_up.recv()
                if msg is None:
                    st["alive"] = False
                    break
                if W.write(msg):
                    st["latest"] = msg
        except (EOFError, OSError):
            st["alive"] = False

    def poll():
        drain()
        x = st["latest"]
        st["latest"] = None
        return x

    def on_tour(tt):
        tt = list(tt)
        if len(tt) < 3 or len(set(tt)) != len(tt) or S.length(tt) > S.t0:
            return
        if W.write(tt):
            if LOG:
                sys.stderr.write("%.1f mip tour P %d\n" % (time.time() - T_START, S.score(tt)))
            try:
                w_dn.send(tt)
            except Exception:
                pass

    def best_obj():
        return W.best_key[1] if W.best_key is not None and W.best_key[0] else -1

    logf = (lambda s: sys.stderr.write("%.1f %s\n" % (time.time() - T_START, s))) if LOG else None
    status = "error"
    try:
        status = run_mip(n, dep, t0, prize, D, deadline, [t], on_tour, poll, log=logf, kn=int(PRM["KN"]),
                         repair=make_repair(S, best_obj))
    except Exception:
        import traceback
        traceback.print_exc()
    if LOG:
        sys.stderr.write("%.1f mip status %s\n" % (time.time() - T_START, status))
    drain()
    if status == "optimal":
        if p.is_alive():
            p.terminate()
        p.join(0.5)
        drain()
        return True
    if time.time() < deadline - 1.0:
        # MIP stopped early without proof: run the ILS here too (second CPU), absorbing the worker's improvements
        def inbox():
            drain()
            x = st["latest"]
            st["latest"] = None
            return x
        best = search(S, t, deadline, W.write, inbox=inbox)
        W.write(best)
    hard = deadline + 1.0
    while st["alive"] and time.time() < hard:
        try:
            if r_up.poll(0.05):
                drain()
        except Exception:
            break
    if p.is_alive():
        p.terminate()
    p.join(0.5)
    return True


def run_mip(n, dep, t0, prize, D, deadline, init_tours, on_tour, poll, log=None, kn=8, repair=None):
    import highspy
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, maximum_flow, breadth_first_order

    T = time.time()
    # ---------------- candidate edges: kn nearest (with ties) + edges of the initial tours
    reach = (D[dep] + D[:, dep]) <= t0
    Dm = D.astype(np.float64) + np.eye(n) * 1e30
    Dm[:, ~reach] = 1e30
    kk = min(kn, max(1, int(reach.sum()) - 1))
    kth = np.partition(Dm, kk - 1, axis=1)[:, kk - 1]
    A = Dm <= kth[:, None]
    if int(A.sum()) > 120000:
        nb = np.argsort(Dm, axis=1, kind="stable")[:, :kk]
        A = np.zeros((n, n), bool)
        A[np.arange(n)[:, None], nb] = True
    del Dm
    A = A | A.T
    A[~reach, :] = False
    A[:, ~reach] = False
    np.fill_diagonal(A, False)
    for tt in init_tours:
        for i in range(len(tt)):
            a, b = tt[i - 1], tt[i]
            if a != b:
                A[a, b] = A[b, a] = True
    I, J = np.nonzero(np.triu(A))
    del A
    E = np.stack([I, J], 1)
    m = len(E)
    if m == 0:
        return "noedges"
    W = D[I, J].astype(np.float64)
    pr = np.asarray(prize, dtype=np.float64)
    eid = {}
    for e, (a, b) in enumerate(E.tolist()):
        eid[(a, b)] = e
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    inf = highspy.kHighsInf
    nv = m + n
    lo = np.zeros(nv); up = np.ones(nv)
    up[m:][~reach] = 0.0
    lo[m + dep] = 1.0; up[m + dep] = 1.0
    h.addVars(nv, lo, up)
    h.changeColsCost(nv, np.arange(nv, dtype=np.int32), np.concatenate([np.zeros(m), -pr]))
    starts = [0]; idx = []; val = []; rlo = []; rup = []
    idx.extend(range(m)); val.extend(W.tolist()); starts.append(len(idx)); rlo.append(-inf); rup.append(float(t0))
    inc = [[] for _ in range(n)]
    for e, (a, b) in enumerate(E.tolist()):
        inc[a].append(e); inc[b].append(e)
    for i in range(n):
        idx.extend(inc[i]); val.extend([1.0] * len(inc[i]))
        idx.append(m + i); val.append(-2.0)
        starts.append(len(idx)); rlo.append(0.0); rup.append(0.0)
    for e, (a, b) in enumerate(E.tolist()):
        for i in (a, b):
            idx.extend((e, m + i)); val.extend((1.0, -1.0))
            starts.append(len(idx)); rlo.append(-inf); rup.append(0.0)
    nr = len(rlo)
    h.addRows(nr, np.array(rlo), np.array(rup), len(idx), np.array(starts[:-1], dtype=np.int32),
              np.array(idx, dtype=np.int32), np.array(val, dtype=np.float64))
    del idx, val, starts
    E0 = E[:, 0]; E1 = E[:, 1]
    cutkeys = set()

    def cutset(S_):
        Sset = np.zeros(n, bool); Sset[S_] = True
        return np.nonzero(Sset[E0] ^ Sset[E1])[0]

    def addsec(S_, nodes):
        key = (tuple(sorted(S_.tolist())), tuple(sorted(int(i) for i in nodes)))
        if key in cutkeys:
            return 0
        cutkeys.add(key)
        cut = cutset(S_)
        k = 0
        for i in nodes:
            ix = np.concatenate([cut, [m + int(i)]]).astype(np.int32)
            h.addRow(0.0, inf, len(ix), ix, np.concatenate([np.ones(len(cut)), [-2.0]]))
            k += 1
        return k

    def tour_vec(tt):
        v = np.zeros(nv)
        for i in range(len(tt)):
            a, b = tt[i - 1], tt[i]
            e = eid.get((min(a, b), max(a, b)))
            if e is None:
                return None
            v[e] = 1.0
        for x in tt:
            v[m + x] = 1.0
        return v

    def extract_cycles(xs):
        sel = np.nonzero(xs > 0.5)[0]
        adj = [[] for _ in range(n)]
        for e in sel.tolist():
            a, b = int(E0[e]), int(E1[e])
            adj[a].append(b); adj[b].append(a)
        seen = [False] * n
        cyc = []
        for s in [dep] + [i for i in range(n) if i != dep]:
            if seen[s] or (s != dep and not adj[s]):
                continue
            c = [s]; seen[s] = True
            prev = -1; cur = s
            while True:
                nx = None
                for w_ in adj[cur]:
                    if w_ != prev and not seen[w_]:
                        nx = w_; break
                if nx is None:
                    break
                c.append(nx); seen[nx] = True; prev = cur; cur = nx
            cyc.append(c)
        return cyc

    # ---------------- root LP cut loop
    for rnd in range(60):
        rem = deadline - time.time()
        if rem < 1.0:
            return "timeout_lp"
        h.setOptionValue("time_limit", rem)
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return "lp_" + h.modelStatusToString(h.getModelStatus())
        sol = np.asarray(h.getSolution().col_value)
        x = sol[:m]; y = sol[m:]
        added = 0
        for thr in (1e-6, 0.3, 0.7):
            s2 = x > thr
            G = csr_matrix((np.ones(int(s2.sum())), (E0[s2], E1[s2])), shape=(n, n))
            nc, lab = connected_components(G, directed=False)
            for c in range(nc):
                if c == lab[dep]:
                    continue
                S_ = np.nonzero(lab == c)[0]
                if y[S_].max() < 1e-3:
                    continue
                cv = x[cutset(S_)].sum(); i = S_[np.argmax(y[S_])]
                if cv < 2 * y[i] - 1e-4:
                    added += addsec(S_, [i])
        if added == 0:
            sup = x > 1e-6
            cap = np.round(x * 1e6).astype(np.int32)
            G = csr_matrix((np.concatenate([cap[sup], cap[sup]]),
                            (np.concatenate([E0[sup], E1[sup]]), np.concatenate([E1[sup], E0[sup]]))), shape=(n, n))
            G.sum_duplicates()
            done = np.zeros(n, bool)
            for i in np.argsort(-y).tolist():
                if y[i] < 1e-3:
                    break
                if i == dep or done[i]:
                    continue
                r = maximum_flow(G, dep, int(i))
                if r.flow_value / 1e6 < 2 * y[i] - 1e-4:
                    R = G - r.flow
                    R.data[R.data < 0] = 0
                    R.eliminate_zeros()
                    rr = breadth_first_order(R, dep, directed=True, return_predecessors=False)
                    Sset = np.ones(n, bool); Sset[rr] = False
                    S_ = np.nonzero(Sset)[0]
                    done[S_] = True
                    added += addsec(S_, [i])
                if added > 60 or time.time() > deadline - 1.0:
                    break
        if log:
            log("lp round %d obj %.2f added %d" % (rnd, -h.getInfo().objective_function_value, added))
        if added == 0:
            break
        poll()
    lp_bound = -h.getInfo().objective_function_value

    # ---------------- MIP rounds (re-solve after adding SECs violated by integer solutions)
    h.changeColsIntegrality(nv, np.arange(nv, dtype=np.int32), np.ones(nv, dtype=np.uint8))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.999 if bool(np.all(pr == np.round(pr))) else 1e-6)
    state = {"best": -1.0, "pending": [], "user": None, "bestvec": None}
    for tt in init_tours:
        v = tour_vec(tt)
        if v is not None:
            val_ = float(pr[list(tt)].sum())
            if val_ > state["best"]:
                state["best"] = val_; state["bestvec"] = v
    cbt = highspy.cb.HighsCallbackType

    def handle_sol(xs):
        cyc = extract_cycles(xs)
        if len(cyc) == 1:
            if len(cyc[0]) >= 3:
                on_tour(cyc[0])
                v = tour_vec(cyc[0])
                val_ = float(pr[cyc[0]].sum())
                if v is not None and val_ > state["best"]:
                    state["best"] = val_; state["bestvec"] = v
                return True
            return False
        sel = xs > 0.5
        G = csr_matrix((np.ones(int(sel.sum())), (E0[sel], E1[sel])), shape=(n, n))
        nc, lab = connected_components(G, directed=False)
        for c in cyc[1:]:
            state["pending"].append(np.nonzero(lab == lab[c[0]])[0])
        if repair is not None:
            try:
                rt = repair(cyc)
                if rt is not None:
                    on_tour(rt)
                    v = tour_vec(rt)
                    val_ = float(pr[rt].sum())
                    if v is not None and val_ > state["best"]:
                        state["best"] = val_; state["bestvec"] = v; state["user"] = v
            except Exception:
                pass
        return False

    def cb(ctype, msg, dout, din, ud):
        try:
            if ctype == cbt.kCallbackMipImprovingSolution:
                handle_sol(np.asarray(dout.mip_solution)[:m])
            elif ctype == cbt.kCallbackMipInterrupt:
                if time.time() > deadline:
                    din.user_interrupt = True
                tt = poll()
                if tt is not None:
                    v = tour_vec(tt)
                    if v is not None:
                        val_ = float(pr[tt].sum())
                        if val_ > state["best"]:
                            state["best"] = val_; state["user"] = v; state["bestvec"] = v
            elif ctype == cbt.kCallbackMipUserSolution:
                if state["user"] is not None:
                    din.setSolution(state["user"])
                    state["user"] = None
        except Exception:
            pass

    h.setCallback(cb, None)
    h.startCallback(cbt.kCallbackMipImprovingSolution)
    h.startCallback(cbt.kCallbackMipInterrupt)
    h.startCallback(cbt.kCallbackMipUserSolution)
    status = "?"
    full = False
    for rnd in range(10000):
        rem = deadline - time.time()
        if rem < 0.5:
            status = "timeout"
            break
        cap_t = rem
        h.setOptionValue("time_limit", cap_t)
        if state["bestvec"] is not None:
            try:
                s0 = highspy.HighsSolution()
                s0.col_value = state["bestvec"].tolist()
                s0.value_valid = True
                h.setSolution(s0)
            except Exception:
                pass
        state["pending"] = []
        h.run()
        ms = h.getModelStatus()
        info = h.getInfo()
        connected = False
        try:
            sol = np.asarray(h.getSolution().col_value)
            if len(sol) >= m and info.primal_solution_status >= 1:
                connected = handle_sol(sol[:m])
        except Exception:
            pass
        added = 0
        for S_ in state["pending"]:
            added += addsec(S_, S_.tolist() if len(S_) <= 30 else [int(S_[0])])
        if log:
            log("mip round %d %s obj %.1f bound %.1f lp %.1f cuts %d conn %s" % (
                rnd, h.modelStatusToString(ms), -info.objective_function_value, -info.mip_dual_bound, lp_bound,
                added, connected))
        if ms == highspy.HighsModelStatus.kOptimal and connected:
            status = "optimal"
            break
        if ms != highspy.HighsModelStatus.kOptimal and added == 0:
            if ms == highspy.HighsModelStatus.kTimeLimit and cap_t < rem - 0.5 and not full:
                full = True
                continue
            status = h.modelStatusToString(ms)
            break
    return status


def _worker(S, t, deadline, seed, conn):
    try:
        S.rng = random.Random(seed)
        S.nrng = np.random.default_rng(seed)

        def report(tt):
            try:
                conn.send(list(tt))
            except Exception:
                pass
        best = search(S, t, deadline, report)
        conn.send(list(best))
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        try:
            conn.send(None)
            conn.close()
        except Exception:
            pass


def parallel_search(S, t, deadline, W, nproc):
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    procs = []
    conns = []
    for k in range(nproc):
        r, w = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_worker, args=(S, t, deadline, PRM["SEED"] + 7919 * k, w), daemon=True)
        p.start()
        w.close()
        procs.append(p)
        conns.append(r)
    alive = set(range(nproc))
    got = 0
    hard = deadline + 1.0
    while alive and time.time() < hard:
        for k in list(alive):
            c = conns[k]
            try:
                while c.poll(0.02):
                    msg = c.recv()
                    if msg is None:
                        alive.discard(k)
                        break
                    got += 1
                    W.write(msg)
            except (EOFError, OSError):
                alive.discard(k)
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(0.5)
    return got


def search(S, t, deadline, report, inbox=None):
    n, dep, t0, prize, D = S.n, S.dep, S.t0, S.prize, S.D
    rng = S.rng
    L = S.length(t)
    best_t = t[:]; best_P = S.score(t); best_L = L
    cur_t = t[:]; cur_P = best_P; cur_L = L

    # temperature scale based on prizes
    pos_pr = [p for p in prize if p > 0]
    avgp = (sum(pos_pr) / len(pos_pr)) if pos_pr else 1.0
    Tstart = PRM["TS"] * avgp
    Tend = PRM["TE"] * avgp
    t_begin = time.time()
    total_time = max(1e-3, deadline - t_begin)
    it = 0
    last_imp_it = 0
    final_phase = False
    eb_t = best_t[:]; eb_P = best_P; eb_L = best_L; ep_imp_it = 0
    nep = 0
    while True:
        now = time.time()
        if now > deadline:
            break
        it += 1
        if inbox is not None:
            nt = inbox()
            if nt:
                nP = S.score(nt); nL = S.length(nt)
                if nL <= t0 and (nP > best_P or (nP == best_P and nL < best_L)):
                    best_t = list(nt); best_P = nP; best_L = nL
                    cur_t = best_t[:]; cur_P = nP; cur_L = nL
                    if nP > eb_P or (nP == eb_P and nL < eb_L):
                        eb_t = best_t[:]; eb_P = nP; eb_L = nL; ep_imp_it = it
                    last_imp_it = it
        frac = (now - t_begin) / total_time
        T = Tstart * (Tend / Tstart) ** frac
        if it - last_imp_it > 4000 and n <= 60:
            break
        # episodes: restart from a fresh randomized construction when stuck (exploration phase),
        # then intensify around the global best in the final phase
        if frac >= PRM["FP"] and not final_phase:
            final_phase = True
            cur_t = best_t[:]; cur_P = best_P; cur_L = best_L
            eb_t = best_t[:]; eb_P = best_P; eb_L = best_L; ep_imp_it = it
        elif not final_phase and it - ep_imp_it > PRM["EP"]:
            t = [dep]
            pos = S.build_pos(t)
            unv = S.cand_mask.copy()
            L = S.local_search(t, pos, 0, unv, [], noise=PRM["CN"], alpha=rng.choice((1.0, 1.5, 2.0)))
            L = S.length(t)
            cur_t = t; cur_P = S.score(t); cur_L = L
            eb_t = t[:]; eb_P = cur_P; eb_L = L; ep_imp_it = it
            nep += 1
        # restart from episode best occasionally
        if it % PRM["RS"] == 0:
            cur_t = eb_t[:]; cur_P = eb_P; cur_L = eb_L
        t = cur_t[:]
        m = len(t)
        pos = S.build_pos(t)
        unv = S.cand_mask.copy()
        for v in t:
            unv[v] = False
        # ---- ruin
        removable = [v for v in t if v != dep]
        if not removable:
            # nothing to ruin; just LS
            L = S.local_search(t, pos, cur_L, unv, list(t), noise=0.3)
        else:
            if rng.random() < PRM["OF"]:
                # overfill: insert k nodes ignoring the budget, shorten, then drop worst ratio nodes
                mr = len(removable)
                kmax = max(1, int(PRM["KF"] * mr) + 2)
                k = rng.randint(1, kmax)
                touched = []
                noise = rng.choice((0.0, 0.1, 0.3, 0.6))
                L = cur_L
                L, _ = S.insert_phase(t, pos, L, unv, noise=noise, alpha=rng.choice((1.0, 1.5)), touched=touched,
                                      budget=10 ** 17, maxadd=k)
                L += S.ls_length(t, pos, touched)
                touched = []
                L = S.drop_phase(t, pos, L, unv, noise=rng.choice((0.0, 0.0, 0.2)), touched=touched)
                L += S.ls_length(t, pos, touched)
                L = S.drop_phase(t, pos, L, unv, touched=touched)
                L = S.local_search(t, pos, L, unv, touched)
            else:
                mr = len(removable)
                kmax = max(1, min(mr, int(PRM["KF"] * mr) + 2))
                k = rng.randint(1, kmax)
                mode = rng.random()
                rem = set()
                if mode < 0.35:
                    # consecutive segment
                    st = rng.randrange(m)
                    q = st
                    while len(rem) < k:
                        v = t[q % m]
                        if v != dep:
                            rem.add(v)
                        q += 1
                        if q - st > m:
                            break
                elif mode < 0.7:
                    # spatial: nodes near a random seed among visited
                    seed = rng.choice(removable)
                    row = D[seed][t]
                    order = np.argsort(row, kind="stable")
                    for q in order.tolist():
                        v = t[q]
                        if v != dep:
                            rem.add(v)
                        if len(rem) >= k:
                            break
                else:
                    rem = set(rng.sample(removable, k))
                touched = []
                newt = []
                for i, v in enumerate(t):
                    if v in rem:
                        continue
                    newt.append(v)
                # touched: neighbors of removed in old tour
                for i, v in enumerate(t):
                    if v in rem:
                        touched.append(t[i - 1]); touched.append(t[(i + 1) % m])
                touched = [v for v in touched if v not in rem]
                t = newt
                pos = S.build_pos(t)
                for v in rem:
                    if S.cand_mask[v]:
                        unv[v] = True
                L = S.length(t)
                # tabu: block removed nodes in first insertion round with some probability
                blocked = []
                if rng.random() < 0.5:
                    for v in rem:
                        if unv[v]:
                            unv[v] = False; blocked.append(v)
                L += S.ls_length(t, pos, touched)
                touched = []
                noise = rng.choice((0.0, 0.1, 0.3, 0.6))
                alpha = rng.choice((1.0, 1.0, 1.5, 2.0))
                L, _ = S.insert_phase(t, pos, L, unv, noise=noise, alpha=alpha, touched=touched)
                for v in blocked:
                    unv[v] = True
                L = S.local_search(t, pos, L, unv, touched)
        P = S.score(t)
        # exact length sanity (cheap)
        if it % 50 == 0:
            L = S.length(t)
        if L > t0:
            continue
        if P > eb_P or (P == eb_P and L < eb_L):
            if P > eb_P:
                ep_imp_it = it
            eb_t = t[:]; eb_P = P; eb_L = L
        if P > best_P or (P == best_P and L < best_L):
            Lx = S.length(t)
            if Lx <= t0:
                best_t = t[:]; best_P = P; best_L = Lx
                if P > cur_P:
                    last_imp_it = it
                if LOG:
                    sys.stderr.write("%.1f it %d P %d L %d\n" % (time.time() - T_START, it, P, Lx))
                report(best_t)
        accept = False
        if P > cur_P or (P == cur_P and L <= cur_L):
            accept = True
        else:
            dlt = P - cur_P
            if dlt == 0:
                dlt = -0.1 * avgp * (L - cur_L) / max(1, t0)
            if rng.random() < math.exp(dlt / max(T, 1e-9)):
                accept = True
        if accept:
            cur_t = t; cur_P = P; cur_L = L
    sys.stderr.write("episodes %d " % nep)
    sys.stderr.write("iters %d best %s len %s/%s\n" % (it, best_P, best_L, t0))
    return best_t


def main():
    args = parse_args()
    try:
        run(args)
    except Exception as ex:  # never crash
        import traceback
        traceback.print_exc()
        if not os.path.exists(args.output):
            try:
                n, dep, t0, prize, D, isint, raw, t0_raw = load(args.instance)
                W = Writer(args.output, n, dep, prize, D, t0, isint, raw, t0_raw)
                W.write([dep], force=True)
            except Exception:
                pass
    sys.exit(0)


if __name__ == "__main__":
    main()
