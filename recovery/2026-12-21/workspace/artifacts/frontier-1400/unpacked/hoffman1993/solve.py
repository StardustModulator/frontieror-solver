#!/usr/bin/env python3
"""Set partitioning (airline crew scheduling, Hoffman & Padberg 1993) with optional base constraints.

Pipeline: quick index-order greedy / DFS for a first exact cover -> LP relaxation (HiGHS via scipy) for duals
(an integral LP optimum is returned immediately) -> dual-priced beam search with dead-end lookahead and
state merging, followed by beam-based large neighbourhood search, run in two processes with different seeds.
Base constraints (if present) are handled by a time-limited MILP plus feasibility filtering of heuristic covers.
"""
import time

T0 = time.time()
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import json
import random
import sys
import tempfile

import numpy as np


# ----------------------------------------------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------------------------------------------
class Problem:
    def __init__(self, d):
        dims = d.get("dimensions", {}) or {}
        cols_raw = (d.get("constraint_matrix_A", {}) or {}).get("columns", []) or []
        cost_raw = d.get("cost_vector", []) or []
        m = int(dims.get("num_rows", 0) or 0)
        n = int(dims.get("num_cols", len(cols_raw)) or 0)
        n = min(n, len(cols_raw)) if cols_raw is not None else 0
        self.m, self.n = m, n
        self.cols = []
        for j in range(n):
            s = sorted(set(int(i) for i in cols_raw[j] if 0 <= int(i) < m))
            self.cols.append(s)
        cost = [float(cost_raw[j]) if j < len(cost_raw) else 0.0 for j in range(n)]
        self.cost = np.array(cost, float)
        self.sz = np.array([len(x) for x in self.cols], np.int64)
        self.cmask = [sum(1 << i for i in x) for x in self.cols]
        self.full = (1 << m) - 1
        # base constraints
        self.has_base = False
        self.D = None
        if d.get("has_base_constraints") and d.get("base_constraints"):
            bc = d["base_constraints"]
            try:
                rows = bc["D_matrix"]["rows"]
                nb = int(bc.get("num_constraints", len(rows)))
                D = np.zeros((nb, n))
                for b in range(nb):
                    r = rows[b]
                    L = min(n, len(r))
                    D[b, :L] = np.array(r[:L], float)
                self.D = D
                self.d1 = np.array([float(v) for v in bc["lower_bounds_d1"][:nb]])
                self.d2 = np.array([float(v) for v in bc["upper_bounds_d2"][:nb]])
                self.has_base = nb > 0
            except Exception:
                self.has_base = False
                self.D = None

    def objective(self, sel):
        return float(sum(self.cost[j] for j in sel))

    def is_cover(self, sel):
        acc = 0
        for j in sel:
            if acc & self.cmask[j]:
                return False
            acc |= self.cmask[j]
        return acc == self.full

    def base_ok(self, sel):
        if not self.has_base:
            return True
        x = np.zeros(self.n)
        x[list(sel)] = 1.0
        v = self.D @ x
        return bool(np.all(v >= self.d1 - 1e-7) and np.all(v <= self.d2 + 1e-7))

    def finalize(self, sel):
        """add free empty columns with negative cost (never hurts feasibility of the cover)."""
        sel = list(dict.fromkeys(int(j) for j in sel))
        if not self.has_base:
            s = set(sel)
            for j in range(self.n):
                if self.sz[j] == 0 and self.cost[j] < 0 and j not in s:
                    sel.append(j)
        return sel


class Writer:
    def __init__(self, prob, path):
        self.p = prob
        self.path = path
        self.best = None
        self.best_sel = None

    def offer(self, sel):
        p = self.p
        sel = p.finalize(sel)
        if not sel or not p.is_cover(sel) or not p.base_ok(sel):
            return False
        obj = p.objective(sel)
        if self.best is not None and obj >= self.best - 1e-9:
            return False
        self.best = obj
        self.best_sel = sorted(sel)
        self._write()
        return True

    def _write(self):
        p = self.p
        sel = self.best_sel
        s = set(sel)
        obj = float(sum(p.cost[j] for j in sel))
        if abs(obj - round(obj)) < 1e-9:
            obj = float(round(obj))
        out = {"objective_value": obj, "selected_rotations": [int(j) for j in sel],
               "variable_values": {str(j): (1.0 if j in s else 0.0) for j in range(p.n)}}
        d = os.path.dirname(os.path.abspath(self.path)) or "."
        try:
            fd, tmp = tempfile.mkstemp(dir=d, prefix=".sol", suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(out, f)
            os.replace(tmp, self.path)
        except Exception:
            with open(self.path, "w") as f:
                json.dump(out, f)


# ----------------------------------------------------------------------------------------------------------------
# Quick constructions
# ----------------------------------------------------------------------------------------------------------------
def index_greedy(p, order):
    acc = 0
    sel = []
    for j in order:
        cm = p.cmask[j]
        if cm and not (acc & cm):
            acc |= cm
            sel.append(j)
            if acc == p.full:
                return sel
    return None


def dfs_cover(p, deadline, order_key=None, node_limit=None):
    """Algorithm X on Python-int bitmasks. Branch on the uncovered row with fewest compatible columns;
    children ordered by order_key (lower first). Returns first cover found (or None)."""
    m = p.m
    n = p.n
    if order_key is None:
        order_key = np.arange(n, dtype=float)
    colorder = [int(j) for j in np.argsort(order_key, kind="stable") if p.sz[j] > 0]
    cm = p.cmask
    rowbits = [1 << i for i in range(m)]
    nodes = 0
    # stack of (covered, compatible list, chosen list)
    sys.setrecursionlimit(10000)
    stack = [(0, colorder, [])]
    while stack:
        nodes += 1
        if nodes % 64 == 0 and time.time() > deadline:
            return None
        if node_limit and nodes > node_limit:
            return None
        cov, compat, chosen = stack.pop()
        if cov == p.full:
            return chosen
        # count compat per uncovered row
        cnt = [0] * m
        for j in compat:
            for i in p.cols[j]:
                cnt[i] += 1
        best_r, best_c = -1, None
        unc = p.full & ~cov
        for i in range(m):
            if unc & rowbits[i]:
                if best_c is None or cnt[i] < best_c:
                    best_r, best_c = i, cnt[i]
                    if best_c == 0:
                        break
        if best_c == 0 or best_r < 0:
            continue
        rb = rowbits[best_r]
        kids = [j for j in compat if cm[j] & rb]
        # push in reverse so the best-ranked child is expanded first
        for j in reversed(kids):
            cj = cm[j]
            ncomp = [k for k in compat if not (cm[k] & cj)]
            stack.append((cov | cj, ncomp, chosen + [j]))
    return None




class Stop(Exception):
    pass


class OptimalFound(BaseException):
    pass


CHILDREN = []


class XCover:
    """Algorithm X on local column-index subsets with bit-packed conflict tests."""

    def __init__(self, p, Mb):
        m, n = p.m, p.n
        self.m, self.n = m, n
        self.Mb = Mb
        W = (m + 63) // 64
        pad = np.zeros((n, W * 64), bool)
        pad[:, :m] = Mb
        P = np.packbits(pad.reshape(n, W, 64), axis=2, bitorder='little').view(np.uint64).reshape(n, W)
        self.P = np.ascontiguousarray(P)
        self.W = W
        self.c = p.cost
        self.valid = np.nonzero(p.sz > 0)[0]

    def run(self, deadline, rank, ylb=None, ub=np.inf, first_only=True, report=None, node_limit=None, idx0=None,
            cov0=None):
        self.deadline = deadline
        self.rank = rank
        self.ylb = ylb
        self.bestv = ub
        self.best = None
        self.first_only = first_only
        self.report = report
        self.nodes = 0
        self.node_limit = node_limit or (1 << 60)
        cov = np.zeros(self.m, bool) if cov0 is None else cov0.copy()
        idx = self.valid if idx0 is None else idx0
        try:
            self._rec(idx, cov, 0.0, [])
        except Stop:
            pass
        return self.best

    def _rec(self, idx, cov, g, chosen):
        self.nodes += 1
        if self.nodes > self.node_limit:
            raise Stop
        if (self.nodes & 63) == 0 and time.time() > self.deadline:
            raise Stop
        Mi = self.Mb[idx]
        cnt = Mi.sum(axis=0)
        cnt[cov] = 1 << 30
        r = int(np.argmin(cnt))
        if cnt[r] == 0:
            return
        sel = Mi[:, r]
        kids = idx[sel]
        ylb = self.ylb
        if ylb is not None and np.isfinite(self.bestv):
            unc_lb = float(ylb[~cov].sum())
            rcj = self.c[kids] - Mi[sel].astype(np.float64) @ ylb
            keep = g + unc_lb + rcj < self.bestv - 1e-9
            kids = kids[keep]
        if len(kids) == 0:
            return
        kids = kids[np.argsort(self.rank[kids], kind="stable")]
        Pi = self.P[idx]
        W = self.W
        for j in kids:
            j = int(j)
            ng = g + self.c[j]
            if ng >= self.bestv - 1e-9:
                continue
            ncov = cov | self.Mb[j]
            if ncov.all():
                self.best = chosen + [j]
                self.bestv = ng
                if self.report:
                    self.report(self.best)
                if self.first_only:
                    raise Stop
                continue
            pj = self.P[j]
            ok = (Pi[:, 0] & pj[0]) == 0
            for w in range(1, W):
                ok &= (Pi[:, w] & pj[w]) == 0
            nidx = idx[ok]
            if len(nidx) == 0:
                continue
            self._rec(nidx, ncov, ng, chosen + [j])



def portfolio_cover(p, X, rc, xx, ymean, deadline, seed, report, base=20000, stop=None):
    """Restarted XCover DFS cycling through child orders (rc, -size, -LP x, random) with growing node limits."""
    rng = np.random.default_rng(seed)
    lim = base
    it = 0
    kinds = ["negsz", "rc", "x", "rand"] if seed % 2 == 0 else ["rc", "x", "negsz", "rand"]
    while time.time() < deadline:
        for kind in kinds:
            if time.time() >= deadline or (stop is not None and stop()):
                return None
            noisy = it > 0 or seed > 0
            if kind == "rc":
                key = rc + (rng.normal(0, 0.3, p.n) * ymean if noisy else 0.0)
            elif kind == "negsz":
                key = -p.sz + (rng.random(p.n) * 0.5 if noisy else 0.0)
            elif kind == "x":
                key = -xx + 1e-3 * rc + (rng.random(p.n) * 1e-4 * (it + seed) if noisy else 0.0)
            else:
                key = rng.random(p.n)
            rank = np.empty(p.n, np.int64)
            rank[np.argsort(key, kind="stable")] = np.arange(p.n)
            s = X.run(deadline, rank, node_limit=lim)
            if s is not None:
                report(s)
                return s
        lim = int(lim * 1.5)
        it += 1
    return None


# ----------------------------------------------------------------------------------------------------------------
# LP and beam search
# ----------------------------------------------------------------------------------------------------------------
class Mats:
    def __init__(self, p):
        import scipy.sparse as sp
        m, n = p.m, p.n
        rows = np.concatenate([np.asarray(x, np.int64) for x in p.cols]) if n else np.zeros(0, np.int64)
        ci = np.repeat(np.arange(n), p.sz)
        self.A = sp.csr_matrix((np.ones(len(rows)), (rows, ci)), shape=(m, n))
        self.Ad = self.A.toarray().astype(np.float32)
        self.Mb = np.ascontiguousarray(self.Ad.T.astype(bool))
        self.c = p.cost
        self.m, self.n = m, n


def lp_solve(mt, colidx, rowmask, time_limit=None):
    from scipy.optimize import linprog
    rws = np.nonzero(rowmask)[0]
    y = np.zeros(mt.m)
    if len(rws) == 0 or len(colidx) == 0:
        return None, y, None
    A = mt.A[rws][:, colidx]
    opts = {}
    if time_limit is not None:
        opts["time_limit"] = max(0.5, float(time_limit))
    try:
        r = linprog(mt.c[colidx], A_eq=A, b_eq=np.ones(len(rws)), bounds=(0, 1), method="highs", options=opts)
    except Exception:
        return None, y, None
    if r.status != 0 or r.x is None:
        return None, y, None
    y[rws] = r.eqlin.marginals
    return float(r.fun), y, r.x


def _rowdot(B, v, blk=32768):
    """B (bool, k x m) @ v without materialising a float64 copy of B."""
    out = np.empty(B.shape[0])
    for a in range(0, B.shape[0], blk):
        out[a:a + blk] = B[a:a + blk].astype(np.float32) @ v.astype(np.float32)
    return out.astype(np.float64)


def beam(mt, colidx, cov0, price, ylb, W, T, deadline, ub=np.inf):
    """Beam search for a min-cost exact cover of the rows not in cov0 with columns colidx
    (all disjoint from cov0). price: per-row completion estimate; ylb: per-row valid dual (lower bound)."""
    m = mt.m
    if len(colidx) == 0:
        return None
    Ad = mt.Ad[:, colidx]
    AdT = np.ascontiguousarray(Ad.T)
    Mb = mt.Mb[colidx]
    c = mt.c[colidx]
    rc = c - AdT.astype(float) @ price
    byrow = [np.nonzero(Ad[i])[0] for i in range(m)]

    def info(cov):
        comp = (cov.astype(np.float32) @ Ad) < 0.5
        counts = comp.astype(np.float32) @ AdT
        counts[cov] = 1e9
        dead = counts.min(axis=1) < 0.5
        return comp, counts, dead

    best = None
    B_cov = cov0[None, :].copy()
    if B_cov.all():
        return 0.0, []
    B_g = np.zeros(1)
    B_ch = [()]
    comp, counts, dead = info(B_cov)
    if dead[0]:
        return None
    while len(B_g):
        if time.time() > deadline:
            break
        ch_cov = []; ch_g = []; ch_ch = []; seen = {}
        Tl = max(8, min(T, 240000 // max(1, len(B_g))))
        for b in range(len(B_g)):
            rsel = int(np.argmin(counts[b]))
            br = byrow[rsel]
            cand = br[comp[b, br]]
            if len(cand) > Tl:
                cand = cand[np.argpartition(rc[cand], Tl)[:Tl]]
            cb = B_cov[b]; gb = B_g[b]; chb = B_ch[b]
            for j in cand:
                nc = cb | Mb[j]
                key = nc.tobytes()
                ng = gb + c[j]
                k = seen.get(key)
                if k is not None:
                    if ch_g[k] > ng:
                        ch_g[k] = ng
                        ch_ch[k] = chb + (int(j),)
                    continue
                seen[key] = len(ch_g)
                ch_cov.append(nc); ch_g.append(ng); ch_ch.append(chb + (int(j),))
            if (b & 63) == 63 and time.time() > deadline:
                break
        if not ch_g:
            break
        ch_cov = np.array(ch_cov); ch_g = np.array(ch_g)
        done = ch_cov.all(axis=1)
        for k in np.nonzero(done)[0]:
            if ch_g[k] < ub - 1e-9 and (best is None or ch_g[k] < best[0]):
                best = (float(ch_g[k]), ch_ch[k])
        unc = ~ch_cov
        fval = ch_g + _rowdot(unc, price)
        fval[done] = np.inf
        lim = best[0] if best is not None else ub
        if np.isfinite(lim):
            fval[ch_g + _rowdot(unc, ylb) >= lim - 1e-9] = np.inf
        order = np.argsort(fval, kind="stable")
        order = order[np.isfinite(fval[order])]
        keep = []; comps = []; cnts = []
        pos = 0
        while len(keep) < W and pos < len(order):
            chunk = order[pos:pos + min(2048, max(8, (W - len(keep)) * 2))]
            pos += len(chunk)
            cp, cn, dd = info(ch_cov[chunk])
            ok = ~dd
            keep.extend(chunk[ok].tolist()); comps.append(cp[ok]); cnts.append(cn[ok])
        if not keep:
            break
        keep = np.array(keep[:W])
        comp = np.concatenate(comps)[:W]
        counts = np.concatenate(cnts)[:W]
        B_cov = ch_cov[keep]; B_g = ch_g[keep]; B_ch = [ch_ch[k] for k in keep]
    if best is None:
        return None
    return best[0], [int(colidx[j]) for j in best[1]]


# ----------------------------------------------------------------------------------------------------------------
# Improvement worker (runs in main process and in one forked child)
# ----------------------------------------------------------------------------------------------------------------
def improve_loop(p, mt, y0, deadline, seed, report, get_best):
    """report(sel) is called with every improving cover; get_best() returns current best selection or None."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed + 12345)
    m, n = p.m, p.n
    allc = np.nonzero(p.sz > 0)[0]
    allrows = np.ones(m, bool)
    ymean = float(np.abs(y0).mean()) if m else 0.0
    cmean = float(np.mean(p.cost[allc] / p.sz[allc])) if len(allc) else 1.0
    # scale of the delta parameter: relative to average dual so it works for any cost scale
    scale = float(y0.sum()) / max(1, m)
    if not scale > 1e-9:
        scale = max(ymean, cmean, 1e-9)
    # initial beam schedule (alpha, delta (x scale), sigma, W)
    if seed % 2 == 0:
        sched = [(1.0, 1.0, 0.0, 500), (1.0, 1.9, 0.0, 1000), (1.0, 0.5, 0.0, 500)]
    else:
        sched = [(1.0, 1.9, 0.0, 500), (1.0, 1.4, 0.3, 800), (1.0, 2.8, 0.0, 500)]
    dls = [1.0, 0.5] if seed % 2 == 0 else [0.5, 1.9]
    Ks = [3000, 2000] if seed % 2 == 0 else [3000, 5000]
    wide = 0
    rc_all = p.cost - mt.A.T @ y0
    rc_order = allc[np.argsort(rc_all[allc], kind="stable")]
    pools = {}

    def get_pool(K):
        if K >= len(allc):
            return allc
        if K not in pools:
            keep = np.zeros(n, bool)
            keep[rc_order[:K]] = True
            # every row keeps its cheapest (by reduced cost) few columns
            for i in range(m):
                ci = np.nonzero(mt.Mb[:, i])[0]
                if len(ci):
                    keep[ci[np.argsort(rc_all[ci], kind="stable")[:5]]] = True
            pools[K] = np.nonzero(keep)[0]
        return pools[K]

    sched = sched[:1]
    it = 0
    fails = 0          # consecutive quick (< 0.3 s) attempts without improvement
    prev_obj = np.inf
    t_it = None
    last_lns = False
    while time.time() < deadline - 0.3:
        it += 1
        cur = get_best()
        cur_obj = p.objective(cur) if cur is not None else np.inf
        if t_it is not None:
            if cur_obj < prev_obj - 1e-9 or (not last_lns and time.time() - t_it > 0.3):
                fails = 0
            elif not last_lns:
                fails += 1
            if fails >= 60 and cur is not None:
                return  # search space exhausted under the current bound: stop early
        prev_obj = cur_obj
        t_it = time.time()
        do_lns = cur is not None and len(cur) >= 3 and (it > len(sched)) and rng.random() < 0.25
        last_lns = do_lns
        try:
            if not do_lns:
                if it <= len(sched):
                    a, dl, sg, W = sched[it - 1]
                else:
                    # growing-width beams: wide beams pay off on hard sparse instances
                    a = 1.0; sg = 0.0
                    dl = dls[wide % len(dls)]
                    K = Ks[(wide // 2) % len(Ks)]
                    W = 4000 * (2 ** (wide // 2))
                    if W > 16000:
                        # at the width cap: diversify instead of repeating identical deterministic beams
                        W = 16000
                        dl = rng.uniform(0.3, 2.5)
                        K = rng.choice([2000, 3000, 5000])
                        sg = rng.choice([0.0, 0.1, 0.2, 0.3])
                    wide += 1
                y = y0 + (sg * ymean * nrng.standard_normal(m) if sg > 0 else 0.0)
                price = a * y + dl * scale
                ub = p.objective(cur) if cur is not None else np.inf
                cidx = allc if it <= len(sched) else get_pool(K)
                r = beam(mt, cidx, np.zeros(m, bool), price, y0, W, 30, deadline, ub=ub)
                if r is not None:
                    report(r[1])
            else:
                k = min(len(cur), rng.randint(10, 22))
                if rng.random() < 0.5:
                    srt = sorted(cur, key=lambda j: -p.cost[j] / max(1, p.sz[j]))
                    nb = rng.randint(1, max(1, k // 3))
                    rem = srt[:nb]
                    rest = [j for j in cur if j not in rem]
                    rem = rem + rng.sample(rest, min(len(rest), k - nb))
                else:
                    rem = rng.sample(cur, k)
                U = np.zeros(m, bool)
                for j in rem:
                    U[p.cols[j]] = True
                sub = np.nonzero((mt.Ad[~U].sum(axis=0) == 0) & (p.sz > 0))[0]
                old = p.objective(rem)
                v, ys, _ = lp_solve(mt, sub, U)
                if v is None:
                    continue
                dl = rng.uniform(0.3, 3.0) * scale
                sg = rng.choice([0.0, 0.2, 0.5])
                pr = ys + dl + (sg * ymean * nrng.standard_normal(m) if sg > 0 else 0.0)
                r = beam(mt, sub, ~U, pr, ys, rng.choice([200, 300, 500]), 30, min(deadline, time.time() + 8),
                         ub=old)
                if r is not None and r[0] < old - 1e-9:
                    rs = set(rem)
                    report([j for j in cur if j not in rs] + r[1])
        except MemoryError:
            return
        except Exception:
            if time.time() > deadline:
                return
            continue


def child_main(p, mt, y0, deadline, seed, conn, mip_frac=0.0):
    best = [None, np.inf]
    if mip_frac > 0:
        # sparse instances: HiGHS MILP often proves optimality quickly. This child is forked before the parent
        # uses HiGHS (HiGHS deadlocks in a child forked after its thread pool started).
        try:
            from scipy.optimize import milp, LinearConstraint, Bounds
            tl = min(18.0, mip_frac * (deadline - time.time()))
            if tl > 2:
                res = milp(p.cost, constraints=[LinearConstraint(mt.A, 1, 1)], integrality=np.ones(p.n),
                           bounds=Bounds(0, 1), options={"time_limit": tl, "disp": False})
                if res.x is not None:
                    sel = [j for j in range(p.n) if res.x[j] > 0.5]
                    if p.is_cover(sel):
                        best[0], best[1] = sel, p.objective(sel)
                        conn.send(("sol", list(map(int, sel))))
                        if res.status == 0:
                            conn.send(("opt", None))
                            conn.send(("done", None))
                            return
        except Exception:
            pass
    if y0 is None:
        try:
            _, y0, _ = lp_solve(mt, np.nonzero(p.sz > 0)[0], np.ones(p.m, bool),
                                time_limit=max(1.0, 0.25 * (deadline - time.time())))
        except Exception:
            y0 = np.zeros(p.m)

    def report(sel):
        if p.is_cover(sel) and p.base_ok(sel):
            o = p.objective(sel)
            if o < best[1] - 1e-9:
                best[0], best[1] = list(sel), o
                try:
                    conn.send(("sol", list(map(int, sel))))
                except Exception:
                    pass

    def get_best():
        # pull shared best from parent if available
        try:
            while conn.poll():
                msg = conn.recv()
                if msg[0] == "sol":
                    s = msg[1]
                    o = p.objective(s)
                    if o < best[1] - 1e-9:
                        best[0], best[1] = s, o
        except Exception:
            pass
        return best[0]

    try:
        improve_loop(p, mt, y0, deadline, seed, report, get_best)
    except Exception:
        pass
    try:
        conn.send(("done", None))
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------------------------
def solve_mip(p, mt, deadline, writer):
    """scipy/HiGHS MILP with base constraints (single thread, time-limited)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    import scipy.sparse as sp
    tl = deadline - time.time()
    if tl < 1:
        return
    cons = [LinearConstraint(mt.A, 1, 1)]
    if p.has_base:
        cons.append(LinearConstraint(sp.csr_matrix(p.D), p.d1, p.d2))
    try:
        res = milp(p.cost, constraints=cons, integrality=np.ones(p.n), bounds=Bounds(0, 1),
                   options={"time_limit": tl, "disp": False})
        if res.x is not None:
            sel = [j for j in range(p.n) if res.x[j] > 0.5]
            writer.offer(sel)
    except Exception:
        pass


def find_first_cover(p, mt, y0, xlp, deadline, w):
    import multiprocessing as mp
    sys.setrecursionlimit(max(10000, 4 * p.m + 100))
    X = XCover(p, mt.Mb)
    rc = p.cost - mt.A.T @ y0
    xx = np.zeros(p.n)
    if xlp is not None:
        xx[np.nonzero(p.sz > 0)[0]] = xlp
    ymean = float(np.abs(y0).mean()) if p.m else 0.0
    if not ymean > 0:
        ymean = float(np.mean(p.cost / np.maximum(p.sz, 1))) + 1e-9
    dl = deadline - 1.0
    try:
        s0 = X.run(min(dl, time.time() + 3.0), np.arange(p.n, dtype=np.int64), node_limit=40000)
        if s0 is not None and w.offer(s0):
            return
    except Exception:
        pass
    child = None
    conn = None
    try:
        ctx = mp.get_context("fork")
        a, b = ctx.Pipe()

        def run_child():
            try:
                portfolio_cover(p, X, rc, xx, ymean, dl, 1, lambda s: b.send(list(map(int, s))))
            except Exception:
                pass
            os._exit(0)

        child = ctx.Process(target=run_child, daemon=True)
        child.start()
        conn = a
    except Exception:
        child = None

    found = []

    def poll():
        try:
            while conn is not None and conn.poll():
                s = conn.recv()
                if w.offer(s):
                    found.append(1)
        except Exception:
            pass

    def stop():
        poll()
        return w.best is not None

    portfolio_cover(p, X, rc, xx, ymean, dl, 0, w.offer, stop=stop)
    poll()
    if child is not None:
        try:
            child.terminate()
            child.join(timeout=1.0)
        except Exception:
            pass
        poll()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="hoffman1993")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    limit = float(args.time_limit)
    deadline = T0 + limit - max(3.0, 0.07 * limit) - 1.0
    with open(args.instance) as f:
        d = json.load(f)
    p = Problem(d)
    del d
    w = Writer(p, args.output)
    m, n = p.m, p.n
    if m == 0:
        sel = [j for j in range(n) if p.sz[j] == 0]
        if sel:
            best = min(sel, key=lambda j: p.cost[j])
            w.offer([best] + [j for j in sel if p.cost[j] < 0 and j != best])
        return

    # 1) quick constructions: index order, then cost/size order
    for order in (range(n), [int(j) for j in np.argsort(p.cost / np.maximum(p.sz, 1), kind="stable")]):
        s = index_greedy(p, order)
        if s is not None:
            w.offer(s)

    mt = Mats(p)
    import multiprocessing as mp
    child = None
    conn = None
    if (not p.has_base) and float(np.mean(p.sz)) <= 0.08 * m:
        try:
            ctx = mp.get_context("fork")
            a, b = ctx.Pipe()
            child = ctx.Process(target=child_main, args=(p, mt, None, deadline - 0.5, 1, b, 0.6), daemon=True)
            child.start()
            conn = a
            CHILDREN.append(child)
        except Exception:
            child = None
            conn = None
    # 2) LP relaxation
    lpval, y0, xlp = lp_solve(mt, np.nonzero(p.sz > 0)[0], np.ones(m, bool),
                              time_limit=max(1.0, 0.25 * (deadline - time.time())))
    if xlp is not None:
        idx = np.nonzero(p.sz > 0)[0]
        xx = np.zeros(n); xx[idx] = xlp
        if np.all(np.minimum(np.abs(xx), np.abs(1 - xx)) < 1e-6):
            sel = [j for j in range(n) if xx[j] > 0.5]
            if w.offer(sel) and not p.has_base:
                return  # LP optimum is integral: optimal
            if w.best is not None and lpval is not None and w.best <= lpval + 1e-6:
                return
    else:
        y0 = np.zeros(m)

    # 3) restarted DFS portfolio for a first feasible cover if still none (both CPUs)
    if w.best is None:
        try:
            find_first_cover(p, mt, y0, xlp, deadline, w)
        except Exception:
            pass

    if p.has_base:
        # MILP handles base constraints directly; give it a share of time, then heuristics
        solve_mip(p, mt, min(deadline, time.time() + 0.6 * (deadline - time.time())), w)

    # 4) beam search + LNS on two processes
    if child is None:
        try:
            ctx = mp.get_context("fork")
            a, b = ctx.Pipe()
            child = ctx.Process(target=child_main, args=(p, mt, y0, deadline - 0.5, 1, b), daemon=True)
            child.start()
            conn = a
            CHILDREN.append(child)
        except Exception:
            child = None
            conn = None
    if conn is not None and w.best_sel is not None:
        try:
            conn.send(("sol", list(map(int, w.best_sel))))
        except Exception:
            pass

    opt_flag = []

    def poll():
        if conn is None or opt_flag:
            return
        try:
            while conn.poll():
                msg = conn.recv()
                if msg[0] == "sol":
                    w.offer(msg[1])
                elif msg[0] == "opt":
                    opt_flag.append(1)
        except Exception:
            pass

    def report(sel):
        if w.offer(sel) and conn is not None:
            try:
                conn.send(("sol", list(map(int, w.best_sel))))
            except Exception:
                pass

    def get_best():
        poll()
        if opt_flag:
            raise OptimalFound()
        return list(w.best_sel) if w.best_sel is not None else None

    try:
        improve_loop(p, mt, y0, deadline - 0.5, 0, report, get_best)
    except OptimalFound:
        pass
    except Exception:
        pass
    # last-resort DFS if nothing found at all
    if w.best is None and time.time() < deadline:
        s = dfs_cover(p, deadline, order_key=np.arange(n, dtype=float))
        if s is not None:
            w.offer(s)
    poll()
    if child is not None:
        child.join(timeout=max(0.1, T0 + limit - max(3.0, 0.07 * limit) - time.time()))
        poll()
        if child.is_alive():
            child.terminate()
            child.join(timeout=0.5)
        poll()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
    for _c in CHILDREN:
        try:
            if _c.is_alive():
                _c.kill()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)
