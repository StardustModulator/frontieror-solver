import time
T0 = time.time()
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def log(*a):
    print(f"[{time.time() - T0:6.1f}]", *a, file=sys.stderr, flush=True)


class Data:
    def __init__(self, d):
        self.I = int(d["num_facilities"])
        self.J = int(d["num_customers"])
        self.K = int(d["num_scenarios"])
        fac = d["facilities"]
        self.f = np.array([float(fac[i]["opening_cost"]) for i in range(self.I)])
        self.s = np.array([float(fac[i]["capacity"]) for i in range(self.I)])
        self.s_list = [fac[i]["capacity"] for i in range(self.I)]
        self.q = np.array(d["transportation_costs"], dtype=float).reshape(self.I, self.J)
        sc = d["scenarios"]
        self.D = np.array([sc[k]["demands"] for k in range(self.K)], dtype=float).reshape(self.K, self.J)
        self.p = np.array([float(sc[k]["probability"]) for k in range(self.K)])
        self.Dmax = float(max(sum(sc[k]["demands"][j] for j in range(self.J)) for k in range(self.K)))

    def cap_ok(self, x):
        # same arithmetic as the checker
        return sum(self.s_list[i] * int(x[i]) for i in range(self.I)) >= self.Dmax - 1e-6


def write_solution(path, data, x, Y, obj):
    I, K = data.I, data.K
    parts = ['{"objective_value": %r, ' % float(obj),
             '"open_facilities": [%s], ' % ", ".join(str(i) for i in range(I) if x[i]),
             '"x": {%s}, ' % ", ".join('"%d": %d' % (i, int(x[i])) for i in range(I)),
             '"y": {']
    for k in range(K):
        Yk = Y[k]
        sk = []
        for i in range(I):
            if not x[i]:
                continue
            row = Yk[i]
            nz = np.nonzero(row > 0.0)[0]
            if len(nz) == 0:
                continue
            sk.append('"%d": {%s}' % (i, ", ".join('"%d": %r' % (j, float(row[j])) for j in nz)))
        parts.append(('' if k == 0 else ', ') + '"%d": {%s}' % (k, ", ".join(sk)))
    parts.append('}}')
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("".join(parts))
    os.replace(tmp, path)


def checker_objective(data, x, Y):
    tot = sum(data.f[i] * float(x[i]) for i in range(data.I))
    tp = 0.0
    for k in range(data.K):
        tp += data.p[k] * float(np.sum(data.q * Y[k]))
    return tot + tp


def repair(data, x, Yk, dk):
    """Make Yk feasible (nonneg, demand, capacity) for open set x."""
    Yk = np.maximum(Yk, 0.0)
    Yk[~np.asarray(x).astype(bool)] = 0.0
    deficit = dk - Yk.sum(0)
    if np.any(deficit > 1e-9):
        resid = data.s * x - Yk.sum(1)
        for j in np.nonzero(deficit > 1e-9)[0]:
            need = deficit[j] + 1e-9
            for i in np.argsort(data.q[:, j]):
                if not x[i] or resid[i] <= 1e-12:
                    continue
                a = min(need, resid[i])
                Yk[i, j] += a
                resid[i] -= a
                need -= a
                if need <= 0:
                    break
    over = Yk.sum(1) - data.s * x
    if np.any(over > 1e-7):
        for i in np.nonzero(over > 1e-7)[0]:
            excess_c = Yk.sum(0) - dk
            amt = over[i]
            for j in np.argsort(-data.q[i]):
                r = min(amt, Yk[i, j], max(0.0, excess_c[j]))
                if r > 0:
                    Yk[i, j] -= r
                    excess_c[j] -= r
                    amt -= r
                if amt <= 1e-9:
                    break
    return Yk


def greedy_alloc(data, x, dk):
    I, J = data.I, data.J
    Yk = np.zeros((I, J))
    resid = data.s * x
    open_idx = np.nonzero(x)[0]
    qo = data.q[open_idx]
    for j in np.argsort(-dk):
        need = dk[j]
        for ii in np.argsort(qo[:, j]):
            i = open_idx[ii]
            if resid[i] <= 0:
                continue
            a = min(need, resid[i])
            Yk[i, j] += a
            resid[i] -= a
            need -= a
            if need <= 1e-12:
                break
    return Yk


class SubSolver:
    """Transportation LP for one scenario, warm-started HiGHS dual simplex."""

    """Restricted model: per customer only the L nearest facilities' arcs plus an expensive artificial
    column; arcs with negative reduced cost (open facilities) are added on the fly, so results are exact."""

    def __init__(self, data, L=None):
        import highspy
        self.hs = highspy
        self.data = data
        I, J = data.I, data.J
        if L is None:
            cf = float(data.s.sum()) / max(1e-9, float(data.D.sum(1).mean()))
            L = int(np.clip(round(12.0 / max(cf, 1e-3)), 4, 15))
        L = max(1, min(I, L))
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("primal_feasibility_tolerance", 1e-9)
        h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        h.setOptionValue("simplex_dual_edge_weight_strategy", 0)
        inf = highspy.kHighsInf
        self.M = 10.0 * float(data.q.max()) + 10.0
        near = np.argsort(data.q, axis=0)[:L]          # (L, J) facility indices
        ai = near.T.ravel()                              # arcs grouped by customer
        aj = np.repeat(np.arange(J), L)
        self.inmodel = np.zeros((I, J), dtype=bool)
        self.inmodel[ai, aj] = True
        self.arc_i = list(ai)
        self.arc_j = list(aj)
        n = J + len(ai)
        lp = highspy.HighsLp()
        lp.num_col_ = n
        lp.num_row_ = J + I
        lp.col_cost_ = np.concatenate([np.full(J, self.M), data.q[ai, aj]])
        lp.col_lower_ = np.zeros(n)
        lp.col_upper_ = np.full(n, inf)
        lp.row_lower_ = np.concatenate([data.D[0], np.full(I, -inf)])
        lp.row_upper_ = np.concatenate([np.full(J, inf), data.s.copy()])
        starts = np.concatenate([np.arange(J), J + 2 * np.arange(len(ai) + 1)]).astype(np.int32)
        idx = np.empty(J + 2 * len(ai), dtype=np.int32)
        idx[:J] = np.arange(J)
        idx[J::2] = aj
        idx[J + 1::2] = J + ai
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = starts
        lp.a_matrix_.index_ = idx
        lp.a_matrix_.value_ = np.ones(J + 2 * len(ai))
        h.passModel(lp)
        self.h = h
        self.drows = np.arange(J, dtype=np.int32)
        self.crows = np.arange(J, J + I, dtype=np.int32)
        self.inf = np.full(J, inf)
        self.ninf = np.full(I, -inf)
        self.capx = data.s.copy()
        self.sol = None

    def set_x(self, x):
        self.capx = self.data.s * np.asarray(x, dtype=float)
        self.h.changeRowsBounds(self.data.I, self.crows, self.ninf, self.capx)

    def set_k(self, k):
        self.h.changeRowsBounds(self.data.J, self.drows, self.data.D[k], self.inf)

    def _run1(self):
        h = self.h
        h.run()
        if h.getModelStatus() != self.hs.HighsModelStatus.kOptimal:
            h.clearSolver()
            h.run()
            if h.getModelStatus() != self.hs.HighsModelStatus.kOptimal:
                raise RuntimeError("subproblem not optimal")

    def run(self):
        d = self.data
        h = self.h
        for _ in range(100):
            self._run1()
            sol = h.getSolution()
            rd = np.asarray(sol.row_dual)
            u = rd[:d.J]
            w = rd[d.J:]  # <= 0 for binding capacity rows
            rc = d.q - u[None, :] - w[:, None]
            bad = (rc < -1e-9) & (~self.inmodel) & (self.capx > 0)[:, None]
            if not bad.any():
                self.sol = sol
                return h.getInfo().objective_function_value
            bi, bj = np.nonzero(bad)
            nb = len(bi)
            self.inmodel[bi, bj] = True
            self.arc_i.extend(bi.tolist())
            self.arc_j.extend(bj.tolist())
            starts = (2 * np.arange(nb)).astype(np.int32)
            idx = np.empty(2 * nb, dtype=np.int32)
            idx[0::2] = bj
            idx[1::2] = d.J + bi
            h.addCols(nb, d.q[bi, bj], np.zeros(nb), np.full(nb, self.hs.kHighsInf), 2 * nb, starts, idx, np.ones(2 * nb))
        raise RuntimeError("column generation did not converge")

    def y_dense(self):
        d = self.data
        cv = np.asarray(self.sol.col_value)
        Y = np.zeros((d.I, d.J))
        np.add.at(Y, (np.asarray(self.arc_i), np.asarray(self.arc_j)), cv[d.J:])
        return Y

    def solve(self, k, want_duals=True, want_y=False):
        d = self.data
        self.set_k(k)
        obj = self.run()
        u = v = y = None
        if want_duals:
            rd = np.asarray(self.sol.row_dual)
            u = np.maximum(rd[:d.J], 0.0)
            v = np.maximum(-rd[d.J:], 0.0)
        if want_y:
            y = self.y_dense()
        return obj, u, v, y


class Evaluator:
    def __init__(self, data, nthreads=2):
        self.data = data
        self.subs = [SubSolver(data) for _ in range(nthreads)]
        self.nt = nthreads
        self.ex = ThreadPoolExecutor(nthreads) if nthreads > 1 else None
        self.cache = {}
        self.nevals = 0

    def _map(self, fn, args):
        if self.ex is None:
            return [fn(a) for a in args]
        return list(self.ex.map(fn, args))

    def exact(self, x, want_cuts=True, want_y=False, stop_at=None):
        """Returns (total objective, A(K), B(K,I) or None, Y list or None); None if stopped."""
        d = self.data
        K = d.K
        objs = np.zeros(K)
        A = np.zeros(K) if want_cuts else None
        B = np.zeros((K, d.I)) if want_cuts else None
        Y = [None] * K if want_y else None
        flag = [False]

        def work(t):
            sub = self.subs[t]
            sub.set_x(x)
            for k in range(t, K, self.nt):
                if stop_at is not None and (k & 7) == 0 and time.time() > stop_at:
                    flag[0] = True
                    return
                o, u, v, y = sub.solve(k, want_cuts, want_y)
                objs[k] = o
                if want_cuts:
                    A[k] = float(np.dot(d.D[k], u))
                    B[k] = d.s * v
                if want_y:
                    Y[k] = y

        self._map(work, range(self.nt))
        if flag[0]:
            return None
        self.nevals += 1
        tot = float(np.dot(d.p, objs)) + float(np.dot(d.f, x))
        xa = np.asarray(x, dtype=float)
        if np.all(xa == np.round(xa)):
            self.cache[tuple(int(v) for v in xa)] = tot
        return tot, A, B, Y

    def subset_many(self, xs, S, stop_at=None, w=None):
        """Estimated objective of each x in xs using scenario subset S (weights w, default equal).
        Loops scenario-outer so consecutive LPs differ only in capacities (warm start)."""
        d = self.data
        n = len(xs)
        vals = np.zeros((n, len(S)))
        flag = [False]

        def work(t):
            sub = self.subs[t]
            for si in range(t, len(S), self.nt):
                if stop_at is not None and time.time() > stop_at:
                    flag[0] = True
                    return
                sub.set_k(S[si])
                for a in range(n):
                    sub.set_x(xs[a])
                    vals[a, si] = sub.run()

        self._map(work, range(self.nt))
        if flag[0]:
            return None
        fx = np.array([float(np.dot(d.f, x)) for x in xs])
        if w is None:
            return fx + vals.mean(1)
        return fx + vals @ np.asarray(w, dtype=float)

    def many(self, xs, stop_at=None):
        """Weighted objective (f x + sum_k p_k Q_k) of each x in xs over ALL scenarios of self.data;
        candidates split across threads (meant for small surrogate scenario sets)."""
        d = self.data
        n = len(xs)
        vals = np.zeros(n)
        flag = [False]

        def work(t):
            sub = self.subs[t]
            for a in range(t, n, self.nt):
                if stop_at is not None and time.time() > stop_at:
                    flag[0] = True
                    return
                sub.set_x(xs[a])
                tot = 0.0
                for k in range(d.K):
                    sub.set_k(k)
                    tot += d.p[k] * sub.run()
                vals[a] = tot

        self._map(work, range(self.nt))
        if flag[0]:
            return None
        fx = np.array([float(np.dot(d.f, x)) for x in xs])
        return fx + vals


class SurData:
    def __init__(self, data, D, p):
        self.I, self.J, self.K = data.I, data.J, len(p)
        self.f, self.s, self.q = data.f, data.s, data.q
        self.D = np.ascontiguousarray(D)
        self.p = np.asarray(p, dtype=float)


def kmeans(X, C, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    C = min(C, n)
    # k-means++ init
    cent = [X[rng.integers(n)]]
    d2 = ((X - cent[0]) ** 2).sum(1)
    for _ in range(1, C):
        if d2.sum() <= 0:
            break
        idx = rng.choice(n, p=d2 / d2.sum())
        cent.append(X[idx])
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(1))
    cent = np.array(cent)
    for _ in range(iters):
        dist = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(2)
        lab = dist.argmin(1)
        new = np.array([X[lab == c].mean(0) if np.any(lab == c) else cent[c] for c in range(len(cent))])
        if np.allclose(new, cent):
            break
        cent = new
    dist = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(2)
    lab = dist.argmin(1)
    w = np.bincount(lab, minlength=len(cent)).astype(float)
    keep = w > 0
    return cent[keep], w[keep] / w.sum()


def key_of(x):
    return tuple(int(v) for v in x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="bodur2017")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    limit = args.time_limit
    deadline = T0 + limit - max(3.0, 0.07 * limit)

    with open(args.instance) as fh:
        raw = json.load(fh)
    data = Data(raw)
    del raw
    I, J, K = data.I, data.J, data.K
    log("parsed", I, J, K)

    state = {"written": float("inf")}

    def write_with(x, Y):
        Y = [repair(data, x, Y[k], data.D[k]) for k in range(K)]
        obj = checker_objective(data, x, Y)
        if obj < state["written"]:
            write_solution(args.output, data, x, Y, obj)
            state["written"] = obj
        return obj

    xall = np.ones(I, dtype=int)
    try:
        ev = Evaluator(data, 2)
    except Exception as e:
        log("evaluator failed", e)
        ev = None

    best = {"x": xall.copy(), "obj": float("inf")}
    t_eval = 1.0
    t_write = 2.0
    try:
        t0 = time.time()
        r = ev.exact(xall, want_cuts=False, want_y=True)
        t_eval = time.time() - t0
        best["obj"] = r[0]
        t1 = time.time()
        write_with(xall, r[3])
        t_write = time.time() - t1
        log("all-open", r[0], "eval", round(t_eval, 2), "write", round(t_write, 2))
        del r
    except Exception as e:
        log("LP all-open failed", e)
        try:
            write_with(xall, [greedy_alloc(data, xall, data.D[k]) for k in range(K)])
        except Exception as e2:
            log("greedy failed", e2)
        if ev is None:
            return
    # time to reserve at the end for the final y-eval + write (closed facilities make LPs slower)
    reserve = 2.0 * t_eval + 1.5 * t_write + 1.0

    def time_left():
        return deadline - reserve - time.time()

    def exact(x):
        k = key_of(x)
        if k in ev.cache:
            return ev.cache[k]
        if time_left() < 0.2:
            return None
        r = ev.exact(x, want_cuts=False, stop_at=deadline - reserve)
        if r is None:
            return None
        if r[0] < best["obj"] - 1e-9:
            best["obj"] = r[0]
            best["x"] = np.array(x, dtype=int).copy()
        return r[0]

    try:
        search(data, ev, exact, best, time_left, t_eval, deadline)
    except Exception:
        import traceback
        traceback.print_exc()

    log("final best", best["obj"], "open", int(best["x"].sum()), "exact evals", ev.nevals)
    try:
        if best["obj"] < state["written"] - 1e-9:
            r = ev.exact(best["x"], want_cuts=False, want_y=True, stop_at=deadline - 0.5 * t_write - 0.5)
            if r is not None:
                o = write_with(best["x"], r[3])
                log("written", o)
    except Exception as e:
        log("final write failed", e)


def mean_value_mip(data, Dc, w, time_limit, x_hint=None):
    """Extensive-form MIP over a few (centroid) scenarios; returns binary x or None."""
    import highspy
    import scipy.sparse as sp
    I, J = data.I, data.J
    C = len(w)
    inf = highspy.kHighsInf
    nv = I + C * I * J
    cost = np.concatenate([data.f] + [w[c] * data.q.ravel() for c in range(C)])
    RI = [np.zeros(I, dtype=np.int64)]; CI = [np.arange(I)]; VV = [data.s.copy()]
    LO = [np.array([data.Dmax])]; HI = [np.array([inf])]
    r = 1
    ii, jj = np.divmod(np.arange(I * J), J)
    for c in range(C):
        base = I + c * I * J
        RI.append(r + jj); CI.append(base + np.arange(I * J)); VV.append(np.ones(I * J))
        LO.append(Dc[c].copy()); HI.append(np.full(J, inf)); r += J
        RI.append(r + ii); CI.append(base + np.arange(I * J)); VV.append(np.ones(I * J))
        RI.append(r + np.arange(I)); CI.append(np.arange(I)); VV.append(-data.s)
        LO.append(np.full(I, -inf)); HI.append(np.zeros(I)); r += I
    M = sp.csc_matrix((np.concatenate(VV), (np.concatenate(RI), np.concatenate(CI))), shape=(r, nv))
    lp = highspy.HighsLp()
    lp.num_col_ = nv
    lp.num_row_ = r
    lp.col_cost_ = cost
    lp.col_lower_ = np.zeros(nv)
    lp.col_upper_ = np.concatenate([np.ones(I), np.full(nv - I, inf)])
    lp.row_lower_ = np.concatenate(LO)
    lp.row_upper_ = np.concatenate(HI)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = M.indptr.astype(np.int32)
    lp.a_matrix_.index_ = M.indices.astype(np.int32)
    lp.a_matrix_.value_ = M.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * I + [highspy.HighsVarType.kContinuous] * (nv - I)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("time_limit", max(0.5, time_limit))
    h.setOptionValue("mip_rel_gap", 1e-5)
    h.passModel(lp)
    h.run()
    sol = h.getSolution()
    if not sol.value_valid:
        return None
    x = (np.asarray(sol.col_value[:I]) > 0.5).astype(int)
    if not data.cap_ok(x):
        return None
    return x


def search(data, ev, exact, best, time_left, t_eval, deadline):
    I, K = data.I, data.K
    # ---- surrogates: mean scenario (fast) and k-means centroids (accurate) ----
    sur1 = Evaluator(SurData(data, data.D.mean(0, keepdims=True), [1.0]), 2)
    Fd = np.sqrt(((data.q[:, None, :] - data.q[None, :, :]) ** 2).mean(2))
    np.fill_diagonal(Fd, np.inf)

    # ---- start point: mean-value MIP ----
    x0 = None
    try:
        tl = min(0.2 * time_left(), 20.0)
        if tl > 1.0:
            x0 = mean_value_mip(data, data.D.mean(0, keepdims=True), np.ones(1), tl)
            log("mean-value MIP ->", None if x0 is None else int(x0.sum()))
    except Exception as e:
        log("MIP failed", e)
    if x0 is None:
        x0 = greedy_drop(data, sur1, time_left)
    v0 = exact(x0)
    log("start exact", v0, "open", int(x0.sum()))

    def neigh_swaps(x, L=10):
        opn = np.nonzero(x)[0]
        cls = np.nonzero(x == 0)[0]
        out = []
        if len(cls) == 0 or len(opn) == 0:
            return out
        LL = min(L, len(cls))
        for a in opn:
            near = cls[np.argsort(Fd[a, cls])[:LL]]
            for b in near:
                y = x.copy(); y[a] = 0; y[b] = 1
                if data.cap_ok(y):
                    out.append(y)
        return out

    def sur_ls(x, sur, max_pass=50):
        """Swap local search on surrogate (fixed cardinality)."""
        cur = sur.many([x])[0]
        for _ in range(max_pass):
            if time_left() < 0.5:
                break
            cands = neigh_swaps(x)
            if not cands:
                break
            vals = sur.many(cands, stop_at=time.time() + max(0.0, time_left()))
            if vals is None:
                break
            i = int(np.argmin(vals))
            if vals[i] < cur - 1e-7:
                x, cur = cands[i], vals[i]
            else:
                break
        return x, cur

    # ---- cardinality scan ----
    card_best = {}   # m -> (exact, x)
    card_bias = {}   # m -> exact - sur1 at card_best[m]

    def do_card(x):
        x, sv = sur_ls(x, sur1)
        v = exact(x)
        if v is None:
            return None, x
        m = int(x.sum())
        if m not in card_best or v < card_best[m][0]:
            card_best[m] = (v, x.copy())
            card_bias[m] = v - sv
        log("card", m, "sur", round(sv, 2), "exact", round(v, 2), "best", round(best["obj"], 2))
        return v, x

    v, x = do_card(x0)
    if v is None:
        return
    m0 = int(x.sum())

    def step(x, direction):
        if direction > 0:
            cls = np.nonzero(x == 0)[0]
            cands = []
            for b in cls:
                y = x.copy(); y[b] = 1; cands.append(y)
        else:
            opn = np.nonzero(x)[0]
            cands = []
            for a in opn:
                y = x.copy(); y[a] = 0
                if data.cap_ok(y):
                    cands.append(y)
        if not cands:
            return None
        vals = sur1.many(cands, stop_at=time.time() + max(0.0, time_left()))
        if vals is None:
            return None
        return cands[int(np.argmin(vals))]

    for direction in (+1, -1):
        xc, vc = x, v
        worse = 0
        while time_left() > 1.5 * t_eval:
            y = step(xc, direction)
            if y is None:
                break
            vy, y = do_card(y)
            if vy is None:
                break
            if vy < vc - 1e-9:
                worse = 0
            else:
                worse += 1
            # stop when clearly worse than the best design (cost is near-convex in the open count)
            if worse >= 2 or (worse == 1 and vy > best["obj"] * (1.0 + 2e-3)):
                break
            xc, vc = y, vy

    # ---- surrogate-driven descent + iterated local search ----
    # Surrogate: fixed random scenario subset (common random numbers) -> differences between
    # neighbouring designs are predicted very accurately at a fraction of the exact cost.
    rng = np.random.default_rng(12345)

    def make_sur(nS, seed):
        if nS >= K:
            S_idx = np.arange(K)
            wS = data.p / data.p.sum()
        else:
            S_idx = np.sort(np.random.default_rng(seed).choice(K, nS, replace=False))
            wS = np.full(nS, 1.0 / nS)
        cache = {}

        def vals(xs):
            need, seen = [], set()
            for x in xs:
                kx = key_of(x)
                if kx not in cache and kx not in seen:
                    seen.add(kx)
                    need.append(x)
            if need:
                v = ev.subset_many(need, S_idx, stop_at=time.time() + max(0.0, time_left()), w=wS)
                if v is None:
                    return None
                for x, vv in zip(need, v):
                    cache[key_of(x)] = float(vv)
            return np.array([cache[key_of(x)] for x in xs])
        return vals

    sur_vals = make_sur(min(K, 30), 777)

    def neighborhood(x, nd=8, na=5, nsw=20, L=8):
        opn = np.nonzero(x)[0]
        cls = np.nonzero(x == 0)[0]
        groups = []
        drops = []
        for a in opn:
            y = x.copy(); y[a] = 0
            if data.cap_ok(y):
                drops.append(y)
        adds = []
        for b in cls:
            y = x.copy(); y[b] = 1; adds.append(y)
        swaps = []
        if len(cls):
            LL = min(L, len(cls))
            for a in opn:
                for b in cls[np.argsort(Fd[a, cls])[:LL]]:
                    y = x.copy(); y[a] = 0; y[b] = 1
                    if data.cap_ok(y):
                        swaps.append(y)
        out = []
        for lst, n in ((drops, nd), (adds, na), (swaps, nsw)):
            if not lst:
                continue
            if len(lst) <= n:
                out.extend(lst)
                continue
            v = sur1.many(lst, stop_at=time.time() + max(0.0, time_left()))
            if v is None:
                return None
            out.extend(lst[i] for i in np.argsort(v)[:n])
        return out

    def descent(x, sx, max_steps=60):
        for _ in range(max_steps):
            if time_left() < 0.5:
                break
            cands = neighborhood(x)
            if not cands:
                break
            sv = sur_vals(cands)
            if sv is None:
                break
            i = int(np.argmin(sv))
            if sv[i] < sx - 1e-7:
                x, sx = cands[i], float(sv[i])
            else:
                break
        return x, sx

    def perturb(x, nmoves):
        y = x.copy()
        for _ in range(nmoves * 4):
            if nmoves <= 0:
                break
            opn = np.nonzero(y)[0]
            cls = np.nonzero(y == 0)[0]
            r = rng.random()
            z = y.copy()
            if r < 0.6 and len(cls) and len(opn):
                a = opn[rng.integers(len(opn))]
                near = cls[np.argsort(Fd[a, cls])[:5]]
                z[a] = 0; z[near[rng.integers(len(near))]] = 1
            elif r < 0.8 and len(opn) > 1:
                z[opn[rng.integers(len(opn))]] = 0
            elif len(cls):
                z[cls[rng.integers(len(cls))]] = 1
            else:
                continue
            if data.cap_ok(z):
                y = z
                nmoves -= 1
        return y

    sv0 = sur_vals([best["x"]])
    if sv0 is None:
        return
    x, sx = descent(best["x"].copy(), float(sv0[0]))
    if key_of(x) not in ev.cache and time_left() > 1.1 * t_eval:
        vv = exact(x)
        log("descent exact %.2f sur %.2f open %d (best %.2f)" % (vv if vv is not None else -1, sx, int(x.sum()), best["obj"]))
    st = {"it": 0}

    def ils(until):
        fails = 0
        t_ils0 = time.time()
        while time_left() > max(until, 1.5 * t_eval):
            fails += 1
            if fails > 6 or time.time() - t_ils0 > 0.08 * (deadline - T0):   # stagnated: stop early (ties are broken by run time)
                return False
            st["it"] += 1
            it = st["it"]
            sb = sur_vals([best["x"]])
            if sb is None:
                return
            sb = float(sb[0])
            best_before = best["obj"]
            y = perturb(best["x"], 2 + (it % 3 == 0))
            sy = sur_vals([y])
            if sy is None:
                return
            y, sy = descent(y, float(sy[0]))
            if time_left() < 1.1 * t_eval:
                return
            if key_of(y) in ev.cache:
                continue
            if sy < sb + 1e-4 * abs(sb):
                vv = exact(y)
                if vv is None:
                    return
                improved = vv < best_before - 1e-9
                log("ils %d exact %.2f sur %.2f vs sur_best %.2f open %d (best %.2f)"
                    % (it, vv, sy, sb, int(y.sum()), best["obj"]))
                if improved:
                    return True
        return False

    # polish: exact-verified best-neighbour search ranked by a larger scenario subset
    sur_big = make_sur(min(K, 100), 4242)
    rejected = set()

    def polish():
        while time_left() > 1.2 * t_eval:
            xb = best["x"].copy()
            cur = best["obj"]
            cands = neighborhood(xb, nd=30, na=30, nsw=30, L=10)
            if cands is None:
                return
            cands = [c for c in cands if key_of(c) not in ev.cache and key_of(c) not in rejected]
            if not cands:
                return
            sv = sur_big([xb] + cands)
            if sv is None:
                return
            pred = sv[1:] - sv[0] + cur
            order = np.argsort(pred)
            improved = False
            for j in order[:4]:
                if pred[j] > cur + 1e-3 * abs(cur) or time_left() < 1.1 * t_eval:
                    break
                vv = exact(cands[j])
                if vv is None:
                    return
                log("polish pred %.2f exact %.2f open %d (best %.2f)" % (pred[j], vv, int(cands[j].sum()), best["obj"]))
                if vv < cur - 1e-9:
                    improved = True
                    break
                rejected.add(key_of(cands[j]))
            if not improved:
                return

    # polish to an exact-verified local optimum; a short ILS only on request (never paid off in tests)
    polish()
    if os.environ.get("SFLP_ILS"):
        while time_left() > 1.2 * t_eval:
            if not ils(0.0):
                break
            polish()
    log("ils iterations", st["it"])


def greedy_drop(data, sur, time_left):
    x = np.ones(data.I, dtype=int)
    cur = sur.many([x])[0]
    while time_left() > 1.0:
        opn = np.nonzero(x)[0]
        cands = []
        for a in opn:
            y = x.copy(); y[a] = 0
            if data.cap_ok(y):
                cands.append(y)
        if not cands:
            break
        vals = sur.many(cands)
        i = int(np.argmin(vals))
        if vals[i] < cur:
            x, cur = cands[i], vals[i]
        else:
            break
    return x


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
    sys.exit(0)
