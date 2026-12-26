import time

T0 = time.monotonic()
import argparse
import copy
import heapq
import json
import math
import os
import sys
import threading

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np


def log(*a):
    print(f"[{time.monotonic() - T0:6.1f}]", *a, file=sys.stderr, flush=True)


class Data:
    def __init__(self, d):
        self.I = int(d["num_facilities"])
        self.J = int(d["num_customers"])
        self.K = int(d["num_scenarios"])
        fac = d["facilities"]
        self.f = np.array([float(fac[i]["opening_cost"]) for i in range(self.I)])
        self.s = np.array([float(fac[i]["capacity"]) for i in range(self.I)])
        self.s_list = self.s.tolist()
        self.q = np.array(d["transportation_costs"], dtype=float).reshape(self.I, self.J)
        sc = d["scenarios"]
        self.D = np.array([a["demands"] for a in sc], dtype=float).reshape(self.K, self.J)
        self.p = np.array([float(sc[k]["probability"]) for k in range(self.K)])
        self.Dmax = float(max(sum(a["demands"]) for a in sc))
        if (self.D < 0).any():
            np.maximum(self.D, 0, out=self.D)
            self.Dmax = self.D.sum(1).max()
        self.expand = None
        # Repeated demands have identical recourse. Price once and expand
        # every output row under the original scenario identifiers.
        if self.K > 1 and self.D.nbytes <= 128000000:
            unique = {}
            first, inverse = [], []
            for k, row in enumerate(self.D):
                n = len(unique)
                idx = unique.setdefault(row.tobytes(), n)
                if idx == n:
                    first.append(k)
                inverse.append(idx)
            if len(first) < self.K:
                self.expand = inverse
                self.K = len(first)
                self.D = self.D[first]
                self.p = np.bincount(inverse, weights=self.p)
        self.mass = self.p.sum()
        self.mean = self.p @ self.D / max(self.mass, 1e-100)
        self.slack = self.s.sum() - self.Dmax
        self.max_closed = int(np.searchsorted(np.cumsum(np.sort(self.s)), self.slack + 1e-7, side="right"))
        self.forced = (self.s > self.slack + 1e-7) | (self.f <= 0)

    def cap_ok(self, x):
        # same arithmetic as the checker
        return sum(self.s_list[i] * int(x[i]) for i in range(self.I)) >= self.Dmax - 1e-6


def guard(until):
    if time.monotonic() >= until:
        raise TimeoutError


def watchdog(deadline):
    time.sleep(max(0.0, deadline + 0.5 - time.monotonic()))
    os._exit(0)


def write_solution(path, data, x, Y, obj, until):
    """Publish a complete sparse solution, with bounded temporary storage."""
    tmp = path + ".tmp"
    header = {
        "objective_value": float(obj),
        "open_facilities": np.flatnonzero(x).tolist(),
        "x": dict(enumerate(x.tolist())),
    }
    with open(tmp, "w") as fh:
        fh.write(json.dumps(header, allow_nan=False)[:-1] + ',"y":{')
        if data.expand is not None:
            encoded = []
            for k, arcs in enumerate(Y):
                if k % 64 == 0:
                    guard(until)
                row = {}
                for i, j, a in zip(*(v.tolist() for v in arcs)):
                    row.setdefault(i, {})[j] = a
                encoded.append(json.dumps(row, allow_nan=False, separators=(",", ":")))
            for k, idx in enumerate(data.expand):
                if k % 256 == 0:
                    guard(until)
                fh.write(("," if k else "") + f'"{k}":' + encoded[idx])
            fh.write("}}")
        else:
            write_rows(fh, data, Y, until)
    os.replace(tmp, path)


def write_rows(fh, data, Y, until):
    batch = {}
    batch_size = max(1, min(512, 50000 // max(1, data.I + data.J)))
    for k, arcs in enumerate(Y):
        if k % 64 == 0:
            guard(until)
        row = {}
        for i, j, a in zip(*(v.tolist() for v in arcs)):
            row.setdefault(i, {})[j] = a
        batch[k] = row
        if len(batch) >= batch_size or k + 1 == data.K:
            if k + 1 > len(batch):
                fh.write(",")
            fh.write(json.dumps(batch, allow_nan=False, separators=(",", ":"))[1:-1])
            batch.clear()
    fh.write("}}")


def checker_objective(data, x, Y, until):
    """Recompute expected cost, checking the actual quantities to be serialized."""
    if not x.any() or not data.cap_ok(x) or len(Y) != data.K:
        raise ValueError("bad first stage")
    cap = data.s * x + 4e-6
    tp = 0.0
    for k, (i, j, a) in enumerate(Y):
        if k % 64 == 0:
            guard(until)
        if (
            (a < 0).any()
            or (np.bincount(i, a, data.I) > cap).any()
            or (np.bincount(j, a, data.J) + 4e-6 < data.D[k]).any()
        ):
            raise ValueError("bad shipments")
        tp += data.p[k] * (data.q[i, j] @ a)
    return float(data.f @ x + tp)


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


def greedy_alloc(data, x, dk, order, priority):
    """The original nearest-open greedy, with sorted choices shared among scenarios."""
    resid = (data.s * x).tolist()
    ii, jj, aa = [], [], []
    for j in priority:
        need = dk[j]
        if need <= 0:
            continue
        for i in order[j]:
            if resid[i] <= 0:
                continue
            a = min(need, resid[i])
            ii.append(i)
            jj.append(j)
            aa.append(a)
            resid[i] -= a
            need -= a
            if need <= 0:
                break
    return np.asarray(ii, dtype=np.int32), np.asarray(jj, dtype=np.int32), np.asarray(aa, dtype=float)


def greedy_plan(data, x, until):
    # Process customers with expensive second choices first. When costs are
    # constant, a capacity sweep also solves every transportation problem.
    op = np.flatnonzero(x)
    idx = np.argsort(data.q[op], axis=0)
    choices = op[idx].T.tolist()
    j = np.arange(data.J)
    regret = data.q[op[idx[min(1, len(op) - 1)]], j] - data.q[op[idx[0]], j]
    priority = np.argsort(-data.mean * regret).tolist()
    Y = []
    for k, dk in enumerate(data.D):
        if k % 64 == 0:
            guard(until)
        Y.append(greedy_alloc(data, x, dk.tolist(), choices, priority))
    return Y


def stream_greedy(data, path, x, raw, until):
    """Fused sparse greedy and encoder for large scenario sets.
    Consume original floats directly without duplicating the shipment arrays.
    """
    op = np.flatnonzero(x)
    near = op[np.argsort(data.q[op], axis=0)]
    order = near.T.tolist()
    j = np.arange(data.J)
    regret = data.q[near[min(1, len(op) - 1)], j] - data.q[near[0], j]
    priority = np.argsort(-data.mean * regret).tolist()
    q = raw["transportation_costs"]
    tags = [f'"{i}":{{' for i in range(data.I)]
    pref = [f'"{j}":' for j in range(data.J)]
    sx = (data.s * x).tolist()
    tmp = path + ".tmp"
    total = 0.0
    with open(tmp, "w") as fh:
        fh.write('{"y":{')
        for k, sc in enumerate(raw["scenarios"]):
            if k % 64 == 0:
                guard(until)
            cap = sx.copy()
            row = [[] for _ in tags]
            tc = 0.0
            dk = sc["demands"]
            for j in priority:
                need = dk[j]
                if need <= 0:
                    continue
                for i in order[j]:
                    a = cap[i]
                    if a <= 0:
                        continue
                    if a >= need:
                        row[i].append(pref[j] + repr(need))
                        cap[i] -= need
                        tc += q[i][j] * need
                        break
                    row[i].append(pref[j] + repr(a))
                    tc += q[i][j] * a
                    cap[i] = 0.0
                    need -= a
                else:
                    if need > 4e-6:
                        raise ValueError("insufficient capacity")
            total += sc["probability"] * tc
            fh.write(("," if k else "") + f'"{k}":{{')
            fh.write(",".join(tag + ",".join(items) + "}" for tag, items in zip(tags, row) if items))
            fh.write("}")
        total += float(data.f @ x)
        header = {
            "objective_value": total,
            "open_facilities": op.tolist(),
            "x": dict(enumerate(x.tolist())),
        }
        fh.write("}," + json.dumps(header, allow_nan=False)[1:])
    os.replace(tmp, path)
    return total


def fallback(data, path, x, until):
    Y = greedy_plan(data, x, until)
    obj = checker_objective(data, x, Y, until)
    write_solution(path, data, x, Y, obj, until)
    return obj


class SubSolver:
    """Transportation LP for one scenario, warm-started HiGHS dual simplex."""

    """Restricted model: per customer only the L nearest facilities' arcs plus an expensive artificial
    column; arcs with negative reduced cost (open facilities) are added on the fly, so results are exact."""

    def __init__(self, data, until, L=None, active=None):
        guard(until)
        import highspy

        self.hs = highspy
        self.until = until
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
        h.setOptionValue("presolve", "off")
        inf = highspy.kHighsInf
        self.M = 10.0 * float(data.q.max()) + 10.0
        if active is not None:
            op = np.flatnonzero(active)
            L = min(len(op), max(L, 10))
            near = op[np.argsort(data.q[op], axis=0)[:L]]
        else:
            near = np.argsort(data.q, axis=0)[:L]
        ai = near.T.ravel()  # arcs grouped by customer
        aj = np.repeat(np.arange(J), L)
        self.inmodel = np.zeros((I, J), dtype=bool)
        self.inmodel[ai, aj] = True
        self.arc_i = ai.astype(np.int32)
        self.arc_j = aj.astype(np.int32)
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
        idx[J + 1 :: 2] = J + ai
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
        guard(self.until)
        # HiGHS accumulates run time on the reused model.
        h.setOptionValue("time_limit", h.getRunTime() + max(0.001, min(1.0, self.until - time.monotonic())))
        h.run()
        if h.getModelStatus() != self.hs.HighsModelStatus.kOptimal:
            guard(self.until)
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
            u = rd[: d.J]
            w = rd[d.J :]  # <= 0 for binding capacity rows
            rc = d.q - u[None, :] - w[:, None]
            bad = (rc < -1e-9) & (~self.inmodel) & (self.capx > 0)[:, None]
            if not bad.any():
                self.sol = sol
                return h.getObjectiveValue()
            # An artificial demand column can make every supplier appear
            # profitable. Add only the most negative arcs in such columns
            # and reprice after reoptimization to keep subsequent LPs sparse.
            wide = np.flatnonzero(bad.sum(axis=0) > 12)
            if len(wide):
                r = np.where(bad[:, wide], rc[:, wide], np.inf)
                more = np.argpartition(r, 3, axis=0)[:4]
                bad[:, wide] = False
                bad[more, wide] = True
            bi, bj = np.nonzero(bad)
            nb = len(bi)
            self.inmodel[bi, bj] = True
            self.arc_i = np.concatenate((self.arc_i, bi.astype(np.int32)))
            self.arc_j = np.concatenate((self.arc_j, bj.astype(np.int32)))
            starts = (2 * np.arange(nb)).astype(np.int32)
            idx = np.empty(2 * nb, dtype=np.int32)
            idx[0::2] = bj
            idx[1::2] = d.J + bi
            h.addCols(
                nb,
                d.q[bi, bj],
                np.zeros(nb),
                np.full(nb, self.hs.kHighsInf),
                2 * nb,
                starts,
                idx,
                np.ones(2 * nb),
            )
        raise RuntimeError("column generation did not converge")

    def shipments(self, k, x):
        d = self.data
        cv = np.asarray(self.sol.col_value)
        nz = np.flatnonzero(cv[d.J :] > 0)
        i, j, a = self.arc_i[nz], self.arc_j[nz], cv[nz + d.J]
        if (cv[: d.J] > 1e-8).any() or not x[i].all():
            y = np.zeros((d.I, d.J))
            y[i, j] = a
            y = repair(d, x, y, d.D[k])
            i, j = np.nonzero(y)
            return i, j, y[i, j]
        return i, j, a


def key_of(x):
    return x.tobytes()


class Policy:
    """Exact recourse, along with certificates usable for nearby opening sets."""

    def __init__(self, d, x):
        self.x = x.copy()
        self.cost = np.empty(d.K)
        self.U = np.empty((d.K, d.J))
        self.V = np.empty((d.K, d.I))
        self.used = np.zeros((d.K, d.I), dtype=bool)
        self.Y = [None] * d.K
        self.obj = math.inf
        self.gains = {}

    def affected(self, d, x, until):
        # A primal solution survives dropping an unused plant. A dual
        # survives adding a plant if no new column has negative reduced cost.
        changed = np.any(self.used[:, self.x > x], axis=1)
        for i in np.flatnonzero(x > self.x):
            guard(until)
            if i not in self.gains:
                self.gains[i] = np.any(self.U > d.q[i] + 1e-10, axis=1)
            changed |= self.gains[i]
        return changed


def deletion_bounds(d, pol, until, alternatives=None):
    """Scenario-wise lower bounds on the cost of closing each facility.

    Keep optimal nonnegative capacity prices V. Each customer's minimum
    adjusted price q+V can only increase upon deletion. Charge the gap
    between the two cheapest suppliers to the first supplier. These
    charges can be added over any subset of deletions from this policy.
    """
    loss = np.maximum(pol.V, 0) * d.s
    opened = np.flatnonzero(pol.x)
    if len(opened) < 2:
        if alternatives is not None:
            alternatives[0][:] = opened[0]
            alternatives[1][:] = pol.U
        return loss
    batch = max(1, 600000 // (len(opened) * d.J))
    for k in range(0, d.K, batch):
        guard(until)
        sl = slice(k, min(k + batch, d.K))
        prices = d.q[opened] + pol.V[sl, opened, None]
        first = prices.argmin(axis=1)
        prices.partition(1, axis=1)
        if alternatives is not None:
            alternatives[0][sl] = opened[first]
            alternatives[1][sl] = prices[:, 1]
        delta = (prices[:, 1] - prices[:, 0]) * d.D[sl]
        np.add.at(loss[sl], (np.arange(len(first))[:, None], opened[first]), delta)
    return loss


def addition_bounds(d, pol, until, prices=None):
    """Strengthen Benders coefficients by limiting inflow to customer demand."""
    gain = np.zeros((d.K, d.I))
    for i in np.flatnonzero(pol.x == 0):
        guard(until)
        margin = np.maximum(0.0, pol.U - d.q[i])
        # Fractional knapsack over customers with positive reduced savings.
        active = np.flatnonzero(margin.max(1) > 0)
        if not len(active):
            continue
        m = margin[active]
        ordj = np.argsort(-m, axis=1)
        load = np.take_along_axis(d.D[active], ordj, axis=1)
        amount = np.maximum(0.0, np.minimum(load, d.s[i] - (np.cumsum(load, axis=1) - load)))
        ranked = np.take_along_axis(m, ordj, axis=1)
        gain[active, i] = (amount * ranked).sum(axis=1)
        if prices is not None:
            cutoff = (np.cumsum(load, axis=1) < d.s[i]).sum(1)
            inside = np.flatnonzero(cutoff < d.J)
            prices[active[inside], i] = ranked[inside, cutoff[inside]]
    return gain


def move_bounds(d, pol, savings, until):
    """Linear dual bounds for drop, add and exchange moves at pol.
    On swapping a out and b in, charge the second-supplier penalty only
    up to the adjusted price of b. The same dual remains feasible.
    """
    first = np.empty(d.D.shape, dtype=np.int32)
    second = np.empty_like(d.D)
    drop = d.f - d.p @ deletion_bounds(d, pol, until, (first, second))
    prices = np.zeros_like(pol.V)
    add = d.p @ addition_bounds(d, pol, until, prices) - d.f
    overlap = {}
    gap = np.maximum(0.0, second - pol.U)
    w = d.D * d.p[:, None]
    for b in np.flatnonzero(pol.x == 0):
        guard(until)
        saved = np.clip(second - d.q[b] - prices[:, b, None], 0, gap)
        overlap[b] = np.bincount(first.ravel(), (w * saved).ravel(), minlength=d.I)

    def improvement(x):
        removed = np.flatnonzero(pol.x > x)
        inserted = np.flatnonzero(pol.x < x)
        if not len(removed):
            return add[inserted].sum()
        if not len(inserted):
            return drop[removed].sum()
        a, b = removed[0], inserted[0]
        return add[b] + min(savings[a], drop[a] + overlap[b][a])

    return improvement


class Evaluator:
    def __init__(self, data, until, path, initial):
        self.data = data
        self.until = until
        self.path = path
        self.sub = SubSolver(data, until)
        self.cache = {}
        self.nevals = 0
        self.written = initial
        self.best = None
        self.base = None
        self.write_time = 0.0
        self.lp_time = 0.0
        self.loss = None
        self.cuts = []

    def publish(self, x, Y):
        t = time.monotonic()
        obj = checker_objective(self.data, x, Y, self.until)
        if obj < self.written:
            write_solution(self.path, self.data, x, Y, obj, self.until)
            self.written = obj
            self.write_time = max(self.write_time, time.monotonic() - t)
            log("saved", round(obj, 7), "open", int(x.sum()))
        return obj

    def exact(self, x, reference=None):
        """Price all scenarios. Reuse unchanged allocations and duals."""
        d, sub = self.data, self.sub
        key = key_of(x)
        if key in self.cache:
            return self.cache[key]
        guard(self.until)
        if not x.any() or not d.cap_ok(x):
            return math.inf
        t = time.monotonic()
        pol = Policy(d, x)
        if reference is None:
            reference = self.best
        if reference is None:
            work = range(d.K)
        else:
            change = reference.affected(d, x, self.until)
            work = np.flatnonzero(change)
            keep = ~change
            pol.cost[keep] = reference.cost[keep]
            pol.U[keep] = reference.U[keep]
            pol.V[keep] = reference.V[keep]
            pol.used[keep] = reference.used[keep]
            pol.Y[:] = reference.Y
        sub.set_x(x)
        for k in work:
            guard(self.until)
            sub.set_k(k)
            pol.cost[k] = sub.run()
            rd = np.asarray(sub.sol.row_dual)
            pol.U[k] = rd[: d.J]
            pol.V[k] = np.maximum(-rd[d.J :], 0.0)
            pol.Y[k] = sub.shipments(k, x)
            pol.used[k, pol.Y[k][0]] = True
        pol.V[:, x == 0] = 0.0
        pol.obj = float(d.f @ x + d.p @ pol.cost)
        self.nevals += 1
        if len(work):
            self.lp_time = max(self.lp_time, (time.monotonic() - t) / len(work))
        if self.path and pol.obj < self.written + 1e-8 * max(1, abs(self.written)):
            pol.obj = self.publish(x, pol.Y)
        if self.best is None or pol.obj < self.best.obj:
            self.best = pol
        if x.all():
            self.base = pol
        self.cache[key] = pol.obj
        return pol.obj

    def subset_many(self, xs, S, reference, stop_at):
        """Common scenarios, exact incremental reoptimization only as needed."""
        d, sub = self.data, self.sub
        vals = np.broadcast_to(reference.cost[S], (len(xs), len(S))).copy()
        work = np.empty(vals.shape, dtype=bool)
        for a, x in enumerate(xs):
            guard(stop_at)
            work[a] = reference.affected(d, x, stop_at)[S]
        for si, k in enumerate(S):
            guard(stop_at)
            ids = np.flatnonzero(work[:, si])
            if len(ids) == 0:
                continue
            sub.set_k(k)
            for a in ids:
                guard(stop_at)
                sub.set_x(xs[a])
                vals[a, si] = sub.run()
        return vals


def run_mip(lp, end, hint):
    import highspy

    guard(end)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("mip_rel_gap", 1e-10)
    h.setOptionValue("mip_abs_gap", 1e-10)
    h.setOptionValue("mip_feasibility_tolerance", 1e-8)
    h.passModel(lp)
    if hint is not None:
        h.setSolution(len(hint), np.arange(len(hint), dtype=np.int32), np.asarray(hint, dtype=float))
    guard(end)
    h.setOptionValue("time_limit", max(0.001, end - time.monotonic()))
    h.run()
    sol = h.getSolution()
    info = h.getInfo()
    optimal = h.getModelStatus() == highspy.HighsModelStatus.kOptimal and info.mip_gap <= 1e-9
    if not sol.value_valid:
        return None, False
    return np.asarray(sol.col_value), optimal


def master(d, cuts, hint, end, exclude=()):
    """Exact binary Benders master. Each affine cut bounds total cost."""
    import highspy

    I = d.I
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_ = I + 1
    lp.col_cost_ = np.r_[np.zeros(I), 1.0]
    lp.col_lower_ = np.r_[d.forced.astype(float), -inf]
    lp.col_upper_ = np.r_[np.ones(I), inf]
    lp.integrality_ = [highspy.HighsVarType.kInteger] * I + [highspy.HighsVarType.kContinuous]
    rows = [np.r_[d.s, 0.0], np.r_[np.ones(I), 0.0]]
    rhs = [d.Dmax, max(1, I - d.max_closed)]
    for b, a in cuts:
        rows.append(np.r_[-a, 1.0])
        rhs.append(b)
    for x in exclude:
        rows.append(np.r_[1.0 - 2 * x, 0.0])
        rhs.append(1 - int(x.sum()))
    lp.num_row_ = len(rows)
    lp.row_lower_ = np.asarray(rhs)
    lp.row_upper_ = np.full(len(rows), inf)
    r, c = np.nonzero(rows)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.r_[0, np.bincount(r, minlength=len(rows)).cumsum()].astype(np.int32)
    lp.a_matrix_.index_ = c.astype(np.int32)
    lp.a_matrix_.value_ = np.asarray(rows)[r, c]
    sol, opt = run_mip(lp, end, hint)
    if sol is None:
        return None, -math.inf
    x = np.rint(sol[:I]).astype(np.int8)
    return (x if x.any() and d.cap_ok(x) else None), (sol[-1] if opt else -math.inf)


def mean_value_mip(data, Dc, w, end, x_hint, exact=False, ev=None):
    """Sparse extensive form with demand equalities and disaggregated links.
    Can also optimize a surrogate distribution without changing peak capacity.
    """
    import highspy

    guard(end)
    I, J = data.I, data.J
    C = len(w)
    inf = highspy.kHighsInf
    # Put x first. Shipment columns have two nonzeros each. Strengthening
    # links y_ij <= min(d_j,s_i)*x_i cut off fractional openings.
    left, right = np.nonzero((data.s[:, None] > 0) & (Dc.max(0)[None, :] > 0))
    m = len(left)
    if m * C > 350000:
        return None, False
    ii, jj = np.tile(left, C), np.tile(right, C)
    kk = np.repeat(np.arange(C), m)
    ub = np.minimum(data.s[ii], Dc[kk, jj])
    link = np.flatnonzero(~data.forced[ii] & (ub < data.s[ii]) & (ub > 0))
    if len(link) > 90000:
        link = link[data.q[ii[link], jj[link]] <= np.quantile(data.q, 0.2)]
    n = len(ii)
    nv = I + n
    r = 2 + (I + J) * C
    nr = r + len(link)
    starts = np.empty(nr + 1, dtype=np.int32)
    starts[0] = 0
    drows = 2 + kk * (J + I) + jj
    crows = 2 + kk * (J + I) + J + ii
    bases = 2 + np.arange(C)[:, None] * (J + I)
    sel = np.arange(I)
    col = np.arange(I, I + n)
    # Assemble directly by sorting row indices, no modeling library.
    rows = np.concatenate(
        [
            np.zeros(I, int),
            np.ones(I, int),
            drows,
            crows,
            (bases + J + sel).ravel(),
            np.repeat(np.arange(r, nr), 2),
        ]
    )
    cols = np.concatenate(
        [sel, sel, col, col, np.tile(sel, C), np.column_stack((col[link], ii[link])).ravel()]
    )
    vals = np.concatenate(
        [
            data.s,
            np.ones(I + 2 * n),
            np.tile(-data.s, C),
            np.column_stack((np.ones(len(link)), -ub[link])).ravel(),
        ]
    )
    order = np.argsort(rows, kind="stable")
    starts[1:] = np.bincount(rows, minlength=nr).cumsum()
    lp = highspy.HighsLp()
    lp.num_col_ = nv
    lp.num_row_ = nr
    lp.col_cost_ = np.concatenate([data.f, w[kk] * data.q[ii, jj]])
    lp.col_lower_ = np.r_[data.forced.astype(float), np.zeros(n)]
    lp.col_upper_ = np.r_[np.ones(I), ub]
    lp.row_lower_ = np.r_[
        data.Dmax,
        max(1, I - data.max_closed),
        np.column_stack((Dc, np.full((C, I), -inf))).ravel(),
        np.full(len(link), -inf),
    ]
    lp.row_upper_ = np.r_[inf, inf, np.column_stack((Dc, np.zeros((C, I)))).ravel(), np.zeros(len(link))]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = starts
    lp.a_matrix_.index_ = cols[order].astype(np.int32)
    lp.a_matrix_.value_ = vals[order]
    lp.integrality_ = [highspy.HighsVarType.kInteger] * I + [highspy.HighsVarType.kContinuous] * n
    sol, opt = run_mip(lp, end, x_hint)
    if sol is None:
        return None, False
    x = np.rint(sol[:I]).astype(np.int8)
    if not x.any() or not data.cap_ok(x):
        return None, False
    if exact and opt and ev is not None:
        Y = []
        for k, flow in enumerate(sol[I:].reshape(C, m)):
            guard(ev.until)
            nz = np.flatnonzero((flow > 0) & (x[left] != 0))
            Y.append((left[nz], right[nz], flow[nz]))
        try:
            ev.publish(x, Y)
        except ValueError:
            # A near-integer solver incumbent might need re-optimization
            # at the actual binary capacities before it can be exported.
            ev.exact(x)
    return x, opt and exact


def stratified_order(data):
    """Nested, probability-weighted samples stratified on total demand."""
    K = data.K
    order = np.argsort(data.D.sum(1))
    if K <= 1:
        return order
    rng = np.random.default_rng(517)
    if not np.all(data.p == data.p[0]):
        # Weighted sampling without replacement using exponential keys.
        clocks = rng.exponential(size=K) / np.maximum(data.p, 1.0e-100)
        data.sample_clocks = np.sort(clocks)
        return np.argsort(clocks)
    # Shuffle within strata. Bit reversal keeps prefixes well spread.
    bits = max(0, (K // 4).bit_length() - 1)
    count = 1 << bits
    cum = np.cumsum(data.p[order])
    splits = np.searchsorted(cum, np.arange(1, count) * (cum[-1] / count))
    pools = np.split(order, splits)
    rank = np.zeros(count, dtype=int)
    for bit in range(bits):
        rank = 2 * rank + ((np.arange(count) >> bit) & 1)
    prio = np.empty(K)
    for j, pool in enumerate(pools):
        prio[pool] = rng.permutation(len(pool)) * count + rank[j]
    return np.argsort(prio)


class Surrogate:
    """Nested SAA. Pairwise comparisons reuse all previously priced scenarios."""

    def __init__(self, ev, stop_at):
        self.ev, self.d, self.until = ev, ev.data, stop_at
        self.order = stratified_order(self.d)
        self.cache = {}
        self.weights = {}

    def weights_for(self, n):
        if n in self.weights:
            return self.weights[n]
        d = self.d
        S = self.order[:n]
        w = d.p[S].copy()
        if n < d.K and w.sum() > 0:
            if hasattr(d, "sample_clocks"):
                w /= np.maximum(-np.expm1(-w * d.sample_clocks[n]), 1.0e-100)
            w *= d.mass / w.sum()
            # Regularized calibration to the exact first moments.
            D = d.D[S] - d.mean
            D = D / max(1.0e-10, np.sqrt(np.mean(D * D)))
            if min(d.J, n) < 600:
                if n <= d.J:
                    M = D @ D.T
                    w = np.linalg.solve(np.eye(n) + M / (0.25 * d.J), w)
                else:
                    M = D.T @ D
                    w -= D @ np.linalg.solve(M + np.eye(d.J) * (0.25 * d.J), D.T @ w)
                w = np.maximum(w, 0.0)
                w *= d.mass / max(w.sum(), 1e-100)
        self.weights[n] = w
        return w

    def vals(self, xs, n, ref=None):
        guard(self.until)
        if ref is None:
            ref = self.ev.best
        keys = [key_of(x) for x in xs]
        groups = {}
        for key, x in zip(keys, xs):
            if key == key_of(ref.x):
                self.cache[key] = ref.cost[self.order]
            size = len(self.cache.get(key, ()))
            if size < n:
                groups.setdefault(size, {})[key] = x
        for m, todo in groups.items():
            costs = self.ev.subset_many(list(todo.values()), self.order[m:n], ref, self.until)
            for key, cost in zip(todo, costs):
                self.cache[key] = np.r_[self.cache.get(key, ()), cost]
        w = self.weights_for(n)
        return np.asarray([self.d.f @ x + w @ self.cache[k][:n] for k, x in zip(keys, xs)])


def greedy_drop(data, ev, sur, n, allowed):
    """Lazy greedy descent using diminishing shipping savings from opening.
    The upper bound on the net saving of a deletion decreases after a drop.
    """
    guard(sur.until)
    x = ev.base.x.copy()
    cur = sur.vals([x], n, ev.base)[0]
    optimistic = data.f - sur.weights_for(n) @ ev.loss[sur.order[:n]]
    heap = [(-optimistic[i], i, -1) for i in allowed if optimistic[i] > 0]
    heapq.heapify(heap)
    version = 0
    while heap:
        guard(sur.until)
        neg, i, v = heapq.heappop(heap)
        if neg >= 0 or version >= data.max_closed:
            break
        y = x.copy()
        y[i] = 0
        if not y.any() or not data.cap_ok(y):
            continue
        if v != version:
            delta = sur.vals([y], n, ev.base)[0] - cur
            if delta < 0:
                heapq.heappush(heap, (delta, i, version))
        else:
            x = y
            cur += neg
            version += 1
    return x


def neighborhood(data, x, allowed, savings, until, limit=160):
    drops = allowed[x[allowed] > 0]
    adds = np.flatnonzero(x == 0)
    out = []
    slack = data.s @ x - data.Dmax
    for b in adds:
        guard(until)
        y = x.copy()
        y[b] = 1
        out.append(y)
    for a in drops:
        guard(until)
        if data.s[a] <= slack + 1e-7 and x.sum() > 1:
            y = x.copy()
            y[a] = 0
            out.append(y)
    if not len(adds) or not len(drops):
        return out
    # For big neighborhoods keep geographically nearby exchanges, plus
    # those with the highest individual potential.
    top = max(1, limit // len(drops))
    for a in drops:
        guard(until)
        if len(adds) <= top:
            near = adds
        else:
            dist = np.mean((data.q[adds] - data.q[a]) ** 2, axis=1)
            near = np.union1d(adds[np.argsort(dist)[:top]], adds[np.argsort(savings[adds])[:2]])
        for b in near:
            if data.s[b] + slack + 1e-7 < data.s[a]:
                continue
            y = x.copy()
            y[a], y[b] = 0, 1
            out.append(y)
    return out


def search(data, ev, savings, end):
    I, J, K = data.I, data.J, data.K
    allowed = np.flatnonzero(~data.forced)
    guard(end)
    sur = Surrogate(ev, end)
    work = max(1e-5, ev.lp_time)
    first = min(
        K, max(4, min(32, int(0.12 * (end - time.monotonic()) / (work * max(10, len(allowed) * 2)))))
    )
    t0 = time.monotonic()
    x = greedy_drop(data, ev, sur, first, allowed)
    log("sample greedy", first, int(x.sum()), round(time.monotonic() - t0, 2))
    # Use a warm-started integer model to get a second seed, then compare
    # the two designs on common scenarios before doing a full evaluation.
    budget = min(1.3, 0.07 * (end - time.monotonic()))
    if budget > 0.08 and I * J <= 90000:
        x0, _ = mean_value_mip(
            data, data.mean[None, :], np.array([data.mass]), time.monotonic() + budget, x
        )
        if x0 is not None and not np.array_equal(x0, x):
            vals = sur.vals([x, x0], min(2 * first, K))
            if vals[1] < vals[0]:
                x = x0
    ev.exact(x)
    # Progressive exact neighbor checks, common scenarios for every design.
    for _ in range(18):
        guard(end)
        ref = ev.best
        x = ref.x
        cands = [y for y in neighborhood(data, x, allowed, savings, end, 300) if key_of(y) not in ev.cache]
        if not cands:
            return
        bound = move_bounds(data, ref, savings, end)
        cands = [y for y in cands if bound(y) > 0]
        if not cands:
            return
        n = first
        while cands:
            vals = sur.vals([x] + cands, n)
            diffs = vals[1:] - vals[0]
            if n == K:
                j = int(np.argmin(diffs))
                if diffs[j] >= -1e-8:
                    return
                ev.exact(cands[j])
                break
            w = sur.weights_for(n)
            base = ref.cost[sur.order[:n]]
            finalists = []
            for j in np.argsort(diffs):
                y = cands[j]
                delta = sur.cache[key_of(y)][:n] - base
                err = np.sqrt((w * w) @ ((delta - delta.mean()) ** 2) * (K - n) / max(1, K - 1))
                if diffs[j] <= min(0, diffs.min()) + 2.1 * err + 1e-7 * abs(ref.obj):
                    finalists.append(y)
                if len(finalists) >= max(3, min(20, 1 + len(cands) // 3)):
                    break
            if not finalists:
                return
            if (
                len(finalists) == 1
                and diffs.min() < 0
                and n >= first * 2
                or n >= max(60, K // 5)
                and len(finalists) <= 3
            ):
                ev.exact(finalists[0])
                if ref is ev.best and len(finalists) == 1:
                    return
                break
            cands = finalists
            n = min(K, n * 3)
    log("polish complete")


def sample_design(d, order, seconds_per_lp, stop):
    """For expensive recourse, re-price blocks of closures on a small SAA.
    Each iteration tests a block, backtracking to smaller blocks if needed.
    """
    work = (stop - time.monotonic()) / max(seconds_per_lp, 1.0e-6)
    count = max(1, min(32, d.K, int(work / 45)))
    sd = copy.copy(d)
    sd.K = count
    if count == 1:
        sd.D = d.mean[None, :]
        sd.p = np.array([d.mass])
    else:
        sd.D = d.D[order[:count]]
        sd.p = d.p[order[:count]].copy()
        if hasattr(d, "sample_clocks") and count < d.K:
            sd.p /= np.maximum(-np.expm1(-sd.p * d.sample_clocks[count]), 1.0e-100)
        sd.p *= d.mass / max(sd.p.sum(), 1.0e-100)
    guard(stop)
    proxy = Evaluator(sd, stop, None, math.inf)
    x = np.ones(d.I, dtype=np.int8)
    try:
        proxy.exact(x)
        while time.monotonic() < stop and np.sum(x) > 1:
            pol = proxy.best
            x = pol.x
            spare = d.s @ x - d.Dmax
            candidates = np.flatnonzero((x == 1) & (~d.forced) & (d.s <= spare + 1.0e-7))
            if not len(candidates):
                break
            safe = d.f - sd.p @ deletion_bounds(sd, pol, stop)
            score = safe / np.sqrt(np.maximum(1.0e-10, d.s))
            active = candidates[score[candidates] > 0]
            if not len(active):
                break
            active = active[np.argsort(-score[active])]
            left = max(1, int((stop - time.monotonic()) / (seconds_per_lp * count * 2)))
            size = max(1, math.ceil(min(len(active), d.max_closed) / (min(9, left))))
            pending = []
            # Group geographically dispersed closures, re-pricing after each block.
            remaining = spare
            used = set()
            for i in active:
                guard(stop)
                if d.s[i] > remaining + 1.0e-7:
                    continue
                nearest = int(d.q[i].argmin())
                if nearest in used and left > 1:
                    continue
                used.add(nearest)
                remaining -= d.s[i]
                pending.append(i)
                if len(pending) >= size or len(pending) >= x.sum() - 1:
                    break
            while pending:
                guard(stop)
                y = x.copy()
                y[pending] = 0
                if proxy.exact(y) < pol.obj:
                    break
                pending = pending[: len(pending) // 2]
            if not pending:
                for i in active[1:]:
                    guard(stop)
                    y = x.copy()
                    y[i] = 0
                    if proxy.exact(y) < pol.obj:
                        break
            if proxy.best is pol:
                break
    except TimeoutError:
        pass
    return proxy.best.x if proxy.best is not None else x


def large_route(d, ev, seed_time):
    """Detect throughput/memory limits before allocating any K-by-I arrays."""
    available = ev.until - time.monotonic()
    heavy = d.K * (d.I + d.J) > 6000000
    if not heavy and max(d.K, d.max_closed) * (d.I * d.J + d.J * 100) < available * 1.0e5:
        return False
    order = stratified_order(d)
    sub = ev.sub
    sub.set_x(np.ones(d.I))
    samples = []
    for k in order[: min(d.K, 12)]:
        guard(ev.until)
        t = time.monotonic()
        sub.set_k(k)
        sub.run()
        samples.append(time.monotonic() - t)
        if len(samples) >= 3 and sum(samples) > available * 0.04:
            break
    per = max(1.0e-6, float(np.median(samples)))
    estimate = per * d.K
    if not heavy and estimate < available * 0.19 and per * d.max_closed < 0.018 * available:
        return False
    log("large regime", "estimated pass", round(estimate, 2))
    x = np.ones(d.I, dtype=np.int8)
    if not d.forced.all() and d.max_closed > 0:
        budget = min(0.26 * available, max(0.07 * available, available - 1.45 * estimate - 2 * seed_time))
        x = sample_design(d, order, per, min(ev.until, time.monotonic() + budget))
    guard(ev.until)
    log("sampled design", int(x.sum()))
    # The greedy suffix makes every prefix of this rolling reoptimization
    # a complete policy, even when not all LPs fit in the remaining time.
    Y = greedy_plan(d, x, ev.until)
    t = time.monotonic()
    ev.publish(x, Y)
    reserve = max(0.1, 1.35 * (time.monotonic() - t), seed_time)
    stop = ev.until - reserve
    if time.monotonic() >= stop:
        return True
    if not x.all() and np.mean(x) < 0.9:
        # Discard inactive columns and start with the nearest open suppliers.
        sub = SubSolver(d, stop, active=x)
    sub.until = stop
    sub.set_x(x)
    done = 0
    try:
        for k in np.argsort(-d.p, kind="stable"):
            guard(stop)
            sub.set_k(k)
            sub.run()
            Y[k] = sub.shipments(k, x)
            done += 1
    except TimeoutError:
        pass
    log("priced scenarios", done, "of", d.K)
    ev.publish(x, Y)
    return True


def optimize(d, ev, seed_time=0.0):
    I, J, K = d.I, d.J, d.K
    end = ev.until
    xall = np.ones(I, dtype=np.int8)
    guard(end)
    if d.s.min() >= d.Dmax and K > 1 and I * J <= 90000:
        # No single capacity can bind. Demand-weighted assignment costs
        # are linear in the demands for every choice of open facilities.
        tl = min(end - 0.1, time.monotonic() + 0.5 * (end - time.monotonic()))
        x, proven = mean_value_mip(d, d.mean[None, :], np.array([d.mass]), tl, xall, True)
        if x is not None:
            ev.publish(x, greedy_plan(d, x, end))
            if proven:
                return
    if large_route(d, ev, seed_time):
        return
    if d.max_closed == 0 or d.forced.all():
        ev.exact(xall)
        return
    # Solve the entire extensive form for small instances.
    if I * J * K <= 16000:
        tl = min(end - 0.1, time.monotonic() + 0.4 * (end - time.monotonic()))
        x, proven = mean_value_mip(d, d.D, d.p, tl, xall, True, ev)
        if proven:
            log("optimal extensive form")
            return
        if x is not None:
            ev.exact(x)

    # For many scenarios, price the relaxation at the all-open solution.
    ev.exact(xall)
    guard(end)
    ev.loss = deletion_bounds(d, ev.base, end)
    savings = d.f - d.p @ ev.loss
    # Recourse is supermodular in the open set. In the dual, take two
    # optimal price vectors. Their minimum prices are feasible for the
    # union and their maxima for the intersection. Together the customer
    # minima can only increase, and the capacity charge cannot increase.
    # Hence a deletion is never cheaper in a smaller open set.
    eps = 1.0e-10 * max(1, abs(ev.base.obj))
    d.forced |= savings < -eps
    free = np.flatnonzero(~d.forced)
    if not len(free):
        log("optimal all open")
        return
    b = ev.base.obj - savings.sum()
    ev.cuts = [(b, savings)]
    equal = np.all(d.s == d.s[0])
    log("optional", len(free), "max closures", d.max_closed)
    if equal:
        # Solve the first linear binary master analytically. Also bound
        # the runner-up by the cost of undoing the least profitable drop.
        order = free[np.argsort(-savings[free])]
        r = min(np.count_nonzero(savings[order] > 0), d.max_closed, I - 1)
        if r == 0:
            return
        x = xall.copy()
        x[order[:r]] = 0
        lower = ev.base.obj - savings[order[:r]].sum()
        second = lower + savings[order[r - 1]]
        if len(order) > r:
            second -= max(0.0, savings[order[r]])
        if r <= 3 or r >= len(order) - 1 or second - lower > 0.04 * (ev.base.obj - lower):
            ev.exact(x)
            if ev.best.obj <= second + eps:
                log("optimal by deletion bounds")
                return
    # A short exact master loop for a small core or a tight capacity budget.
    if len(free) <= 8 or d.max_closed <= 3:
        for it in range(10):
            guard(end)
            x, lb = master(
                d,
                ev.cuts,
                ev.best.x,
                min(end, time.monotonic() + 0.4),
                [np.frombuffer(k, dtype=np.int8) for k in ev.cache],
            )
            if x is None:
                break
            if lb >= ev.best.obj - eps:
                log("optimal by master bound")
                return
            ev.exact(x)
            if ev.best.obj <= lb + eps:
                return
            if np.array_equal(ev.best.x, x):
                a = savings.copy()
                g = d.p @ addition_bounds(d, ev.best, end)
                a[x == 0] = d.f[x == 0] - g[x == 0]
                ev.cuts.append((ev.best.obj - a @ x, a))
    search(d, ev, savings, end - max(0.08, ev.write_time))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="bodur2017")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    limit = args.time_limit
    deadline = T0 + limit - max(3.5, 0.08 * limit)
    with open(args.instance) as fh:
        raw = json.load(fh)
    data = Data(raw)
    I, J, K = data.I, data.J, data.K
    log("parsed", I, J, K)
    xall = np.ones(I, dtype=np.int8)
    constant = np.all(data.q == data.q[0])
    simple = constant and np.all(data.s == data.s[0])
    if simple or data.Dmax <= 0:
        xall[:] = 0
        r = max(1, I - data.max_closed, np.count_nonzero(data.f <= 0))
        xall[np.argsort(data.f)[:r]] = 1
    seed_start = time.monotonic()
    if data.expand is None and K * (I + J) > 300000:
        value = stream_greedy(data, args.output, xall, raw, deadline)
    else:
        value = fallback(data, args.output, xall, deadline)
    seed_time = time.monotonic() - seed_start
    threading.Thread(target=watchdog, args=(deadline,), daemon=True).start()
    log("fallback", round(value, 6))
    del raw
    if simple or data.Dmax <= 0:
        return
    end = deadline - min(0.5, max(0.14, 0.008 * limit))
    guard(end)
    if constant:
        x, _ = master(data, [(0.0, data.f)], xall, end)
        if x is not None and data.f @ x < data.f @ xall:
            fallback(data, args.output, x, end)
        return
    ev = Evaluator(data, end, args.output, value)
    optimize(data, ev, seed_time)
    log("final", ev.written, "exact evals", ev.nevals)


if __name__ == "__main__":
    try:
        main()
    except TimeoutError:
        log("time budget exhausted")
    except Exception:  # noqa: BLE001 - preserve the last atomic incumbent
        import traceback

        traceback.print_exc()
    sys.exit(0)
