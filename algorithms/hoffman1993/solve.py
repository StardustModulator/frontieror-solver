#!/usr/bin/env python3
"""Set partitioning (airline crew scheduling, Hoffman & Padberg 1993) with optional base constraints.

Greedy covers and bit-parallel Algorithm X with a short-support pivot rule.
Use an LP-priced integer master and neighborhood repairs on harder instances.
"""
import time

T0 = time.monotonic()
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import json
import random
import sys
import threading
from bisect import bisect_left, bisect_right
from itertools import chain
from math import isqrt


# ----------------------------------------------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------------------------------------------
class Problem:
    def __init__(self, d, deadline=float('inf')):
        dims = d.get("dimensions", {}) or {}
        cols_raw = (d.get("constraint_matrix_A", {}) or {}).get("columns", []) or []
        cost_raw = d.get("cost_vector", []) or []
        m = int(dims.get("num_rows", 0) or 0)
        n = int(dims.get("num_cols", len(cols_raw)) or 0)
        self.m, self.n = m, n
        self.cols = cols_raw[:n]
        if len(self.cols) < n:
            self.cols.extend([] for _ in range(n - len(self.cols)))
        self.cmask = []
        bits = [1 << i for i in range(m)] if m <= 8192 else None
        for j in range(n):
            if j % 4096 == 0 and time.monotonic() >= deadline:
                raise Stop
            col = self.cols[j]
            if col and (min(col) < 0 or max(col) >= m):
                col = self.cols[j] = sorted({i for i in col if 0 <= i < m})
            mask = (sum(map(bits.__getitem__, col)) if bits is not None
                    else sum(1 << i for i in col))
            # Every carry decreases popcount. Only rebuild columns with repeats.
            if mask.bit_count() != len(col):
                col = self.cols[j] = sorted(set(col))
                mask = sum(1 << i for i in col)
            self.cmask.append(mask)
        self.cost = [float(cost_raw[j]) if j < len(cost_raw) else 0.0 for j in range(n)]
        self.sz = list(map(len, self.cols))
        self.full = (1 << m) - 1
        self.integer = all(c.is_integer() for c in self.cost)
        # base constraints
        self.has_base = False
        self.D = None
        if d.get("has_base_constraints") and d.get("base_constraints"):
            bc = d["base_constraints"]
            rows = bc["D_matrix"]["rows"]
            nb = int(bc.get("num_constraints", len(rows)))
            if nb:
                self.arrays()
                self.D = np.asarray(rows[:nb], dtype=float)[:, :n]
                self.d1 = np.array([float(v) for v in bc["lower_bounds_d1"][:nb]])
                self.d2 = np.array([float(v) for v in bc["upper_bounds_d2"][:nb]])
                self.has_base = True
        self.free, self.extra = [], []
        for j, size in enumerate(self.sz):
            if not size:
                if self.has_base and np.any(self.D[:, j]):
                    self.extra.append(j)
                elif self.cost[j] < 0:
                    self.free.append(j)

    def arrays(self):
        # Pure bitset solves can finish before loading the numerical stack.
        global np
        import numpy as np
        self.cost = np.asarray(self.cost, dtype=float)
        self.sz = np.asarray(self.sz, dtype=np.int64)

    def objective(self, sel):
        return sum(float(self.cost[j]) for j in sel)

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
        v = self.D[:, sel].sum(axis=1)
        return bool(np.all(v >= self.d1 - 1e-7) and np.all(v <= self.d2 + 1e-7))

    def finalize(self, sel):
        """add free empty columns with negative cost (never hurts feasibility of the cover)."""
        return sorted(set(map(int, sel)).union(self.free))


def _daemon_exit_watchdog(deadline):
    # Hard stop shortly after the solver deadline, armed only once a valid solution is on disk.
    time.sleep(max(0.0, deadline + 0.5 - time.monotonic()))
    os._exit(0)


class Writer:
    def __init__(self, prob, path, deadline):
        self.p = prob
        self.path = path
        self.best = None
        self.best_sel = None
        self.deadline = deadline
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.lb = -float("inf")

    def watchdog(self):
        time.sleep(max(0.0, self.deadline + 0.5 - time.monotonic()))
        os._exit(0)

    def proven(self):
        if self.best is None:
            return False
        if self.p.integer:
            return self.lb > self.best - 1.0 + 1e-6
        return self.lb >= self.best - 1e-8

    def offer(self, sel):
        p = self.p
        sel = p.finalize(sel)
        if not sel or sel[0] < 0 or sel[-1] >= p.n or not p.is_cover(sel) or not p.base_ok(sel):
            return False
        obj = p.objective(sel)
        with self.lock:
            if self.best is not None and obj >= self.best:
                return False
            first = self.best is None
            self._write(sel, obj)
            self.best_sel = sel
            self.best = obj
            if first:
                threading.Thread(target=self.watchdog, daemon=True).start()
                threading.Thread(target=_daemon_exit_watchdog, args=(self.deadline,), daemon=True).start()
            if self.proven():
                self.done.set()
        return True

    def _write(self, sel, obj):
        p = self.p
        s = set(sel)
        out = {"objective_value": obj, "selected_rotations": sel,
               "variable_values": {str(j): (1.0 if j in s else 0.0) for j in range(p.n)}}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------------------------------------------
# Quick constructions
# ----------------------------------------------------------------------------------------------------------------
def index_greedy(p, order, deadline):
    acc = 0
    sel = []
    for k, j in enumerate(order):
        if k % 8192 == 0 and time.monotonic() >= deadline:
            break
        cm = p.cmask[j]
        if cm and not (acc & cm):
            acc |= cm
            sel.append(j)
            if acc == p.full:
                return sel
    return None


class Stop(Exception):
    pass


def simplify(p, deadline):
    """Only identical nonempty columns are interchangeable. Empty ones can coexist."""
    cheapest = {}
    single = {}
    allowed = None
    if p.has_base and np.min(p.D) >= 0:
        allowed = np.all(p.D <= p.d2[:, None] + 1e-7, axis=0)
    for j, mask in enumerate(p.cmask):
        if j % 4096 == 0 and time.monotonic() >= deadline:
            raise Stop
        if not mask or (allowed is not None and not allowed[j]):
            continue
        key = (mask, p.D[:, j].tobytes()) if p.has_base else mask
        other = cheapest.get(key)
        if other is None or p.cost[j] < p.cost[other]:
            cheapest[key] = j
            if len(p.cols[j]) == 1:
                single[p.cols[j][0]] = j
    active = list(cheapest.values())
    if not p.has_base and single:
        # A rotation replaceable by cheaper singletons is dominated.
        smask = sum(1 << i for i in single)
        active = [j for j in active if len(p.cols[j]) == 1 or p.cmask[j] & ~smask
                  or p.cost[j] < sum(p.cost[single[i]] for i in p.cols[j])]
    return active


class XCover:
    """Algorithm X on local column-index subsets with bit-packed conflict tests.

    Number columns by increasing length. After picking a long column, most
    compatible columns have low indices, so subsequent bitsets get shorter.
    A prefix of this order can be passed to the MIP after exhaustive probing.
    """

    def __init__(self, p, active, deadline, dense=False):
        self.p = p
        self.order = sorted(active, key=lambda j: (p.sz[j], -p.cost[j], -j))
        self.lengths = [len(p.cols[j]) for j in self.order]
        self.n = len(self.order)
        self.remaining = self.n
        self.m = p.m
        self.full = (1 << self.n) - 1
        self.cm = [p.cmask[j] for j in self.order]
        self.cost = [float(p.cost[j]) for j in self.order]
        rb = [bytearray((self.n + 7) // 8) for _ in range(p.m)]
        single = set()
        support = [0.] * p.m
        smallest = self.lengths[0]
        for a, j in enumerate(self.order):
            if a % 1024 == 0 and time.monotonic() >= deadline:
                raise Stop
            pos, flag = a >> 3, 1 << (a & 7)
            # At about half coverage each additional leg roughly halves a
            # rotation's chance to survive. Normalize by the shortest length.
            weight = 2.0 ** (smallest - self.lengths[a])
            for i in p.cols[j]:
                rb[i][pos] |= flag
                support[i] += weight
            if len(p.cols[j]) == 1:
                single.add(p.cols[j][0])
        self.rows = [int.from_bytes(b, 'little') for b in rb]
        self.inv = [self.full ^ r for r in self.rows]
        # Support by short rotations is particularly valuable as conflicts
        # accumulate. Inspect the rows lacking such support first.
        rank = sorted(range(p.m), key=lambda i: (i in single, support[i], self.rows[i].bit_count()))
        # In high-conflict masters, scan a short list of scarce legs. If
        # all were covered, continue to the next uncovered one. The cutoff
        # only chooses the branching row, never excludes any of its children.
        scan = 2 * isqrt(p.m - len(single)) if dense else p.m
        self.byrow = [(self.rows[i], 1 << i, k >= scan and i not in single)
                      for k, i in enumerate(rank)]
        self.adj = [None] * self.n
        self.cache_max = min(self.n, 800_000_000 // (self.n + 256))
        self.required = p.full ^ sum(1 << i for i in single)
        self.hard_rows = self.byrow[:p.m - len(single)]
        self.easy_rows = self.byrow[p.m - len(single):]
        self.monotone = not p.has_base or np.min(p.D) >= 0
        price = min(c / k for c, k in zip(self.cost, self.lengths))
        self.lower = price * p.m + p.objective(p.free)
        self.lower += sum(min(0.0, p.cost[j]) for j in p.extra)
        self.penalty = [c - price * k for c, k in zip(self.cost, self.lengths)]

    def compatible(self, a, v):
        x = self.adj[a]
        if x is None:
            save = a < self.cache_max
            x = self.full if save else v
            for i in self.p.cols[self.order[a]]:
                x &= self.inv[i]
            if save:
                self.adj[a] = x
        return x & v

    def run(self, writer, deadline, largest=False, key=None, max_nodes=None, first_only=False,
            pool=None, dual=None):
        """Return True only after exhausting the entire requested search.

        In largest-first mode each root branch is a disjoint case, with one
        specified maximum-index column. Retain the unprocessed prefix on stop.
        """
        p, order, cm = self.p, self.order, self.cm
        required = self.required if pool is None else p.full
        hard_rows = self.hard_rows if pool is None else self.byrow
        easy_rows = self.easy_rows
        adj = self.adj
        chosen = []
        nodes = 0
        limit = max_nodes or (1 << 60)
        check_mask = 255 if self.n * self.m < 5_000_000 else 7
        if pool is None:
            valid = (1 << self.remaining) - 1
        else:
            valid = pool
        if key is not None:
            rank = [float(key[j]) for j in order]
        # A dual bound is additive along a path. Before solving the LP,
        # the cheapest cost per leg gives a valid uniform price.
        if dual is None:
            lower, penalty = self.lower, self.penalty
        else:
            lower, rc = dual
            penalty = [max(0., float(rc[j])) for j in order]
        initial = np.zeros(len(p.d2)) if p.has_base else None

        def visit(rem, v, bound, usage):
            nonlocal nodes
            nodes += 1
            if nodes > limit or ((nodes & check_mask) == 1 and
                                 (time.monotonic() >= deadline or writer.done.is_set())):
                raise Stop
            if writer.best is not None and bound > writer.best - margin:
                return
            if not rem:
                if writer.offer(chosen) and first_only:
                    raise Stop
                return
            # Singleton rows can wait until the other rows have been
            # covered. Branching on them early causes a lot of duplicates
            # in the search for dead ends.
            best_degree = self.n + 1
            rows = hard_rows if rem & required else easy_rows
            for r, bit, stop in rows:
                if rem & bit:
                    s = r & v
                    if not s:
                        return
                    cnt = s.bit_count()
                    if cnt < best_degree:
                        best_degree, kids = cnt, s
                        if cnt == 1:
                            break
                    if stop:
                        break
            choices = None
            if key is not None and best_degree > 1:
                choices = []
                while kids:
                    a = kids.bit_length() - 1
                    kids ^= 1 << a
                    choices.append(a)
                    if (len(choices) & 511) == 0 and time.monotonic() >= deadline:
                        raise Stop
                choices.sort(key=rank.__getitem__, reverse=True)
            while kids or choices:
                if kids:
                    a = kids.bit_length() - 1
                    kids ^= 1 << a
                else:
                    a = choices.pop()
                j = order[a]
                new_usage = usage
                if p.has_base:
                    if a % 256 == 0 and time.monotonic() >= deadline:
                        raise Stop
                    new_usage = usage + p.D[:, j]
                    if self.monotone and np.any(new_usage > p.d2 + 1e-7):
                        continue
                chosen.append(j)
                nc = v & adj[a] if adj[a] is not None else self.compatible(a, v)
                visit(rem ^ cm[a], nc, bound + penalty[a], new_usage)
                chosen.pop()

        margin = (1. if p.integer else 0.) - (1e-6 + abs(lower) * 1e-10)
        try:
            if largest:
                for a in range(self.remaining - 1, -1, -1):
                    if a % 128 == 0 and (time.monotonic() >= deadline or writer.done.is_set()):
                        raise Stop
                    j = order[a]
                    chosen.append(j)
                    prefix = (1 << a) - 1
                    # Do not cache large columns only visited at the root.
                    v = prefix
                    for i in p.cols[j]:
                        v &= self.inv[i]
                        if not v:
                            break
                    if v or cm[a] == p.full:
                        visit(p.full ^ cm[a], v, lower + penalty[a], p.D[:, j] if p.has_base else None)
                    chosen.pop()
                    self.remaining = a
            else:
                visit(p.full, valid, lower, initial)
        except (Stop, RecursionError):
            return False
        return not p.extra

    def balanced(self, writer, deadline):
        """Try exact covers using floor(m/k) and ceil(m/k) legs per rotation.

        Such covers are common when duties have similar lengths. These are
        feasibility probes only, independent of the unrestricted search.
        """
        m = self.m
        sizes = self.lengths
        tried = set()
        for k in range(2, m + 1):
            if time.monotonic() >= deadline or writer.best is not None:
                break
            lo, hi = m // k, (m + k - 1) // k
            if (lo, hi) in tried:
                continue
            tried.add((lo, hi))
            a, b = bisect_left(sizes, lo), bisect_right(sizes, hi)
            if min(b, self.remaining) - a < k:
                continue
            pool = (1 << min(b, self.remaining)) - (1 << a)
            if all(r & pool for r in self.rows):
                self.run(writer, min(deadline, time.monotonic() + 0.035), pool=pool,
                         first_only=True, max_nodes=8000)

    def long_cores(self, writer, deadline):
        """Widen the integer master from longer rotations towards the full set.

        Short columns survive many conflicts and can make the search for a
        first partition expensive. A temporary minimum length leaves much
        smaller branching factors after the first decision. These probes do
        not advance 'remaining', even when a restricted master is exhausted.
        """
        if not self.remaining:
            return
        lengths = self.lengths
        longest = lengths[self.remaining - 1]
        min_count = (self.m + longest - 1) // longest
        floor = min(lengths[self.n // 2], self.m // min_count)
        top = 1 << self.remaining
        while floor > lengths[0] and writer.best is None:
            now = time.monotonic()
            if now >= deadline:
                return
            start = bisect_left(lengths, floor, 0, self.remaining)
            pool = top - (1 << start)
            if self.remaining - start >= min_count and all(pool & row for row in self.rows):
                self.run(writer, min(deadline, now + 0.35), pool=pool, first_only=True)
            # Step to a strictly larger pool even for gaps in the length distribution.
            floor = min(lengths[start - 1], floor - max(1, round(floor * 0.15)))


# ----------------------------------------------------------------------------------------------------------------
# Sparse LP, MIP and dual-guided beam search
# ----------------------------------------------------------------------------------------------------------------
class Mats:
    def __init__(self, p):
        import scipy.sparse as sp
        m, n = p.m, p.n
        self.p = p
        starts = np.empty(n + 1, np.int32)
        starts[0] = 0
        np.cumsum(p.sz, out=starts[1:])
        rows = np.fromiter(chain.from_iterable(p.cols), np.int32, count=int(starts[-1]))
        self.A = sp.csc_matrix((np.ones(len(rows)), rows, starts), shape=(m, n))
        self.M = self.A
        self.lo = self.hi = np.ones(m)
        if p.has_base:
            self.M = sp.vstack((self.M, sp.csc_matrix(p.D)), format='csc')
            self.lo = np.r_[self.lo, p.d1]
            self.hi = np.r_[self.hi, p.d2]
        if not m:
            # The solution contract requires a non-empty witness.
            self.M = sp.vstack((self.M, sp.csc_matrix(np.ones((1, n)))), format='csc')
            self.lo = np.r_[self.lo, 1.]
            self.hi = np.r_[self.hi, float(n)]
        self.c = p.cost
        self.m, self.n = m, n
        self.beam_cache = None
        self.entries = np.diff(self.M.indptr)

    def fit(self, idx, writer, budget, rank=None):
        """Limit native matrix copies on huge inputs. Include the incumbent
        and at least one alternative per row in every restricted master."""
        if self.entries[idx].sum() <= budget and len(idx) <= 300_000:
            return idx
        if rank is None:
            rank = self.c / np.maximum(1, self.p.sz)
        order = idx[np.argsort(rank[idx], kind='stable')]
        take = min(300_000, int(self.entries[order].cumsum().searchsorted(budget)))
        keep = np.zeros(self.n, bool)
        keep[order[:take]] = True
        keep[idx[self.p.sz[idx] == 0]] = True
        covered = 0
        for k, j in enumerate(order):
            if k % 2048 == 0 and time.monotonic() >= writer.deadline - 0.2:
                break
            mask = self.p.cmask[j]
            if mask & ~covered:
                keep[j] = True
                covered |= mask
                if covered == self.p.full:
                    break
        if writer.best_sel is not None:
            keep[writer.best_sel] = True
        return idx[keep[idx]]

    def model(self, idx, integer, fixed=()):
        import highspy as hs
        h = hs.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 13)
        h.setOptionValue("mip_rel_gap", 0.)
        h.setOptionValue("mip_abs_gap", 0.)
        h.setOptionValue("mip_feasibility_tolerance", 1e-7)
        mat = self.M[:, idx]
        nr, nc = mat.shape
        lower = np.zeros(nc)
        if len(fixed):
            lower[np.isin(idx, fixed)] = 1.
        h.addRows(nr, self.lo, self.hi, 0, np.zeros(nr + 1, np.int32), [], [])
        status = h.addCols(nc, self.c[idx], lower, np.ones(nc), mat.nnz,
                           mat.indptr, mat.indices, mat.data)
        if status == hs.HighsStatus.kError:
            raise ValueError("invalid MIP matrix")
        if integer:
            h.changeColsIntegrality(nc, np.arange(nc, dtype=np.int32), np.ones(nc, np.uint8))
        return h


def lp_solve(mt, idx, deadline, writer):
    import highspy as hs
    if deadline - time.monotonic() < 0.03:
        return None
    core = mt.fit(idx, writer, 4_000_000)
    if time.monotonic() >= deadline:
        return None
    h = mt.model(core, False)
    if len(core) > 10 * mt.M.shape[0]:
        h.setOptionValue("presolve", "off")
    h.setOptionValue("time_limit", max(0.01, deadline - time.monotonic()))
    h.run()
    if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
        return None
    sol = h.getSolution()
    x = np.zeros(mt.n)
    x[core] = sol.col_value
    y = np.asarray(sol.row_dual)
    # Minimize the Lagrangian over binary bounds, including upper-bound
    # nonbasics. This also prices variables omitted from a restricted LP.
    rc = mt.c - mt.M.T @ y
    lb = float(np.dot(y, np.where(y >= 0, mt.lo, mt.hi)) + np.minimum(rc[idx], 0.).sum())
    writer.lb = max(writer.lb, lb)
    writer.offer(np.flatnonzero(x > 0.5))
    if writer.proven():
        writer.done.set()
    return lb, y[:mt.m], x, rc


def solve_mip(mt, idx, deadline, writer, fixed=(), exact=True, node_limit=None):
    """Solve a full or restricted binary master. Always check the original model."""
    import highspy as hs
    if not len(idx) or deadline - time.monotonic() < 0.04 or writer.done.is_set():
        return False
    core = mt.fit(idx, writer, 2_500_000)
    if len(core) < len(idx):
        exact = False
        idx = np.union1d(core, np.asarray(fixed, dtype=np.int32))
    if time.monotonic() >= deadline:
        return False
    h = mt.model(idx, True, fixed)
    if node_limit is not None:
        h.setOptionValue("mip_max_nodes", int(node_limit))
    rev = np.full(mt.n, -1, np.int32)
    rev[idx] = np.arange(len(idx), dtype=np.int32)

    def warm_start(sel):
        if sel is None or np.min(rev[sel]) < 0:
            return None
        vec = np.zeros(len(idx))
        vec[rev[sel]] = 1.
        return vec

    sent = writer.best_sel
    start = warm_start(sent)
    if start is not None:
        h.setSolution(len(idx), np.arange(len(idx), dtype=np.int32), start)

    def save(event):
        values = event.data_out.mip_solution
        if len(values) == len(idx):
            writer.offer(idx[values > 0.5])

    def interrupt(event):
        if writer.done.is_set() or time.monotonic() >= deadline:
            event.interrupt()

    def update(event):
        nonlocal sent
        if writer.best_sel is not sent:
            sent = writer.best_sel
            x = warm_start(sent)
            if x is not None:
                event.data_in.setSolution(x)

    h.cbMipImprovingSolution.subscribe(save)
    h.cbMipInterrupt.subscribe(interrupt)
    if exact:
        h.cbMipUserSolution.subscribe(update)
    left = deadline - time.monotonic()
    if left <= 0 or writer.done.is_set():
        return False
    h.setOptionValue("time_limit", left)
    h.run()
    info, status = h.getInfo(), h.getModelStatus()
    sol = h.getSolution()
    if sol.value_valid:
        writer.offer(idx[np.asarray(sol.col_value) > 0.5])
    proven = (status == hs.HighsModelStatus.kOptimal or
              (info.valid and 0 <= info.mip_gap <= 1e-9 and np.isfinite(info.mip_dual_bound)))
    if exact and writer.best is not None:
        if (proven and sol.value_valid and writer.best <= info.objective_function_value + 1e-6
                or status == hs.HighsModelStatus.kInfeasible):
            writer.done.set()
        elif info.valid and np.isfinite(info.mip_dual_bound):
            writer.lb = max(writer.lb, info.mip_dual_bound)
            if writer.proven():
                writer.done.set()
    return proven


def _rowdot(B, v, blk=32768):
    """B (bool, k x m) @ v without materialising a float64 copy of B."""
    out = np.empty(B.shape[0])
    for a in range(0, B.shape[0], blk):
        out[a:a + blk] = B[a:a + blk].astype(np.float32) @ v.astype(np.float32)
    return out.astype(np.float64)


def beam(mt, colidx, cov0, price, ylb, W, T, deadline, writer, ub=float('inf'), steering=None):
    """Beam search for a min-cost exact cover of the rows not in cov0 with columns colidx
    (all disjoint from cov0). price: per-row completion estimate; ylb: per-row valid dual (lower bound)."""
    m = mt.m
    if len(colidx) == 0 or m * len(colidx) > 8_000_000:
        return None
    W = min(W, 3_000_000 // (m + len(colidx)), 10_000_000 // (T * (m + 100)))
    if not W:
        return None
    if mt.beam_cache is not None and np.array_equal(mt.beam_cache[0], colidx):
        _, Ad, AdT, Mb, pairs = mt.beam_cache
    else:
        mt.beam_cache = None
        Ad = mt.A[:, colidx].astype(np.float32).toarray()
        AdT = np.ascontiguousarray(Ad.T)
        Mb = AdT.astype(bool)
        pairs = None
        if len(colidx) ** 2 <= 16_000_000 and len(colidx) ** 2 * m < 3_000_000_000:
            pairs = (AdT @ Ad) < 0.5
        mt.beam_cache = colidx, Ad, AdT, Mb, pairs
    c = mt.c[colidx]
    if steering is not None:
        # In feasibility mode, measure consumed hours in fractions of the
        # target per base. The ranking is heuristic, never a dual bound.
        p = mt.p
        score, balance, slope, rng = steering
        c = score[colidx]
        center = np.maximum((p.d1 + p.d2) * 0.5, 1e-12)
        hours = p.D[:, colidx].T / center
        lower = (p.d1 - 1e-7) / center
        upper = (p.d2 + 1e-7) / center
        use = np.zeros((1, len(center)))
        W = min(W, max(1, 2_000_000 // (T * len(center))))
        # Protect legs whose alternatives are especially demanding on
        # base capacity. Vary the priorities to diversify successive beams.
        weights = np.exp(np.clip(-c * 0.75, -10., 2.))
        priority = (Ad @ weights + 0.01) / (Ad.sum(axis=1) + 0.01)
        priority /= priority.mean()
        price = price - np.log(priority) * rng.uniform(0.3, 1.4)
        priority *= rng.uniform(0.7, 1.4, m)
    rc = c - mt.A[:, colidx].T @ price
    # Each row has a fixed ordering by reduced cost. Gather compatible
    # children of all beam states at once, taking the first T in each row.
    priority_order = np.argsort(rc, kind='stable')
    byrow = mt.A[:, colidx[priority_order]].tocsr()
    byrow.sort_indices()
    starts = byrow.indptr
    ranked = priority_order[byrow.indices]

    def info(cov, available=None):
        if available is None:
            available = (cov.astype(np.float32) @ Ad) < 0.5
        counts = available.astype(np.float32) @ AdT
        counts[cov] = np.inf
        dead = counts.min(axis=1) < 0.5
        if steering is not None:
            counts *= priority
        return available, counts, dead

    best = None
    B_cov = cov0[None, :].copy()
    if B_cov.all():
        return 0.0, []
    B_g = np.zeros(1)
    B_ch = np.empty((1, 0), np.int32)
    comp, counts, dead = info(B_cov)
    if dead[0]:
        return None
    while len(B_g):
        if time.monotonic() > deadline or writer.done.is_set():
            break
        row = np.argmin(counts, axis=1)
        sizes = starts[row + 1] - starts[row]
        offset = np.cumsum(sizes) - sizes
        parents = np.repeat(np.arange(len(row)), sizes)
        last = ranked[np.arange(len(parents)) + (starts[row] - offset)[parents]]
        eligible = comp[parents, last]
        parents, last = parents[eligible], last[eligible]
        if not len(last):
            break
        sizes = np.bincount(parents, minlength=len(row))
        if sizes.max() > T:
            offset = np.cumsum(sizes) - sizes
            take = np.arange(len(last)) < offset[parents] + T
            parents, last = parents[take], last[take]
        ch_g = B_g[parents] + c[last]
        ch_cov = B_cov[parents] | Mb[last]
        done = ch_cov.all(axis=1)
        unc = ~ch_cov
        fval = ch_g + _rowdot(unc, price)
        if steering is not None:
            new_use = use[parents] + hours[last]
            f = ch_cov.mean(axis=1)
            target = f * (1. - slope * (1. - f))
            fval += balance * m * np.abs(new_use - target[:, None]).mean(axis=1)
            above = np.any(new_use > upper, axis=1)
            fval[above] = np.inf
            for k in np.flatnonzero(done & ~above & np.all(new_use >= lower, axis=1)):
                writer.offer(colidx[np.append(B_ch[parents[k]], last[k])])
                if writer.done.is_set():
                    return
        else:
            for k in np.flatnonzero(done):
                if ch_g[k] < ub - 1e-9 and (best is None or ch_g[k] < best[0]):
                    selected = np.append(B_ch[parents[k]], last[k])
                    best = (float(ch_g[k]), selected)
                    writer.offer(colidx[selected])
        fval[done] = np.inf
        lim = best[0] if best is not None else ub
        if np.isfinite(lim):
            fval[ch_g + _rowdot(unc, ylb) >= lim - 1e-9] = np.inf
        order = np.argsort(fval, kind="stable")
        order = order[np.isfinite(fval[order])]
        if steering is None and len(order) > 1:
            # Equal covered sets have identical completions in the absence
            # of base constraints. Keep the cheapest representative.
            packed = np.packbits(ch_cov[order], axis=1)
            keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
            first = np.unique(keys, return_index=True)[1]
            order = order[np.sort(first)]
        keep, comps, cnts = [], [], []
        pos = total = 0
        while total < W and pos < len(order):
            if time.monotonic() >= deadline or writer.done.is_set():
                return
            chunk = order[pos:pos + min(512, max(8, int((W - total) * 1.08)))]
            pos += len(chunk)
            available = None
            if pairs is not None:
                available = comp[parents[chunk]] & pairs[last[chunk]]
            cp, cn, dd = info(ch_cov[chunk], available)
            ok = np.flatnonzero(~dd)[:W - total]
            if len(ok):
                keep.append(chunk[ok])
                comps.append(cp[ok])
                cnts.append(cn[ok])
                total += len(ok)
        if not keep:
            break
        keep = np.concatenate(keep)
        if steering is not None:
            use = new_use[keep]
        comp = np.concatenate(comps)
        counts = np.concatenate(cnts)
        B_cov = ch_cov[keep]
        B_g = ch_g[keep]
        B_ch = np.column_stack((B_ch[parents[keep]], last[keep]))
    if best is None:
        return None
    return best[0], [int(colidx[j]) for j in best[1]]


def base_beam(mt, colidx, deadline, w, rng, attempt, width=None):
    """Penalize spending scarce hours early, then steer towards each interval."""
    p = mt.p
    if width is None:
        # Start with inexpensive probes and broaden the search geometrically.
        width = 32 << (2 * (attempt % 3))
    center = np.maximum((p.d1 + p.d2) * 0.5, 1e-12)
    z = p.D / center[:, None] * p.m
    demand = z[:, colidx].mean(axis=1) / max(1., p.sz[colidx].mean())
    weights = np.clip(demand, 0.05, 4.) ** rng.uniform(1., 3.)
    weights /= weights.sum()
    if attempt:
        weights *= rng.uniform(0.7, 1.3, len(weights))
    if np.all(demand < 0.65):
        weights = -np.maximum(0.01, 1. - demand)
        weights /= np.abs(weights).sum()
    score = weights @ z
    score += rng.normal(0., 0.15 * (attempt % 3), p.n)
    if w.best is not None:
        score += rng.uniform(0.2, 1.) * p.cost / max(abs(w.best) / p.m, 1e-9)
    balance, slope = rng.uniform(0.35, 2.), rng.uniform(0.2, 1.)
    price = np.full(p.m, rng.uniform(0.9, 2.2))
    beam(mt, colidx, np.zeros(p.m, bool), price, None, width, 24, deadline, w,
         steering=(score, balance, slope, rng))


# ----------------------------------------------------------------------------------------------------------------
# Restricted integer masters and large neighbourhood search
# ----------------------------------------------------------------------------------------------------------------
def tighten(p, idx, dual, writer):
    """Fix nonbasics only if even the LP bound excludes a strict improvement."""
    if writer.best is None or dual is None:
        return idx, []
    lb, _, _, rc = dual
    gap = writer.best - lb - (1 if p.integer else 0)
    gap = max(0., gap) + 1e-6 + 1e-10 * abs(lb)
    hot = np.zeros(p.n, bool)
    hot[writer.best_sel] = True
    fixed = idx[(rc[idx] < -gap) & hot[idx]]
    keep = (rc[idx] <= gap) | hot[idx]
    if len(fixed):
        used = 0
        for j in fixed:
            used |= p.cmask[j]
        keep &= hot[idx] | np.fromiter((not (p.cmask[j] & used) for j in idx), bool, len(idx))
    return idx[keep], fixed


def improve_loop(p, mt, idx, dual, deadline, seed, w, X, dense, base_rng, attempt):
    """Complement the full solve with DFS, LP-priced beams and MIP repairs."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed + 12345)
    m, n = p.m, p.n
    if dual is None:
        y0, xx, rc = np.zeros(m), np.zeros(n), p.cost.copy()
    else:
        _, y0, xx, rc = dual
    scale = max(float(np.abs(y0).mean()), float(np.mean(np.abs(p.cost) / np.maximum(p.sz, 1))), 1e-9)
    allc = idx[p.sz[idx] > 0]
    if not len(allc):
        return
    base_search = (p.has_base and not p.extra and m * len(allc) <= 4_000_000
                   and len(p.d1) * n < 2_000_000)
    if base_search and w.best is None:
        # Tighter ranges can have many exact partitions and very few that
        # satisfy the hours. Search directly for balanced partitions while
        # the other core runs the exact model.
        until = min(deadline, time.monotonic() + 0.5 * (deadline - time.monotonic()))
        while w.best is None and not w.done.is_set() and time.monotonic() < until:
            base_beam(mt, allc, until, w, base_rng, attempt)
            attempt += 1
    if dense and X is not None and X.remaining and not p.extra:
        # Finish the remaining maximum-column cases when the residual MIP
        # still has many conflicts. Its LP bound applies to this prefix.
        end = min(deadline, time.monotonic() + (deadline - time.monotonic()) * 0.45)
        if X.run(w, end, largest=True, dual=(dual[0], rc) if dual else None):
            if w.best is not None:
                w.done.set()
                return
    if w.done.is_set() or time.monotonic() >= deadline:
        return
    rc_order = allc[np.argsort(rc[allc], kind="stable")]
    # Every row keeps some of its cheapest columns even if its dual is low.
    coverage = mt.A[:, rc_order].tocsr()
    required = np.zeros(n, bool)
    required[idx[p.sz[idx] == 0]] = True
    required[idx[xx[idx] > 1e-7]] = True
    for i in range(m):
        a, b = coverage.indptr[i:i+2]
        required[rc_order[coverage.indices[a:min(b, a + 3)]]] = True

    def get_pool(K, noise):
        keep = required.copy()
        if K >= len(allc):
            keep[allc] = True
        elif noise:
            score = rc[allc] + noise * scale * nrng.standard_normal(len(allc))
            keep[allc[np.argpartition(score, K)[:K]]] = True
        else:
            keep[rc_order[:K]] = True
        if w.best_sel is not None:
            keep[w.best_sel] = True
        return np.flatnonzero(keep)

    it = 0
    stalls = 0
    while time.monotonic() < deadline - 0.08 and not w.done.is_set():
        cur, prev = w.best_sel, w.best
        current = [j for j in cur if p.sz[j]] if cur else []
        base_k = max(128, 3 * m)
        K = min(len(allc), base_k * (1 << min(4, (it // 2) % 5)))
        noise = 0. if it < 6 else rng.choice([0.05, 0.15, 0.5, 1.])
        pool = get_pool(K, noise)
        if cur is None and X is not None and X.remaining and it % 2 == 0:
            key = rc / scale - xx * m + nrng.standard_normal(n) * (it + 1) * 0.3
            X.run(w, min(deadline, time.monotonic() + 0.25), key=key, first_only=True)
        if w.done.is_set():
            return
        do_lns = len(current) >= 4 and it > 1 and it % 3 == 2
        if do_lns:
            # Retain the complement of the removal set, and only admit new
            # rotations disjoint from it. All base rows stay in the model.
            k = min(len(current) - 1, max(3, int(len(current) * min(0.9, 0.35 + stalls * 0.06))))
            if rng.random() < 0.5:
                srt = sorted(current, key=lambda j: -rc[j] / p.sz[j])
                nb = rng.randint(1, max(1, k // 3))
                rem = srt[:nb] + rng.sample(srt[nb:], k - nb)
            else:
                rem = rng.sample(current, k)
            fixed = sorted(set(current).difference(rem))
            U = np.zeros(m, bool)
            for j in fixed:
                U[p.cols[j]] = True
            compatible = (mt.A.T @ U.astype(float)) == 0
            compatible[fixed] = True
            sub = idx[compatible[idx]]
            solve_mip(mt, sub, min(deadline, time.monotonic() + 1.4), w, fixed, False, 1000)
        elif base_search and it % 3 == 1:
            base_beam(mt, allc, min(deadline, time.monotonic() + 1.2), w, base_rng, attempt, 420)
            attempt += 1
        elif not p.has_base and it % 3 == 1 and m * len(pool) <= 8_000_000:
            dl = (1. if it == 1 else rng.uniform(0.25, 2.3)) * scale
            price = y0 + dl + noise * scale * nrng.standard_normal(m)
            # Distribute any negative reduced cost across that column's
            # legs to obtain safe prices for arbitrary partial covers.
            bound = y0.copy()
            for j in allc[rc[allc] < -1e-8]:
                bound[p.cols[j]] += rc[j] / p.sz[j]
            ub = prev - p.objective(p.free) if prev is not None else np.inf
            width = min(6000, 400 * (1 + it // 3))
            beam(mt, pool[p.sz[pool] > 0], np.zeros(m, bool), price, bound,
                 width, 30, min(deadline, time.monotonic() + 2.0), w, ub)
        else:
            # Optimizing a restricted master proves global optimality only
            # when it contains every column surviving the safe fixings.
            full = len(pool) == len(idx) and np.all(np.isin(idx, pool))
            seconds = min(4., 0.5 + it * 0.35)
            solve_mip(mt, pool, min(deadline, time.monotonic() + seconds), w,
                      exact=full, node_limit=2000)
        stalls = 0 if w.best != prev else stalls + 1
        it += 1


def optimize(p, w, end):
    m, n = p.m, p.n
    if not n:
        return
    if not m:
        w.offer([min(range(n), key=p.cost.__getitem__)])
        if not p.has_base:
            return
        solve_mip(Mats(p), np.arange(n), end, w)
        return

    # 1) Preserve both greedy constructions, including the original input order.
    def greedy_orders():
        yield range(n)
        yield range(n - 1, -1, -1)
        yield sorted(range(n), key=lambda j: p.cost[j] / max(p.sz[j], 1))
        yield sorted(range(n), key=p.sz.__getitem__)

    for order in greedy_orders():
        sel = index_greedy(p, order, end)
        if sel is not None:
            w.offer(sel)
        if time.monotonic() >= end:
            return

    active = simplify(p, end)
    if not len(active):
        return
    mean_size = float(sum(p.sz[j] for j in active)) / len(active)
    density = mean_size / m
    single_fraction = sum(p.sz[j] == 1 for j in active) / m
    dense = (density * mean_size >= 1.5 and single_fraction < 0.75 and len(active) > 2 * m)
    tight = (p.has_base and np.any((p.d2 - p.d1) < 0.1 * np.maximum(p.d2, 1e-12)))
    early_base = (tight and not dense and not p.extra and len(active) > 3 * m
                  and m * len(active) <= 4_000_000 and len(p.d1) * n < 2_000_000)
    X = None
    # 2) A bounded DFS often finishes the entire instance, especially
    # when every long rotation conflicts with almost all other rotations.
    if m <= 6000 and m * len(active) <= 360_000_000 and time.monotonic() < end:
        try:
            X = XCover(p, active, end, dense)
        except Stop:
            return
        budget = (1.10 if dense else 0.04) if w.best is not None else (1.2 if dense else 0.22)
        if tight or p.extra:
            budget = min(budget, 0.12)
        if early_base:
            budget = min(budget, 0.025)
        dl = min(end, time.monotonic() + budget, max(T0 + 1.55, time.monotonic() + 0.03))
        pilot = min(dl, time.monotonic() + 0.18) if w.best is None else dl
        if X.run(w, pilot, largest=dense, max_nodes=None if dense else 10000) and w.best is not None:
            return
        if dense and w.best is None and not p.extra:
            X.long_cores(w, min(end, T0 + 1.25, time.monotonic() + 0.95))
        if w.best is None and not p.extra:
            X.balanced(w, min(end, T0 + 1.35, time.monotonic() + (0.025 if early_base else 0.18)))
        if dense and time.monotonic() < dl and X.run(w, dl, largest=True) and w.best is not None:
            return
        if w.best is None and not early_base and time.monotonic() < min(T0 + 1.55, end):
            ratios = [p.cost[j] / max(p.sz[j], 1) for j in range(n)]
            for key in (range(n), ratios):
                dl = min(end, T0 + 1.6, time.monotonic() + 0.13)
                if X.run(w, dl, key=key, max_nodes=16000, first_only=True) or w.best is not None:
                    break
        if dense and not p.extra:
            # Each discarded case was either infeasible or no better than
            # an already saved cover. Keep that cover for the warm start.
            active = X.order[:X.remaining]

    if time.monotonic() >= end:
        return
    p.arrays()
    keep = np.zeros(n, bool)
    keep[active] = True
    keep[p.free] = True
    keep[p.extra] = True
    if w.best_sel is not None:
        keep[w.best_sel] = True
    idx = np.flatnonzero(keep)

    # 3) Full sparse LP with base rows, followed by reduced-cost fixing.
    mt = Mats(p)
    base_rng = np.random.default_rng(7)
    attempt = 0
    if (w.best is None and p.has_base and not p.extra and m * len(active) <= 4_000_000
            and len(p.d1) * n < 2_000_000 and len(active)):
        probe_end = min(T0 + 1.87, end - 0.2)
        probe_cols = np.sort(active)
        while w.best is None and time.monotonic() < probe_end and (early_base or attempt < 6):
            base_beam(mt, probe_cols, probe_end, w, base_rng, attempt)
            attempt += 1
    left = end - time.monotonic()
    if left < 0.04:
        return
    dual = lp_solve(mt, idx, min(end, time.monotonic() + min(5., 0.18 * left)), w)
    if w.done.is_set():
        return
    if dual and X is not None and not p.extra:
        lb, _, x, rc = dual
        scale = max(float(np.mean(np.abs(p.cost))), 1e-9)
        key = -x + rc / scale
        dl = min(end, time.monotonic() + (0.16 if w.best is None else 0.035))
        if X.run(w, dl, key=key, max_nodes=12000, dual=(lb, rc)) and w.best is not None:
            return
    if w.done.is_set():
        return
    idx, fixed = tighten(p, idx, dual, w)
    # 4) Full branch-and-cut plus one other single-threaded worker on
    # difficult masters. Each has its own HiGHS object. No fork or shared
    # native model. The outer thread controls the hard return time.
    if time.monotonic() >= end:
        return
    finished = threading.Event()

    def full_mip():
        try:
            solve_mip(mt, idx, end - 0.12, w, fixed)
        finally:
            finished.set()

    main_solver = threading.Thread(target=full_mip, daemon=True)
    main_solver.start()
    if w.done.wait(min(0.06, max(0., end - time.monotonic()))):
        return
    if time.monotonic() < end - 0.1 and mt.M.nnz < 10_000_000:
        worker = threading.Thread(target=improve_loop, daemon=True,
                                  args=(p, mt, idx, dual, end - 0.1, 73, w, X, dense,
                                        base_rng, attempt))
        worker.start()
    else:
        worker = None
    while not w.done.is_set() and time.monotonic() < end:
        if finished.is_set() and (worker is None or not worker.is_alive()):
            break
        w.done.wait(min(0.02, max(0., end - time.monotonic())))


def run_instance(args, deadline):
    try:
        with open(args.instance) as f:
            p = Problem(json.load(f), deadline)
        w = Writer(p, args.output, deadline)
        sys.setrecursionlimit(max(2000, min(8000, p.m + 100)))
        optimize(p, w, deadline - 0.18)
    except Stop:
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="hoffman1993")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    limit = float(args.time_limit)
    deadline = T0 + limit - max(3.5, 0.08 * limit)
    # Bound even the initial search, before the first-save watchdog exists.
    job = threading.Thread(target=run_instance, args=(args, deadline), daemon=True)
    job.start()
    job.join(max(0., deadline - time.monotonic() - 0.05))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
    os._exit(0)
