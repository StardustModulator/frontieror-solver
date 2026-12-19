"""Set partitioning with optional base constraints (Hoffman & Padberg 1993) -- baseline solver.

Phases (best solution always on disk, written atomically on every improvement):
  1. construction: index-order greedy (finds a planted/prefix partition), randomized cost-ratio greedy,
     bitmask exact-cover DFS (Algorithm X, min-branching row) with a node budget.
  2. LP duals -> reduced costs and a Lagrangian bound; exact MIPs on a growing core of low-reduced-cost columns,
     with reduced-cost fixing (stops as proven optimal once the core holds every column that could still improve).
     Full MIP only as a fallback (no LP duals, or no feasible partition yet: then it runs until one is found).
  3. LNS: free the rows of a few incumbent columns (chosen around a promising non-incumbent column), solve the
     sub set-partitioning MIP over all columns contained in the freed rows exactly (HiGHS, small time limit),
     accept improvements; neighbourhood size adapts.
Objective = sum of the integer costs of the selected columns (exactly the checker's recomputation).
"""
import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

SEED = 20240613


def log(*a):
    print(f"[{time.time() - T0:6.2f}s]", *a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- instance
class Inst:
    def __init__(self, d):
        from scipy.sparse import csc_matrix

        self.m = m = int(d["dimensions"]["num_rows"])
        self.n = n = int(d["dimensions"]["num_cols"])
        raw_cols = d["constraint_matrix_A"]["columns"]
        cost = d["cost_vector"]
        self.c = np.zeros(n)
        self.cols = []
        ind, ptr = [], [0]
        for j in range(n):
            rows = sorted(set(int(i) for i in raw_cols[j] if 0 <= int(i) < m)) if j < len(raw_cols) else []
            self.cols.append(rows)
            ind.extend(rows)
            ptr.append(len(ind))
            self.c[j] = float(cost[j]) if j < len(cost) else 0.0
        self.A = csc_matrix((np.ones(len(ind)), np.array(ind, dtype=np.int32), np.array(ptr, dtype=np.int64)),
                            shape=(m, n))
        self.AT = self.A.T.tocsr()  # n x m
        self.Ar = self.A.tocsr()  # m x n
        self.len = np.diff(self.A.indptr)
        self.mask = [0] * n
        for j, rows in enumerate(self.cols):
            v = 0
            for i in rows:
                v |= 1 << i
            self.mask[j] = v
        self.full = (1 << m) - 1
        # base constraints
        self.D = None
        if d.get("has_base_constraints", False) and d.get("base_constraints") is not None:
            bc = d["base_constraints"]
            nb = int(bc["num_constraints"])
            if nb > 0:
                self.D = np.array(bc["D_matrix"]["rows"], dtype=float)[:nb, :n]
                if self.D.shape[1] < n:
                    self.D = np.hstack([self.D, np.zeros((nb, n - self.D.shape[1]))])
                self.d1 = np.array(bc["lower_bounds_d1"][:nb], dtype=float)
                self.d2 = np.array(bc["upper_bounds_d2"][:nb], dtype=float)
        self.cost_list = cost

    def feasible(self, sel):
        cover = np.zeros(self.m, dtype=np.int64)
        for j in sel:
            cover[self.cols[j]] += 1
        if not np.all(cover == 1):
            return False
        if self.D is not None:
            x = np.zeros(self.n)
            x[list(sel)] = 1.0
            Dx = self.D @ x
            if np.any(Dx < self.d1 - 1e-7) or np.any(Dx > self.d2 + 1e-7):
                return False
        return True

    def objective(self, sel):
        # checker: float(sum(float(c_j) * float(x_j) for j in range(n)))
        s = set(sel)
        return float(sum(float(self.cost_list[j]) * (1.0 if j in s else 0.0) for j in range(min(self.n, len(self.cost_list)))))


# ----------------------------------------------------------------------------- output
class Best:
    def __init__(self, inst, out):
        self.inst, self.out = inst, out
        self.obj = float("inf")
        self.sel = None

    def offer(self, sel, tag=""):
        sel = sorted(set(int(j) for j in sel))
        inst = self.inst
        if not sel or not inst.feasible(sel):
            return False
        obj = inst.objective(sel)
        if obj < self.obj - 1e-9:
            s = set(sel)
            # empty-row columns with negative cost would only help; ignore (never in data)
            sol = {
                "objective_value": obj,
                "selected_rotations": sel,
                "variable_values": {str(j): (1.0 if j in s else 0.0) for j in range(inst.n)},
            }
            d = os.path.dirname(os.path.abspath(self.out)) or "."
            tmp = os.path.join(d, ".sol_tmp_%d.json" % os.getpid())
            with open(tmp, "w") as f:
                json.dump(sol, f, separators=(",", ":"))
            os.replace(tmp, self.out)
            self.obj, self.sel = obj, sel
            log(f"written obj={obj:.0f} ncols={len(sel)} {tag}")
            return True
        return False


# ----------------------------------------------------------------------------- construction
def greedy_order(inst, order):
    cov = 0
    sel = []
    full = inst.full
    mask = inst.mask
    for j in order:
        mj = mask[j]
        if mj and not (cov & mj):
            cov |= mj
            sel.append(int(j))
            if cov == full:
                return sel
    return None


def dfs_exact_cover(inst, deadline, max_nodes=200000):
    """Algorithm X with bitmasks; branch on the uncovered row with the fewest compatible columns,
    trying columns by increasing cost per row. Returns first cover found (or None)."""
    m = inst.m
    rows_cols = []
    for i in range(m):
        cs = inst.Ar.indices[inst.Ar.indptr[i]:inst.Ar.indptr[i + 1]]
        cs = sorted(cs, key=lambda j: inst.c[j] / max(1, inst.len[j]))
        rows_cols.append([int(j) for j in cs])
    mask = inst.mask
    full = inst.full
    nodes = [0]

    def rec(cov, sel):
        if cov == full:
            return list(sel)
        nodes[0] += 1
        if nodes[0] > max_nodes or (nodes[0] & 255) == 0 and time.time() > deadline:
            raise TimeoutError
        best_i, best_c = -1, None
        for i in range(m):
            if (cov >> i) & 1:
                continue
            cand = [j for j in rows_cols[i] if not (mask[j] & cov)]
            if best_c is None or len(cand) < len(best_c):
                best_i, best_c = i, cand
                if len(cand) <= 1:
                    break
        if not best_c:
            return None
        for j in best_c:
            sel.append(j)
            r = rec(cov | mask[j], sel)
            sel.pop()
            if r is not None:
                return r
        return None

    try:
        return rec(0, [])
    except (TimeoutError, RecursionError):
        return None


# ----------------------------------------------------------------------------- MIP (HiGHS)
def solve_spp(inst, cols_idx, rows_idx, time_limit, start=None, cb_offer=None, d_lo=None, d_hi=None,
              want_lp=False, mip_gap=1e-6):
    """Set partitioning on rows_idx with candidate columns cols_idx (every column's rows must lie in rows_idx).
    Returns (selected original column indices or None, objective, proven_optimal)."""
    import highspy

    cols_idx = np.asarray(cols_idx, dtype=np.int64)
    rows_idx = np.asarray(rows_idx, dtype=np.int64)
    nc, nr = len(cols_idx), len(rows_idx)
    rmap = -np.ones(inst.m, dtype=np.int64)
    rmap[rows_idx] = np.arange(nr)
    sub = inst.A[:, cols_idx]
    sub = sub[rows_idx, :].tocsc()
    nb = 0
    if inst.D is not None and d_lo is not None:
        Dsub = inst.D[:, cols_idx]
        nb = Dsub.shape[0]
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", SEED % 997)
    h.setOptionValue("time_limit", float(max(0.05, time_limit)))
    h.setOptionValue("mip_rel_gap", mip_gap)
    lp = highspy.HighsLp()
    lp.num_col_ = nc
    lp.num_row_ = nr + nb
    lp.col_cost_ = inst.c[cols_idx]
    lp.col_lower_ = np.zeros(nc)
    lp.col_upper_ = np.ones(nc)
    if nb:
        from scipy.sparse import vstack, csc_matrix
        M = vstack([sub, csc_matrix(Dsub)]).tocsc()
        lp.row_lower_ = np.concatenate([np.ones(nr), d_lo])
        lp.row_upper_ = np.concatenate([np.ones(nr), d_hi])
    else:
        M = sub
        lp.row_lower_ = np.ones(nr)
        lp.row_upper_ = np.ones(nr)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = M.indptr.astype(np.int32)
    lp.a_matrix_.index_ = M.indices.astype(np.int32)
    lp.a_matrix_.value_ = M.data.astype(float)
    if not want_lp:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * nc
    h.passModel(lp)
    if start is not None and not want_lp:
        try:
            pos = {int(j): k for k, j in enumerate(cols_idx)}
            v = np.zeros(nc)
            for j in start:
                v[pos[int(j)]] = 1.0
            sol = highspy.HighsSolution()
            sol.col_value = list(v)
            sol.value_valid = True
            h.setSolution(sol)
        except Exception:
            pass
    if cb_offer is not None and not want_lp:
        def _cb(e):
            try:
                xv = np.asarray(e.data_out.mip_solution)
                cb_offer([int(cols_idx[k]) for k in np.nonzero(xv > 0.5)[0]])
            except Exception:
                pass
        try:
            h.cbMipImprovingSolution.subscribe(_cb)
        except Exception:
            pass
    h.run()
    st = h.getModelStatus()
    if want_lp:
        if st != highspy.HighsModelStatus.kOptimal:
            return None
        s = h.getSolution()
        return np.array(s.col_value), np.array(s.row_dual)  # duals: nr partition rows, then the base rows
    info = h.getInfo()
    if info.primal_solution_status < 2:
        return None, None, st == highspy.HighsModelStatus.kInfeasible
    xv = np.array(h.getSolution().col_value)
    sel = [int(cols_idx[k]) for k in np.nonzero(xv > 0.5)[0]]
    return sel, info.objective_function_value, st == highspy.HighsModelStatus.kOptimal


# ----------------------------------------------------------------------------- LP core search
def _base_bounds(inst):
    return (inst.d1, inst.d2) if inst.D is not None else (None, None)


def lagrangian(inst, time_limit):
    """LP duals (y, w) -> (reduced costs rc, lower bound lb), or None if the LP did not solve.
    Every feasible x has cost = y.1 + w.Dx + rc.x, so lb = y.1 + min(w.Dx) + sum(min(rc, 0)) is valid for
    ANY duals (no reliance on LP exactness), and a solution using column k costs at least lb + max(rc_k, 0)."""
    m = inst.m
    d_lo, d_hi = _base_bounds(inst)
    r = solve_spp(inst, np.nonzero(inst.len > 0)[0], np.arange(m), time_limit, want_lp=True, d_lo=d_lo, d_hi=d_hi)
    if r is None:
        return None
    y = r[1]
    rc = inst.c - inst.AT @ y[:m]
    lb = float(y[:m].sum())
    if inst.D is not None:
        w = y[m:]
        rc = rc - inst.D.T @ w
        with np.errstate(invalid="ignore"):
            lb += float(np.where(w > 0, w * inst.d1, np.where(w < 0, w * inst.d2, 0.0)).sum())
    return rc, lb + float(np.minimum(rc, 0.0)[inst.len > 0].sum())


def live_mask(inst, rc, lb, best):
    """Columns that can appear in a solution strictly better than the incumbent (reduced-cost fixing)."""
    live = inst.len > 0
    if lb is not None and best.sel is not None:
        step = 1.0 if np.all(inst.c == np.round(inst.c)) else 0.0  # integer costs: improve by >= 1
        live = live & (lb + np.maximum(rc, 0.0) <= best.obj - step + 1e-6)
        live[best.sel] = True
    return live


def seed_cover(inst, best, rc, deadline, restarts=400):
    """Find cheap exact covers before MIP. Each bit represents a column in price order."""
    import random

    if inst.D is not None or inst.m > 400 or inst.n > 50000:
        return
    rng = random.Random(SEED)
    order = np.argsort(rc / np.maximum(inst.len, 1), kind="stable").tolist()
    rows = [0] * inst.m
    for k, j in enumerate(order):
        for i in inst.cols[j]:
            rows[i] |= 1 << k
    for attempt in range(restarts):
        if time.time() >= deadline:
            break
        uncovered = inst.full
        available = (1 << inst.n) - 1
        sel = []
        while uncovered:
            todo = uncovered
            count = inst.n + 1
            while todo:
                bit = todo & -todo
                todo ^= bit
                choices = rows[bit.bit_length() - 1] & available
                n = choices.bit_count()
                if n < count:
                    count, candidates = n, choices
                    if not n:
                        break
            if not count:
                break
            # Vary just the first few cheapest alternatives on each restart.
            if attempt:
                for _ in range(rng.randrange(min(count, 1 + attempt % 6))):
                    candidates &= candidates - 1
            j = order[(candidates & -candidates).bit_length() - 1]
            sel.append(j)
            uncovered ^= inst.mask[j]
            for i in inst.cols[j]:
                available &= ~rows[i]
        if not uncovered:
            best.offer(sel, "priced-cover")


def core_search(inst, best, deadline, rc, lb):
    """Exact MIPs on a growing core of the smallest-reduced-cost columns (plus the incumbent). Once the core
    holds every live column, its optimum is the global optimum. Returns True iff optimality is proven."""
    usable = inst.len > 0
    order = np.argsort(np.where(usable, rc, np.inf), kind="stable")
    n_us = int(usable.sum())
    k = min(n_us, max(10 * inst.m, 200))
    d_lo, d_hi = _base_bounds(inst)
    while time.time() < deadline - 0.2:
        live = live_mask(inst, rc, lb, best)
        core = order[:k]
        core = core[live[core]]
        if best.sel is not None:
            core = np.union1d(core, best.sel)
        exact = k >= n_us or len(core) >= int(live.sum())
        res, _, opt = solve_spp(inst, core, np.arange(inst.m), deadline - time.time(), start=best.sel,
                                cb_offer=lambda s: best.offer(s, "core-cb"), d_lo=d_lo, d_hi=d_hi)
        if res is not None:
            best.offer(res, f"core |C|={len(core)}")
        log(f"core |C|={len(core)}/{n_us} live={int(live.sum())} opt={opt} exact={exact} best={best.obj}")
        if not opt:
            return False
        if exact:
            return best.sel is not None
        k = min(n_us, 2 * k)
    return False


# ----------------------------------------------------------------------------- LNS
def lns(inst, best, deadline, rng, rc=None, lb=None):
    m, n = inst.m, inst.n
    AT = inst.AT
    target = max(6, min(m, int(round(m * 0.25))))
    it = 0
    fails = 0
    fix_rc = rc
    if rc is None:
        rc = inst.c / np.maximum(1, inst.len)
    # candidate "insertion" columns: low reduced cost first (biased sampling)
    order = np.argsort(rc, kind="stable")
    pool = order[: max(50, min(n, 3000))]
    overhead = 0.5  # model build + solve time beyond HiGHS's own time_limit (largest seen so far)
    while time.time() < deadline - overhead - 0.3:
        it += 1
        sel = best.sel
        inc = set(sel)
        row_owner = np.empty(m, dtype=np.int64)
        for j in sel:
            row_owner[inst.cols[j]] = j
        # grow freed set around random promising columns
        freed_cols = set()
        R = np.zeros(m, dtype=bool)
        tries = 0
        while R.sum() < target and tries < 50:
            tries += 1
            if rng.random() < 0.3:
                j0 = int(sel[rng.integers(len(sel))])
            else:
                j0 = int(pool[min(len(pool) - 1, int(rng.exponential(len(pool) / 4)))])
                if j0 in inc or inst.len[j0] == 0:
                    continue
            owners = set(int(row_owner[i]) for i in inst.cols[j0])
            for o in owners:
                if o not in freed_cols:
                    freed_cols.add(o)
                    R[inst.cols[o]] = True
        rows_idx = np.nonzero(R)[0]
        if len(rows_idx) == 0:
            continue
        outside = AT @ (~R).astype(np.float64)
        cand = np.nonzero((outside == 0) & live_mask(inst, fix_rc, lb if fix_rc is not None else None, best))[0]
        old_cost = sum(inst.c[j] for j in freed_cols)
        d_lo = d_hi = None
        if inst.D is not None:
            keep = [j for j in sel if j not in freed_cols]
            fixed = inst.D[:, keep].sum(axis=1) if keep else np.zeros(inst.D.shape[0])
            d_lo, d_hi = inst.d1 - fixed, inst.d2 - fixed
        tl = min(max(0.3, 0.02 * (deadline - T0)), deadline - time.time() - overhead)
        if tl < 0.1:
            break
        t = time.time()
        res, obj, opt = solve_spp(inst, cand, rows_idx, tl, start=sorted(freed_cols), d_lo=d_lo, d_hi=d_hi)
        dt = time.time() - t
        overhead = max(overhead, dt - tl)
        if res is not None and obj is not None and obj < old_cost - 1e-9:
            newsel = [j for j in sel if j not in freed_cols] + res
            if best.offer(newsel, tag=f"LNS it={it} |R|={len(rows_idx)} |C|={len(cand)}"):
                fails = 0
                continue
        fails += 1
        # adapt neighbourhood size: grow if sub-problems are easy, shrink if they time out
        if opt and dt < 0.3 * tl:
            if fails % 3 == 0:
                target = min(m, target + max(1, m // 50))
        elif not opt:
            target = max(4, int(target * 0.85))
    return it


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="hoffman1993")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    tl = float(args.time_limit)
    deadline = T0 + tl - max(3.0, 0.07 * tl)
    # Watchdog: if a solver call ignores its time limit, exit cleanly (code 0) shortly before the hard limit.
    # The best solution is always on disk (atomic writes), so exiting keeps it.
    import threading

    def _watchdog():
        log("watchdog: exiting at the safety deadline")
        os._exit(0)

    wd = threading.Timer(max(0.5, T0 + tl - max(2.5, 0.04 * tl) - time.time()), _watchdog)
    wd.daemon = True
    wd.start()

    with open(args.instance) as f:
        inst = Inst(json.load(f))
    log(f"m={inst.m} n={inst.n} nnz={inst.A.nnz} base={'yes' if inst.D is not None else 'no'}")
    best = Best(inst, args.output)
    rng = np.random.default_rng(SEED)

    def remaining():
        return deadline - time.time()

    # --- construction heuristics
    try:
        s = greedy_order(inst, range(inst.n))
        if s:
            best.offer(s, "index-greedy")
        ratio = inst.c / np.maximum(1, inst.len)
        for r in range(20):
            if remaining() < 0.7 * tl:
                break
            noise = 1.0 if r == 0 else rng.uniform(0.7, 1.3, inst.n)
            s = greedy_order(inst, np.argsort(ratio * noise, kind="stable"))
            if s:
                best.offer(s, "ratio-greedy")
        if best.sel is None:
            s = dfs_exact_cover(inst, time.time() + min(5.0, 0.1 * tl))
            if s:
                best.offer(s, "dfs")
    except Exception as e:
        log("construction failed:", repr(e))

    # --- LP duals, then exact core search with reduced-cost fixing (also guides and prunes the LNS)
    rc = lb = None
    try:
        r = lagrangian(inst, max(0.5, min(5.0, 0.1 * remaining())))
        if r is not None:
            rc, lb = r
            log(f"LP bound {lb:.2f}")
            if inst.n > 5 * inst.m:
                seed_cover(inst, best, rc, time.time() + min(1.5, 0.18 * remaining()))
            if core_search(inst, best, time.time() + 0.4 * remaining(), rc, lb):
                log("proven optimal (core)")
                return
    except Exception as e:
        log("core search failed:", repr(e))

    # --- full MIP fallback (no LP duals or still no incumbent); runs until a first solution if none is known
    if rc is None or best.sel is None:
        try:
            d_lo, d_hi = _base_bounds(inst)
            budget = 0.25 * remaining() if best.sel is not None else remaining()
            res, obj, opt = solve_spp(inst, np.nonzero(inst.len > 0)[0], np.arange(inst.m), budget, start=best.sel,
                                      cb_offer=lambda s: best.offer(s, "mip-cb"), d_lo=d_lo, d_hi=d_hi)
            if res is not None:
                best.offer(res, "mip")
            log(f"full MIP done opt={opt}")
            if opt and res is not None:
                log("proven optimal")
                return
        except Exception as e:
            log("MIP failed:", repr(e))

    if best.sel is None:
        log("no feasible solution found")
        return

    try:
        it = lns(inst, best, deadline, rng, rc=rc, lb=lb)
        log(f"LNS iterations {it}")
    except Exception as e:
        log("LNS failed:", repr(e))
    log(f"done best={best.obj:.0f}")


if __name__ == "__main__":
    main()
