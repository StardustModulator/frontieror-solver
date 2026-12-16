"""Stochastic capacitated facility location (Bodur et al. 2017, CAP) -- baseline solver.

Pipeline (anytime, best solution always on disk):
  1. fallback: open every facility, solve the K transportation LPs exactly (HiGHS, warm-started), write.
  2. SAA: extensive-form MIP over a random subset of scenarios (+ the exact capacity-cover constraint 15d),
     HiGHS with a time limit; the resulting x is evaluated exactly on all K scenarios and written if better.
  3. local search (drop / add / swap moves) on a larger scenario sample (common random numbers), each
     locally optimal point evaluated exactly on all K scenarios and written if better.
The objective is recomputed with the same arithmetic as the checker.
"""
import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import highspy  # noqa: E402

INF = highspy.kHighsInf
SEED = 12345


def log(*a):
    print(f"[{time.time() - T0:6.2f}s]", *a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- data
class Inst:
    def __init__(self, d):
        self.raw = d
        self.I = int(d["num_facilities"])
        self.J = int(d["num_customers"])
        self.K = int(d["num_scenarios"])
        fac = d["facilities"]
        self.fc = np.array([float(fac[i]["opening_cost"]) for i in range(self.I)])
        self.cap = np.array([float(fac[i]["capacity"]) for i in range(self.I)])
        self.q = np.array(d["transportation_costs"], dtype=float)[: self.I, : self.J]
        sc = d["scenarios"]
        self.L = np.array([[float(v) for v in sc[k]["demands"][: self.J]] for k in range(self.K)])
        self.p = np.array([float(sc[k]["probability"]) for k in range(self.K)])
        # exactly as the checker: max_k sum_j lambda (python float sums in order)
        self.maxdem = max(sum(sc[k]["demands"][j] for j in range(self.J)) for k in range(self.K))
        self.pos_f = None
        try:
            self.pos_f = np.array([[float(f["location_x"]), float(f["location_y"])] for f in fac[: self.I]])
        except Exception:
            pass

    def cap_ok(self, x):
        return float(np.dot(self.cap, x)) >= self.maxdem + 1e-6


# ----------------------------------------------------------------------------- transportation LP
class TP:
    """One HiGHS LP (facility capacity rows + customer demand rows) re-solved per scenario (warm start)."""

    def __init__(self, inst):
        I, J = inst.I, inst.J
        self.I, self.J, self.cap = I, J, inst.cap
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        nv = I * J
        lp = highspy.HighsLp()
        lp.num_col_ = nv
        lp.num_row_ = I + J
        lp.col_cost_ = inst.q.ravel()
        lp.col_lower_ = np.zeros(nv)
        lp.col_upper_ = np.full(nv, INF)
        ii = np.repeat(np.arange(I), J)
        jj = np.tile(np.arange(J), I)
        idx = np.empty(2 * nv, np.int32)
        idx[0::2] = ii
        idx[1::2] = I + jj
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = np.arange(0, 2 * nv + 1, 2, dtype=np.int32)
        lp.a_matrix_.index_ = idx
        lp.a_matrix_.value_ = np.ones(2 * nv)
        lp.row_lower_ = np.concatenate([np.full(I, -INF), np.zeros(J)])
        lp.row_upper_ = np.concatenate([inst.cap, np.full(J, INF)])
        h.passModel(lp)
        self.h = h
        self.crows = np.arange(I, I + J, dtype=np.int32)
        self.frows = np.arange(I, dtype=np.int32)
        self.cinf = np.full(J, INF)

    def set_open(self, x):
        self.h.changeRowsBounds(self.I, self.frows, np.full(self.I, -INF), self.cap * np.asarray(x, float))

    def solve(self, lam, want_y=False):
        self.h.changeRowsBounds(self.J, self.crows, lam, self.cinf)
        self.h.run()
        st = self.h.getModelStatus()
        if st != highspy.HighsModelStatus.kOptimal:
            # rebuild basis from scratch once
            self.h.clearSolver()
            self.h.run()
            if self.h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError("TP not optimal: " + self.h.modelStatusToString(self.h.getModelStatus()))
        v = self.h.getInfo().objective_function_value
        if want_y:
            return v, np.array(self.h.getSolution().col_value).reshape(self.I, self.J)
        return v

    def expected(self, inst, x, ks, deadline=None):
        """sum_k p_k Q_k(x) / sum p_k over ks (sample mean if ks is a sample)."""
        self.set_open(x)
        tot = 0.0
        for k in ks:
            if deadline is not None and time.time() > deadline:
                return None
            tot += self.solve(inst.L[k])
        return tot / len(ks)


# ----------------------------------------------------------------------------- output
def repair_y(inst, Y, x):
    """Clip tiny negatives and push any tiny demand deficit onto an open facility."""
    Y = np.where(Y > 1e-12, Y, 0.0)
    for k in range(inst.K):
        dem = inst.L[k]
        served = Y[k].sum(axis=0)
        deficit = dem - served
        bad = np.nonzero(deficit > 0)[0]
        for j in bad:
            # add to the open facility already shipping most to j (or any open one)
            col = Y[k][:, j] * (x > 0.5)
            i = int(np.argmax(col)) if col.max() > 0 else int(np.nonzero(x > 0.5)[0][0])
            Y[k][i, j] += deficit[j] + 1e-12
    return Y


def build_solution(inst, x, Y):
    I, J, K = inst.I, inst.J, inst.K
    xi = [int(round(v)) for v in x]
    ydict = {}
    for k in range(K):
        sk = {}
        Yk = Y[k]
        for i in range(I):
            if not xi[i]:
                continue
            row = Yk[i]
            nz = np.nonzero(row > 0.0)[0]
            if len(nz):
                sk[str(i)] = {str(int(j)): float(row[j]) for j in nz}
        ydict[str(k)] = sk
    # objective exactly as the checker computes it
    fac = inst.raw["facilities"]
    scen = inst.raw["scenarios"]
    transport = inst.raw["transportation_costs"]
    opening = sum(fac[i]["opening_cost"] * float(xi[i]) for i in range(I))
    tr = 0.0
    for k_str, sd in ydict.items():
        p = scen[int(k_str)]["probability"]
        for i_str, rd in sd.items():
            qrow = transport[int(i_str)]
            for j_str, val in rd.items():
                tr += p * qrow[int(j_str)] * float(val)
    obj = opening + tr
    sol = {
        "objective_value": obj,
        "open_facilities": [i for i in range(I) if xi[i]],
        "x": {str(i): xi[i] for i in range(I)},
        "y": ydict,
    }
    return sol, obj


def write_atomic(path, sol):
    d = os.path.dirname(os.path.abspath(path)) or "."
    tmp = os.path.join(d, ".sol_tmp_%d.json" % os.getpid())
    with open(tmp, "w") as f:
        json.dump(sol, f, separators=(",", ":"))
    os.replace(tmp, path)


class Best:
    def __init__(self, inst, out):
        self.inst, self.out = inst, out
        self.obj = float("inf")
        self.x = None

    def full_eval_and_offer(self, tp, x, deadline):
        """Exact evaluation on all scenarios; write if better. Returns objective or None (out of time)."""
        inst = self.inst
        x = np.asarray(x, float)
        tp.set_open(x)
        Y = np.zeros((inst.K, inst.I, inst.J))
        for k in range(inst.K):
            if time.time() > deadline:
                return None
            _, Y[k] = tp.solve(inst.L[k], want_y=True)
        Y = repair_y(inst, Y, x)
        sol, obj = build_solution(inst, x, Y)
        if obj < self.obj - 1e-9:
            write_atomic(self.out, sol)
            self.obj, self.x = obj, x.copy()
            log(f"written obj={obj:.4f} open={int(x.sum())}")
        return obj


# ----------------------------------------------------------------------------- SAA MIP
def saa_mip(inst, ks, time_limit, x_start=None):
    from scipy.sparse import coo_matrix

    I, J = inst.I, inst.J
    S = len(ks)
    nY = I * J * S
    nv = I + nY
    cost = np.concatenate([inst.fc, np.tile(inst.q.ravel(), S) / S])
    base = I + (np.arange(S)[:, None, None] * I * J + np.arange(I)[None, :, None] * J + np.arange(J)[None, None, :])
    rows, cols, vals, rl, ru = [], [], [], [], []
    # demand rows (s,j)
    rr = np.broadcast_to(np.arange(S)[:, None, None] * J + np.arange(J)[None, None, :], (S, I, J))
    rows.append(rr.ravel()); cols.append(base.ravel()); vals.append(np.ones(nY))
    rl.append(inst.L[ks].ravel()); ru.append(np.full(S * J, INF))
    r = S * J
    # capacity rows (s,i)
    rr = r + np.broadcast_to(np.arange(S)[:, None, None] * I + np.arange(I)[None, :, None], (S, I, J))
    rows.append(rr.ravel()); cols.append(base.ravel()); vals.append(np.ones(nY))
    rr2 = r + np.arange(S)[:, None] * I + np.arange(I)[None, :]
    rows.append(rr2.ravel()); cols.append(np.tile(np.arange(I), S)); vals.append(-np.tile(inst.cap, S))
    rl.append(np.full(S * I, -INF)); ru.append(np.zeros(S * I))
    r += S * I
    # 15d
    rows.append(np.full(I, r)); cols.append(np.arange(I)); vals.append(inst.cap)
    rl.append(np.array([inst.maxdem + 1e-6])); ru.append(np.array([INF]))
    r += 1
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, nv)).tocsc()
    del rows, cols, vals
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", SEED % 1000)
    h.setOptionValue("time_limit", float(max(0.5, time_limit)))
    h.setOptionValue("mip_rel_gap", 1e-5)
    lp = highspy.HighsLp()
    lp.num_col_ = nv
    lp.num_row_ = r
    lp.col_cost_ = cost
    lp.col_lower_ = np.zeros(nv)
    lp.col_upper_ = np.concatenate([np.ones(I), np.full(nY, INF)])
    lp.row_lower_ = np.concatenate(rl).astype(float)
    lp.row_upper_ = np.concatenate(ru).astype(float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * I + [highspy.HighsVarType.kContinuous] * nY
    h.passModel(lp)
    del A
    if x_start is not None:
        try:
            sol = highspy.HighsSolution()
            sol.col_value = list(np.concatenate([np.asarray(x_start, float), np.zeros(nY)]))
            sol.value_valid = True
            h.setSolution(sol)
        except Exception:
            pass
    h.run()
    try:
        vals = np.array(h.getSolution().col_value[:I])
        if len(vals) != I or h.getInfo().primal_solution_status < 2:
            return None
    except Exception:
        return None
    return (vals > 0.5).astype(float)


# ----------------------------------------------------------------------------- local search
def local_search(inst, tp, x, ks, deadline, rng):
    """First-improvement drop/add/swap on a scenario sample (common random numbers)."""
    I = inst.I
    x = x.copy()
    est_t = [None]

    def ev(xx):
        t = time.time()
        v = tp.expected(inst, xx, ks, deadline)
        if v is None:
            return None
        est_t[0] = time.time() - t
        return float(inst.fc @ xx) + v

    cur = ev(x)
    if cur is None:
        return x, None
    # neighbour lists by facility distance (cost-profile distance if no locations)
    if inst.pos_f is not None:
        P = inst.pos_f
        Dff = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    else:
        Dff = np.abs(inst.q[:, None, :] - inst.q[None, :, :]).mean(-1)
    nbr = np.argsort(Dff, axis=1)[:, 1:]
    improved = True
    while improved:
        improved = False
        moves = []
        opn = np.nonzero(x > 0.5)[0]
        cls = np.nonzero(x < 0.5)[0]
        for i in opn:
            moves.append(("drop", int(i), -1))
        for i in cls:
            moves.append(("add", int(i), -1))
        nn = 6
        for i in opn:
            c = [int(j) for j in nbr[i] if x[j] < 0.5][:nn]
            for j in c:
                moves.append(("swap", int(i), j))
        order = rng.permutation(len(moves))
        for mi in order:
            kind, a, b = moves[mi]
            if time.time() + (est_t[0] or 0.0) > deadline:
                return x, cur
            y = x.copy()
            if kind == "drop":
                y[a] = 0.0
            elif kind == "add":
                y[a] = 1.0
            else:
                y[a] = 0.0
                y[b] = 1.0
            if not inst.cap_ok(y):
                continue
            v = ev(y)
            if v is None:
                return x, cur
            if v < cur - 1e-7 * abs(cur):
                x, cur = y, v
                improved = True
                log(f"LS {kind} {a} {b} -> {cur:.3f} (sample)")
                break
    return x, cur


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="bodur2017")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    tl = float(args.time_limit)
    deadline = T0 + tl - max(3.0, 0.07 * tl)

    with open(args.instance) as f:
        inst = Inst(json.load(f))
    log(f"I={inst.I} J={inst.J} K={inst.K} maxdem={inst.maxdem:.1f} totcap={inst.cap.sum():.1f}")
    rng = np.random.default_rng(SEED)
    tp = TP(inst)
    best = Best(inst, args.output)

    # time for one exact evaluation (estimated from the fallback)
    t = time.time()
    x_all = np.ones(inst.I)
    best.full_eval_and_offer(tp, x_all, T0 + tl - 1.0)  # fallback: must succeed
    t_full = time.time() - t
    log(f"fallback done, full eval {t_full:.2f}s")
    reserve = t_full * 1.3 + 0.5  # time to evaluate+write a final candidate

    def remaining():
        return deadline - time.time()

    # --- SAA MIP
    x_cur = None
    S = int(np.clip(round(50000 / max(1, inst.I * inst.J)), 3, inst.K))
    saa_time = 0.0
    try:
        ks = np.sort(rng.choice(inst.K, S, replace=False))
        budget = max(0.0, min(0.45 * (remaining() - reserve), remaining() - 2 * reserve - 1.0))
        if budget > 1.0:
            t = time.time()
            x_saa = saa_mip(inst, ks, budget)
            saa_time = time.time() - t
            if x_saa is not None and inst.cap_ok(x_saa):
                x_cur = x_saa
                log(f"SAA S={S} open={int(x_saa.sum())} ({saa_time:.1f}s)")
                best.full_eval_and_offer(tp, x_saa, deadline)
    except Exception as e:  # keep fallback
        log("SAA failed:", repr(e))

    if x_cur is None:
        # greedy: open cheapest per capacity until capacity covers maxdem, else keep all-open
        order = np.argsort(inst.fc / np.maximum(inst.cap, 1e-9))
        x_cur = np.zeros(inst.I)
        for i in order:
            x_cur[i] = 1.0
            if inst.cap_ok(x_cur):
                break
        if not inst.cap_ok(x_cur):
            x_cur = np.ones(inst.I)

    # --- alternate: local search on fresh samples (exact evaluation of each new local optimum);
    #     when LS stalls, a new SAA replicate (different scenarios, warm-started with the incumbent)
    seen = {tuple(int(v) for v in x_cur)}
    stale = 0
    while remaining() > reserve + 1.0:
        try:
            if stale >= 1 and saa_time > 0:
                budget = min(remaining() - reserve - 1.0, max(3.0, saa_time))
                if budget < 2.0:
                    break
                ks = np.sort(rng.choice(inst.K, S, replace=False))
                t = time.time()
                x_saa = saa_mip(inst, ks, budget, x_start=best.x)
                log(f"SAA replicate ({time.time() - t:.1f}s)")
                stale = 0
                if x_saa is not None and inst.cap_ok(x_saa):
                    key = tuple(int(v) for v in x_saa)
                    if key not in seen:
                        seen.add(key)
                        if remaining() > reserve * 0.8:
                            best.full_eval_and_offer(tp, x_saa, deadline)
                    x_cur = x_saa
                continue
            per = t_full / max(1, inst.K)
            R = int(np.clip((0.25 / max(per, 1e-5)), 20, inst.K))
            ks2 = np.sort(rng.choice(inst.K, R, replace=False))
            x_ls, _ = local_search(inst, tp, x_cur, ks2, deadline - reserve, rng)
            key = tuple(int(v) for v in x_ls)
            if key in seen:
                stale += 1
            else:
                seen.add(key)
                if remaining() > reserve * 0.8:
                    best.full_eval_and_offer(tp, x_ls, deadline)
            x_cur = best.x.copy() if best.x is not None else x_ls
        except Exception as e:
            log("improvement phase failed:", repr(e))
            break
    log(f"done best={best.obj:.4f}")


if __name__ == "__main__":
    main()
