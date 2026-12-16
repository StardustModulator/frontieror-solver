#!/usr/bin/env python3
"""ODIMCF (Barnhart, Hane, Vance 2000): unsplittable multicommodity flow with rejection.

1. Reject-all solution written immediately; greedy residual shortest-path routing (several orders).
2. Path-based column generation on the LP relaxation (Dijkstra pricing per origin).
3. Restricted master MIP over generated columns (HiGHS, warm-started), keep best; repair/insert pass.
"""
import time

T0 = time.time()

import argparse
import heapq
import json
import os
import random
import sys


GLOBAL_FRAC = 0.35
DIV_FIRST = True
DIV_PATHS = 6


def log(*a):
    print("[%.2f]" % (time.time() - T0), *a, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="barnhart2000")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    limit = args.time_limit
    deadline = T0 + limit - max(3.0, 0.07 * limit) - 0.5

    with open(args.instance) as f:
        data = json.load(f)
    arcs = data["network"]["arcs"]
    comms = data["commodities"]["commodity_list"]
    A = len(arcs)
    K = len(comms)
    afrom = [a["from_node"] for a in arcs]
    ato = [a["to_node"] for a in arcs]
    acap = [float(a["capacity"]) for a in arcs]
    acost = [float(a.get("cost", 0) or 0) for a in arcs]
    aid = [a["arc_id"] for a in arcs]
    nodes = set(data["network"].get("nodes", []))
    for a in arcs:
        nodes.add(a["from_node"]); nodes.add(a["to_node"])
    out_adj = {v: [] for v in nodes}
    for j in range(A):
        out_adj[afrom[j]].append(j)
    corig = [c["origin"] for c in comms]
    cdest = [c["destination"] for c in comms]
    cq = [float(c["demand"]) for c in comms]
    crej = [float(c["artificial_arc_cost"]) * float(c["demand"]) for c in comms]

    def path_cost(k, p):
        return sum(acost[j] for j in p) * cq[k]

    def objective(sol):
        tot = 0.0
        for k in range(K):
            if sol[k] is None:
                tot += crej[k]
            else:
                tot += path_cost(k, sol[k])
        return tot

    best = {"obj": float("inf"), "sol": None}

    def write(sol):
        obj = objective(sol)
        if obj >= best["obj"] - 1e-9:
            return False
        # verify capacity
        load = [0.0] * A
        for k in range(K):
            if sol[k] is not None:
                for j in sol[k]:
                    load[j] += cq[k]
        for j in range(A):
            if load[j] > acap[j] + 1e-6:
                log("capacity violation, not writing")
                return False
        out = {"objective_value": obj, "commodities": []}
        for k in range(K):
            p = sol[k]
            if p is None:
                out["commodities"].append({"commodity_id": comms[k]["commodity_id"], "rejected": True, "path_arcs": []})
            else:
                out["commodities"].append({
                    "commodity_id": comms[k]["commodity_id"], "rejected": False,
                    "path_arcs": [{"from": afrom[j], "to": ato[j], "arc_id": aid[j]} for j in p]})
        tmp = args.output + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, args.output)
        best["obj"] = obj
        best["sol"] = list(sol)
        log("wrote obj", obj)
        return True

    write([None] * K)

    # routable commodities (origin != destination)
    routable = [k for k in range(K) if corig[k] != cdest[k] and corig[k] in nodes and cdest[k] in nodes]

    def dijkstra(src, w, resid=None, q=0.0, target=None):
        dist = {src: 0.0}
        pred = {}
        pq = [(0.0, src)]
        done = set()
        while pq:
            d, u = heapq.heappop(pq)
            if u in done:
                continue
            done.add(u)
            if u == target:
                break
            for j in out_adj.get(u, ()):
                if resid is not None and resid[j] < q - 1e-9:
                    continue
                v = ato[j]
                nd = d + w[j]
                if nd < dist.get(v, float("inf")) - 1e-12:
                    dist[v] = nd
                    pred[v] = j
                    heapq.heappush(pq, (nd, v))
        return dist, pred

    def extract(pred, src, dst):
        p = []
        v = dst
        seen = 0
        while v != src:
            j = pred[v]
            p.append(j)
            v = afrom[j]
            seen += 1
            if seen > A + 1:
                return None
        p.reverse()
        return p

    base_w = [max(acost[j], 0.0) + 1e-6 for j in range(A)]

    def greedy(order, sol=None, resid=None, w=None):
        if sol is None:
            sol = [None] * K
        if resid is None:
            resid = list(acap)
            for k in range(K):
                if sol[k] is not None:
                    for j in sol[k]:
                        resid[j] -= cq[k]
        if w is None:
            w = base_w
        for k in order:
            if sol[k] is not None:
                continue
            dist, pred = dijkstra(corig[k], w, resid, cq[k], cdest[k])
            if cdest[k] not in pred:
                continue
            p = extract(pred, corig[k], cdest[k])
            if p is None:
                continue
            if path_cost(k, p) < crej[k] - 1e-9:
                sol[k] = p
                for j in p:
                    resid[j] -= cq[k]
        return sol

    # columns: per commodity list of paths (tuples)
    cols = [dict() for _ in range(K)]  # k -> {tuple(path): None}

    def add_sol_cols(sol):
        for k in range(K):
            if sol[k] is not None:
                cols[k][tuple(sol[k])] = None

    # greedy constructions
    try:
        order1 = sorted(routable, key=lambda k: (-crej[k] / cq[k] if cq[k] > 0 else -1e18, cq[k], k))
        s = greedy(order1)
        add_sol_cols(s); write(s)
        order2 = sorted(routable, key=lambda k: (-crej[k], k))
        s = greedy(order2)
        add_sol_cols(s); write(s)
        # shortest-path length based: route short ones first (less capacity usage)
        hop = {}
        for k in routable:
            dist, pred = dijkstra(corig[k], base_w, None, 0, cdest[k])
            if cdest[k] in pred:
                p = extract(pred, corig[k], cdest[k])
                if p:
                    hop[k] = len(p)
                    cols[k][tuple(p)] = None
        order3 = sorted(routable, key=lambda k: (-(crej[k] / (cq[k] * hop.get(k, 1e9))) if cq[k] > 0 else 0, k))
        s = greedy(order3)
        add_sol_cols(s); write(s)
    except Exception as e:
        log("greedy error", e)

    rng = random.Random(12345)
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix

    def build_master():
        colk, colp = [], []
        for k in range(K):
            for p in cols[k]:
                colk.append(k); colp.append(p)
        return colk, colp

    def lp_solve(colk, colp):
        n = len(colk)
        nvar = n + K
        c = np.empty(nvar)
        rows, cidx, vals = [], [], []
        for i in range(n):
            k = colk[i]
            c[i] = path_cost(k, colp[i])
            for j in colp[i]:
                rows.append(j); cidx.append(i); vals.append(cq[k])
        c[n:] = crej
        Aub = csc_matrix((vals, (rows, cidx)), shape=(A, nvar))
        er = list(colk) + list(range(K))
        ec = list(range(n)) + list(range(n, n + K))
        Aeq = csc_matrix((np.ones(len(er)), (er, ec)), shape=(K, nvar))
        res = linprog(c, A_ub=Aub, b_ub=np.array(acap), A_eq=Aeq, b_eq=np.ones(K),
                      bounds=(0, None), method="highs")
        return res

    # ---- column generation ----
    lp_bound = None
    cg_deadline = T0 + (deadline - T0) * 0.45
    it = 0
    w_dual = list(base_w)
    try:
        by_origin = {}
        for k in routable:
            by_origin.setdefault(corig[k], []).append(k)
        while time.time() < cg_deadline:
            it += 1
            colk, colp = build_master()
            res = lp_solve(colk, colp)
            if res.status != 0:
                log("LP status", res.status, res.message)
                break
            lp_bound = res.fun
            pi = res.ineqlin.marginals  # <= 0
            sig = res.eqlin.marginals
            w = [max(acost[j], 0.0) - pi[j] + 1e-9 for j in range(A)]
            w_dual[:] = w
            added = 0
            for o, ks in by_origin.items():
                if time.time() > cg_deadline:
                    break
                dist, pred = dijkstra(o, w)
                for k in ks:
                    d = cdest[k]
                    if d not in pred:
                        continue
                    rc = cq[k] * dist[d] - sig[k]
                    if rc < -1e-6 * max(1.0, crej[k]):
                        p = extract(pred, o, d)
                        if p is not None and tuple(p) not in cols[k]:
                            cols[k][tuple(p)] = None
                            added += 1
            log("CG it", it, "lp", round(lp_bound, 4), "cols", len(colk), "added", added)
            # lagrangian-guided greedy using current duals
            if it % 3 == 1 and time.time() < cg_deadline:
                xv = res.x
                frac = [0.0] * K
                for i in range(len(colk)):
                    frac[colk[i]] += xv[i]
                order = sorted(routable, key=lambda k: (-frac[k], -crej[k] / max(cq[k], 1e-9), k))
                s = greedy(order, w=w)
                add_sol_cols(s); write(s)
            if added == 0:
                break
    except Exception as e:
        log("CG error", repr(e))

    # ---- restricted master MIP ----
    mip_state = {"optimal": False}

    def mip(ks, cap, tlim, warm, verbose=True):
        """Path MIP over pool columns for commodities ks with arc capacities cap.
        Returns dict k -> path(list) or None, or None on failure."""
        colk, colp = [], []
        for k in ks:
            for p in cols[k]:
                if all(cap[j] >= cq[k] - 1e-9 for j in p):
                    colk.append(k); colp.append(p)
        n = len(colk)
        nk = len(ks)
        kpos = {k: t for t, k in enumerate(ks)}
        used = sorted({j for p in colp for j in p})
        apos = {j: r for r, j in enumerate(used)}
        nA = len(used)
        nvar = n + nk
        cost = [path_cost(colk[i], colp[i]) for i in range(n)] + [crej[k] for k in ks]
        start, index, value = [0], [], []
        for i in range(n):
            k = colk[i]
            for j in sorted(set(colp[i])):
                index.append(apos[j]); value.append(cq[k])
            index.append(nA + kpos[k]); value.append(1.0)
            start.append(len(index))
        for t in range(nk):
            index.append(nA + t); value.append(1.0)
            start.append(len(index))
        rlo = [-float("inf")] * nA + [1.0] * nk
        rup = [cap[j] for j in used] + [1.0] * nk
        x0 = [0.0] * nvar
        pos = {(colk[i], colp[i]): i for i in range(n)}
        for k in ks:
            i = pos.get((k, tuple(warm[k]))) if warm[k] is not None else None
            if i is None:
                x0[n + kpos[k]] = 1.0
            else:
                x0[i] = 1.0
        A_ = nA
        try:
            import highspy
            h = highspy.Highs()
            h.setOptionValue("output_flag", False)
            h.setOptionValue("time_limit", max(1.0, tlim))
            h.setOptionValue("threads", 2)
            h.setOptionValue("random_seed", 0)
            h.setOptionValue("mip_rel_gap", 1e-9)
            lp = highspy.HighsLp()
            lp.num_col_ = nvar
            lp.num_row_ = A_ + nk
            lp.col_cost_ = np.array(cost, dtype=float)
            lp.col_lower_ = np.zeros(nvar)
            lp.col_upper_ = np.ones(nvar)
            lp.row_lower_ = np.array(rlo, dtype=float)
            lp.row_upper_ = np.array(rup, dtype=float)
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
            lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
            lp.a_matrix_.value_ = np.array(value, dtype=float)
            lp.integrality_ = [highspy.HighsVarType.kInteger] * nvar
            h.passModel(lp)
            try:
                sol0 = highspy.HighsSolution()
                sol0.col_value = x0
                h.setSolution(sol0)
            except Exception as e:
                log("warm start failed", e)
            h.run()
            xs = list(h.getSolution().col_value)
            inf = h.getInfo()
            mip_state["optimal"] = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
            if verbose:
                log("highs status", h.modelStatusToString(h.getModelStatus()), "obj", inf.objective_function_value,
                    "bound", inf.mip_dual_bound, "nodes", inf.mip_node_count, "cols", n)
        except Exception as e:
            log("highspy failed, scipy milp", repr(e))
            from scipy.optimize import milp, LinearConstraint, Bounds
            M = csc_matrix((value, index, start), shape=(A_ + nk, nvar))
            r = milp(np.array(cost), constraints=LinearConstraint(M, rlo, rup),
                     integrality=np.ones(nvar), bounds=Bounds(0, 1),
                     options={"time_limit": max(1.0, tlim), "disp": False})
            if r.x is None:
                return None
            xs = list(r.x)
        if not xs or len(xs) < nvar:
            return None
        res = {k: None for k in ks}
        for i in range(n):
            if xs[i] > 0.5:
                res[colk[i]] = list(colp[i])
        # sanity: capacity
        ld = {}
        for k, p in res.items():
            if p is not None:
                for j in p:
                    ld[j] = ld.get(j, 0.0) + cq[k]
        for j, v in ld.items():
            if v > cap[j] + 1e-6:
                return None
        return res

    def apply(sol, res):
        s = list(sol)
        for k, p in res.items():
            s[k] = p
        return s

    def global_mip():
        try:
            rem = deadline - time.time() - 0.5
            if rem > 1.0 and GLOBAL_FRAC > 0:
                budget = rem * GLOBAL_FRAC
                log("global MIP budget", round(budget, 1))
                r = mip(list(range(K)), acap, budget, best["sol"])
                if r is not None:
                    write(apply([None] * K, r))
                s2 = greedy(order1, sol=list(best["sol"]))
                add_sol_cols(s2)
                write(s2)
        except Exception as e:
            log("MIP error", repr(e))

    def diversify():
        # penalized shortest paths -> alternative routes per commodity
        try:
            added = 0
            for k in routable:
                if time.time() > deadline - 0.5 - 0.3 * (deadline - time.time()):
                    break
                ww = [base_w[j] + 1.0 for j in range(A)]
                for rep in range(DIV_PATHS):
                    dist, pred = dijkstra(corig[k], ww, None, 0, cdest[k])
                    if cdest[k] not in pred:
                        break
                    p = extract(pred, corig[k], cdest[k])
                    if p is None:
                        break
                    if path_cost(k, p) < crej[k] and tuple(p) not in cols[k]:
                        cols[k][tuple(p)] = None
                        added += 1
                    for j in p:
                        ww[j] += 1.5 + rng.random()
            log("diversified cols added", added)
        except Exception as e:
            log("div error", repr(e))

    if DIV_FIRST:
        diversify(); global_mip()
    else:
        global_mip(); diversify()

    # ---- LNS with sub-MIPs ----
    try:
        cur = list(best["sol"])
        cur_obj = best["obj"]
        load = [0.0] * A
        for k in range(K):
            if cur[k] is not None:
                for j in cur[k]:
                    load[j] += cq[k]
        maxF = max(20, min(120, K // 4))
        users = [[] for _ in range(A)]  # pool columns touching arc: commodity ids
        rnd_iter = 0
        nimp = 0
        full_stall = 0
        while time.time() < deadline - 0.6 and routable:
            rnd_iter += 1
            rejected = [k for k in routable if cur[k] is None and cols[k]]
            S = set()
            seeds = []
            mode = rng.random()
            if rejected and mode < 0.6:
                ns = rng.randint(1, 4)
                tot = sum(crej[k] for k in rejected)
                for _ in range(ns):
                    x = rng.random() * tot
                    for k in rejected:
                        x -= crej[k]
                        if x <= 0:
                            break
                    seeds.append(k)
                for k in seeds:
                    for p in list(cols[k])[:6]:
                        S.update(p)
            else:
                tight = [j for j in range(A) if load[j] > acap[j] - 1.0 - 1e-9 and load[j] > 0]
                if not tight:
                    tight = list(range(A))
                j0 = rng.choice(tight)
                S.add(j0)
                # expand with arcs adjacent
                for j in range(A):
                    if (afrom[j] == ato[j0] or ato[j] == afrom[j0]) and rng.random() < 0.5:
                        S.add(j)
            F = set(seeds)
            cand = []
            for k in routable:
                if k in F:
                    continue
                if cur[k] is not None:
                    if any(j in S for j in cur[k]):
                        cand.append(k)
                elif cols[k] and any(j in S for p in cols[k] for j in p):
                    cand.append(k)
            rng.shuffle(cand)
            for k in cand[:max(0, maxF - len(F))]:
                F.add(k)
            F = sorted(F)
            if not F:
                continue
            cap = list(acap)
            Fs = set(F)
            for k in range(K):
                if k not in Fs and cur[k] is not None:
                    for j in cur[k]:
                        cap[j] -= cq[k]
            # enrich pools for free commodities
            pool_before = sum(len(cols[k]) for k in F)
            for k in F:
                if time.time() > deadline - 0.6:
                    break
                for ww in (base_w, w_dual):
                    dist, pred = dijkstra(corig[k], ww, cap, cq[k], cdest[k])
                    if cdest[k] in pred:
                        p = extract(pred, corig[k], cdest[k])
                        if p is not None and path_cost(k, p) < crej[k]:
                            cols[k][tuple(p)] = None
            tl = min(4.0, deadline - 0.5 - time.time())
            if tl < 0.3:
                break
            pool_grew = sum(len(cols[k]) for k in F) > pool_before
            t1 = time.time()
            mip_state["optimal"] = False
            r = mip(F, cap, tl, cur, verbose=False)
            dt = time.time() - t1
            if r is None:
                continue
            if len(F) == len(routable) and mip_state["optimal"] and not pool_grew:
                full_stall += 1
                if full_stall >= 3:
                    new = apply(cur, r)
                    if objective(new) < best["obj"] - 1e-9:
                        write(new)
                    log("full-pool MIP optimal and pool stable; stopping")
                    break
            else:
                full_stall = 0
            new = apply(cur, r)
            nobj = objective(new)
            if dt > 0.8 * tl:
                maxF = max(15, int(maxF * 0.85))
            elif dt < 0.25 * tl:
                maxF = min(400, int(maxF * 1.1) + 1)
            if nobj <= cur_obj + 1e-9:
                if nobj < cur_obj - 1e-9:
                    nimp += 1
                cur, cur_obj = new, nobj
                load = [0.0] * A
                for k in range(K):
                    if cur[k] is not None:
                        for j in cur[k]:
                            load[j] += cq[k]
                if cur_obj < best["obj"] - 1e-9:
                    write(cur)
        log("LNS iters", rnd_iter, "improvements", nimp, "maxF", maxF)
    except Exception as e:
        log("LNS error", repr(e))
    log("final", best["obj"], "lp bound", lp_bound)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("fatal", repr(e), file=sys.stderr)
    sys.exit(0)
