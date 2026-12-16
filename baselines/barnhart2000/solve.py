"""ODIMCF with rejection (barnhart2000) baseline: greedy + column generation + path-based MIP (HiGHS).

Pipeline
  1. write the trivial solution (reject everything) immediately;
  2. greedy: commodities in decreasing value per unit of capacity used, each routed on a fewest-hop path of the
     residual network (arcs with residual capacity >= demand); then a residual "augment" pass;
  3. column generation on the LP relaxation of the path formulation (min lost value; capacity rows + one convexity
     row per commodity), pricing = Dijkstra per origin with arc weights cost + capacity duals;
     extra columns: k fewest-hop simple paths per commodity;
  4. HiGHS MIP over the generated columns, warm-started with the incumbent, time limited; augment pass on its result;
  5. local search (rip-up & reroute) with the remaining time.
The objective is recomputed exactly like the checker: sum over rejected k of artificial_arc_cost*demand plus, for
routed k, sum of arc cost*demand. Best solution written atomically on each improvement.
"""
import time

T0 = time.time()

import argparse  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from collections import deque  # noqa: E402

import numpy as np  # noqa: E402

EPS = 1e-9


def log(*a):
    print("[%.2f]" % (time.time() - T0), *a, file=sys.stderr, flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="barnhart2000")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=12345)
    return ap.parse_args()


class Inst:
    def __init__(self, data):
        net = data["network"]
        arcs = net["arcs"]
        self.arc_id = [a["arc_id"] for a in arcs]
        self.tail = [a["from_node"] for a in arcs]
        self.head = [a["to_node"] for a in arcs]
        self.cap = [float(a["capacity"]) for a in arcs]
        self.acost = [float(a.get("cost", 0) or 0) for a in arcs]
        self.A = len(arcs)
        nodes = list(net.get("nodes", []))
        for a in arcs:
            nodes.append(a["from_node"])
            nodes.append(a["to_node"])
        comms = data["commodities"]["commodity_list"]
        for c in comms:
            nodes.append(c["origin"])
            nodes.append(c["destination"])
        self.nodes = sorted(set(nodes), key=lambda x: (str(type(x)), x))
        self.out = {v: [] for v in self.nodes}
        for k in range(self.A):
            self.out[self.tail[k]].append(k)
        self.comms = comms
        self.K = len(comms)
        self.cid = [c["commodity_id"] for c in comms]
        self.orig = [c["origin"] for c in comms]
        self.dest = [c["destination"] for c in comms]
        self.q = [float(c["demand"]) for c in comms]
        self.rej = [float(c["artificial_arc_cost"]) * float(c["demand"]) for c in comms]  # rejection cost

    def path_cost(self, k, path):
        return sum(self.acost[a] for a in path) * self.q[k]

    def value(self, k, path):
        """Saving of routing k on path instead of rejecting it."""
        return self.rej[k] - self.path_cost(k, path)


class Sol:
    """paths[k] = list of arc indices or None (rejected). load[a] = used capacity."""

    def __init__(self, inst):
        self.inst = inst
        self.paths = [None] * inst.K
        self.load = [0.0] * inst.A

    def copy(self):
        s = Sol.__new__(Sol)
        s.inst = self.inst
        s.paths = list(self.paths)
        s.load = list(self.load)
        return s

    def route(self, k, path):
        q = self.inst.q[k]
        for a in path:
            self.load[a] += q
        self.paths[k] = path

    def unroute(self, k):
        p = self.paths[k]
        if p is None:
            return
        q = self.inst.q[k]
        for a in p:
            self.load[a] -= q
        self.paths[k] = None

    def objective(self):
        inst = self.inst
        tot = 0.0
        for k in range(inst.K):
            p = self.paths[k]
            if p is None:
                tot += float(inst.comms[k]["artificial_arc_cost"]) * float(inst.comms[k]["demand"])
            else:
                for a in p:
                    tot += inst.acost[a] * float(inst.comms[k]["demand"])
        return tot

    def feasible(self):
        inst = self.inst
        load = [0.0] * inst.A
        for k in range(inst.K):
            p = self.paths[k]
            if p is None:
                continue
            if not p:
                return False
            # path must be a simple o-d path
            cur = inst.orig[k]
            seen = {cur}
            for a in p:
                if inst.tail[a] != cur:
                    return False
                cur = inst.head[a]
                if cur in seen:
                    return False
                seen.add(cur)
                load[a] += inst.q[k]
            if cur != inst.dest[k]:
                return False
        return all(load[a] <= inst.cap[a] + 1e-7 for a in range(inst.A))


def to_json(inst, sol):
    out = []
    for k in range(inst.K):
        p = sol.paths[k]
        if p is None:
            out.append({"commodity_id": inst.cid[k], "rejected": True, "path_arcs": []})
        else:
            out.append({"commodity_id": inst.cid[k], "rejected": False,
                        "path_arcs": [{"from": inst.tail[a], "to": inst.head[a], "arc_id": inst.arc_id[a]}
                                      for a in p]})
    return {"objective_value": float(sol.objective()), "commodities": out}


class Writer:
    def __init__(self, path, inst):
        self.path = path
        self.inst = inst
        self.best = None
        self.best_obj = float("inf")

    def offer(self, sol):
        obj = sol.objective()
        if obj < self.best_obj - 1e-9:
            if not sol.feasible():
                log("WARNING: infeasible solution offered, ignored")
                return False
            self.best = sol.copy()
            self.best_obj = obj
            self.write()
            return True
        return False

    def write(self):
        data = to_json(self.inst, self.best)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------- shortest paths
def bfs_path(inst, src, dst, ok_arc):
    """Fewest-hop path using arcs a with ok_arc(a) True. Returns list of arc indices or None."""
    if src == dst:
        return None
    prev = {src: None}
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for a in inst.out.get(u, ()):
            if not ok_arc(a):
                continue
            v = inst.head[a]
            if v in prev:
                continue
            prev[v] = a
            if v == dst:
                path = []
                while v != src:
                    a2 = prev[v]
                    path.append(a2)
                    v = inst.tail[a2]
                return path[::-1]
            dq.append(v)
    return None


def dijkstra(inst, src, w, ok_arc=None):
    dist = {src: 0.0}
    prev = {src: None}
    pq = [(0.0, 0, src)]
    cnt = 1
    done = set()
    while pq:
        d, _, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        for a in inst.out.get(u, ()):
            if ok_arc is not None and not ok_arc(a):
                continue
            v = inst.head[a]
            nd = d + w[a]
            if v not in dist or nd < dist[v] - 1e-12:
                dist[v] = nd
                prev[v] = a
                heapq.heappush(pq, (nd, cnt, v))
                cnt += 1
    return dist, prev


def extract(inst, prev, src, dst):
    if dst not in prev or dst == src:
        return None
    path = []
    v = dst
    guard = 0
    while v != src:
        a = prev[v]
        path.append(a)
        v = inst.tail[a]
        guard += 1
        if guard > len(prev) + 1:
            return None
    return path[::-1]


def k_shortest_hops(inst, src, dst, kmax, max_extra_hops=3):
    """Up to kmax simple paths in nondecreasing hop count (Yen-like via DFS bounded by hop length)."""
    base = bfs_path(inst, src, dst, lambda a: True)
    if base is None:
        return []
    limit = len(base) + max_extra_hops
    res = []
    # iterative deepening DFS by length
    for L in range(len(base), limit + 1):
        stack = [(src, [], {src})]
        while stack:
            u, path, seen = stack.pop()
            if len(path) == L:
                if u == dst:
                    res.append(path)
                    if len(res) >= kmax:
                        return res
                continue
            if u == dst:
                continue
            for a in inst.out.get(u, ()):
                v = inst.head[a]
                if v in seen:
                    continue
                stack.append((v, path + [a], seen | {v}))
            if len(stack) > 20000:
                break
    return res


# ---------------------------------------------------------------------- heuristics
def augment(inst, sol, order=None):
    """Route rejected commodities on residual fewest-hop paths (if profitable)."""
    K = inst.K
    if order is None:
        order = sorted(range(K), key=lambda k: -inst.rej[k] / max(inst.q[k], 1e-9))
    changed = False
    for k in order:
        if sol.paths[k] is not None:
            continue
        q = inst.q[k]
        load, cap = sol.load, inst.cap
        p = bfs_path(inst, inst.orig[k], inst.dest[k], lambda a: load[a] + q <= cap[a] + 1e-9)
        if p is not None and inst.value(k, p) > 1e-9:
            sol.route(k, p)
            changed = True
    return changed


def greedy(inst, hops):
    sol = Sol(inst)
    order = sorted(range(inst.K), key=lambda k: -inst.rej[k] / (max(inst.q[k], 1e-9) * max(hops[k], 1)))
    augment(inst, sol, order)
    return sol


def local_search(inst, sol, rng, deadline, writer):
    """Rip-up & reroute: remove a few routed commodities sharing arcs with a rejected one, re-insert greedily."""
    K = inst.K
    best = sol.copy()
    best_obj = best.objective()
    cur = sol.copy()
    cur_obj = best_obj
    arc_users = None
    it = 0
    while time.time() < deadline:
        it += 1
        rejected = [k for k in range(K) if cur.paths[k] is None and inst.rej[k] > 0]
        if not rejected:
            break
        k0 = rng.choice(rejected)
        # candidate path for k0 ignoring capacity (fewest hops), random among few
        p0 = bfs_path(inst, inst.orig[k0], inst.dest[k0], lambda a: True)
        if p0 is None or inst.value(k0, p0) <= 0:
            continue
        trial = cur.copy()
        # remove commodities on the overloaded arcs of p0
        arc_users = {}
        for k in range(K):
            p = trial.paths[k]
            if p is not None:
                for a in p:
                    arc_users.setdefault(a, []).append(k)
        q0 = inst.q[k0]
        removed = []
        for a in p0:
            if trial.load[a] + q0 <= inst.cap[a] + 1e-9:
                continue
            users = [k for k in arc_users.get(a, []) if trial.paths[k] is not None]
            rng.shuffle(users)
            users.sort(key=lambda k: inst.rej[k] / max(inst.q[k], 1e-9))
            for k in users:
                if trial.load[a] + q0 <= inst.cap[a] + 1e-9:
                    break
                trial.unroute(k)
                removed.append(k)
        ok = all(trial.load[a] + q0 <= inst.cap[a] + 1e-9 for a in p0)
        if not ok:
            continue
        trial.route(k0, p0)
        # reinsert removed and other rejected commodities
        order = removed + [k for k in rejected if k != k0]
        order.sort(key=lambda k: -inst.rej[k] / max(inst.q[k], 1e-9) * (0.7 + 0.6 * rng.random()))
        augment(inst, trial, order)
        obj = trial.objective()
        if obj <= cur_obj + 1e-9 or rng.random() < 0.02:
            cur, cur_obj = trial, obj
        if obj < best_obj - 1e-9:
            best, best_obj = trial.copy(), obj
            writer.offer(best)
        if it % 200 == 0:
            cur, cur_obj = best.copy(), best_obj
    return best


# ---------------------------------------------------------------------- column generation + MIP
class PathModel:
    def __init__(self, inst):
        import highspy
        self.hp = highspy
        self.inst = inst
        h = highspy.Highs()
        h.silent()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 0)
        self.h = h
        inf = highspy.kHighsInf
        self.inf = inf
        K, A = inst.K, inst.A
        # rows 0..K-1: convexity sum_p z_kp <= 1 ; rows K..K+A-1: capacity
        lo = np.full(K + A, -inf)
        hi = np.concatenate([np.ones(K), np.array(inst.cap, dtype=np.float64)])
        h.addRows(K + A, lo, hi, 0, np.array([], dtype=np.int32), np.array([], dtype=np.int32),
                  np.array([], dtype=np.float64))
        self.cols = []  # (k, path tuple)
        self.colset = set()

    def add_col(self, k, path):
        key = (k, tuple(path))
        if key in self.colset:
            return False
        inst = self.inst
        val = inst.value(k, path)
        if val <= 1e-9:
            return False
        self.colset.add(key)
        idx = [k] + [inst.K + a for a in path]
        vals = [1.0] + [inst.q[k]] * len(path)
        self.h.addCol(-val, 0.0, 1.0, len(idx), np.array(idx, dtype=np.int32), np.array(vals, dtype=np.float64))
        self.cols.append(key)
        return True

    def solve_lp(self, tlim):
        h = self.h
        h.setOptionValue("time_limit", max(0.1, float(tlim)))
        h.run()
        sol = h.getSolution()
        rd = np.array(sol.row_dual)
        K = self.inst.K
        sigma = np.maximum(-rd[:K], 0.0)
        pi = np.maximum(-rd[K:], 0.0)
        return h.getInfo().objective_function_value, sigma, pi

    def price(self, sigma, pi, max_per_comm=1):
        inst = self.inst
        w = [inst.acost[a] + pi[a] + 1e-7 for a in range(inst.A)]
        by_origin = {}
        for k in range(inst.K):
            by_origin.setdefault(inst.orig[k], []).append(k)
        added = 0
        for o, ks in by_origin.items():
            dist, prev = dijkstra(inst, o, w)
            for k in ks:
                d = inst.dest[k]
                if d not in dist:
                    continue
                # reduced profit = rej - q*(cost + pi) - sigma
                rp = inst.rej[k] - inst.q[k] * (dist[d] - 1e-7 * 0) - sigma[k]
                if rp > 1e-6:
                    p = extract(inst, prev, o, d)
                    if p is not None and self.add_col(k, p):
                        added += 1
        return added

    def solve_mip(self, tlim, incumbent=None):
        h = self.h
        n = len(self.cols)
        h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.ones(n, dtype=np.uint8))
        h.setOptionValue("time_limit", max(0.1, float(tlim)))
        h.setOptionValue("mip_rel_gap", 0.0)
        if all(float(r).is_integer() for r in self.inst.rej) and all(c == 0 for c in self.inst.acost):
            h.setOptionValue("mip_abs_gap", 0.999)
        if incumbent is not None:
            col = np.zeros(n)
            index = {key: j for j, key in enumerate(self.cols)}
            okk = True
            for k, p in enumerate(incumbent.paths):
                if p is None:
                    continue
                j = index.get((k, tuple(p)))
                if j is None:
                    okk = False
                    break
                col[j] = 1.0
            if okk:
                try:
                    h.setSolution(n, np.arange(n, dtype=np.int32), col)
                except Exception:
                    pass
        h.run()
        info = h.getInfo()
        st = h.getModelStatus()
        if info.primal_solution_status != 2:
            return None, False
        x = np.array(h.getSolution().col_value)
        sol = Sol(self.inst)
        for j in np.flatnonzero(x > 0.5):
            k, p = self.cols[j]
            if sol.paths[k] is None:
                sol.route(k, list(p))
        return sol, st == self.hp.HighsModelStatus.kOptimal


def main():
    args = parse_args()
    tl = float(args.time_limit)
    deadline = T0 + tl - max(3.0, 0.07 * tl)
    with open(args.instance) as f:
        data = json.load(f)
    inst = Inst(data)
    writer = Writer(args.output, inst)
    triv = Sol(inst)
    writer.best_obj = float("inf")
    writer.offer(triv)
    rng = random.Random(args.seed)

    # ---------------- greedy
    best = triv
    try:
        hops = []
        for k in range(inst.K):
            p = bfs_path(inst, inst.orig[k], inst.dest[k], lambda a: True)
            hops.append(len(p) if p else 10 ** 6)
        g = greedy(inst, hops)
        writer.offer(g)
        best = writer.best.copy()
        log("greedy", writer.best_obj)
    except Exception:
        import traceback
        traceback.print_exc()

    # ---------------- column generation + MIP
    proven = False
    try:
        pm = PathModel(inst)
        for k in range(inst.K):
            if best.paths[k] is not None:
                pm.add_col(k, best.paths[k])
        kpaths = 4
        for k in range(inst.K):
            if time.time() > T0 + 0.25 * (deadline - T0):
                break
            for p in k_shortest_hops(inst, inst.orig[k], inst.dest[k], kpaths, max_extra_hops=2):
                pm.add_col(k, p)
        log("initial cols", len(pm.cols))
        cg_end = T0 + 0.45 * (deadline - T0)
        rounds = 0
        converged = False
        while time.time() < cg_end:
            obj, sigma, pi = pm.solve_lp(cg_end - time.time())
            rounds += 1
            added = pm.price(sigma, pi)
            if added == 0:
                converged = True
                break
        lpobj = pm.h.getInfo().objective_function_value
        lb = sum(inst.rej) + lpobj
        log("cg rounds", rounds, "cols", len(pm.cols), "LP bound", lb)
        if converged and lb > writer.best_obj - 1e-6:
            proven = True
        if not proven:
            sol, opt = pm.solve_mip(deadline - time.time() - 0.5, incumbent=writer.best)
            if sol is not None:
                log("mip", sol.objective(), "opt(cols)", opt)
                writer.offer(sol)
                s2 = sol.copy()
                if augment(inst, s2):
                    writer.offer(s2)
            mb = pm.h.getInfo().mip_dual_bound
            log("mip bound", sum(inst.rej) + mb)
    except Exception:
        import traceback
        traceback.print_exc()

    # ---------------- local search with the remaining time
    if not proven and time.time() < deadline - 0.5:
        try:
            local_search(inst, writer.best.copy(), rng, deadline, writer)
        except Exception:
            import traceback
            traceback.print_exc()
    log("final", writer.best_obj)


if __name__ == "__main__":
    main()
