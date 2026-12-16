#!/usr/bin/env python3
"""DARP (Cordeau 2006) solver: exact route-schedule feasibility (least fixpoint of
difference constraints) + adaptive LNS (Shaw/random/worst removal, greedy/regret
insertion) with simulated annealing; two worker processes with different seeds."""
import time
T0 = time.time()
import argparse
import json
import math
import os
import random
import sys

EPS = 1e-7


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="cordeau2006")
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    return ap.parse_args()


class Inst:
    def __init__(self, data):
        self.n = n = int(data["num_users"])
        self.K = int(data["num_vehicles"])
        self.Q = data["vehicle_capacity"]
        self.L = data["maximum_ride_time"]
        self.T = data["maximum_route_duration"]
        self.N = N = 2 * n + 2
        nodes = {nd["node_id"]: nd for nd in data["nodes"]}
        self.x = [float(nodes[i]["x"]) for i in range(N)]
        self.y = [float(nodes[i]["y"]) for i in range(N)]
        self.e = [float(nodes[i]["earliest_time"]) for i in range(N)]
        self.l = [float(nodes[i]["latest_time"]) for i in range(N)]
        self.d = [float(nodes[i]["service_duration"]) for i in range(N)]
        self.q = [int(nodes[i]["load"]) for i in range(N)]
        x, y = self.x, self.y
        self.c = [[(math.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) if i != j else 0.0)
                   for j in range(N)] for i in range(N)]
        self.end = N - 1


class Solver:
    def __init__(self, inst, seed, deadline, tf=0.3):
        self.tf = tf
        self.I = inst
        self.rng = random.Random(seed)
        self.deadline = deadline
        n = inst.n
        self.n = n
        # relatedness for Shaw removal
        c, e = inst.c, inst.e
        self.rel = [[0.0] * (n + 1) for _ in range(n + 1)]
        for a in range(1, n + 1):
            for b in range(1, n + 1):
                if a != b:
                    self.rel[a][b] = (c[a][b] + c[n + a][n + b]
                                      + 0.5 * (abs(e[a] - e[b]) + abs(e[n + a] - e[n + b])))

    # ---------- exact schedule ----------
    def schedule(self, r):
        """r: list of request nodes. Returns B list for [0]+r+[end] or None."""
        I = self.I
        e, l, d, c, n = I.e, I.l, I.d, I.c, I.n
        seq = [0] + r + [I.end]
        m = len(seq)
        B = [0.0] * m
        B[0] = e[0]
        prev = 0
        for k in range(1, m):
            v = seq[k]
            t = B[k - 1] + d[prev] + c[prev][v]
            if t < e[v]:
                t = e[v]
            if t > l[v] + EPS:
                return None
            B[k] = t
            prev = v
        # ride time constraints
        pos = {}
        for k in range(1, m - 1):
            pos[seq[k]] = k
        pairs = []
        for k in range(1, m - 1):
            v = seq[k]
            if v > n:
                pairs.append((pos[v - n], k, d[v - n]))
        L = I.L
        T = I.T
        it = 0
        maxit = 4 * m + 10
        while True:
            changed_from = m
            for pk, dk, dp in pairs:
                need = B[dk] - dp - L
                if B[pk] < need - 1e-9:
                    B[pk] = need
                    if need > l[seq[pk]] + EPS:
                        return None
                    if pk + 1 < changed_from:
                        changed_from = pk + 1
                    # propagate immediately forward
                    kk = pk + 1
                    while kk < m:
                        u = seq[kk - 1]
                        t = B[kk - 1] + d[u] + c[u][seq[kk]]
                        if t > B[kk] + 1e-12:
                            if t > l[seq[kk]] + EPS:
                                return None
                            B[kk] = t
                            kk += 1
                        else:
                            break
            need = B[m - 1] - T
            if B[0] < need - 1e-9:
                B[0] = need
                if need > l[0] + EPS:
                    return None
                changed_from = 1
                kk = 1
                while kk < m:
                    u = seq[kk - 1]
                    t = B[kk - 1] + d[u] + c[u][seq[kk]]
                    if t > B[kk] + 1e-12:
                        if t > l[seq[kk]] + EPS:
                            return None
                        B[kk] = t
                        kk += 1
                    else:
                        break
            if changed_from == m:
                break
            it += 1
            if it > maxit:
                return None
        # final verification
        for pk, dk, dp in pairs:
            if B[dk] - B[pk] - dp > L + 1e-6:
                return None
        if B[m - 1] - B[0] > T + 1e-6:
            return None
        return B

    def route_cost(self, r):
        c = self.I.c
        if not r:
            return 0.0
        s = c[0][r[0]] + c[r[-1]][self.I.end]
        for a, b in zip(r, r[1:]):
            s += c[a][b]
        return s

    # ---------- insertion ----------
    def best_insert(self, r, u, info):
        """Best feasible insertion of request u into route r. info = (B_forward, loads)."""
        I = self.I
        n, c, d, e, l, Q, L = I.n, I.c, I.d, I.e, I.l, I.Q, I.L
        p, dr = u, n + u
        qp = I.q[p]
        seq = [0] + r + [I.end]
        m = len(seq)
        A, load = info
        cand = []
        lp = l[p]
        dp = d[p]
        cpd = c[p][dr]
        for i in range(m - 1):
            a = seq[i]
            if A[i] > lp:
                break
            if load[i] + qp > Q:
                continue
            arr = A[i] + d[a] + c[a][p]
            if arr > lp + EPS:
                continue
            b = seq[i + 1]
            base = c[a][p] - c[a][b]
            # j == i : p, dr consecutive
            if dp + cpd <= L + EPS:
                cand.append((base + cpd + c[dr][b], i, i))
            # j > i
            ins_p = base + c[p][b]
            ride = c[p][b]
            for j in range(i + 1, m - 1):
                x = seq[j]
                if load[j] + qp > Q:
                    break
                ride += d[x]
                if ride + c[x][dr] > L + EPS:
                    break
                y = seq[j + 1]
                if A[j] > l[dr]:
                    break
                cand.append((ins_p + c[x][dr] + c[dr][y] - c[x][y], i, j))
                ride += c[x][y]
        if not cand:
            return None
        cand.sort()
        tries = 0
        for delta, i, j in cand:
            nr = r[:i] + [p] + r[i:j] + [dr] + r[j:]
            if self.schedule(nr) is not None:
                return (delta, nr)
            tries += 1
            if tries > 60:
                break
        return None

    def route_info(self, r):
        I = self.I
        seq = [0] + r + [I.end]
        e, d, c, q = I.e, I.d, I.c, I.q
        A = [e[0]] * len(seq)
        load = [0] * len(seq)
        for k in range(1, len(seq)):
            u, v = seq[k - 1], seq[k]
            t = A[k - 1] + d[u] + c[u][v]
            A[k] = t if t > e[v] else e[v]
            load[k] = load[k - 1] + q[v]
        return (A, load)

    def insert_all(self, routes, unassigned, mode, noise):
        """mode: 0 greedy (random order), k>=2 regret-k."""
        rng = self.rng
        K = len(routes)
        infos = [self.route_info(r) for r in routes]
        cache = {}
        unassigned = list(unassigned)
        failed = []
        if mode == 0:
            rng.shuffle(unassigned)
            # sort mostly by earliest time with randomness
            if rng.random() < 0.5:
                unassigned.sort(key=lambda u: self.I.e[u] + rng.random() * 30)
            for u in unassigned:
                best = None
                for k in range(K):
                    res = self.best_insert(routes[k], u, infos[k])
                    if res is not None:
                        val = res[0] * (1 + noise * (rng.random() - 0.5)) if noise else res[0]
                        if best is None or val < best[0]:
                            best = (val, k, res[1])
                if best is None:
                    failed.append(u)
                else:
                    k = best[1]
                    routes[k] = best[2]
                    infos[k] = self.route_info(routes[k])
            return failed
        # regret
        ver = [0] * K
        pending = set(unassigned)
        while pending:
            if time.time() > self.deadline:
                failed.extend(pending)
                return failed
            bestu = None
            for u in pending:
                vals = []
                for k in range(K):
                    key = (u, k)
                    ent = cache.get(key)
                    if ent is None or ent[0] != ver[k]:
                        res = self.best_insert(routes[k], u, infos[k])
                        ent = (ver[k], res)
                        cache[key] = ent
                    res = ent[1]
                    if res is not None:
                        v = res[0]
                        if noise:
                            v *= 1 + noise * (rng.random() - 0.5)
                        vals.append((v, k))
                if not vals:
                    score = (1e18, 0)
                    continue
                vals.sort()
                reg = 0.0
                for t in range(1, mode):
                    reg += (vals[t][0] if t < len(vals) else 1e6) - vals[0][0]
                score = (reg - 0.0 * vals[0][0], -vals[0][0])
                # fewer options -> higher priority
                if len(vals) == 1:
                    score = (1e9 - vals[0][0], 0)
                if bestu is None or score > bestu[0]:
                    bestu = (score, u, vals[0][1])
            if bestu is None:
                failed.extend(pending)
                return failed
            _, u, k = bestu
            res = cache[(u, k)][1]
            routes[k] = res[1]
            infos[k] = self.route_info(routes[k])
            ver[k] += 1
            pending.discard(u)
        return failed

    # ---------- removal ----------
    def remove(self, routes, qn, op):
        rng = self.rng
        n = self.n
        where = {}
        for k, r in enumerate(routes):
            for v in r:
                if v <= n:
                    where[v] = k
        served = list(where.keys())
        if not served:
            return []
        qn = min(qn, len(served))
        if op == 0:  # random
            rem = rng.sample(served, qn)
        elif op == 1:  # shaw
            seed = rng.choice(served)
            rem = [seed]
            rest = [u for u in served if u != seed]
            while len(rem) < qn:
                ref = rng.choice(rem)
                rest.sort(key=lambda u: self.rel[ref][u])
                idx = int(len(rest) * (rng.random() ** 4))
                rem.append(rest.pop(idx))
        elif op == 2:  # worst removal
            c = self.I.c
            sav = []
            for k, r in enumerate(routes):
                seq = [0] + r + [self.I.end]
                posd = {v: i for i, v in enumerate(seq)}
                for v in r:
                    if v <= n:
                        i, j = posd[v], posd[v + n]
                        if j == i + 1:
                            s = c[seq[i - 1]][v] + c[v][v + n] + c[v + n][seq[j + 1]] - c[seq[i - 1]][seq[j + 1]]
                        else:
                            s = (c[seq[i - 1]][v] + c[v][seq[i + 1]] - c[seq[i - 1]][seq[i + 1]]
                                 + c[seq[j - 1]][v + n] + c[v + n][seq[j + 1]] - c[seq[j - 1]][seq[j + 1]])
                        sav.append((s, v))
            sav.sort(reverse=True)
            rem = []
            while len(rem) < qn and sav:
                idx = int(len(sav) * (rng.random() ** 3))
                rem.append(sav.pop(idx)[1])
        else:  # route-based: remove a chunk of a route (time-contiguous)
            k = rng.choice([k for k in range(len(routes)) if routes[k]])
            reqs = [v for v in routes[k] if v <= n]
            if len(reqs) > qn:
                st = rng.randrange(len(reqs) - qn + 1)
                rem = reqs[st:st + qn]
            else:
                rem = reqs
        rs = set(rem)
        for k in range(len(routes)):
            routes[k] = [v for v in routes[k] if (v if v <= n else v - n) not in rs]
        return rem

    def total(self, routes):
        return sum(self.route_cost(r) for r in routes)

    # ---------- intra-route local search: relocate each request ----------
    def polish(self, routes):
        n = self.n
        improved = True
        while improved and time.time() < self.deadline:
            improved = False
            reqs = [v for r in routes for v in r if v <= n]
            self.rng.shuffle(reqs)
            for u in reqs:
                if time.time() > self.deadline:
                    break
                k0 = next(k for k, r in enumerate(routes) if u in r)
                old = routes[k0]
                cold = self.route_cost(old)
                nr = [v for v in old if v != u and v != u + n]
                gain_rm = cold - self.route_cost(nr)
                best = None
                for k in range(len(routes)):
                    base = nr if k == k0 else routes[k]
                    res = self.best_insert(base, u, self.route_info(base))
                    if res is not None and res[0] < gain_rm - 1e-6:
                        if best is None or res[0] < best[0]:
                            best = (res[0], k, res[1])
                if best is not None:
                    _, k, r2 = best
                    routes[k0] = nr
                    routes[k] = r2
                    improved = True
        return routes

    def run(self, report):
        I = self.I
        n, K = I.n, I.K
        rng = self.rng
        # ---- construction ----
        best_routes = None
        best_cost = float("inf")
        routes = [[] for _ in range(K)]
        un = self.insert_all(routes, list(range(1, n + 1)), 2, 0.0)
        attempts = 0
        while un and time.time() < self.deadline:
            attempts += 1
            # LNS on infeasible with penalty: remove and reinsert
            r2 = [list(r) for r in routes]
            rem = self.remove(r2, max(2, rng.randint(2, max(3, n // 3))), rng.randrange(4))
            un2 = self.insert_all(r2, rem + un, rng.choice([0, 2, 3]), 0.2)
            if len(un2) <= len(un):
                routes, un = r2, un2
            if attempts % 50 == 0 and un:
                # restart with random greedy
                r3 = [[] for _ in range(K)]
                u3 = self.insert_all(r3, list(range(1, n + 1)), 0, 0.3)
                if len(u3) < len(un):
                    routes, un = r3, u3
        if un:
            return None
        cur = [list(r) for r in routes]
        cur_cost = self.total(cur)
        best_routes, best_cost = [list(r) for r in cur], cur_cost
        report(best_routes, best_cost)
        # ---- LNS ----
        t_start = time.time()
        span = max(1e-3, self.deadline - t_start)
        T_init = float(os.environ.get('DARP_TF', str(self.tf))) * cur_cost / max(1, n)
        ops_rem = 4
        ops_ins = [0, 2, 3]
        w_rem = [1.0] * ops_rem
        w_ins = [1.0] * len(ops_ins)
        sc_rem = [0.0] * ops_rem
        cn_rem = [0] * ops_rem
        sc_ins = [0.0] * len(ops_ins)
        cn_ins = [0] * len(ops_ins)
        it = 0
        last_imp = 0
        qmax = max(4, int(float(os.environ.get('DARP_QF', '0.4')) * n))
        while True:
            now = time.time()
            if now > self.deadline:
                break
            it += 1
            frac = (now - t_start) / span
            Temp = T_init * (1 - frac) ** 2 + 1e-9
            r2 = [list(r) for r in cur]
            qn = rng.randint(2, qmax)
            ro = rng.choices(range(ops_rem), weights=w_rem)[0]
            io = rng.choices(range(len(ops_ins)), weights=w_ins)[0]
            rem = self.remove(r2, qn, ro)
            noise = 0.1 if rng.random() < 0.3 else 0.0
            un2 = self.insert_all(r2, rem, ops_ins[io], noise)
            score = 0.0
            if not un2:
                c2 = self.total(r2)
                if c2 < best_cost - 1e-7:
                    try:
                        r2 = self.polish(r2)
                    except Exception:
                        pass
                    c2 = self.total(r2)
                    best_routes, best_cost = [list(r) for r in r2], c2
                    report(best_routes, best_cost)
                    cur, cur_cost = r2, c2
                    score = 5.0
                    last_imp = it
                elif c2 < cur_cost - 1e-7:
                    cur, cur_cost = r2, c2
                    score = 2.0
                elif c2 > cur_cost + 1e-7 and rng.random() < math.exp(-(c2 - cur_cost) / Temp):
                    cur, cur_cost = r2, c2
                    score = 0.5
            sc_rem[ro] += score
            cn_rem[ro] += 1
            sc_ins[io] += score
            cn_ins[io] += 1
            if it % 50 == 0:
                for o in range(ops_rem):
                    if cn_rem[o]:
                        w_rem[o] = max(0.1, 0.7 * w_rem[o] + 0.3 * sc_rem[o] / cn_rem[o])
                    sc_rem[o] = 0.0
                    cn_rem[o] = 0
                for o in range(len(ops_ins)):
                    if cn_ins[o]:
                        w_ins[o] = max(0.1, 0.7 * w_ins[o] + 0.3 * sc_ins[o] / cn_ins[o])
                    sc_ins[o] = 0.0
                    cn_ins[o] = 0
            if it - last_imp > int(os.environ.get('DARP_RS', '1500')):
                cur, cur_cost = [list(r) for r in best_routes], best_cost
                last_imp = it
        return best_routes, best_cost, it


def build_solution(I, solver, routes):
    n = I.n
    out_routes = {}
    st = {}
    rides = {}
    obj = 0.0
    for k in range(I.K):
        r = routes[k] if k < len(routes) else []
        B = solver.schedule(r)
        if B is None:
            raise RuntimeError("infeasible route in output")
        seq = [0] + list(r) + [I.end]
        out_routes[str(k)] = seq
        st[f"depot_start_{k}"] = B[0]
        st[f"depot_end_{k}"] = B[-1]
        for idx in range(1, len(seq) - 1):
            st[str(seq[idx])] = B[idx]
        for idx in range(len(seq) - 1):
            a, b = seq[idx], seq[idx + 1]
            if a != b:
                obj += math.sqrt((I.x[a] - I.x[b]) ** 2 + (I.y[a] - I.y[b]) ** 2)
    for u in range(1, n + 1):
        rides[str(u)] = st[str(n + u)] - (st[str(u)] + I.d[u])
    return {"objective_value": obj, "routes": out_routes, "service_times": st, "ride_times": rides}


def write_atomic(path, sol):
    d = os.path.dirname(os.path.abspath(path)) or "."
    tmp = os.path.join(d, ".tmp_sol_%d.json" % os.getpid())
    with open(tmp, "w") as f:
        json.dump(sol, f)
    os.replace(tmp, path)


def worker(inst_data, seed, deadline, conn, tf=0.3):
    try:
        I = Inst(inst_data)
        S = Solver(I, seed, deadline, tf)

        def report(routes, cost):
            try:
                conn.send((cost, [list(r) for r in routes]))
            except Exception:
                pass
        S.run(report)
    except Exception:
        pass
    try:
        conn.send(None)
        conn.close()
    except Exception:
        pass


def trivial_routes(I, S):
    """Fallback: one request per vehicle chunks if possible (greedy)."""
    routes = [[] for _ in range(I.K)]
    un = S.insert_all(routes, list(range(1, I.n + 1)), 0, 0.0)
    return routes, un


def main():
    args = parse_args()
    limit = args.time_limit
    deadline = T0 + limit - max(3.0, 0.07 * limit)
    with open(args.instance) as f:
        data = json.load(f)
    I = Inst(data)
    S = Solver(I, args.seed, deadline)
    best = [float("inf"), None, time.time()]
    stall = max(20.0, 0.4 * limit) if I.n <= 20 else 1e18

    def accept(cost, routes):
        if cost < best[0] - 1e-9:
            try:
                sol = build_solution(I, S, routes)
            except Exception:
                return
            best[0] = cost
            best[1] = routes
            best[2] = time.time()
            write_atomic(args.output, sol)

    # quick construction in main process
    try:
        S.deadline = min(deadline, time.time() + 2.0)
        routes, un = trivial_routes(I, S)
        if not un:
            accept(S.total(routes), routes)
    except Exception:
        pass

    workers = max(1, args.workers)
    w_deadline = deadline - 0.6
    if workers >= 2:
        try:
            import multiprocessing as mp
            ctx = mp.get_context("fork")
            procs = []
            conns = []
            for w in range(workers):
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=worker, args=(data, args.seed + 1000 * w, w_deadline, b, [0.2, 0.5][w % 2]), daemon=True)
                p.start()
                b.close()
                procs.append(p)
                conns.append(a)
            from multiprocessing.connection import wait
            active = list(conns)
            while active and time.time() < deadline:
                if best[1] is not None and time.time() - best[2] > stall:
                    break
                ready = wait(active, timeout=max(0.01, min(0.5, deadline - time.time())))
                for cn in ready:
                    try:
                        msg = cn.recv()
                    except Exception:
                        active.remove(cn)
                        continue
                    if msg is None:
                        active.remove(cn)
                        continue
                    accept(msg[0], msg[1])
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=0.2)
        except Exception:
            pass
    else:
        S.deadline = w_deadline
        try:
            S.run(lambda r, c: accept(c, r))
        except Exception:
            pass
    if best[1] is None and time.time() < deadline - 1.0:
        S.deadline = deadline - 0.3
        try:
            S.run(lambda r, c: accept(c, r))
        except Exception:
            pass
    if best[1] is None:
        # last resort: write whatever (possibly infeasible) to avoid missing file
        try:
            S.deadline = T0 + limit - 1.5
            routes = [[] for _ in range(I.K)]
            un = S.insert_all(routes, list(range(1, I.n + 1)), 2, 0.0)
            for i, u in enumerate(un):
                routes[i % I.K] += [u, u + I.n]
            sol = {"objective_value": S.total(routes), "routes": {str(k): [0] + routes[k] + [I.end] for k in range(I.K)},
                   "service_times": {}, "ride_times": {}}
            write_atomic(args.output, sol)
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
