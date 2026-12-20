"""Job-shop scheduling (makespan). Instance: {num_jobs, num_machines, jobs: [[[machine, duration], ...]],
objective: minimize}. Solution: {objective_value (makespan), starts: [[start of op k of job j]]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    nj = n_for(size, 30, 3)
    nm = max(2, n_for(size, 15, 2))
    jobs = []
    for _ in range(nj):
        ms = list(range(nm))
        rng.shuffle(ms)
        jobs.append([[m, rng.randint(1, 99)] for m in ms])
    return {"name": f"jobshop_s{seed}_{size}", "num_jobs": nj, "num_machines": nm, "jobs": jobs,
            "objective": "minimize"}


def evaluate(inst, sol):
    st, v = sol.get("starts", []), []
    jobs = inst["jobs"]
    if len(st) != len(jobs) or any(len(st[j]) != len(jobs[j]) for j in range(len(jobs))):
        return False, None, ["starts must have one entry per operation"]
    per_machine = {}
    for j, ops in enumerate(jobs):
        for k, (m, p) in enumerate(ops):
            if st[j][k] < 0 or (k and st[j][k] < st[j][k - 1] + ops[k - 1][1]):
                v.append(f"precedence violated job {j} op {k}")
            per_machine.setdefault(m, []).append((st[j][k], st[j][k] + p))
    for m, iv in per_machine.items():
        iv.sort()
        if any(a[1] > b[0] for a, b in zip(iv, iv[1:])):
            v.append(f"machine {m} overlap")
    obj = max(st[j][-1] + jobs[j][-1][1] for j in range(len(jobs)))
    if obj != sol.get("objective_value"):
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    """Greedy list scheduling (earliest start among next operations)."""
    jobs = inst["jobs"]
    nxt = [0] * len(jobs)
    jready = [0] * len(jobs)
    mready = [0] * inst["num_machines"]
    st = [[0] * len(ops) for ops in jobs]
    remaining = sum(len(o) for o in jobs)
    while remaining:
        j = min((j for j in range(len(jobs)) if nxt[j] < len(jobs[j])),
                key=lambda j: (max(jready[j], mready[jobs[j][nxt[j]][0]]), -sum(p for _, p in jobs[j][nxt[j]:])))
        m, p = jobs[j][nxt[j]]
        s = max(jready[j], mready[m])
        st[j][nxt[j]] = s
        jready[j] = mready[m] = s + p
        nxt[j] += 1
        remaining -= 1
    return {"objective_value": max(jready), "starts": st}


def _earliest(jobs, orders):
    """Earliest start of every op (j, k) given each machine's op order, as longest paths in topological order, plus the
    predecessor that fixes each start. None if job and machine order contradict each other (a cycle)."""
    succ = {(j, k): [(j, k + 1)] if k + 1 < len(ops) else [] for j, ops in enumerate(jobs) for k in range(len(ops))}
    for order in orders:
        for a, b in zip(order, order[1:]):
            succ[a].append(b)
    waiting = dict.fromkeys(succ, 0)
    for after in succ.values():
        for op in after:
            waiting[op] += 1
    start, pred = dict.fromkeys(succ, 0), {}
    ready = [op for op in succ if not waiting[op]]
    for op in ready:  # grows while iterating
        end = start[op] + jobs[op[0]][op[1]][1]
        for nxt in succ[op]:
            if end >= start[nxt]:
                start[nxt], pred[nxt] = end, op
            waiting[nxt] -= 1
            if not waiting[nxt]:
                ready.append(nxt)
    return (start, pred) if len(ready) == len(succ) else None


def improve(inst, max_passes=1000):
    """Critical path local search from `baseline`. Each pass tries every swap of two neighbouring ops on a machine along
    one critical path and keeps the best strictly shorter schedule. Other single swaps cannot shorten that path."""
    jobs, base = inst["jobs"], baseline(inst)

    def end(start, op):
        return start[op] + jobs[op[0]][op[1]][1]

    def makespan(plan):
        return max(end(plan[0], op) for op in plan[0])

    base_start = {(j, k): s for j, row in enumerate(base["starts"]) for k, s in enumerate(row)}
    orders = [[] for _ in range(inst["num_machines"])]
    for op in sorted(base_start, key=lambda op: (base_start[op], end(base_start, op), op)):
        orders[jobs[op[0]][op[1]][0]].append(op)
    plan = _earliest(jobs, orders)
    if plan is None:
        return base
    for _ in range(max_passes):
        start, pred = plan
        best, move = makespan(plan), None
        b = max(start, key=lambda op: end(start, op))
        while b in pred:  # walk one critical path backwards
            a, m = pred[b], jobs[b[0]][b[1]][0]
            i = orders[m].index(b)
            if i and orders[m][i - 1] == a:
                trial_orders = orders[:m] + [orders[m][: i - 1] + [b, a] + orders[m][i + 1 :]] + orders[m + 1 :]
                trial = _earliest(jobs, trial_orders)
                if trial and makespan(trial) < best:
                    best, move = makespan(trial), (trial_orders, trial)
            b = a
        if move is None:
            break
        orders, plan = move
    if makespan(plan) >= base["objective_value"]:
        return base
    starts = [[plan[0][j, k] for k in range(len(ops))] for j, ops in enumerate(jobs)]
    return {"objective_value": makespan(plan), "starts": starts}
