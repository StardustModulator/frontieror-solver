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
