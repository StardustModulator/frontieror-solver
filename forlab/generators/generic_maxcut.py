"""Weighted max-cut (a quadratic binary problem). Instance: {n, edges: [[u, v, w]], objective: maximize}.
Solution: {objective_value, side: [0/1 per node]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n = n_for(size, 800, 6)
    m = n * 4
    edges = set()
    while len(edges) < m:
        u, v = rng.sample(range(n), 2)
        edges.add((min(u, v), max(u, v)))
    return {"name": f"maxcut_s{seed}_{size}", "n": n,
            "edges": [[u, v, rng.choice([-1, 1]) * rng.randint(1, 10)] for u, v in sorted(edges)],
            "objective": "maximize"}


def evaluate(inst, sol):
    s = sol.get("side", [])
    if len(s) != inst["n"] or any(x not in (0, 1) for x in s):
        return False, None, ["side must be 0/1 per node"]
    obj = sum(w for u, v, w in inst["edges"] if s[u] != s[v])
    v = [] if obj == sol.get("objective_value") else ["objective mismatch"]
    return not v, obj, v


def baseline(inst):
    n = inst["n"]
    adj = [[] for _ in range(n)]
    for u, v, w in inst["edges"]:
        adj[u].append((v, w))
        adj[v].append((u, w))
    s = [0] * n
    improved = True
    while improved:  # 1-flip local search
        improved = False
        for i in range(n):
            gain = sum(w if s[j] == s[i] else -w for j, w in adj[i])
            if gain > 0:
                s[i] ^= 1
                improved = True
    return {"objective_value": sum(w for u, v, w in inst["edges"] if s[u] != s[v]), "side": s}
