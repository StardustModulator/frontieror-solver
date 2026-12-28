"""Weighted max-cut (a quadratic binary problem). Instance: {n, edges: [[u, v, w]], objective: maximize}.
Solution: {objective_value, side: [0/1 per node]}."""

from __future__ import annotations

import random

from forlab.generators._common import n_for

DEV_AXES = {"edges_per_node": (2, 4, 8), "weight_bias": ("negative", "balanced", "positive")}


def dev_features(data):
    edges = data["edges"]
    positive = sum(w > 0 for _, _, w in edges) / len(edges)
    return {"edges_per_node": len(edges) // data["n"],
            "weight_bias": "negative" if positive < 0.35 else "positive" if positive > 0.65 else "balanced"}


def generate(seed: int, size: str = "medium", *, development=None) -> dict:
    rng = random.Random(seed)
    n = n_for(size, 800, 6)
    degree = (development or {}).get("edges_per_node", 4)
    if degree not in DEV_AXES["edges_per_node"] or degree * 2 >= n:
        raise ValueError("Invalid edge count for graph size")
    m = n * degree
    edges = set()
    while len(edges) < m:
        u, v = rng.sample(range(n), 2)
        edges.add((min(u, v), max(u, v)))
    weighted = [[u, v, rng.choice([-1, 1]) * rng.randint(1, 10)] for u, v in sorted(edges)]
    if development and "weight_bias" in development:
        fraction = {"negative": 0.2, "balanced": 0.5, "positive": 0.8}[development["weight_bias"]]
        positive = set(rng.sample(range(m), round(fraction * m)))
        for i, edge in enumerate(weighted):
            edge[2] = abs(edge[2]) * (1 if i in positive else -1)
    return {"name": f"maxcut_s{seed}_{size}", "n": n, "edges": weighted, "objective": "maximize"}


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
