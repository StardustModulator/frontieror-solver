"""Fixed-charge single-commodity network design. Instance: {num_nodes, arcs: [{from, to, fixed_cost, unit_cost,
capacity}], supply[num_nodes] (sums to 0; >0 = source), objective: minimize}. Solution: {objective_value, open:
[arc indices], flow: [flow on arc a]} with flow 0 on closed arcs, flow <= capacity, conservation."""

from __future__ import annotations

import random

from forlab.generators._common import n_for


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n = n_for(size, 60, 5)
    arcs = []
    for i in range(n):  # a ring guarantees connectivity
        for a, b in ((i, (i + 1) % n), ((i + 1) % n, i)):
            arcs.append({"from": a, "to": b, "fixed_cost": rng.randint(50, 200), "unit_cost": rng.randint(1, 10),
                         "capacity": 10**6})
    for _ in range(n * 3):
        a, b = rng.sample(range(n), 2)
        arcs.append({"from": a, "to": b, "fixed_cost": rng.randint(20, 300), "unit_cost": rng.randint(1, 10),
                     "capacity": rng.randint(20, 80)})
    supply = [0] * n
    srcs = rng.sample(range(n), max(1, n // 10))
    for s in srcs:
        supply[s] = rng.randint(20, 60)
    total = sum(supply)
    sinks = [i for i in range(n) if i not in srcs]
    for k in range(total):
        supply[sinks[k % len(sinks)]] -= 1
    return {"name": f"netdesign_s{seed}_{size}", "num_nodes": n, "arcs": arcs, "supply": supply,
            "objective": "minimize"}


def evaluate(inst, sol):
    op, fl, v = set(sol.get("open", [])), sol.get("flow", []), []
    arcs = inst["arcs"]
    if len(fl) != len(arcs):
        return False, None, ["flow must have one value per arc"]
    bal = [0.0] * inst["num_nodes"]
    for a, arc in enumerate(arcs):
        if fl[a] < -1e-9 or fl[a] > arc["capacity"] + 1e-9 or (fl[a] > 1e-9 and a not in op):
            v.append(f"arc {a} flow invalid")
        bal[arc["from"]] += fl[a]
        bal[arc["to"]] -= fl[a]
    if any(abs(bal[i] - inst["supply"][i]) > 1e-6 for i in range(inst["num_nodes"])):
        v.append("flow conservation violated")
    obj = sum(arcs[a]["fixed_cost"] for a in op) + sum(arcs[a]["unit_cost"] * fl[a] for a in range(len(arcs)))
    if abs(obj - sol.get("objective_value", float("nan"))) > 1e-6:
        v.append("objective mismatch")
    return not v, obj, v


def baseline(inst):
    """Min-cost flow where the fixed cost is spread over capacity (a linearisation), then open the used arcs."""
    import networkx as nx

    g = nx.DiGraph()
    for i, s in enumerate(inst["supply"]):
        g.add_node(i, demand=-s)
    idx = {}
    for a, arc in enumerate(inst["arcs"]):
        key = (arc["from"], arc["to"])
        cap = min(arc["capacity"], sum(x for x in inst["supply"] if x > 0))
        w = arc["unit_cost"] + arc["fixed_cost"] / max(1, cap)
        if key in idx and g.edges[key]["weight"] <= w:
            continue
        idx[key] = a
        g.add_edge(*key, capacity=int(arc["capacity"]), weight=int(round(w * 100)))
    flow = nx.min_cost_flow(g)
    fl = [0] * len(inst["arcs"])
    for (u, v), a in idx.items():
        fl[a] = flow[u][v]
    op = [a for a in range(len(fl)) if fl[a] > 0]
    obj = sum(inst["arcs"][a]["fixed_cost"] for a in op) + sum(inst["arcs"][a]["unit_cost"] * fl[a] for a in range(len(fl)))
    return {"objective_value": obj, "open": op, "flow": fl}
