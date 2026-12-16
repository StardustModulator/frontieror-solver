"""ODIMCF instances in the exact barnhart2000 benchmark schema (random mesh, arc costs 0, revenue = demand =
artificial_arc_cost). Benchmark: tiny 14 nodes/16 arcs/23 commodities; large 50 nodes/130 arcs/~585 commodities,
capacities 6-15, demands 1-5."""

from __future__ import annotations

import random

SIZES = {"tiny": (14, 16, 23), "small": (25, 55, 150), "medium": (40, 100, 350), "large": (50, 130, 585)}


def generate(seed: int, size: str = "medium") -> dict:
    rng = random.Random(seed)
    n, m, k = SIZES[size]
    arcs: list[tuple[int, int]] = []
    seen = set()
    order = list(range(n))
    rng.shuffle(order)
    for a, b in zip(order, order[1:]):  # a random spanning path keeps the network connected (one direction)
        arcs.append((a, b))
        seen.add((a, b))
    while len(arcs) < m:
        a, b = rng.sample(range(n), 2)
        if (a, b) not in seen:
            seen.add((a, b))
            arcs.append((a, b))
    arcs.sort()
    lo, hi = (4, 10) if size == "tiny" else (6, 15)
    arc_list = [{"arc_id": i, "from_node": a, "to_node": b, "capacity": rng.randint(lo, hi), "cost": 0}
                for i, (a, b) in enumerate(arcs)]
    dmax = 3 if size == "tiny" else 5
    comms = []
    for c in range(k):
        o, d = rng.sample(range(n), 2)
        dem = rng.randint(1, dmax)
        comms.append({"commodity_id": c, "origin": o, "destination": d, "demand": dem, "revenue": dem,
                      "artificial_arc_cost": dem})
    return {
        "instance_id": seed, "scale": "large" if size == "large" else "small", "seed": seed,
        "problem_description": "Origin-Destination Integer Multicommodity Flow (ODIMCF). Each commodity must be "
        "routed on exactly one path from origin to destination, or rejected via an artificial arc. Minimize total "
        "cost of rejected commodities (artificial arc costs).",
        "network": {"num_nodes": n, "num_arcs": len(arc_list), "nodes": list(range(n)), "arcs": arc_list},
        "commodities": {"num_commodities": k, "commodity_list": comms},
        "objective": "minimize",
        "formulation_notes": {
            "arc_costs": "All original arcs have cost 0. Artificial arcs have cost equal to commodity revenue.",
            "capacity_constraints": "Sum of demands of commodities using each arc <= arc capacity.",
            "flow_constraints": "Each commodity assigned to exactly one path or rejected (artificial arc).",
            "integrality": "Binary path assignment variables (unsplittable flow)."},
        "topology_class": "random_mesh",
    }
