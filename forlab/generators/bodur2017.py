"""Stochastic capacitated facility location instances in the exact bodur2017 benchmark schema (Bodur et al. 2017,
Sec. 4.4 style): points in [0,100]^2, transport cost = Euclidean distance, equal capacities = capacity_factor *
total expected demand / num_facilities, normal demand scenarios, equal probabilities, and total capacity >= max
scenario demand (relatively complete recourse)."""

from __future__ import annotations

import math

import numpy as np

SIZES = {"tiny": (8, 12, 10), "small": (25, 50, 100), "medium": (50, 50, 500), "large": (50, 50, 1500)}


DEV_AXES = {"capacity_factor": (1.2, 1.5, 2.0), "variance_level": ("normal", "high")}


def generate(seed: int, size: str = "medium", *, development=None) -> dict:
    rng = np.random.default_rng(seed)
    nf, nc, ns = SIZES[size]
    cap_factor = float(rng.choice(DEV_AXES["capacity_factor"]))
    variance = str(rng.choice(DEV_AXES["variance_level"]))
    if development:
        cap_factor = development.get("capacity_factor", cap_factor)
        variance = development.get("variance_level", variance)
    std_lo, std_hi = (0.1, 0.3) if variance == "normal" else (0.2, 0.4)
    fx, fy = rng.uniform(0, 100, nf), rng.uniform(0, 100, nf)
    cx, cy = rng.uniform(0, 100, nc), rng.uniform(0, 100, nc)
    det = rng.uniform(50, 150, nc)
    stdf = rng.uniform(std_lo, std_hi, nc)
    oc = rng.uniform(75, 325, nf)
    scen = np.maximum(0.0, rng.normal(det, det * stdf, size=(ns, nc)))
    max_total = float(scen.sum(axis=1).max())
    cap = cap_factor * float(det.sum()) / nf
    if cap * nf < max_total * 1.02:
        cap = max_total * 1.02 / nf
    trans = [[math.hypot(fx[i] - cx[j], fy[i] - cy[j]) for j in range(nc)] for i in range(nf)]
    return {
        "instance_id": seed, "problem_type": "CAP",
        "description": f"Synthetic CAP instance (forlab generator, {nf} facilities, {nc} customers, {ns} scenarios, "
                       f"capacity_factor={cap_factor}, variance={variance}).",
        "source_paper": "Bodur, M., Dash, S., Gunluk, O., & Luedtke, J. (2017). Strengthened Benders Cuts for "
                        "Stochastic Integer Programs with Continuous Recourse. INFORMS Journal on Computing, 29(1), 77-91.",
        "num_facilities": nf, "num_customers": nc, "num_scenarios": ns, "capacity_factor": cap_factor,
        "variance_level": variance, "seed_used": seed, "generation_iteration": 0,
        "facilities": [{"id": i, "opening_cost": float(oc[i]), "capacity": cap, "location_x": float(fx[i]),
                        "location_y": float(fy[i])} for i in range(nf)],
        "customers": [{"id": j, "deterministic_demand": float(det[j]), "demand_std_fraction": float(stdf[j]),
                       "location_x": float(cx[j]), "location_y": float(cy[j])} for j in range(nc)],
        "transportation_costs": trans,
        "scenarios": [{"id": s, "probability": 1.0 / ns, "demands": [float(v) for v in scen[s]]} for s in range(ns)],
        "feasibility_info": {"total_capacity": cap * nf, "max_scenario_total_demand": max_total,
                             "capacity_slack": cap * nf - max_total, "relatively_complete_recourse_satisfied": True},
    }
