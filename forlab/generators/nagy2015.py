"""Seeded generator for nagy2015 (VRP with divisible deliveries and pickups) in the exact benchmark schema.

Mimics the benchmark: integer coordinates in [0, 100] (distinct points), integer rounded Euclidean distance matrix
(Python round, as in the benchmark files), capacity C, and the Salhi-Nagy demand sets, where the pickup of customer
i equals the delivery of customer i-1 (cyclic rotation):
  set1: delivery U{1..50} (low utilisation, ~12% of C on average, C=200 in the benchmark);
  set2: delivery = 4*b + 0.1*C with b U{1..44} (10%..98% of C);
  set3: asymmetric, odd customers high (75%..97% of C), even customers low (20%..45% of C); pickup of customer 1
        is drawn low (the benchmark breaks the rotation once).
Every single demand is <= C, so one-route-per-request is always feasible (unlimited fleet).
Sizes: tiny n=10 (C=160, set2, like the tiny benchmark instance), small n=30, medium n=100, large n=199 (C=200,
depot (35, 35), like the large benchmark instances). Some medium/large instances carry the (unchecked) CMT10
max_route_time/service_time fields like large_instance_4/5. Setting num_customers opts into stress controls
for capacity and geometry. Only duration stress cases size the limit to fit every two-request singleton.
"""

from __future__ import annotations

import math
import random

SIZES = {"tiny": (10, 160), "small": (30, 200), "medium": (100, 200), "large": (199, 200)}

NOTES = {
    "distance_metric": "Euclidean distance rounded to nearest integer",
    "fleet_type": "Homogeneous, unlimited vehicles",
    "objective": "Minimize total distance travelled",
    "splitting_rule": "A customer with both delivery and pickup may be served in two separate visits (one for "
                      "delivery, one for pickup). Each delivery/pickup request must be fully satisfied in a single "
                      "visit.",
    "formulation_reference": "Section 5.1, Nagy et al. (2015), Transportation Science 49(2):271-294",
}


def _demands(rng: random.Random, n: int, C: int, dset: str):
    if dset == "set1":
        dl = [rng.randint(1, 50) for _ in range(n)]
    elif dset == "set2":
        dl = [min(C, 4 * rng.randint(1, 44) + int(round(0.1 * C))) for _ in range(n)]
    else:
        dl = []
        for i in range(n):
            if i % 2 == 0:
                dl.append(rng.randint(int(0.75 * C), int(0.97 * C)))
            else:
                dl.append(rng.randint(int(0.20 * C), int(0.45 * C)))
    pk = [dl[i - 1] for i in range(n)]  # pickup_i = delivery_{i-1} (cyclic)
    if dset == "set3":
        pk[0] = rng.randint(int(0.20 * C), int(0.45 * C))
    dl = [max(1, min(C, v)) for v in dl]
    pk = [max(1, min(C, v)) for v in pk]
    return dl, pk


def _coords(rng: random.Random, n: int, clustered: bool, depot):
    used = {depot}
    pts = []
    centers = [(rng.randint(10, 90), rng.randint(10, 90)) for _ in range(rng.randint(3, 6))]
    while len(pts) < n:
        if clustered and rng.random() < 0.75:
            cx, cy = rng.choice(centers)
            p = (int(round(min(100, max(0, rng.gauss(cx, 8))))), int(round(min(100, max(0, rng.gauss(cy, 8))))))
        else:
            p = (rng.randint(0, 100), rng.randint(0, 100))
        if p in used:
            continue
        used.add(p)
        pts.append(p)
    return pts


DEV_AXES = {"demand_set": ("set1", "set2", "set3"), "clustered": (False, True), "duration": (False, True)}


def dev_features(data):
    return {**data, "duration": "max_route_time" in data}


def generate(seed: int, size: str = "medium", *, development=None) -> dict:
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}")
    rng = random.Random(seed)
    n, C = SIZES[size]
    dset = "set2" if size == "tiny" else rng.choice(DEV_AXES["demand_set"])
    clustered = size != "tiny" and rng.random() < 0.3
    controls = development or {}
    dset = controls.get("demand_set", dset)
    clustered = controls.get("clustered", clustered)
    stress = controls if "num_customers" in controls else {}
    n = stress.get("num_customers", n)
    C = stress.get("vehicle_capacity", C)
    scale = stress.get("coordinate_scale", 1)
    if not 1 <= n <= 1000 or C < 1 or scale < 1:
        raise ValueError("Invalid Nagy stress dimensions")
    depot = (35, 35) if size == "large" else (rng.randint(20, 80), rng.randint(20, 80))
    if stress.get("collinear"):
        xs = rng.sample(range(1, n + 1), n)
        pts = [(depot[0] + x, depot[1]) for x in xs]
    else:
        pts = _coords(rng, n, clustered, depot)
    if scale != 1:
        depot = (depot[0] * scale, depot[1] * scale)
        pts = [(x * scale, y * scale) for x, y in pts]
    dl, pk = _demands(rng, n, C, dset)
    allp = [depot] + pts
    dm = [[int(round(math.hypot(a[0] - b[0], a[1] - b[1]))) for b in allp] for a in allp]
    customers = [{"id": i + 1, "x": pts[i][0], "y": pts[i][1], "delivery_demand": dl[i], "pickup_demand": pk[i]}
                 for i in range(n)]
    inst = {
        "instance_id": seed,
        "problem_type": "nagy2015",
        "description": f"forlab generated ({size}, n={n}), {dset} demands",
        "num_customers": n,
        "vehicle_capacity": C,
        "demand_set": dset,
        "clustered": clustered,
        "seed_used": seed,
        "generation_attempt": 1,
        "depot": {"id": 0, "x": depot[0], "y": depot[1]},
        "customers": customers,
        "distance_matrix": dm,
        "notes": dict(NOTES),
    }
    if size in ("medium", "large") and controls.get("duration", rng.random() < 0.3):
        # Ordinary CMT10 draws always carry the original limit, even for distant customers.
        service = 10 * scale
        limit = 2 * (max(dm[0]) + service) if stress else 200
        inst["max_route_time"] = limit
        inst["service_time"] = service
        inst["notes"]["route_duration_constraint"] = (
            "CMT10 family: each route's total traversed distance plus service_time*stops must not exceed "
            f"max_route_time={limit} (not enforced by the benchmark checker).")
    return inst


def witness(data: dict) -> dict:
    """Deliver, then collect at the same location on one trip per customer."""
    n = data["num_customers"]
    distance = data["distance_matrix"][0]
    routes, details = [], []
    depot = {"customer_id": 0, "entity_type": "depot", "delivery": 0, "pickup": 0}
    for c in data["customers"]:
        i = c["id"]
        routes.append([0, i, n + i, 0])
        details.append([depot,
                        {"customer_id": i, "entity_type": "linehaul", "delivery": c["delivery_demand"], "pickup": 0},
                        {"customer_id": i, "entity_type": "backhaul", "delivery": 0, "pickup": c["pickup_demand"]},
                        depot])
    return {"routes": routes, "routes_detailed": details, "objective_value": 2 * sum(distance)}
