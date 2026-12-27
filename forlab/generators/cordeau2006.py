"""Seeded generator for cordeau2006 (Dial-a-Ride Problem) in the exact benchmark instance schema.

Mimics the benchmark instances (Cordeau 2006 style): square [-10, 10]^2, depot at (0, 0) for both depot nodes,
first half of users outbound (time window of width 15 at the drop-off, tightened at the pickup), second half
inbound (window at the pickup, tightened at the drop-off), depot windows derived from the user windows and the
horizon. Set 'a' (tiny): load 1, service 3, Q=3, L=30. Set 'b': load U{1..6}, service = load, Q=6, L=45.
Spatial layouts: uniform / clustered / grid / mixed / radial. After generation a greedy insertion with an exact
schedule check is run; if it cannot route every user, num_vehicles is increased until it can, so every generated
instance is guaranteed to have a feasible solution.
"""

from __future__ import annotations

import math
import random

SIZES = {
    # n users, vehicles, horizon, set type
    "tiny": (16, 2, 480, "a"),
    "small": (16, 3, 240, "b"),
    "medium": (24, 3, 360, "b"),
    "large": (36, 4, 540, "b"),
}
LAYOUTS = ["uniform", "clustered", "grid", "mixed", "radial"]


def _clip(v):
    return max(-10.0, min(10.0, v))


def _points(rng: random.Random, layout: str, n: int):
    """Return n (pickup, dropoff) coordinate pairs."""
    pairs = []
    if layout == "uniform":
        for _ in range(n):
            pairs.append(((rng.uniform(-10, 10), rng.uniform(-10, 10)), (rng.uniform(-10, 10), rng.uniform(-10, 10))))
    elif layout in ("clustered", "mixed"):
        centers = [(rng.uniform(-8, 8), rng.uniform(-8, 8)) for _ in range(rng.randint(3, 5))]

        def cpt():
            cx, cy = rng.choice(centers)
            return (_clip(rng.gauss(cx, 1.5)), _clip(rng.gauss(cy, 1.5)))

        for _ in range(n):
            if layout == "mixed" and rng.random() < 0.5:
                pairs.append(((rng.uniform(-10, 10), rng.uniform(-10, 10)), cpt()))
            else:
                pairs.append((cpt(), cpt()))
    elif layout == "grid":
        grid = [float(v) for v in range(-9, 10, 3)]
        for _ in range(n):
            a = (rng.choice(grid), rng.choice(grid))
            if rng.random() < 0.6:
                b = (_clip(a[0] + rng.gauss(0, 1.0)), _clip(a[1] + rng.gauss(0, 1.0)))
            else:
                b = (rng.uniform(-10, 10), rng.uniform(-10, 10))
            pairs.append((a, b))
    else:  # radial
        def rpt():
            r = min(10.0, rng.expovariate(1 / 3.0))
            th = rng.uniform(0, 2 * math.pi)
            return (_clip(r * math.cos(th)), _clip(r * math.sin(th)))

        for _ in range(n):
            pairs.append((rpt(), rpt()))
    return [((round(a[0], 6), round(a[1], 6)), (round(b[0], 6), round(b[1], 6))) for a, b in pairs]


def _build(n, K, H, set_type, pairs, anchors, loads, layout, seed):
    if set_type == "a":
        Q, L = 3, 30
    else:
        Q, L = 6, 45
    dist = lambda a, b: math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)  # noqa: E731
    pick, drop = [None] * (n + 1), [None] * (n + 1)
    for i in range(1, n + 1):
        (a, b), e, ld = pairs[i - 1], anchors[i - 1], loads[i - 1]
        s = 3.0 if set_type == "a" else float(ld)
        t = dist(a, b)
        if i <= n // 2:  # outbound: window at the drop-off
            de, dl = e, e + 15.0
            pe, pl = max(0.0, de - L - s), min(dl - t - s, float(H))
            rt = "outbound"
        else:  # inbound: window at the pickup
            pe, pl = e, e + 15.0
            de, dl = pe + s + t, min(pl + s + L, float(H))
            rt = "inbound"
        pick[i] = dict(node_id=i, x=a[0], y=a[1], earliest_time=round(pe, 6), latest_time=round(pl, 6),
                       service_duration=s, load=ld, node_type="pickup", user_id=i, paired_node=n + i,
                       request_type=rt)
        drop[i] = dict(node_id=n + i, x=b[0], y=b[1], earliest_time=round(de, 6), latest_time=round(dl, 6),
                       service_duration=s, load=-ld, node_type="dropoff", user_id=i, paired_node=i,
                       request_type=rt)
    o = (0.0, 0.0)
    e0 = max(0.0, min(pick[i]["earliest_time"] - dist(o, (pick[i]["x"], pick[i]["y"])) for i in range(1, n + 1)))
    l0 = min(float(H), max(drop[i]["latest_time"] + drop[i]["service_duration"] + dist((drop[i]["x"], drop[i]["y"]), o)
                           for i in range(1, n + 1)))
    dep = lambda nid, typ: dict(node_id=nid, x=0.0, y=0.0, earliest_time=round(e0, 6), latest_time=round(l0, 6),  # noqa
                                service_duration=0.0, load=0, node_type=typ)
    nodes = [dep(0, "origin_depot")] + pick[1:] + drop[1:] + [dep(2 * n + 1, "destination_depot")]
    return {
        "problem_type": "DARP",
        "description": "Dial-a-Ride Problem instance generated following Cordeau (2006) (forlab generator)",
        "num_vehicles": K,
        "num_users": n,
        "planning_horizon": H,
        "vehicle_capacity": Q,
        "maximum_ride_time": L,
        "set_type": set_type,
        "depot_location": {"x": 0.0, "y": 0.0},
        "num_nodes": 2 * n + 2,
        "nodes": nodes,
        "cost_type": "euclidean_distance",
        "travel_time_type": "euclidean_distance",
        "maximum_route_duration": H,
        "seed_used": seed,
        "spatial_layout": layout,
    }


# ---- exact route feasibility (difference constraints) used to certify feasibility -------------------------
def _schedule_ok(inst, r, t):
    n = inst["num_users"]
    nd = inst["nodes"]
    Q, L, T = inst["vehicle_capacity"], inst["maximum_ride_time"], inst["maximum_route_duration"]
    load = 0
    for v in r:
        load += nd[v]["load"]
        if load < 0 or load > Q:
            return False
    m = len(r)
    pos = {v: k for k, v in enumerate(r)}
    edges = [(k, k - 1, -(nd[r[k - 1]]["service_duration"] + t[r[k - 1]][r[k]])) for k in range(m - 1, 0, -1)]
    for k, v in enumerate(r):
        if 1 <= v <= n:
            if pos.get(v + n, -1) < k:
                return False
            edges.append((k, pos[v + n], L + nd[v]["service_duration"]))
        edges.append((k, m, -nd[v]["earliest_time"]))
    edges.append((0, m - 1, T))
    for k, v in enumerate(r):
        edges.append((m, k, nd[v]["latest_time"]))
    dist = [nd[v]["latest_time"] for v in r] + [0.0]
    for _ in range(m + 3):
        ch = False
        for u, v, w in edges:
            if dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                ch = True
        if not ch:
            return True
    return False


def _greedy_feasible(inst):
    n = inst["num_users"]
    K = inst["num_vehicles"]
    nd = inst["nodes"]
    N = 2 * n + 2
    t = [[math.hypot(nd[i]["x"] - nd[j]["x"], nd[i]["y"] - nd[j]["y"]) for j in range(N)] for i in range(N)]
    routes = [[0, N - 1] for _ in range(K)]
    order = sorted(range(1, n + 1), key=lambda i: nd[i]["latest_time"])
    for i in order:
        cands = []
        for k, r in enumerate(routes):
            for a in range(1, len(r)):
                for b in range(a, len(r)):
                    nr = r[:a] + [i] + r[a:b] + [n + i] + r[b:]
                    c = sum(t[nr[x]][nr[x + 1]] for x in range(len(nr) - 1))
                    cands.append((c - sum(t[r[x]][r[x + 1]] for x in range(len(r) - 1)), k, nr))
        cands.sort(key=lambda z: z[0])
        for _, k, nr in cands:
            if _schedule_ok(inst, nr, t):
                routes[k] = nr
                break
        else:
            return False
    return True


DEV_AXES = {"num_users": (32, 36, 40), "spatial_layout": tuple(LAYOUTS)}


def generate(seed: int, size: str = "medium", *, development=None) -> dict:
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}")
    rng = random.Random(seed)
    n, K, H, st = SIZES[size]
    if size == "large":
        n = rng.choice([32, 36, 36, 40])
    layout = "uniform" if size == "tiny" else rng.choice(LAYOUTS)
    if development:
        n = development.get("num_users", n)
        layout = development.get("spatial_layout", layout)
    L = 30 if st == "a" else 45
    for _attempt in range(50):
        pairs = _points(rng, layout, n)
        loads = [1 if st == "a" else rng.randint(1, 6) for _ in range(n)]
        anchors = []
        for i in range(1, n + 1):
            if i <= n // 2:  # outbound drop-off window start
                anchors.append(round(rng.uniform(L + 15.0, H - 25.0), 6))
            else:  # inbound pickup window start
                anchors.append(round(rng.uniform(15.0, H - 25.0 - L), 6))
        inst = _build(n, K, H, st, pairs, anchors, loads, layout, seed)
        # every single request must be servable alone and windows non-empty
        nd = inst["nodes"]
        if any(nd[v]["latest_time"] < nd[v]["earliest_time"] for v in range(1, 2 * n + 1)):
            continue
        kk = K
        while kk <= n:
            inst["num_vehicles"] = kk
            if _greedy_feasible(inst):
                return inst
            kk += 1
    raise RuntimeError("could not generate a feasible cordeau2006 instance")
