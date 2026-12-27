"""Development-only stress cases for binary, perishable order trees.

The public schema determines applicability. All randomness belongs to a separate
practice stream. Never infer dimensions or order policies from scored instances.
"""

from __future__ import annotations

import random
from copy import deepcopy

LEVELS = ((7, 24), (7, 32), (8, 28), (8, 40), (9, 44))
SHIFT_REGIMES = ("substitution", "rebound")


def supports(example: dict) -> bool:
    return (
        set(example) == {"days", "cold_capacity", "regular_capacity", "express_capacity", "express_days",
                         "express_fee", "suppliers", "items", "demand"}
        and isinstance(example["items"], list) and bool(example["items"])
        and set(example["items"][0]) == {"initial", "pack", "volume", "supplier", "lead", "minimum",
                                         "regular", "express", "lost", "expire", "hold"}
        and isinstance(example["suppliers"], list) and bool(example["suppliers"])
        and set(example["suppliers"][0]) == {"fee", "threshold", "rebate"}
        and type(example["days"]) is int and 1 <= example["days"] <= 12
        and len(example["demand"]) == 2 * (2 ** example["days"] - 1)
    )


def generate(seed: int, level: int) -> dict:
    """Alternate persistent market shocks and supplier-specific bursts under shared limits."""
    days, count = LEVELS[level]
    rng = random.Random(seed)
    market = level % 2 == 0
    groups = max(2, count // (5 if market else 8))
    suppliers = [dict(fee=rng.randint(5, 14), threshold=rng.randint(5, 10), rebate=rng.randint(1, 3))
                 for _ in range(groups)]
    items, means = [], []
    for i in range(count):
        pack, volume = rng.randint(2, 5), rng.choice((1, 1, 2))
        regular = pack * rng.randint(2, 4) + rng.randint(0, 3)
        life = rng.randint(2, 4)
        initial = [0] * life
        initial[rng.randrange(life)] = rng.randrange(pack + 1)
        items.append(dict(pack=pack, volume=volume, supplier=i % groups, lead=rng.choice((1, 1, 2)),
                          minimum=rng.choice((1, 1, 2)), regular=regular, express=regular + pack * rng.randint(2, 4),
                          hold=rng.randint(1, 3), expire=rng.randint(2, 6), lost=rng.randint(9, 18), initial=initial))
        means.append(rng.uniform(0.65, 1.55) * pack)
    normal = sum(m * item["volume"] for m, item in zip(means, items, strict=True))
    initial_load = sum(sum(item["initial"]) * item["volume"] for item in items)
    demand = []
    states = [0.0]
    for node in range(2 ** days - 1):
        hot = rng.randrange(groups)
        for side in (-1, 1):
            shock = 0.48 * states[node] + 0.52 * side
            states.append(shock)
            values = []
            for item, mean in zip(items, means, strict=True):
                if market:
                    factor = 1 + 0.92 * shock
                else:
                    factor = 1 + (1.05 if item["supplier"] == hot else -0.32) * side
                values.append(max(0, round(mean * factor * rng.uniform(0.55, 1.45))))
            demand.append(values)
    return dict(days=days, items=items, suppliers=suppliers, demand=demand,
                cold_capacity=max(initial_load, round(normal * (1.12 if market else 1.45))),
                regular_capacity=[round(normal * rng.uniform(0.68, 1.03)) for _ in range(days)],
                express_capacity=[round(normal * rng.uniform(0.14, 0.36)) for _ in range(days)],
                express_days=days // 3 if market else days // 2, express_fee=rng.randint(7, 19))


def generate_shift(seed: int, regime: str) -> dict:
    """Stress delayed replenishment under changing product mix or a market rebound.

    In substitution, paired products at different suppliers share a fixed
    demand in units. A branch moves demand between them. In rebound, today's
    shock reverses two days later, during the arrival window of earlier orders.
    Both processes randomize branch orientation independently at every node.
    """
    if regime not in SHIFT_REGIMES:
        raise ValueError("Unknown demand regime")
    substitution = regime == "substitution"
    days, pairs = (7, 15) if substitution else (8, 16)
    rng = random.Random(seed)
    groups = 4
    items, totals = [], []
    for pair in range(pairs):
        total = rng.randint(6, 12)
        totals.append(total)
        for side in range(2):
            pack = rng.randint(2, 4)
            regular = pack * rng.randint(3, 5)
            life = rng.randint(2, 4)
            initial = [0] * life
            initial[rng.randrange(life)] = rng.randrange(pack + 1)
            items.append(dict(pack=pack, volume=rng.choice((1, 2)), initial=initial,
                              supplier=2 * side + pair % 2, lead=1 + (pair + side) % 3,
                              minimum=rng.choice((1, 2)), regular=regular,
                              express=regular + pack * rng.randint(2, 5), lost=rng.randint(11, 20),
                              hold=rng.randint(1, 3), expire=rng.randint(3, 8)))

    # Put the all-units discount near a pooled replenishment, so individual
    # purchases compete with activating a second supplier under the same cap.
    suppliers = []
    for group in range(groups):
        packs = sum(totals[j // 2] / (2 * item["pack"]) for j, item in enumerate(items)
                    if item["supplier"] == group)
        suppliers.append(dict(fee=rng.randint(12, 22), threshold=round(0.8 * packs),
                              rebate=rng.randint(2, 4)))
    nominal = sum(totals[j // 2] * item["volume"] for j, item in enumerate(items)) / 2
    initial_load = sum(sum(item["initial"]) * item["volume"] for item in items)
    demand = []
    history = [(0, 0)]
    for node in range(2 ** days - 1):
        lag, previous = history[node]
        orientation = rng.choice((-1, 1))
        for shock in (orientation, -orientation):
            history.append((previous, shock))
            row = []
            for total in totals:
                if substitution:
                    share = 0.5 + 0.22 * previous + 0.25 * shock
                    first = round(total * share)
                    row.extend((first, total - first))
                else:
                    factor = 1 + 0.45 * shock - 0.45 * lag
                    row.extend(round(total * factor * rng.uniform(0.35, 0.65)) for _ in range(2))
            demand.append(row)
    return dict(days=days, items=items, suppliers=suppliers, demand=demand,
                cold_capacity=max(initial_load, round(nominal * (0.9 if substitution else 1.1))),
                regular_capacity=[round(nominal * (0.55 if t % 3 == 1 else 0.9)) for t in range(days)],
                express_capacity=[round(nominal * rng.uniform(0.12, 0.22)) for _ in range(days)],
                express_days=1 if substitution else 2, express_fee=rng.randint(12, 22))


def storage_pair(data: dict) -> tuple[dict, dict]:
    """Make matched development controls by changing only pre-sale storage.

    Halve the original room above initial stock for the tight control. For
    the loose control, bound stock even if nothing sells. A release can
    contribute at most its entire mode allowance once, regardless of how
    many different leads could leave some of its packs on hand that day.
    """
    items = data["items"]
    initial = sum(sum(item["initial"]) * item["volume"] for item in items)
    capacity = data["cold_capacity"]
    if capacity <= initial:
        raise ValueError("No storage headroom above initial stock")
    longest = max(len(item["initial"]) for item in items)
    ages = {age for item in items
            for age in range(item["lead"], min(data["days"], item["lead"] + len(item["initial"])))}
    upper = 0
    for day in range(data["days"]):
        surviving = sum(sum(item["initial"][day:]) * item["volume"] for item in items)
        regular = sum(data["regular_capacity"][day - age] for age in ages if age <= day)
        express = data["express_capacity"][max(0, day - longest + 1):day + 1]
        urgent = sum(sorted(express, reverse=True)[:data["express_days"]])
        upper = max(upper, surviving + regular + urgent)
    tight, loose = deepcopy(data), deepcopy(data)
    tight["cold_capacity"] = initial + (capacity - initial) // 2
    loose["cold_capacity"] = max(upper, capacity) + 1
    return tight, loose


def witness(data: dict) -> dict:
    """Evaluate zero orders independently by node and remaining shelf life, weighted by descendant leaves."""
    days, items = data["days"], data["items"]
    nodes = 2 ** days - 1
    if sum(sum(i["initial"]) * i["volume"] for i in items) > data["cold_capacity"]:
        raise ValueError("Initial storage overflow")
    cost = 0
    for j, item in enumerate(items):
        stock = [item["initial"]]
        for b in range(nodes):
            remaining = days - (b + 1).bit_length()
            for edge in (2 * b, 2 * b + 1):
                lots = stock[b].copy()
                unsold_demand = data["demand"][edge][j]
                for k, units in enumerate(lots):
                    sold = min(units, unsold_demand)
                    lots[k] -= sold
                    unsold_demand -= sold
                carry = sum(lots[1:])
                charge = item["lost"] * unsold_demand + item["expire"] * lots[0] + item["hold"] * carry
                if remaining:
                    stock.append(lots[1:] + [0])
                else:
                    charge += item["expire"] * carry
                cost += charge * (1 << remaining)
    zero = [[0] * len(items) for _ in range(nodes)]
    return {"regular": zero, "express": zero, "objective_value": cost}
