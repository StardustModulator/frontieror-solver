"""Shape-checked growth of a binary inventory tree from a caller-supplied draw."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from random import Random

from forlab.generators import perishable

MAX_DEMAND_CELLS = 50_000


@dataclass(frozen=True)
class Shape:
    days: int
    items: int

    @property
    def nodes(self):
        return (1 << self.days) - 1

    @property
    def cells(self):
        return self.nodes * self.items


ORDINARY = Shape(6, 40)


def shape(data):
    """Validate cross-field relations that an annotated JSON schema cannot express."""
    if not perishable.supports(data):
        raise ValueError("Invalid binary inventory tree")
    size = Shape(data["days"], len(data["items"]))

    def natural(value):
        return type(value) is int and value >= 0

    def vector(values, length):
        return isinstance(values, list) and len(values) == length and all(map(natural, values))

    if (not all(vector(data[k], size.days) for k in ("regular_capacity", "express_capacity"))
            or not all(vector(row, size.items) for row in data["demand"])
            or not all(natural(data[k]) for k in ("cold_capacity", "express_fee", "express_days"))
            or data["express_days"] > size.days):
        raise ValueError("Invalid horizon, demand or capacity")
    suppliers = data["suppliers"]
    for supplier in suppliers:
        if set(supplier) != set(suppliers[0]) or not all(map(natural, supplier.values())):
            raise ValueError("Invalid supplier")
    occupied = 0
    for item in data["items"]:
        if (set(item) != set(data["items"][0]) or not item["initial"]
                or not vector(item["initial"], len(item["initial"]))
                or not all(natural(v) for k, v in item.items() if k != "initial")
                or min(item["lead"], item["pack"], item["volume"], item["minimum"]) < 1
                or item["supplier"] >= len(suppliers)):
            raise ValueError("Invalid item or supplier link")
        occupied += sum(item["initial"]) * item["volume"]
    if occupied > data["cold_capacity"]:
        raise ValueError("Initial storage overflow")
    return size


def require_growth(size, baseline=ORDINARY):
    if not (size.days > baseline.days and size.items > baseline.items
            and 5 * baseline.cells <= size.cells <= 20 * baseline.cells
            and 2 * size.cells <= MAX_DEMAND_CELLS):
        raise ValueError("Inventory scale_up must grow both axes within the workload band")


def expand_tree(base: dict, rng: Random, baseline=ORDINARY) -> dict:
    """Expand a fresh draw, keeping breadth-first sibling pairs and complete catalog columns."""
    source = shape(base)
    if source.days > baseline.days and source.items > baseline.items:
        require_growth(source, baseline)
        return base
    target = Shape(baseline.days + 2, baseline.items * 2)
    require_growth(target, baseline)
    if source.days > target.days or source.items > target.items:
        raise ValueError("Cannot truncate an inventory draw")
    result = deepcopy(base)
    indices = list(range(source.items)) + rng.choices(range(source.items), k=target.items - source.items)
    result["items"] = [deepcopy(base["items"][i]) for i in indices]
    demand = [[row[i] for i in indices] for row in base["demand"]]
    for day in range(source.days, target.days):
        # New siblings share a sampled parent and a load shock.
        for _ in range(1 << day):
            parent = rng.randrange((1 << (day - 1)) - 1, (1 << day) - 1)
            shock = rng.uniform(0.85, 1.15)
            for edge in (2 * parent, 2 * parent + 1):
                demand.append([round(shock * value) for value in demand[edge]])
    result.update(days=target.days, demand=demand, express_days=round(base["express_days"] * target.days / source.days))
    for key in ("regular_capacity", "express_capacity"):
        result[key] = [round(base[key][i % source.days] * target.items / source.items) for i in range(target.days)]
    opening = sum(sum(item["initial"]) * item["volume"] for item in result["items"])
    result["cold_capacity"] = max(opening, round(base["cold_capacity"] * target.items / source.items))
    require_growth(shape(result), baseline)
    return result
