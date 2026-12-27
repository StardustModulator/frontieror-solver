"""Deterministic last-mile shuttle instances and constructive timetables."""

from random import Random

DEVELOPMENT_REGIMES = (
    "scale_up",
    "degenerate",
    "density_extreme",
    "tight_cliff",
    "numeric_scale",
)
DEVELOPMENT_CAPACITY_FIELD = "capacity"

_PERIOD = 15
_SEATS = {
    "scale_up": 3,
    "degenerate": 8,
    "density_extreme": 10,
    "tight_cliff": 6,
    "numeric_scale": 100_003,
}


def _catalogue(rng, pairs, regime, depth):
    # The first routes partition the destinations. Each can make a round
    # trip in at most one period, even when it carries only one stop's load.
    order = [j for pair in pairs for j in pair]
    n = len(order)
    fleet = len(pairs)
    if regime == "degenerate":
        # Both directions around a ring, with identical costs on every edge.
        edges = pairs + [[order[i], order[(i + 1) % n]] for i in range(1, n, 2)]
        return [
            {"stops": stops, "ride_times": [3, 6], "duration": _PERIOD}
            for edge in edges for stops in (edge, edge[::-1])
        ]

    def route(stops, duration):
        return {
            "stops": stops,
            "ride_times": sorted(rng.sample(range(1, duration), len(stops))),
            "duration": duration,
        }

    tight = regime == "tight_cliff"
    routes = [
        route(pair, _PERIOD if tight else rng.randint(10, _PERIOD))
        for pair in pairs
    ]
    # Cycle the first stop so that every destination has an alternative
    # with an early drop-off. Successive passes visit more stops.
    for i in range((3 + depth) * fleet):
        first = order[i % n]
        if regime in ("scale_up", "numeric_scale") and i < fleet:
            routes.append(route([first], rng.randint(6, 9)))
            continue
        if regime == "density_extreme":
            width = 3 * n // 4 + i // n
        else:
            width = max(3, 2 + 2 * depth) + i // n
        rest = [j for j in order if j != first]
        stops = [first] + rng.sample(rest, width - 1)
        if regime == "numeric_scale" and order[0] not in stops:
            stops[-1] = order[0]
        duration = max(_PERIOD, width + 3) + rng.choice((0, 0, 0, 1, 3))
        routes.append(route(stops, duration))
    return routes


def _arrivals(rng, pairs, regime, depth):
    fleet = len(pairs)
    seats = _SEATS[regime]
    tight = regime == "tight_cliff"
    first_wave = 0 if tight else 1
    # In the difficult series the share of loads one seat short of full
    # falls from 4/8 to 1/8. The deadline wave is always completely full.
    short = (5 - depth) * fleet // 8 if depth else fleet // 5
    rows = []
    # Construct demand from at most one load per vehicle at each grid time.
    # Any part of a load can be released on an earlier train. No trip or
    # passenger identifiers need to be saved to recover a feasible schedule.
    for wave in range(first_wave, fleet + 1):
        departure = wave * _PERIOD
        initial = wave == first_wave
        if tight and wave in (0, fleet):
            times = [departure]
        else:
            first = 0 if initial else departure - rng.randint(8, 14)
            second = first if regime == "degenerate" else departure - rng.randrange(7)
            times = [first, second]
        trains = [{"time": t, "counts": [0] * (2 * fleet)} for t in times]
        rows.extend(trains)

        if regime in ("degenerate", "density_extreme"):
            for a, b in pairs:
                if regime == "degenerate":
                    # Identical batches, interchangeable destinations.
                    q = rng.randint(1, seats // 4)
                    for train in trains:
                        train["counts"][a] = train["counts"][b] = q
                else:
                    for train in trains:
                        load = rng.randint(2, seats // 2)
                        q = rng.randint(1, load - 1)
                        train["counts"][a], train["counts"][b] = q, load - q
            continue

        # The first wave reaches every stop. Later waves can require several
        # shuttles on the same route, especially at the high-volume hub.
        if initial:
            selected = pairs
        elif tight:
            selected = rng.choices(pairs, k=fleet)
        elif regime == "numeric_scale":
            other = fleet // 4
            selected = [pairs[0]] * (fleet - other) + rng.sample(pairs[1:], other)
            rng.shuffle(selected)
        else:
            selected = rng.sample(pairs, fleet - rng.randint(0, fleet // 3))

        # Reserve a load for each current train. Other riders may have waited
        # across several arrivals. The final tight wave arrives at the deadline.
        eligible = trains if len(trains) == 1 else rows[-(3 + 2 * depth):]
        for i, (a, b) in enumerate(selected):
            if tight:
                load = seats - int(wave < fleet and i < short)
            elif regime == "numeric_scale":
                load = seats - rng.randrange(1000)
            else:
                load = seats if initial else rng.randint(1, seats)

            if initial:
                q = rng.randint(1, load - 1)
            elif regime == "numeric_scale" and a == pairs[0][0]:
                q = load - rng.randint(1, 31)
            else:
                q = rng.randint(0, load)
            for stop, count in ((a, q), (b, load - q)):
                train = trains[i] if i < len(trains) else rng.choice(eligible)
                train["counts"][stop] += count
    return rows


def _build(seed, regime, fleet, depth=0):
    rng = Random(seed)
    stops = list(range(2 * fleet))
    rng.shuffle(stops)
    pairs = [stops[i:i + 2] for i in range(0, len(stops), 2)]
    numeric = regime == "numeric_scale"
    return {
        "fleet_size": fleet,
        "capacity": _SEATS[regime],
        "wait_weight": 65_537 if numeric else 2,
        "ride_weight": 101 if numeric else 1,
        "last_departure": _PERIOD * fleet,
        "arrivals": _arrivals(rng, pairs, regime, depth),
        "routes": _catalogue(rng, pairs, regime, depth),
    }


def generate(seed: int, regime: str = "scale_up", scale: str = "medium",
             *, size: str | None = None) -> dict:
    """Scale the tiny fleet, stops, arrival records, routes and horizon together."""
    if size is not None:
        scale = size
    if scale not in ("medium", "large"):
        raise ValueError("scale must be 'medium' or 'large'")
    if regime not in DEVELOPMENT_REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    return _build(seed, regime, 5 if scale == "medium" else 20)


def classify_development(data: dict) -> str:
    """Measure simultaneous releases, route coverage, demand skew and load."""
    rows, routes = data["arrivals"], data["routes"]
    if 2 * len({row["time"] for row in rows}) <= len(rows):
        return "degenerate"
    n = len(rows[0]["counts"])
    if 2 * sum(len(route["stops"]) for route in routes) >= n * len(routes):
        return "density_extreme"
    totals = [sum(column) for column in zip(*(row["counts"] for row in rows))]
    riders = sum(totals)
    fastest = min(route["duration"] for route in routes)
    slots = data["fleet_size"] * (1 + data["last_departure"] // fastest)
    if 10 * riders >= 9 * slots * data["capacity"]:
        return "tight_cliff"
    if 2 * max(totals) > riders:
        return "numeric_scale"
    return "scale_up"


def generate_difficult(seed: int, level: int) -> dict:
    """Combine a tight deadline with growing route overlap and release windows."""
    if type(level) is not int or not 0 <= level <= 4:
        raise ValueError("level must be an integer from 0 to 4")
    depth = max(1, level)
    data = _build(seed, "tight_cliff", 20 + 4 * (depth - 1), depth)
    # All vehicles are needed for the last train at six seats per shuttle.
    # Use the very same trains and catalogue for the loose comparison.
    if level == 0:
        data["capacity"] *= 2
    return data


def witness(data: dict) -> dict:
    """Pack late releases first, then dispatch in order of readiness.

    For any time t, a route with Q riders released at or after t needs at
    least ceil(Q / capacity) departures in that suffix. Packing backwards
    attains this bound simultaneously for all t on each partition route.
    Thus the loads fit the original fleet slots even after regrouping.
    In readiness order, round-robin dispatch can only improve on those
    slots, since each chosen route returns within one grid period.
    """
    routes = data["routes"]
    seats = data["capacity"]
    fleet = data["fleet_size"]
    assignment = {}
    for k, route in enumerate(routes):
        for pos, stop in enumerate(route["stops"]):
            assignment.setdefault(stop, (k, pos))

    trips = []
    partial = {}
    waiting = riding = 0
    for row in sorted(data["arrivals"], key=lambda r: r["time"], reverse=True):
        for stop, count in enumerate(row["counts"]):
            if not count:
                continue
            k, pos = assignment[stop]
            route = routes[k]
            waiting -= row["time"] * count
            riding += route["ride_times"][pos] * count
            while count:
                if k not in partial:
                    board = [0] * len(route["stops"])
                    trips.append({"route": k, "departure": row["time"], "board": board})
                    partial[k] = board
                board = partial[k]
                take = min(count, seats - sum(board))
                board[pos] += take
                count -= take
                if sum(board) == seats:
                    del partial[k]

    trips.reverse()
    free = [0] * fleet
    for i, trip in enumerate(trips):
        vehicle = i % fleet
        t = max(free[vehicle], trip["departure"])
        if t > data["last_departure"]:
            raise ValueError("partition timetable exceeds last_departure")
        trip["vehicle"] = vehicle
        trip["departure"] = t
        free[vehicle] = t + routes[trip["route"]]["duration"]
        waiting += t * sum(trip["board"])
    cost = data["wait_weight"] * waiting + data["ride_weight"] * riding
    return {"objective_value": cost, "trips": trips}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", choices=["medium", "large"], default="medium")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(generate(args.seed, args.size), allow_nan=False)
    if args.output:
        args.output.write_text(text)
    else:
        print(text)
