import json
import random
from itertools import product

import pytest

from forlab import cli, netdesign_duel
from forlab.generators import generic_netdesign as netdesign


def hand(supply, *arcs):
    keys = ("from", "to", "fixed_cost", "unit_cost", "capacity")
    return dict(name="hand", num_nodes=len(supply), supply=supply, arcs=[dict(zip(keys, arc)) for arc in arcs])


def optimum(inst):
    """Cheapest integer flow by enumeration, including flows that go round in circles."""
    best = None
    for flow in product(*(range(arc["capacity"] + 1) for arc in inst["arcs"])):
        balance = [0] * inst["num_nodes"]
        for x, arc in zip(flow, inst["arcs"]):
            balance[arc["from"]] += x
            balance[arc["to"]] -= x
        if balance == inst["supply"]:
            cost = sum(arc["fixed_cost"] + arc["unit_cost"] * x for x, arc in zip(flow, inst["arcs"]) if x)
            best = cost if best is None else min(best, cost)
    return best


def replay(inst, potentials, scale):
    """The README formula, written apart from the module."""
    demand = sum(s for s in inst["supply"] if s > 0)
    total = sum(p * s for p, s in zip(potentials, inst["supply"]))
    for arc in inst["arcs"]:
        most = min(arc["capacity"], demand)
        weight = scale * arc["unit_cost"] + scale * arc["fixed_cost"] // max(1, most)
        total -= most * max(0, potentials[arc["from"]] - potentials[arc["to"]] - weight)
    return -(-total // scale)


def test_parallel_arcs_keep_their_own_capacity():
    inst = hand([5, -5], (0, 1, 2, 1, 2), (0, 1, 10, 1, 5))
    assert netdesign_duel.route(inst, [1, 2]) == [2, 3]


def test_real_loads_find_the_parallel_arc_the_baseline_drops():
    # Arc 1 looks cheap spread over 6 units (3 each) but carries 3 (5 each); arc 0 costs 4 each.
    inst = hand([6, -3, -3], (0, 1, 6, 2, 3), (0, 1, 12, 1, 6), (0, 2, 0, 1, 6))
    row = netdesign_duel.duel(inst)
    assert row["baseline"]["objective_value"] == 18
    assert row["candidate"] == {"objective_value": 15, "open": [0, 2], "flow": [3, 0, 3]}
    assert (row["saved"], row["bound"], row["gap"], row["status"]) == (3, 12, 3, "feasible")


def test_baseline_without_a_flow_is_a_clean_error():
    # The baseline keeps only the last parallel arc, which is too small here although a feasible flow exists.
    with pytest.raises(ValueError, match="baseline found no feasible flow"):
        netdesign_duel.duel(hand([5, -5], (0, 1, 10, 1, 5), (0, 1, 2, 1, 2)))


def test_bound_is_tight_on_a_full_load_despite_rounding():
    row = netdesign_duel.duel(hand([3, -3], (0, 1, 10, 1, 100)))  # 10 / 3 per unit is rounded down
    assert (row["candidate"]["objective_value"], row["bound"], row["gap"]) == (13, 13, 0)
    assert row["status"] == "proven_optimal"


def test_negative_costs_are_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        netdesign_duel.lower_bound(hand([1, -1], (0, 1, 5, -1, 1)), [0, 0])


def test_bounds_hold_against_brute_force():
    rng = random.Random(7)
    for _ in range(30):
        a, b = rng.randint(1, 2), rng.randint(0, 2)
        # A ring with more capacity than demand, so circulating flow is possible, plus two smaller reverse arcs.
        arcs = [(i, (i + 1) % 3, rng.randint(0, 20), rng.randint(0, 5), 6) for i in range(3)]
        for i in (rng.randrange(3), rng.randrange(3)):
            arcs.append(((i + 1) % 3, i, rng.randint(0, 20), rng.randint(0, 5), rng.randint(1, 3)))
        inst = hand([a + b, -a, -b], *arcs)
        best, row = optimum(inst), netdesign_duel.duel(inst)
        assert row["bound"] <= best <= row["candidate"]["objective_value"] <= row["baseline"]["objective_value"]
        for _ in range(10):  # any integer potentials give a valid bound, not only the tuned ones
            potentials, scale = [rng.randint(-60, 60) for _ in range(3)], rng.randint(1, 20)
            assert best >= netdesign_duel.lower_bound(inst, potentials, scale) == replay(inst, potentials, scale)


@pytest.mark.parametrize("size", ["tiny", "small", "medium"])
def test_result_is_replayable_deterministic_and_never_worse(size):
    inst = netdesign.generate(0, size)
    before, row = json.dumps(inst), netdesign_duel.duel(inst)
    assert json.dumps(inst) == before and netdesign_duel.duel(inst) == row
    assert row["baseline"] == netdesign.baseline(inst)
    assert netdesign.evaluate(inst, row["candidate"]) == (True, row["candidate"]["objective_value"], [])
    assert 0 < row["bound"] <= row["candidate"]["objective_value"] <= row["baseline"]["objective_value"]
    assert row["bound"] == replay(inst, row["potentials"], row["scale"])


def test_cli_prints_replayable_rows(capsys):
    args = ["netdesign-duel", "--size", "small", "--seeds", "3"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert cli.main(args) == 0 and capsys.readouterr().out == out
    data = json.loads(out)
    assert data["size"] == "small" and [r["seed"] for r in data["results"]] == [0, 1, 2]
    for row in data["results"]:
        inst = netdesign.generate(row["seed"], "small")
        assert row["bound"] == replay(inst, row["potentials"], row["scale"])
        assert all(netdesign.evaluate(inst, row[side])[0] for side in ("baseline", "candidate"))
    assert data["summary"]["gap"] == sum(r["gap"] for r in data["results"])


def test_bad_input_and_bad_results_fail_closed(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        cli.main(["netdesign-duel", "--seeds", "0"])

    def all_open(inst, start):
        idle = sum(arc["fixed_cost"] for a, arc in enumerate(inst["arcs"]) if a not in start["open"])
        return {**start, "open": list(range(len(inst["arcs"]))), "objective_value": start["objective_value"] + idle}

    for found, bound, message in (
        (lambda inst, start: {**start, "objective_value": 1}, 0, "mismatch"),
        (all_open, 0, "worse than baseline"),
        (lambda inst, start: start, 10**9, "below the bound"),
    ):
        monkeypatch.setattr(netdesign_duel, "search", lambda i, s, f=found, b=bound: (f(i, s), b, []))
        assert cli.main(["netdesign-duel", "--size", "tiny"]) == 1
        out, err = capsys.readouterr()
        assert out == "" and message in err
