import json

import pytest

from forlab import cvrp_duel
from forlab.generators import generic_cvrp as cvrp


def make_inst(dist, demand, capacity, fleet):
    return {
        "name": "hand",
        "n": len(dist) - 1,
        "capacity": capacity,
        "num_vehicles": fleet,
        "demand": demand,
        "dist": dist,
    }


def line(xs, *limits):
    return make_inst([[abs(a - b) for b in [0, *xs]] for a in [0, *xs]], *limits)


@pytest.mark.parametrize("a", [1, 2])
@pytest.mark.parametrize("b", [3, 4])
def test_savings_joins_routes_at_either_end(a, b):
    """1-2 and 3-4 merge first, then the cheap a-b link joins them, which needs a reversal unless a=2, b=3."""
    d = [[0 if i == j else 10 if 0 in (i, j) else 15 for j in range(5)] for i in range(5)]
    for i, j, w in ((1, 2, 1), (3, 4, 1), (a, b, 2)):
        d[i][j] = d[j][i] = w
    routes = cvrp.savings_routes(make_inst(d, [0, 1, 1, 1, 1], 4, 1))
    assert [sorted(r) for r in routes] == [[1, 2, 3, 4]] and cvrp.route_cost(d, routes[0]) == 24


def test_savings_capacity_and_two_opt_crossing():
    routes = cvrp.savings_routes(line([10, 11, 12], [0, 2, 2, 2], 4, 3))
    assert sorted(map(sorted, routes)) == [[1], [2, 3]]
    d = line([1, 2, 3, 4], [0] * 5, 1, 1)["dist"]
    assert cvrp.route_cost(d, cvrp.two_opt(d, [3, 1, 4, 2])) == 8


@pytest.mark.parametrize("savings_fail", [False, True])
def test_beats_greedy_within_the_fleet_even_on_fallback(monkeypatch, savings_fail):
    inst = line([2, -3, 8], [0, 1, 1, 1], 3, 1)
    if savings_fail:
        monkeypatch.setattr(cvrp, "savings_routes", lambda inst: [[1], [2], [3]])  # over the fleet limit
    assert cvrp.evaluate(inst, cvrp.baseline(inst)) == (True, 26, [])
    assert cvrp.evaluate(inst, cvrp.improved(inst)) == (True, 22, [])


@pytest.mark.parametrize("size", ["tiny", "small", "medium"])
def test_never_worse_and_deterministic(size):
    for seed in range(1, 9):
        inst = cvrp.generate(seed, size)
        sol = cvrp.improved(inst)
        ok, obj, violations = cvrp.evaluate(inst, sol)
        base_ok, base_obj, _ = cvrp.evaluate(inst, cvrp.baseline(inst))
        assert ok and (not base_ok or obj <= base_obj), violations
        assert cvrp.improved(inst) == sol and inst == cvrp.generate(seed, size)


def test_oversized_demand_never_reaches_baseline(monkeypatch):
    monkeypatch.setattr(cvrp, "baseline", lambda inst: pytest.fail("baseline would loop forever"))
    inst = line([1, 2], [0, 1, 5], 4, 2)
    assert cvrp.improved(inst) is None
    row = cvrp_duel.duel(inst)
    assert (
        row["baseline"]
        == row["improved"]
        == {
            "feasible": False,
            "objective": None,
            "routes": None,
            "violations": ["demand over vehicle capacity: customers [2]"],
        }
    )


def test_no_solution_within_fleet_is_reported():
    row = cvrp_duel.duel(line([1, 2, 3], [0, 2, 2, 2], 3, 2))
    assert row["baseline"]["violations"] == ["too many routes"] and not row["baseline"]["feasible"]
    assert row["improved"] == {
        "feasible": False,
        "objective": None,
        "routes": None,
        "violations": ["no feasible solution found"],
    }
    assert row["improvement_pct"] is None


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="symmetric"):
        cvrp.improved(make_inst([[0, 1, 2], [1, 0, 3], [2, 4, 0]], [0, 1, 1], 2, 1))
    with pytest.raises(SystemExit):
        cvrp_duel.main(["--n", "0"])


def test_cli_json_is_reproducible_and_checks_out(capsys):
    args = ["--size", "tiny", "--seed", "4", "--n", "2"]
    assert cvrp_duel.main(args) == 0
    out = capsys.readouterr().out
    assert cvrp_duel.main(args) == 0 and capsys.readouterr().out == out
    rows = json.loads(out)["results"]
    assert [r["seed"] for r in rows] == [4, 5]
    for r in rows:
        for side in (r["baseline"], r["improved"]):
            sol = {"objective_value": side["objective"], "routes": side["routes"]}
            assert cvrp.evaluate(cvrp.generate(r["seed"], "tiny"), sol)[0] is side["feasible"] is True
