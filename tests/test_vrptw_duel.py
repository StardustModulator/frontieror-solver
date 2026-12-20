import json

import pytest

from forlab import vrptw_duel
from forlab.generators import generic_vrptw as vrptw


def two_stops(**changes):
    """Customers 10 and 11 away in the same direction: 42 on separate routes, 22 when one vehicle serves both."""
    inst = {
        "name": "hand",
        "n": 2,
        "capacity": 2,
        "num_vehicles": 2,
        "demand": [0, 1, 1],
        "ready": [0, 0, 0],
        "dist": [[0, 10, 11], [10, 0, 1], [11, 1, 0]],
        "due": [100, 100, 100],
        "service": [0, 0, 0],
    }
    return inst | changes


def test_merges_when_everything_fits():
    inst = two_stops()
    assert vrptw_duel.improve(inst, [[1], [2]])["objective_value"] == 22
    assert vrptw_duel.improve(inst, [[1], [2]], max_moves=0) == {"objective_value": 42, "routes": [[1], [2]]}


@pytest.mark.parametrize(
    "limits",
    [
        {"service": [0, 5, 5], "due": [100, 10, 11]},  # service at the first stop misses the second deadline
        {"ready": [0, 50, 0], "due": [100, 50, 40], "service": [0, 0, 45]},  # waiting at 1 misses the deadline at 2
        {"service": [0, 1, 1], "due": [23, 100, 100]},  # back at the depot one unit late
        {"capacity": 1},
    ],
    ids=["deadline", "waiting", "depot", "capacity"],
)
def test_shorter_but_infeasible_merge_is_rejected(limits):
    inst = two_stops(**limits)
    sol = vrptw_duel.improve(inst, [[1], [2]])
    assert sol == {"objective_value": 42, "routes": [[1], [2]]}
    assert vrptw.evaluate(inst, sol)[0]


@pytest.mark.parametrize("limits", [{"due": [100, 5, 100]}, {"demand": [0, 3, 1]}], ids=["unreachable", "oversized"])
def test_invalid_baseline_is_not_improved(monkeypatch, limits):
    monkeypatch.setattr(vrptw_duel, "improve", lambda *a: pytest.fail("searched from an invalid baseline"))
    row = vrptw_duel.duel(two_stops(**limits))
    assert not row["baseline"]["feasible"] and row["baseline"]["violations"]
    assert not row["improved"]["feasible"] and row["improved"]["routes"] is None and row["improvement_pct"] is None


def test_cli_gain_is_feasible_and_deterministic(capsys):
    args = ["--size", "medium", "--seed", "101", "--n", "2"]
    assert vrptw_duel.main(args) == 0
    out = capsys.readouterr().out
    assert vrptw_duel.main(args) == 0 and capsys.readouterr().out == out
    rows = json.loads(out)["results"]
    assert [r["seed"] for r in rows] == [101, 102]
    for r in rows:
        inst = vrptw.generate(r["seed"], "medium")
        assert r["baseline"]["routes"] == vrptw.baseline(inst)["routes"]
        for side in (r["baseline"], r["improved"]):
            sol = {"objective_value": side["objective"], "routes": side["routes"]}
            assert vrptw.evaluate(inst, sol) == (True, side["objective"], []) and side["feasible"]
        assert r["improved"]["objective"] < 0.95 * r["baseline"]["objective"]


def test_bad_count_is_rejected():
    with pytest.raises(SystemExit):
        vrptw_duel.main(["--n", "0"])
