import itertools
import json

import pytest

from forlab import gap_duel
from forlab.generators import generic_assignment as gap


def gap_instance(cost, resource, capacity):
    return {"name": "hand", "m": len(cost), "n": len(cost[0]), "cost": cost, "resource": resource, "capacity": capacity}


def replay(inst, prices, scale):
    """Independent bound from the emitted prices; deliberately shares no code with gap_duel."""
    total = -sum(p * c for p, c in zip(prices, inst["capacity"]))
    for costs, resources in zip(zip(*inst["cost"]), zip(*inst["resource"])):
        total += min(scale * c + p * r for c, p, r in zip(costs, prices, resources))
    return -(-total // scale)


def optimum(inst):
    """Cheapest feasible cost over every assignment, or None."""
    costs = []
    for a in itertools.product(range(inst["m"]), repeat=inst["n"]):
        load = [sum(inst["resource"][i][j] for j in range(inst["n"]) if a[j] == i) for i in range(inst["m"])]
        if all(used <= cap for used, cap in zip(load, inst["capacity"])):
            costs.append(sum(inst["cost"][i][j] for j, i in enumerate(a)))
    return min(costs, default=None)


def test_bound_and_cost_bracket_the_brute_force_optimum():
    solved = 0
    for seed in range(25):
        full = gap.generate(seed, "tiny")
        m, n = 2 + seed % 2, 7
        rows = {k: [(full[k][i % 2][7 * (i // 2):])[:n] for i in range(m)] for k in ("cost", "resource")}
        inst = gap_instance(**rows, capacity=[int(1.2 * sum(r) / m) for r in rows["resource"]])
        best, row = optimum(inst), gap_duel.duel(inst)
        assert all(type(p) is int and p >= 0 for p in row["prices"])
        assert row["bound"] == replay(inst, row["prices"], row["scale"])
        if best is None:
            assert row["challenger"] is None and row["status"] == "no_solution_found"
            continue
        assert row["bound"] <= best
        # Any nonnegative prices must give a valid bound, not only the tuned ones.
        assert gap_duel.lower_bound(inst, [seed * 997] * m)[0] <= best
        if row["challenger"]:
            solved += 1
            assert best <= row["challenger"]["cost"]
            assert row["status"] != "proven_optimal" or row["challenger"]["cost"] == best
    assert solved >= 15


def test_ejection_move_escapes_a_full_agent():
    inst = gap_instance([[1, 5], [9, 6]], [[2, 2], [2, 2]], [2, 2])
    assert gap_duel.improve(inst, [1, 0]) == [0, 1]  # both agents are full, so no single job can move


def test_invalid_baseline_is_never_a_saving():
    valid = gap_duel.duel(gap_instance([[1, 1], [1, 9]], [[3, 4], [3, 3]], [3, 3]))  # job 1 only fits agent 1
    assert valid["baseline"]["valid"] and valid["challenger"]["cost"] == 10

    impossible = gap_duel.duel(gap_instance([[1, 1], [1, 1]], [[5, 5], [5, 5]], [4, 4]))
    assert impossible["challenger"] is None and impossible["status"] == "no_solution_found"
    assert not impossible["baseline"]["valid"] and impossible["baseline"]["cost"] is None
    assert impossible["saving"] is None and impossible["gap_percent"] is None
    s = gap_duel.summarize([valid, impossible])
    assert (s["instances"], s["compared"], s["challenger_valid"]) == (2, 1, 1)
    assert s["baseline_cost"] == valid["baseline"]["cost"]


@pytest.mark.parametrize("bad", [[0], [0, 2], [0, -1], [0, None], [0, 1.0], [0, True], [0, 0]])
def test_check_rejects_bad_assignments(bad):
    inst = gap_instance([[1, 1], [1, 1]], [[2, 2], [2, 2]], [2, 2])
    assert gap_duel.check(inst, {"assignment": bad, "objective_value": 2})["valid"] is False
    assert gap_duel.check(inst, {"assignment": [0, 1], "objective_value": 2})["valid"] is True
    assert gap_duel.check(inst, {"assignment": [0, 1], "objective_value": 1})["cost"] is None


def test_cli_rows_replay_and_are_deterministic(capsys):
    args = ["--size", "small", "--seeds", "4"]
    assert gap_duel.main(args) == 0
    out = capsys.readouterr().out
    assert gap_duel.main(args) == 0 and capsys.readouterr().out == out
    report = json.loads(out)
    assert [r["seed"] for r in report["results"]] == [0, 1, 2, 3]
    for r in report["results"]:
        inst, new = gap.generate(r["seed"], "small"), r["challenger"]
        assert gap.evaluate(inst, {**new, "objective_value": new["cost"]}) == (True, new["cost"], [])
        assert r["baseline"]["assignment"] == gap.baseline(inst)["assignment"]
        assert r["bound"] == replay(inst, r["prices"], r["scale"]) <= new["cost"]
        assert r["saving"] is None or r["saving"] >= 0
    s = report["summary"]
    assert s["compared"] > 0 and s["challenger_cost"] < s["baseline_cost"]


def test_cli_rejects_bad_count():
    with pytest.raises(SystemExit):
        gap_duel.main(["--seeds", "0"])
