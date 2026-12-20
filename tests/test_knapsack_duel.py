import json
import random
from itertools import product

import pytest

from forlab import cli, knapsack_duel
from forlab.generators import generic_knapsack as knapsack


def hand(profits, weights, capacities):
    return dict(name="hand", n=len(profits), m=len(capacities), profits=profits, weights=weights, capacities=capacities)


def optimum(inst):
    return max(
        sum(p * x for p, x in zip(inst["profits"], bits))
        for bits in product((0, 1), repeat=inst["n"])
        if all(sum(w * x for w, x in zip(row, bits)) <= cap for row, cap in zip(inst["weights"], inst["capacities"]))
    )


def replay(inst, prices, scale):
    """The README formula, written apart from the module."""
    total = sum(price * cap for price, cap in zip(prices, inst["capacities"]))
    for j, profit in enumerate(inst["profits"]):
        total += max(0, scale * profit - sum(prices[k] * inst["weights"][k][j] for k in range(inst["m"])))
    return total // scale


def test_bound_is_floored_after_scaling():
    inst = hand([5, 4], [[3, 3]], [4])
    assert knapsack_duel.upper_bound(inst, [1], 2)[0] == 8  # (4 + 7 + 5) / 2; flooring each term first would give 7
    with pytest.raises(ValueError, match="non-negative"):
        knapsack_duel.upper_bound(inst, [-1], 2)


def test_bounds_hold_against_brute_force():
    rng = random.Random(7)
    for _ in range(60):
        n, m = rng.randint(1, 8), rng.randint(1, 3)
        weights = [[rng.randint(0, 12) for _ in range(n)] for _ in range(m)]
        inst = hand([rng.randint(0, 20) for _ in range(n)], weights, [rng.randint(1, sum(row) + 1) for row in weights])
        best, row = optimum(inst), knapsack_duel.duel(inst)
        assert row["baseline"]["objective_value"] <= row["candidate"]["objective_value"] <= best <= row["bound"]
        assert row["status"] != "proven_optimal" or row["candidate"]["objective_value"] == best
        for _ in range(10):  # any non-negative prices give a valid bound, not only the tuned ones
            prices, scale = [rng.randint(0, 60) for _ in range(m)], rng.randint(1, 20)
            assert best <= knapsack_duel.upper_bound(inst, prices, scale)[0] == replay(inst, prices, scale)


@pytest.mark.parametrize("size", ["tiny", "small", "medium", "large"])
def test_result_is_replayable_deterministic_and_never_worse(size):
    inst = knapsack.generate(0, size)
    before, row = json.dumps(inst), knapsack_duel.duel(inst)
    assert json.dumps(inst) == before and knapsack_duel.duel(inst) == row
    assert row["baseline"] == knapsack.baseline(inst)
    assert knapsack.evaluate(inst, row["candidate"]) == (True, row["candidate"]["objective_value"], [])
    assert row["baseline"]["objective_value"] <= row["candidate"]["objective_value"] <= row["bound"]
    assert row["bound"] == replay(inst, row["prices"], row["scale"]) < sum(inst["profits"])


def test_cli_prints_replayable_rows(capsys):
    args = ["knapsack-duel", "--size", "small", "--seeds", "3"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert cli.main(args) == 0 and capsys.readouterr().out == out
    data = json.loads(out)
    assert data["size"] == "small" and [r["seed"] for r in data["results"]] == [0, 1, 2]
    for row in data["results"]:
        inst = knapsack.generate(row["seed"], "small")
        assert row["bound"] == replay(inst, row["prices"], row["scale"])
        assert all(knapsack.evaluate(inst, row[side])[0] for side in ("baseline", "candidate"))
    assert data["summary"]["candidate_profit"] > data["summary"]["baseline_profit"]


def test_bad_input_and_bad_results_fail_closed(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        cli.main(["knapsack-duel", "--seeds", "0"])
    for found, message in (
        ({"objective_value": 1, "selected": []}, "mismatch"),
        ({"objective_value": 0, "selected": []}, "worse than baseline"),
    ):
        monkeypatch.setattr(knapsack_duel, "search", lambda inst, start, sol=found: (sol, 10**9, [0] * inst["m"]))
        assert cli.main(["knapsack-duel", "--size", "tiny"]) == 1
        out, err = capsys.readouterr()
        assert out == "" and message in err
