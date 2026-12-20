import json
import random

import pytest

from forlab import pmedian_duel as duel
from forlab.generators import generic_pmedian as pmedian


def line(xs, demand, p):
    """Sites on a line, so distances are easy to check by hand."""
    return {"name": "hand", "n": len(xs), "p": p, "demand": demand, "dist": [[abs(a - b) for b in xs] for a in xs]}


def cost(inst, medians):
    return sum(w * min(row[m] for m in medians) for w, row in zip(inst["demand"], inst["dist"]))


def exhaustive_best_swap(inst, medians):
    """Recosts every swap from scratch; ties go to the lowest incoming id, then the lowest outgoing id."""
    base, options = cost(inst, medians), []
    for new in set(range(inst["n"])) - set(medians):
        for old in medians:
            gain = base - cost(inst, [new if m == old else m for m in medians])
            options.append((-gain, new, old))
    if not options or min(options)[0] >= 0:
        return None
    gain, new, old = min(options)
    return -gain, new, old


def random_instance(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 12)
    pts = [(rng.randint(0, 4), rng.randint(0, 4)) for _ in range(n)]  # 25 cells: many ties and co-located sites
    inst = line([0] * n, [rng.randint(1, 5) for _ in range(n)], rng.randint(1, n))
    inst["dist"] = [[abs(a - c) + abs(b - d) for c, d in pts] for a, b in pts]
    return inst, rng.sample(range(n), inst["p"])


def test_best_swap_matches_exhaustive_search():
    found = [0, 0]
    for seed in range(400):
        inst, medians = random_instance(seed)
        expected = exhaustive_best_swap(inst, medians)
        assert duel.best_swap(inst, medians) == expected, seed
        found[expected is None] += 1
    assert min(found) > 20  # both improvable and locally optimal starts were covered


@pytest.mark.parametrize("size", ["tiny", "small"])
def test_result_is_one_swap_optimal(size):
    for seed in range(1, 6):
        inst = pmedian.generate(seed, size)
        sol, _ = duel.improve(inst, pmedian.baseline(inst))
        assert pmedian.evaluate(inst, sol) == (True, cost(inst, sol["medians"]), [])
        assert exhaustive_best_swap(inst, sol["medians"]) is None


def test_hand_example_improves_greedy():
    inst = line([0, 4, 5, 6, 10], [3, 1, 1, 1, 3], 2)  # greedy opens the centre first
    base = pmedian.baseline(inst)
    sol, swaps = duel.improve(inst, base)
    assert (base["medians"], base["objective_value"]) == ([2, 0], 17)
    assert sol == {"objective_value": 13, "medians": [4, 0], "assign": [0, 0, 4, 4, 4]}
    assert swaps == 1


def test_ties_and_strict_gain():
    twins = line([0, 0, 9, 9], [1, 1, 1, 1], 2)
    assert duel.best_swap(twins, [0, 1]) == (18, 2, 0)  # sites 2 and 3 tie, and so do the twins they replace
    assert duel.best_swap(twins, [1, 0]) == (18, 2, 0)  # list order does not matter
    assert duel.best_swap(twins, [0, 2]) is None  # swapping a site for its twin gains exactly 0
    start = {"objective_value": 0, "medians": [2, 0], "assign": [0, 0, 2, 2]}
    assert duel.improve(twins, start) == (start, 0)


def test_cli_replays_and_is_deterministic(capsys):
    args = ["--size", "small", "--seed", "3", "--n", "4"]
    assert duel.main(args) == 0
    out = capsys.readouterr().out
    assert duel.main(args) == 0 and capsys.readouterr().out == out
    data = json.loads(out)
    rows = data["results"]
    assert [r["seed"] for r in rows] == [3, 4, 5, 6]
    for r in rows:
        inst = pmedian.generate(r["seed"], "small")
        assert r["baseline"] == pmedian.baseline(inst)
        for side in ("baseline", "improved"):
            assert pmedian.evaluate(inst, r[side]) == (True, r[side]["objective_value"], [])
        assert (r["swaps"] > 0) == (r["improved"]["objective_value"] < r["baseline"]["objective_value"])
    assert data["totals"] == {
        "baseline_cost": sum(r["baseline"]["objective_value"] for r in rows),
        "improved_cost": sum(r["improved"]["objective_value"] for r in rows),
        "swaps": sum(r["swaps"] for r in rows),
    }
    assert data["totals"]["improved_cost"] < data["totals"]["baseline_cost"]


GOOD = {"objective_value": 1, "medians": [0, 2], "assign": [0, 0, 2]}


@pytest.mark.parametrize(
    "change",
    [
        {"objective_value": 2},
        {"objective_value": 1.0},
        {"medians": [0, 2, 2]},  # evaluate alone accepts this one
        {"medians": [0, 3]},
        {"medians": [0, 2.0]},
        {"assign": [0, 0]},
        {"assign": [0, 1, 2]},
        {"assign": [0, 2, 2], "objective_value": 4},  # consistent, but site 1 is not sent to its nearest median
    ],
)
def test_check_rejects_invalid_solutions(change):
    inst = line([0, 1, 5], [1, 1, 1], 2)
    assert duel.checked(inst, GOOD, "x") == 1
    with pytest.raises(ValueError):
        duel.checked(inst, GOOD | change, "x")


def test_cli_fails_closed(monkeypatch, capsys):
    real = pmedian.baseline
    monkeypatch.setattr(pmedian, "baseline", lambda inst: real(inst) | {"objective_value": -1})
    assert duel.main(["--size", "tiny", "--n", "1"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "error:" in err
    with pytest.raises(SystemExit):
        duel.main(["--n", "0"])


def test_regression_is_rejected(monkeypatch):
    inst = line([0, 1, 5], [1, 1, 1], 2)
    worse = {"objective_value": 4, "medians": [0, 1], "assign": [0, 1, 1]}
    monkeypatch.setattr(duel, "improve", lambda inst, start: (worse, 1))
    with pytest.raises(ValueError, match="worse than baseline"):
        duel.duel(inst)
