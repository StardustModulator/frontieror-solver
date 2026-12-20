import json
from itertools import combinations, product

import pytest

from forlab import cut_duel
from forlab.generators import generic_maxcut as maxcut


def graph(n, *edges):
    return {"name": "hand", "n": n, "edges": [list(e) for e in edges]}


def value(inst, side):
    return maxcut.evaluate(inst, {"side": side})[1]


def flipped(side, nodes):
    return [x ^ (i in nodes) for i, x in enumerate(side)]


TRAP = graph(4, (0, 1, -5), (0, 2, 3), (1, 3, 3), (2, 3, -5))  # every single flip from all zeros loses 2


def test_pair_flip_alone_escapes_the_single_flip_trap(monkeypatch):
    monkeypatch.setattr(cut_duel, "STARTS", 0)  # only the baseline start, so restarts cannot hide a broken pair move
    row = cut_duel.duel(TRAP)
    assert row["baseline"] == {"objective_value": 0, "side": [0, 0, 0, 0]}
    assert row["candidate"] == {"objective_value": 6, "side": [1, 1, 0, 0]}


@pytest.mark.parametrize("w, best", [(7, 7), (-7, 0)])
def test_only_positive_edges_are_worth_cutting(w, best):
    assert cut_duel.duel(graph(2, (0, 1, w)))["candidate"]["objective_value"] == best


def test_every_signed_five_cycle_matches_brute_force():
    for weights in product((-3, -1, 2, 4), repeat=5):
        inst = graph(5, *((i, (i + 1) % 5, w) for i, w in enumerate(weights)))
        best = max(value(inst, side) for side in product((0, 1), repeat=5))
        assert cut_duel.duel(inst)["candidate"]["objective_value"] == best


@pytest.mark.parametrize("starts", [0, cut_duel.STARTS])
@pytest.mark.parametrize("seed", range(3))
def test_no_single_or_pair_flip_improves_the_result(monkeypatch, seed, starts):
    monkeypatch.setattr(cut_duel, "STARTS", starts)
    inst = maxcut.generate(seed, "tiny")
    sol = cut_duel.duel(inst)["candidate"]
    for nodes in [*combinations(range(inst["n"]), 1), *combinations(range(inst["n"]), 2)]:
        assert value(inst, flipped(sol["side"], nodes)) <= sol["objective_value"]


@pytest.mark.parametrize("size", ["tiny", "small", "medium", "large"])
def test_result_is_replayable_deterministic_and_never_worse(size):
    for seed in range(2):
        inst = maxcut.generate(seed, size)
        before = json.dumps(inst)
        row = cut_duel.duel(inst)
        assert json.dumps(inst) == before and cut_duel.duel(inst) == row
        assert row["baseline"] == maxcut.baseline(inst)
        assert maxcut.evaluate(inst, row["candidate"]) == (True, row["candidate"]["objective_value"], [])
        assert row["candidate"]["objective_value"] >= row["baseline"]["objective_value"]


def test_cli_prints_one_replayable_object(capsys):
    args = ["--size", "large", "--seed", "0"]
    assert cut_duel.main(args) == 0
    out = capsys.readouterr().out
    assert cut_duel.main(args) == 0 and capsys.readouterr().out == out
    row, inst = json.loads(out), maxcut.generate(0, "large")
    assert (row["size"], row["seed"]) == ("large", 0)
    for label in ("baseline", "candidate"):
        assert maxcut.evaluate(inst, row[label]) == (True, row[label]["objective_value"], [])
    assert row["candidate"]["objective_value"] > row["baseline"]["objective_value"]


@pytest.mark.parametrize("owner, name", [(maxcut, "baseline"), (cut_duel, "improve")])
def test_wrong_objective_fails_closed(monkeypatch, capsys, owner, name):
    monkeypatch.setattr(owner, name, lambda inst, *a: {"objective_value": 1, "side": [0] * inst["n"]})
    assert cut_duel.main(["--size", "tiny"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "objective mismatch" in err


def test_regression_is_rejected(monkeypatch):
    monkeypatch.setattr(cut_duel, "improve", lambda *a: {"objective_value": -5, "side": [1, 0, 1, 0]})
    with pytest.raises(ValueError, match="worse than baseline"):
        cut_duel.duel(graph(4, (0, 1, -5)))
