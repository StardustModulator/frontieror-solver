import json
from itertools import chain, combinations

import pytest

from forlab import cover_duel
from forlab.generators import generic_setcover as setcover


def cover(n, *sets):
    return {"name": "hand", "n_elements": n, "sets": [{"cost": c, "elements": e} for c, e in sets]}


TRAP = cover(6, (4, [0, 1, 2, 3]), (5, [4, 5]), (4, [0, 1, 4]), (4, [2, 3, 5]))  # no single drop helps


def test_pair_exchange_escapes_the_greedy_trap():
    assert setcover.baseline(TRAP) == {"objective_value": 9, "chosen": [0, 1]}
    assert cover_duel.duel(TRAP)["improved"] == {"objective_value": 8, "chosen": [2, 3]}


def test_one_set_can_replace_a_pair():
    inst = cover(4, (3, [0, 1, 2]), (3, [3]), (5, [0, 1, 2, 3]))
    assert cover_duel.duel(inst)["baseline"]["objective_value"] == 6
    assert cover_duel.duel(inst)["improved"] == {"objective_value": 5, "chosen": [2]}


def test_redundant_start_is_pruned():
    start = {"objective_value": 17, "chosen": [0, 1, 2, 3]}
    assert cover_duel.improve(TRAP, start) == {"objective_value": 8, "chosen": [2, 3]}


@pytest.mark.parametrize("seed", range(4))
def test_brute_force_finds_no_cheaper_small_exchange(seed):
    inst = setcover.generate(seed, "tiny")
    sol = cover_duel.duel(inst)["improved"]
    sets = [(s["cost"], set(s["elements"])) for s in inst["sets"]]
    for drop in chain(combinations(sol["chosen"], 1), combinations(sol["chosen"], 2)):
        kept = set().union(*(sets[s][1] for s in sol["chosen"] if s not in drop))
        holes, budget = set(range(inst["n_elements"])) - kept, sum(sets[s][0] for s in drop)
        for add in chain.from_iterable(combinations(sets, k) for k in range(3)):
            assert sum(c for c, _ in add) >= budget or holes - set().union(*(e for _, e in add))


def test_cli_replays_feasible_gains_and_is_deterministic(capsys):
    args = ["--size", "medium", "--seeds", "3"]
    assert cover_duel.main(args) == 0
    out = capsys.readouterr().out
    assert cover_duel.main(args) == 0 and capsys.readouterr().out == out
    rows = json.loads(out)["rows"]
    assert [r["seed"] for r in rows] == [0, 1, 2]
    for r in rows:
        inst = setcover.generate(r["seed"], "medium")
        assert r["baseline"] == setcover.baseline(inst)
        assert setcover.evaluate(inst, r["improved"]) == (True, r["improved"]["objective_value"], [])
        assert r["improved"]["objective_value"] < r["baseline"]["objective_value"]


@pytest.mark.parametrize("owner, name", [(setcover, "baseline"), (cover_duel, "improve")])
def test_invalid_cover_fails_closed(monkeypatch, capsys, owner, name):
    monkeypatch.setattr(owner, name, lambda *a: {"objective_value": 0, "chosen": []})
    assert cover_duel.main(["--size", "tiny", "--seeds", "1"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "uncovered" in err


def test_regression_and_bad_count_are_rejected(monkeypatch):
    monkeypatch.setattr(cover_duel, "improve", lambda *a: {"objective_value": 17, "chosen": [0, 1, 2, 3]})
    with pytest.raises(ValueError, match="worse than baseline"):
        cover_duel.duel(TRAP)
    with pytest.raises(SystemExit):
        cover_duel.main(["--seeds", "0"])
