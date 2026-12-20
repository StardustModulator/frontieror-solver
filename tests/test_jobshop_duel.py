import json

import pytest

from forlab import jobshop_duel
from forlab.generators import generic_jobshop as jobshop


def shop(*jobs):
    return {"name": "hand", "num_jobs": len(jobs), "num_machines": 2, "jobs": list(jobs)}


def test_critical_swap_reaches_the_optimum():
    inst = shop([[0, 5]], [[0, 1], [1, 3]])  # greedy runs the long job first; machine 0 alone needs 6
    assert jobshop.baseline(inst)["objective_value"] == 9
    assert jobshop.improve(inst) == {"objective_value": 6, "starts": [[1], [0, 1]]}
    assert jobshop.improve(inst, max_passes=0) == jobshop.baseline(inst)


def test_cycles_are_rejected():
    jobs = [[[0, 1], [1, 1]], [[1, 1], [0, 1]]]
    assert jobshop._earliest(jobs, [[(1, 1), (0, 0)], [(0, 1), (1, 0)]]) is None
    start, _ = jobshop._earliest(jobs, [[(0, 0), (1, 1)], [(1, 0), (0, 1)]])
    assert start == {(0, 0): 0, (0, 1): 1, (1, 0): 0, (1, 1): 1}
    inst = shop([[0, 2], [0, 3]])  # the only critical swap would reverse the job itself
    assert jobshop.improve(inst) == {"objective_value": 5, "starts": [[0, 2]]}


@pytest.mark.parametrize("size", ["tiny", "small"])
def test_never_worse_than_baseline(size):
    for seed in range(1, 21):
        inst = jobshop.generate(seed, size)
        sol = jobshop.improve(inst)
        assert jobshop.evaluate(inst, sol) == (True, sol["objective_value"], [])
        assert sol["objective_value"] <= jobshop.baseline(inst)["objective_value"]


def test_cli_replays_and_is_deterministic(capsys):
    args = ["--size", "medium", "--seeds", "3"]
    assert jobshop_duel.main(args) == 0
    out = capsys.readouterr().out
    assert jobshop_duel.main(args) == 0 and capsys.readouterr().out == out
    rows = json.loads(out)["results"]
    assert [r["seed"] for r in rows] == [1, 2, 3]
    for r in rows:
        inst = jobshop.generate(r["seed"], "medium")
        sol = {"objective_value": r["optimized_makespan"], "starts": r["optimized_starts"]}
        assert jobshop.evaluate(inst, sol) == (True, r["optimized_makespan"], [])
        assert r["baseline_makespan"] == jobshop.baseline(inst)["objective_value"]
    assert sum(r["optimized_makespan"] for r in rows) < sum(r["baseline_makespan"] for r in rows)


@pytest.mark.parametrize("side", ["baseline", "improve"])
@pytest.mark.parametrize("start", [-1, float("nan")])
def test_invalid_schedule_fails_closed(monkeypatch, capsys, side, start):
    real = getattr(jobshop, side)

    def broken(inst):
        sol = real(inst)
        sol["starts"][0][0] = start
        return sol

    monkeypatch.setattr(jobshop, side, broken)
    assert jobshop_duel.main(["--size", "tiny", "--seeds", "1"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "error:" in err


def test_regression_and_bad_count_are_rejected(monkeypatch):
    worse = {"objective_value": 10, "starts": [[0], [5, 7]]}
    monkeypatch.setattr(jobshop, "improve", lambda inst: worse)
    with pytest.raises(ValueError, match="worse than baseline"):
        jobshop_duel.duel(shop([[0, 5]], [[0, 1], [1, 3]]))
    with pytest.raises(SystemExit):
        jobshop_duel.main(["--seeds", "0"])
