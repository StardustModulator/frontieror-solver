"""Small synthetic trials only. Never launch an agent or use a benchmark input."""

import json
import os
import threading
import time
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from forlab import evaluate, sandbox, timing
from forlab.problems import Instance, Problem


@pytest.fixture(autouse=True)
def isolate_work(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate.paths, "RUNS", tmp_path / "scratch")


def task_at(tmp_path):
    case = Instance("practice", tmp_path / "input.json")
    case.path.write_text("{}")
    problem = Problem("synthetic", tmp_path, "min", instances=[case])
    problem.checker.write_text(
        "import sys, pathlib\npathlib.Path(sys.argv[-1]).write_text('{\"feasible\":true}')\n")
    return problem


@pytest.mark.parametrize("probe", ["_dir_bytes", "_tree_rss_mb"])
def test_guard_fires_inside_blocked_probe(tmp_path, monkeypatch, make_algo, probe):
    problem = task_at(tmp_path)
    algo = make_algo('json.dump({"objective_value": 3}, open(a.output, "w"))\ntime.sleep(5)')
    started, sent = threading.Event(), threading.Event()
    calls = []
    real_kill = sandbox._kill_group

    def blocked(*args):
        if not started.is_set():
            started.set()
            assert sent.wait(2.5), "watchdog waited for the sampler"
            time.sleep(0.06)
        return 0

    def kill(group):
        assert started.is_set() and group == os.getpgid(group) == os.getsid(group)
        calls.append((group, time.monotonic_ns()))
        outcome = real_kill(group)
        sent.set()
        return outcome

    monkeypatch.setattr(sandbox, probe, blocked)
    monkeypatch.setattr(sandbox, "_kill_group", kill)
    private = tmp_path / "private"
    with timing.private_timing(private), evaluate.private_evaluation(tmp_path / "evidence"):
        row, = evaluate.evaluate_problem(algo, problem, time_limit=1, checker=problem.checker)
    data = json.loads((private / "trial-01/result.json").read_text())
    assert len(calls) == 1 and row.status == "timeout" and row.score == 0 and row.runtime_s > 1
    assert 0 <= calls[0][1] - data["guard"]["deadline_ns"] < 500_000_000
    assert data["guard"]["trigger"] and data["guard"]["outcome"] == "accepted"
    assert data["returncode"] == -9 and data["exited_on_own"] is False
    assert data["first_legal"]["first_legal_objective"] == 3
    assert data["max_poll_gap_ns"] >= 900_000_000
    key = "tmp_scan" if probe == "_dir_bytes" else "tree_rss"
    assert data["probes"][key]["max_ns"] >= 900_000_000
    assert "tree_cpu_s" not in asdict(row) and not any(t.name == "forlab-deadline" for t in threading.enumerate())


def test_private_series_keeps_cpu_and_phases_out_of_feedback(tmp_path, make_algo, monkeypatch):
    problem = task_at(tmp_path)
    algo = make_algo('json.dump({"objective_value": 7}, open(a.output, "w"))')
    root = tmp_path / "timing"
    records = []
    original = evaluate.first_legal_write

    def replay(*args):
        assert (timing.current().root / "solver.json").is_file()
        return original(*args)

    monkeypatch.setattr(evaluate, "first_legal_write", replay)
    with timing.private_timing(root), sandbox.exclusive_evaluations():
        assert json.loads((root / "policy.json").read_text()) == timing.POLICY
        for num, mode in enumerate(("none", "rss", "as", "both"), 1):
            with timing.label(side="candidate" if num % 2 else "incumbent"):
                row, = evaluate.evaluate_problem(algo, problem, time_limit=3, checker=problem.checker, mem_mode=mode)
            assert row.status == "feasible" and not row.message
            path = root / f"trial-{num:02d}/result.json"
            records.append(json.loads(path.read_text()))
            assert path.stat().st_mode & 0o777 == 0o600
    for i, r in enumerate(records):
        assert r["tree_cpu_s"] == r["user_cpu_s"] + r["system_cpu_s"] > 0
        assert r["cpu_scope"] == "leader_plus_waited_descendants" and not r["accounting_complete"]
        assert r["exited_on_own"] and r["returncode"] == 0 and not r["guard"]["trigger"]
        assert r["guard"]["cleanup_only"] and r["guard"]["reaped_ns"] >= r["guard"]["exit_observed_ns"]
        assert r["complete"] and r["poll_count"] > 0
        assert isinstance(r["real_minus_mono_ns"], int) and isinstance(r["boot_minus_mono_ns"], int)
        assert {"checking", "staging", "cpu_slot_wait", "first_legal_replay"} <= {p["name"] for p in r["spans"]}
        if i:
            assert r["previous_trial_id"] == i
            assert 0 <= r["unattributed_ns"] < r["between_trials_ns"]
    assert not any(k in row.to_dict() for k in ("guard", "flags", "tree_cpu_s", "spans"))
    assert timing.current() is timing.current_session() is None


def test_symmetric_flags_preserve_timeouts_and_opposite_steps(tmp_path, monkeypatch):
    samples = iter(dict(mono_ns=i, real_ns=i + offset, boot_ns=i, bracket_ns=1)
                   for i, offset in enumerate([0, timing.NS, 0]))
    monkeypatch.setattr(timing, "clock_sample", lambda: next(samples))
    session = timing.Session(tmp_path / "private")
    obj = session.new_trial(60, {}, 0, True)
    obj.sample("solver_start")
    obj.poll(terminal=True)
    assert obj.data["real_minus_mono_ns"] == 0
    for side in ("candidate", "incumbent"):
        for status in ("feasible", "timeout"):
            data = dict(obj.data, side=side, status=status, max_poll_gap_ns=timing.NS, tree_cpu_s=1,
                        guard={"late_by_ns": timing.NS})
            before = json.dumps(data)
            assert timing.stall_flags(data) == ["clock_divergence", "poll_delay", "guard_delay"]
            assert json.dumps(data) == before
    assert timing.uncovered(0, 20, [{"start_ns": 1, "end_ns": 10}, {"start_ns": 3, "end_ns": 12}]) == 9


def test_replay_budget_and_deduplication(tmp_path, monkeypatch):
    checker = task_at(tmp_path).checker
    times = []
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(evaluate, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def check(*args, timeout, **kwargs):
        times.append(timeout)
        clock.now += 6
        return SimpleNamespace(status="infeasible", feasible=False, objective=None)

    monkeypatch.setattr(evaluate, "run_checker", check)
    run = SimpleNamespace(writes_observed=True, writes_started=0, writes=list(enumerate([b"a", b"a", b"b", b"c"])))
    record = evaluate.first_legal_write(run, checker, tmp_path / "input.json", None)
    assert times == [10, 4] and record["budget_exhausted"] and not record["complete"]


def test_guard_cancels_on_start_error(tmp_path, monkeypatch, make_algo):
    def fail(*a, **kw):
        raise OSError("synthetic launch failure")

    monkeypatch.setattr(sandbox.subprocess, "Popen", fail)
    problem = task_at(tmp_path)
    with timing.private_timing(tmp_path / "private"):
        row, = evaluate.evaluate_problem(make_algo("pass"), problem, time_limit=1, checker=problem.checker)
    assert row.status == "start_error" and not any(t.name == "forlab-deadline" for t in threading.enumerate())


def test_parallel_sessions_keep_trials_separate(tmp_path, monkeypatch):
    problem = task_at(tmp_path)
    problem.instances.append(Instance("second", problem.instances[0].path))
    gate = threading.Barrier(2, timeout=3)

    def simulate(algo, task, inst, *args, **kwargs):
        gate.wait()
        obj = timing.current()
        obj.data["marker"] = 11 if inst.name == "practice" else 22
        return evaluate.InstanceEval("synthetic", inst.name, False, "feasible", 1, 1, 1, None, 1, 0.1, 1)

    monkeypatch.setattr(evaluate, "evaluate_instance", simulate)
    root = tmp_path / "private"
    with timing.private_timing(root):
        slots = SimpleNamespace(acquire=lambda: None, release=lambda slot: None)
        evaluate.evaluate_problem(tmp_path, problem, jobs=2, slots=slots, checker=problem.checker)
    records = [json.loads(path.read_bytes()) for path in root.glob("trial-*/result.json")]
    assert {r["case_ordinal"]: r["marker"] for r in records} == {0: 11, 1: 22}
    assert all(r["between_trials_ns"] is None for r in records)


def test_no_signal_after_lost_ownership(monkeypatch):
    def lost(*args):
        raise ChildProcessError()

    def unexpected(*args):
        pytest.fail("Group action after loss of ownership")

    monkeypatch.setattr(sandbox.os, "waitid", lost)
    monkeypatch.setattr(sandbox, "_kill_group", unexpected)
    guard = sandbox._DeadlineGuard(SimpleNamespace(pid=123, returncode=None), 0)
    guard._watch()
    assert guard.info["outcome"] == "ownership_error"
    with pytest.raises(ChildProcessError):
        guard.finish("exception", 0, False)


def test_creation_is_not_a_completed_solution(tmp_path):
    watcher = sandbox.SolutionWatcher(tmp_path)
    assert watcher.ok
    try:
        with (tmp_path / "solution.json").open("w") as stream:
            watcher._drain()
            assert not watcher.events
            stream.write('{"objective_value":1}')
        watcher._drain()
        assert [payload for _, payload in watcher.events] == [b'{"objective_value":1}']
        temporary = tmp_path / "next.json"
        temporary.write_text('{"objective_value":2}')
        temporary.replace(tmp_path / "solution.json")
        watcher._drain()
        assert watcher.events[-1][1] == b'{"objective_value":2}'
    finally:
        watcher.stop()
