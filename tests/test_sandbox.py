import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forlab import evaluate as ev_mod
from forlab import sandbox
from forlab.evaluate import evaluate_problem
from forlab.paths import TASKS
from forlab.problems import Instance, Problem, load_problem
from forlab.sandbox import _make_readonly, rmtree, run_algorithm

TINY = TASKS / "barnhart2000" / "instance" / "tiny_instance.json"

REJECT_ALL = '''
inst = json.load(open(a.instance))
cs = inst["commodities"]["commodity_list"]
json.dump({"objective_value": sum(c["artificial_arc_cost"] * c["demand"] for c in cs),
           "commodities": [{"commodity_id": c["commodity_id"], "rejected": True, "path_arcs": []} for c in cs]},
          open(a.output, "w"))
'''


def test_ok_and_env(make_algo, tmp_path):
    algo = make_algo('''
assert os.environ["SANDBOX_PROBLEM"] == "barnhart2000"
assert os.environ["SANDBOX_TIMEOUT_S"] == "7"
assert os.environ["OMP_NUM_THREADS"] == "2"
assert a.time_limit == "7" and a.problem == "barnhart2000"
assert sys.stdin.read() == ""
try:
    open("x.txt", "w")
    raise SystemExit(3)  # the algorithm folder must be read-only
except PermissionError:
    pass
open(os.path.join(os.environ["TMPDIR"], "t"), "w").write("ok")
json.dump({"objective_value": 1}, open(a.output, "w"))
''')
    r = run_algorithm(algo, "barnhart2000", TINY, time_limit=7, workdir=tmp_path / "w")
    assert r.status == "ok", r.log_tail
    assert r.wall_s < 7


def test_timeout_even_with_solution(make_algo, tmp_path):
    algo = make_algo('''
json.dump({"objective_value": 1}, open(a.output, "w"))
time.sleep(30)
''')
    r = run_algorithm(algo, "barnhart2000", TINY, time_limit=2, workdir=tmp_path / "w")
    assert r.status == "timeout"
    assert r.wall_s < 4


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("wall,expected", [(56.0, "feasible"), (60.0001, "timeout"), (134.4, "timeout")])
def test_success_between_polls_respects_official_limit(make_algo, tmp_path, monkeypatch, private, wall, expected):
    # Simulate a descheduled monitor. The first poll sees a valid output and a zero exit code.
    def spawn(*args, cwd, **kwargs):
        (cwd.parent / "out/solution.json").write_text('{"objective_value": 10}')
        return SimpleNamespace(pid=123, returncode=0, poll=lambda: 0)

    clock = iter([0, wall])
    monkeypatch.setattr(sandbox, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(sandbox.subprocess, "Popen", spawn)
    monkeypatch.setattr(sandbox, "_kill_group", lambda _: None)
    checker = Mock(return_value=sandbox.CheckResult("feasible", True, [], 10, ""))
    monkeypatch.setattr(ev_mod, "run_checker", checker)
    inst = Instance("sample", tmp_path / "input.json", reference=10)
    inst.path.write_text("{}")
    evidence = tmp_path / "evidence" if private else None
    if evidence:
        evidence.mkdir()
    row = ev_mod.evaluate_instance(make_algo("# inert"), Problem("demo", tmp_path, "min"), inst, 60, False,
                                  work_root=tmp_path, keep_work=True, mem_mode="none", reserve_seconds=5,
                                  checker=tmp_path / "unused", evidence_dir=evidence)
    assert row.status == expected
    if expected == "timeout":
        checker.assert_not_called()
        assert row.score == 0 and row.objective is None and row.time_share == 1
    else:
        checker.assert_called_once()
        assert row.score == 1
    if evidence:
        record = json.loads((evidence / "termination.json").read_text())
        assert record["termination"] == ("timeout" if wall > 60 else "ok")
        assert record["wall_s"] == wall and record["returncode"] == 0 and record["output_present"]


def test_timeout_kills_children(make_algo, tmp_path):
    algo = make_algo('''
import subprocess
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
time.sleep(30)
''')
    r = run_algorithm(algo, "barnhart2000", TINY, time_limit=2, workdir=tmp_path / "w")
    assert r.status == "timeout"


def test_memory_rss_kill(make_algo, tmp_path):
    algo = make_algo('''
blocks = []
for _ in range(18):
    blocks.append(b"x" * (20 * 1024 * 1024))
    time.sleep(0.02)
time.sleep(2)
json.dump({"objective_value": 1}, open(a.output, "w"))
''')
    r = run_algorithm(algo, "barnhart2000", TINY, time_limit=20, workdir=tmp_path / "w", memory_mb=300, mem_mode="rss")
    assert r.status == "memory", (r.status, r.message)
    assert r.peak_rss_mb > 300


@pytest.mark.parametrize("parent_mb,exit_kib,expected,observed_kib", [
    (25, 300 * 1024, "ok", 300 * 1024),
    (25, 300 * 1024 + 1, "memory", 300 * 1024 + 1),
    (350, 340 * 1024, "ok", 0),  # ambiguous high water inherited across fork
    (350, 360 * 1024, "memory", 360 * 1024),
])
def test_rss_exit_sample_between_polls(tmp_path, monkeypatch, parent_mb, exit_kib, expected, observed_kib):
    # Simulate a busy host missing every live poll. Never spawn or signal a process.
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    proc = SimpleNamespace(pid=123, returncode=None)

    def spawn(*args, **kwargs):
        (kwargs["cwd"].parent / "out" / "solution.json").write_text("{}")
        return proc

    def wait4(pid, flags):
        assert pid == proc.pid and flags == 0
        return pid, 0, SimpleNamespace(ru_maxrss=exit_kib)

    monkeypatch.setattr(sandbox.subprocess, "Popen", spawn)
    launcher = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=parent_mb * 1024**2))
    monkeypatch.setattr(sandbox.psutil, "Process", lambda pid: launcher)
    monkeypatch.setattr(sandbox.os, "waitid", lambda *args: object())
    monkeypatch.setattr(sandbox.os, "wait4", wait4, raising=False)
    monkeypatch.setattr(sandbox, "_kill_group", lambda pid: None)
    src = tmp_path / "mock"
    src.mkdir()
    (src / "solve.py").write_text("# inert")
    instance = tmp_path / "practice.json"
    instance.write_text("{}")
    result = run_algorithm(src, "example", instance, workdir=tmp_path / "work",
                           memory_mb=300, mem_mode="rss", keep=False)
    assert proc.returncode == 0
    assert result.status == expected and result.peak_rss_mb == observed_kib / 1024


def test_rss_live_tree_over_limit_triggers_intervention(tmp_path, monkeypatch):
    # The exit sample alone cannot prove enforcement while a child is still running.
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    actions = []

    def wait(pid, flags):
        assert actions == [123] and pid == 123 and flags == 0
        actions.append("reaped")
        return pid, 9, SimpleNamespace(ru_maxrss=0)

    proc = SimpleNamespace(pid=123, returncode=None, wait=wait)
    monkeypatch.setattr(sandbox.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(sandbox.os, "waitid", lambda *args: None)
    monkeypatch.setattr(sandbox.os, "wait4", wait)
    launcher = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=350 * 1024**2))
    monkeypatch.setattr(sandbox.psutil, "Process", lambda pid: launcher)
    monkeypatch.setattr(sandbox, "_tree_rss_mb", lambda pid: 301)
    monkeypatch.setattr(sandbox, "_kill_group", actions.append)
    src = tmp_path / "mock"
    src.mkdir()
    (src / "solve.py").write_text("# inert")
    instance = tmp_path / "practice.json"
    instance.write_text("{}")
    result = run_algorithm(src, "example", instance, workdir=tmp_path / "work",
                           memory_mb=300, mem_mode="rss", keep=False)
    assert actions == [123, "reaped"]
    assert result.status == "memory" and result.peak_rss_mb == 301


def test_rss_parent_still_measured_when_children_disappear(monkeypatch):
    def vanish(recursive):
        raise sandbox.psutil.NoSuchProcess(123)

    child = SimpleNamespace(children=vanish, memory_info=lambda: SimpleNamespace(rss=333 * 1024**2))
    monkeypatch.setattr(sandbox.psutil, "Process", lambda pid: child)
    assert sandbox._tree_rss_mb(123) == 333


def test_memory_address_space_limit(make_algo, tmp_path):
    algo = make_algo('''
x = bytearray(600 * 1024 * 1024)
json.dump({"objective_value": 1}, open(a.output, "w"))
''')
    r = run_algorithm(algo, "barnhart2000", TINY, time_limit=20, workdir=tmp_path / "w", memory_mb=400, mem_mode="as")
    assert r.status == "memory", (r.status, r.message, r.log_tail)


def test_tmp_limit_allows_exactly_64_mib(make_algo, tmp_path):
    algo = make_algo('''
with open(os.path.join(os.environ["TMPDIR"], "buffer"), "wb") as f:
    f.truncate(64 * 1024 * 1024)
json.dump({"objective_value": 1}, open(a.output, "w"))
''')
    run = run_algorithm(algo, "barnhart2000", TINY, workdir=tmp_path / "w")
    assert run.status == "ok" and run.tmp_bytes == 64 * 1024 * 1024


TMP_OVERFLOW = '''
tmp = os.environ["TMPDIR"]
os.mkdir(os.path.join(tmp, "nested"))
with open(os.path.join(tmp, "buffer"), "wb") as f:
    f.truncate(64 * 1024 * 1024)
with open(os.path.join(tmp, "nested", "extra"), "wb") as f:
    f.write(b"x")
'''


def test_tmp_overflow_kills_running_solver(make_algo, tmp_path):
    algo = make_algo(REJECT_ALL + TMP_OVERFLOW + "time.sleep(30)")
    run = run_algorithm(algo, "barnhart2000", TINY, time_limit=5, workdir=tmp_path / "w", mem_mode="none")
    assert run.status == "tmp_limit" and run.tmp_bytes == 64 * 1024 * 1024 + 1
    assert "/tmp" in run.message and "64 MiB" in run.message
    assert run.wall_s < 5


def test_tmp_overflow_at_exit_scores_zero_even_with_valid_solution(make_algo):
    public, private = _eval(make_algo(REJECT_ALL + TMP_OVERFLOW))
    assert public.status == "tmp_limit" and public.score == 0 and public.objective is None
    assert private.status == "skipped" and private.score == 0


def test_crash_and_no_solution(make_algo, tmp_path):
    r = run_algorithm(make_algo("raise ValueError('boom')", "c"), "barnhart2000", TINY, 10, workdir=tmp_path / "w1")
    assert r.status == "crash" and "boom" in r.message
    r = run_algorithm(make_algo("pass", "n"), "barnhart2000", TINY, 10, workdir=tmp_path / "w2")
    assert r.status == "no_solution"


def _eval(algo, **kw):
    p = load_problem("barnhart2000")
    insts = [p.instance("tiny_instance"), p.instance("large_instance_2")]
    return evaluate_problem(algo, p, insts, time_limit=kw.pop("time_limit", 10), **kw)


def test_feasible_scored(make_algo):
    rs = _eval(make_algo(REJECT_ALL))
    assert [r.status for r in rs] == ["feasible", "feasible"]
    tiny = rs[0]
    assert tiny.public and 0 < tiny.score < 1
    assert tiny.score == tiny.reference / tiny.objective


def test_infeasible_scores_zero(make_algo):
    algo = make_algo('''
inst = json.load(open(a.instance))
cs = inst["commodities"]["commodity_list"]
json.dump({"objective_value": 0, "commodities": [{"commodity_id": c["commodity_id"], "rejected": False,
           "path_arcs": []} for c in cs]}, open(a.output, "w"))
''')
    rs = _eval(algo, skip_after_public_failure=False)
    assert all(r.status == "infeasible" and r.score == 0 for r in rs)


def test_wrong_objective_rejected(make_algo):
    body = REJECT_ALL.replace('"objective_value": sum(', '"objective_value": 1.1 * sum(')
    rs = _eval(make_algo(body), skip_after_public_failure=False)
    assert all(r.score == 0 for r in rs)


def test_public_failure_skips_private(make_algo):
    algo = make_algo('''
if json.load(open(a.instance))["scale"] != "large":  # the tiny instance
    raise SystemExit(1)
''' + REJECT_ALL)
    rs = _eval(algo)
    assert rs[0].status == "crash"
    assert rs[1].status == "skipped" and rs[1].score == 0 and "public instance" in rs[1].message


def test_no_objective(make_algo):
    rs = _eval(make_algo('json.dump({"commodities": []}, open(a.output, "w"))'), skip_after_public_failure=False)
    assert all(r.status == "no_objective" for r in rs)


def test_missing_algorithm(tmp_path):
    rs = _eval(tmp_path)
    assert rs[0].status == "start_error" and rs[0].score == 0


def test_instance_readonly(make_algo, tmp_path):
    algo = make_algo('''
try:
    open(a.instance, "a")
    raise SystemExit(4)
except PermissionError:
    pass
json.dump({"objective_value": 1}, open(a.output, "w"))
''')
    if os.geteuid() == 0:  # root ignores permission bits
        return
    r = run_algorithm(algo, "barnhart2000", TINY, 10, workdir=tmp_path / "w")
    assert r.status == "ok"
    assert json.loads(Path(r.solution_path).read_text())["objective_value"] == 1


def test_capture_cross_device_move_readonly_algorithm(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence" / "case-0000"
    evidence.parent.mkdir(parents=True)
    real_rename = os.rename

    def fake_exdev(src, dst, *args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(src), None, str(dst))

    monkeypatch.setattr(ev_mod.os, "rename", fake_exdev)
    with ev_mod._capture(evidence) as opts:
        work = opts["work_root"] / "work"
        algo = work / "algorithm"
        sub = algo / "pkg"
        sub.mkdir(parents=True)
        (algo / "solve.py").write_text("print('ok')\n")
        (sub / "helper.py").write_text("X = 1\n")
        _make_readonly(algo)

    try:
        assert (evidence / "work" / "algorithm" / "solve.py").read_text() == "print('ok')\n"
        assert (evidence / "work" / "algorithm" / "pkg" / "helper.py").read_text() == "X = 1\n"
    finally:
        monkeypatch.setattr(ev_mod.os, "rename", real_rename)
        rmtree(evidence)


def test_partial_capture_retains_complete_source(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"

    def exdev(*args):
        raise OSError(errno.EXDEV, "cross-device")

    def partial(src, dst, **kwargs):
        dst.mkdir()
        (dst / "first").write_bytes((src / "first").read_bytes())
        raise OSError(errno.ENOSPC, "partial copy")

    monkeypatch.setattr(ev_mod.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(ev_mod.os, "rename", exdev)
    monkeypatch.setattr(ev_mod.shutil, "copytree", partial)
    with pytest.raises(OSError, match="partial copy"):
        with ev_mod._capture(evidence) as opts:
            work = opts["work_root"] / "work"
            work.mkdir()
            (work / "first").write_text("a")
            (work / "second").write_text("b")
    assert (work / "first").read_text() == "a"
    assert (work / "second").read_text() == "b"
    assert not list(evidence.iterdir())


def test_cross_device_capture_owns_only_its_staging_directory(tmp_path, monkeypatch):
    def exdev(*args):
        raise OSError(errno.EXDEV, "cross-device")

    monkeypatch.setattr(ev_mod.os, "rename", exdev)
    previous = tmp_path / ".work-partial"
    previous.mkdir()
    (previous / "marker").write_text("preserve")
    src = tmp_path / "source"
    src.mkdir()
    (src / "marker").write_text("new")
    ev_mod._move_work(src, tmp_path / "work")
    assert (previous / "marker").read_text() == "preserve"
    assert (tmp_path / "work/marker").read_text() == "new"
    assert set(tmp_path.iterdir()) == {previous, tmp_path / "work"}


def test_private_evaluation_cross_device_capture_end_to_end(make_algo, tmp_path, monkeypatch):

    algo = make_algo(REJECT_ALL)
    problem = load_problem("barnhart2000")
    inst = problem.instance("tiny_instance")
    private_root = tmp_path / "private-evidence"

    def fake_exdev(src, dst, *args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(src), None, str(dst))

    monkeypatch.setattr(ev_mod.os, "rename", fake_exdev)
    try:
        with ev_mod.private_evaluation(private_root):
            rows = evaluate_problem(algo, problem, [inst], time_limit=10, jobs=1)
        assert len(rows) == 1
        assert rows[0].status == "feasible", rows[0]
        captured_algo = private_root / "case-0000" / "work" / "algorithm" / "solve.py"
        assert captured_algo.is_file()
        assert (private_root / "case-0000" / "termination.json").is_file()
    finally:
        rmtree(private_root)
