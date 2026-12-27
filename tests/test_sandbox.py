import json
import os
from pathlib import Path

from forlab.evaluate import evaluate_problem
from forlab.paths import TASKS
from forlab.problems import load_problem
from forlab.sandbox import run_algorithm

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
for _ in range(200):
    blocks.append(bytearray(20 * 1024 * 1024))
    time.sleep(0.02)
json.dump({"objective_value": 1}, open(a.output, "w"))
''')
    r = run_algorithm(algo, "barnhart2000", TINY, time_limit=20, workdir=tmp_path / "w", memory_mb=300, mem_mode="rss")
    assert r.status == "memory", (r.status, r.message)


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
    import errno
    from forlab import evaluate as ev_mod
    from forlab.sandbox import _make_readonly, rmtree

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


def test_private_evaluation_cross_device_capture_end_to_end(make_algo, tmp_path, monkeypatch):
    import errno
    from forlab import evaluate as ev_mod
    from forlab.sandbox import rmtree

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
