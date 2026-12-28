"""Offline solver timeouts with real search, snapshotting, confirmation and promotion."""

import datetime as dt
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab.agent import loop
from forlab.agent.backends import MOCK_WATCHDOG, STUB, BackendResult, MockBackend
from forlab.evaluate import InstanceEval
from forlab.problems import Instance, Problem

SLUG = "nagy2015"
TIMEOUT = BackendResult("", False, error="codex timed out after 2400s", session_id="expired")
OK = BackendResult("ok", True, session_id="active")


@pytest.fixture
def search(tmp_path, monkeypatch):
    monkeypatch.delenv("FORLAB_TIMEOUT_SAVE_ROOT", raising=False)
    monkeypatch.delenv("FORLAB_NO_PROMOTE", raising=False)
    cases = []
    for index, name in enumerate(("tiny_instance", "case_one", "case_two")):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"index": index}))
        cases.append(Instance(name, path))
    problem = Problem(SLUG, tmp_path, "min", instances=cases)
    problem.checker.write_text("# offline checker")
    monkeypatch.setattr(loop, "load_problem", lambda *a, **kw: problem)
    cfg = loop.AgentConfig(iterations=3, held_out=0, ood_fallback=False, use_frozen_references=False,
                           min_mem_mb=0, runs_root=tmp_path / "runs", out_root=tmp_path / "out")
    (dev,), (held,) = loop.split_dev_held_out(cases, seed=cfg.split_seed)
    evaluations = []

    def measure(snapshot, problem, instances, **kwargs):
        evaluations.append((snapshot.name, [i.name for i in instances]))
        cost = {"iter-2": 80, "partner": 90, "donor2": 120}.get(snapshot.name, 100)
        return [InstanceEval(SLUG, i.name, i.public, "feasible", 1, cost, 100, None, 1, 0.1, 10)
                for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", measure)
    return cfg, dev.name, held.name, evaluations


def run(cfg, edit):
    backend = MockBackend(SLUG)
    backend.run = Mock(side_effect=edit)
    result = loop.run_agent(SLUG, cfg, backend)
    work = Path(result["workdir"])
    history = json.loads((work / "history.json").read_text())
    assert backend.run.call_count == len(history) == result["iterations_run"]
    return result, work, history


@pytest.mark.parametrize("mode", ["promote", "lock", "fail_watchdog"])
def test_fresh_island_timeout_enters_normal_selection_and_confirmation(search, monkeypatch, mode):
    cfg, dev, held, evaluations = search
    cfg.evolutionary = cfg.confirm_all = True
    cfg.iterations = 1
    if mode == "lock":
        monkeypatch.setenv("FORLAB_NO_PROMOTE", "1")
    save = Mock(wraps=loop.save_algorithm)
    monkeypatch.setattr(loop, "save_algorithm", save)
    calls = []
    source = ("" if mode == "fail_watchdog" else MOCK_WATCHDOG) + STUB

    def edit(prompt, workdir, **kwargs):
        assert held not in prompt
        calls.append(workdir)
        candidate = workdir / "candidate"
        if len(calls) == 3:
            assert not calls[1].exists()
            saved, = cfg.runs_root.glob(f"{SLUG}/*/timeout-candidates/iter-2")
            assert (saved / "candidate/solve.py").read_text() == source
            assert (saved / "timeout.json").is_file()
            assert not list(candidate.iterdir())
        if len(calls) == 2:
            assert workdir != calls[0]
            (candidate / "solve.py").write_text(source)
            (candidate / "search.py").write_text("raise RuntimeError('compile only')")
            return TIMEOUT
        (candidate / "solve.py").write_text(MOCK_WATCHDOG + STUB + f"# {len(calls)}")
        return OK

    out, work, history = run(cfg, edit)
    assert out["stopped"] is None and len(history) == 3
    entry = history[1]
    assert entry["agent_timeout"] and entry["timed_out_candidate_evaluated"] and not entry["agent_ok"]
    assert entry["session_id"] is None and entry["error"] == TIMEOUT.error
    saved = work / "timeout-candidates/iter-2"
    info = json.loads((saved / "timeout.json").read_text())
    assert info["changed"] and info["iteration"] == 2 and info["error"] == TIMEOUT.error
    assert dt.datetime.fromisoformat(info["timestamp"]).tzinfo
    assert info["solve_py_sha256"] == entry["solve_py_sha256"] == loop.sha256_file(saved / "candidate/solve.py")
    assert (work / "iter-2/search.py").read_bytes() == (saved / "candidate/search.py").read_bytes()
    assert not (work / "iter-2/timeout.json").exists() and not list(saved.rglob("*.pyc"))
    assert evaluations == [(f"iter-{it}", ["tiny_instance", dev]) for it in (1, 2, 3)] + [("iter-2", [held])] * 3
    assert held not in json.dumps(history) and held not in json.dumps(info)
    assert out["promoted"] == (mode == "promote")
    assert save.call_count == int(out["promoted"])
    if mode == "fail_watchdog":
        assert out["blocked_candidate"]["failed_gates"] == ["audit_compat"]
    else:
        assert out["promotion_gates"]["passed"] and out["best"]["iteration"] == 2
        if mode == "lock":
            assert out["promotion_locked"] and set(out["best"]) == {"iteration", "summary", "dev_score", "held_out_score"}
        else:
            assert (Path(out["best"]["path"]) / "solve.py").read_text() == source


@pytest.mark.parametrize("reason", ["unchanged", "compile_error", "missing_solve_py", "missing_candidate", "symlink"])
def test_linear_timeout_skips_unusable_edit_and_restarts_session(search, tmp_path, monkeypatch, reason):
    cfg, _, _, evaluations = search
    override = tmp_path / "rescued"
    monkeypatch.setenv("FORLAB_TIMEOUT_SAVE_ROOT", str(override))
    sessions = []

    def edit(prompt, workdir, session_id, **kwargs):
        sessions.append(session_id)
        folder = workdir / "candidate"
        if len(sessions) == 2:
            (folder / "notes.txt").write_text("non-code edit")
            if reason == "compile_error":
                (folder / "lib").mkdir()
                (folder / "lib/helper.py").write_text("def broken(")
            elif reason == "missing_solve_py":
                (folder / "solve.py").rename(folder / "unfinished.py")
            elif reason == "missing_candidate":
                folder.rename(workdir / "unfinished")
            elif reason == "symlink":
                (folder / "link.py").symlink_to(tmp_path / "case_one.json")
            return TIMEOUT
        if len(sessions) == 3:
            assert "Problem description" in prompt and "Development evaluation" in prompt
            assert [p.name for p in folder.iterdir()] == ["solve.py"]
            assert (folder / "solve.py").read_text().endswith("# 1")
        (folder / "solve.py").write_text(MOCK_WATCHDOG + STUB + f"# {len(sessions)}")
        return OK

    out, work, history = run(cfg, edit)
    assert out["stopped"] is None and sessions == [None, "active", None]
    assert all(name != "iter-2" for name, _ in evaluations) and not (work / "iter-2").exists()
    entry = history[1]
    assert entry["agent_timeout"] and not entry["timed_out_candidate_evaluated"] and entry["eval"] is None
    saved = override / SLUG / work.name / "timeout-candidates/iter-2"
    assert Path(entry["timeout_dir"]) == saved and not (work / "timeout-candidates").exists()
    info = json.loads((saved / "timeout.json").read_text())
    assert info["skip_reason"] == entry["timeout_skip_reason"] == reason
    assert info["changed"] == (reason == "compile_error")
    if reason in ("symlink", "missing_candidate"):
        assert not (saved / "candidate").exists()
    else:
        assert (saved / "candidate/notes.txt").read_text() == "non-code edit"
    if reason == "compile_error":
        assert (saved / "candidate/lib/helper.py").read_text() == "def broken("


@pytest.mark.parametrize("same_helpers", [False, True])
def test_cooperative_timeout_matching_another_parent_is_skipped(search, make_algo, same_helpers):
    cfg, _, _, evaluations = search
    cfg.evolutionary = True
    cfg.iterations, cfg.population_size = 1, 2
    seed = make_algo("# shared launcher", "base")
    partner = make_algo("# shared launcher", "partner")
    (seed / "search.py").write_text("x = 1")
    (partner / "search.py").write_text("x = 1" if same_helpers else "x = 2")
    cfg.seed_from, cfg.partner_from = str(seed), str(partner)
    calls = []

    def edit(prompt, workdir, **kwargs):
        calls.append(workdir)
        folder = workdir / "candidate"
        if len(calls) == 1:
            assert (workdir / "partner").exists() == (not same_helpers)
            assert (folder / "search.py").read_text() == "x = 1"
            if not same_helpers:
                (folder / "search.py").write_bytes((workdir / "partner/search.py").read_bytes())
            return TIMEOUT
        assert not list(folder.iterdir())
        (folder / "solve.py").write_text(MOCK_WATCHDOG + STUB)
        return OK

    out, work, (first, second) = run(cfg, edit)
    assert out["stopped"] is None
    assert first["warm_started"] == same_helpers and first["timeout_skip_reason"] == "unchanged"
    assert not first["timed_out_candidate_evaluated"] and second["eval"]
    assert not any(name == "iter-1" for name, _ in evaluations)
    assert (work / "timeout-candidates/iter-1/candidate/search.py").read_bytes() == (partner / "search.py").read_bytes()


@pytest.mark.parametrize("island", [False, True])
def test_timeout_with_only_seed_helper_changed(search, make_algo, island):
    cfg, _, held, _ = search
    cfg.iterations = cfg.population_size = 1
    seed = make_algo("import tight")
    cfg.seed_from = str(seed)
    (seed / "tight.py").write_text("x = 1")
    (seed / "data.txt").write_text("regular sibling")
    (seed / "provenance.json").write_text(held)
    (seed / "alias.py").symlink_to(seed / "provenance.json")
    (seed / "__pycache__").mkdir()
    (seed / "__pycache__/cache").write_text(held)
    (seed / "stale.pyc").write_text(held)
    if island:
        cfg.evolutionary = True
        cfg.partner_from = str(make_algo("# partner", "first"))
        cfg.donor_from = str(make_algo("# donor", "second"))

    def edit(prompt, workdir, **kwargs):
        assert held not in prompt
        for name in ("seed", "candidate"):
            folder = workdir / name
            assert {p.name for p in folder.iterdir()} == {"solve.py", "tight.py", "data.txt"}
            assert (folder / "tight.py").read_text() == "x = 1"
        (workdir / "candidate/tight.py").write_text("x = 2")
        return TIMEOUT

    out, work, (entry,) = run(cfg, edit)
    assert out["stopped"] is None and entry["timed_out_candidate_evaluated"]
    assert entry["solve_py_sha256"] == entry["input_sha256"]["seed"]
    assert (work / "seed/tight.py").read_text() == (seed / "tight.py").read_text() == "x = 1"
    assert (work / "iter-1/tight.py").read_text() == "x = 2"


@pytest.mark.parametrize("name,data", [("search.py", "# private_case"), ("private_case.txt", "data")])
def test_contaminated_helper_withholds_entire_seed(tmp_path, make_algo, name, data):
    seed = make_algo("import search")
    (seed / name).write_text(data)
    with pytest.warns(UserWarning, match="Private identifier in seed"):
        loop._stage_seed(tmp_path, loop.AgentConfig(seed_from=str(seed)), ["private_case"])
    assert not (tmp_path / "seed").exists()


@pytest.mark.parametrize("limited", [False, True])
def test_other_backend_failures_still_stop(search, limited):
    cfg, _, _, evaluations = search

    def edit(prompt, workdir, **kwargs):
        (workdir / "candidate/solve.py").write_text(STUB)
        return BackendResult("", False, usage_limited=limited, error=TIMEOUT.error if limited else "codex failed")

    out, work, history = run(cfg, edit)
    assert out["stopped"] == ("usage_limit" if limited else "backend_error")
    assert len(history) == 1 and not evaluations and not (work / "timeout-candidates").exists()
