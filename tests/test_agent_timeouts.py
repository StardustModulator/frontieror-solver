"""Offline solver timeouts, including isolated islands and multi-file seeds."""

import datetime as dt
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab.agent import loop
from forlab.agent.backends import MOCK_WATCHDOG, STUB, Backend, BackendResult
from forlab.evaluate import InstanceEval
from forlab.problems import Instance, Problem

TIMEOUT = BackendResult("", False, error="codex timed out after 2400s", session_id="expired")
OK = BackendResult("done", True, session_id="live")
SOLVER = MOCK_WATCHDOG + STUB


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.delenv("FORLAB_TIMEOUT_SAVE_ROOT", raising=False)
    monkeypatch.setenv("FORLAB_NO_PROMOTE", "1")
    cases = [Instance(name, tmp_path / f"{name}.json") for name in ("tiny_instance", "case_a", "case_b")]
    for i, case in enumerate(cases):
        case.path.write_text(json.dumps({"value": i}))
    problem = Problem("maxcut", tmp_path, "min", instances=cases)
    problem.checker.write_text("# offline checker")
    monkeypatch.setattr(loop, "load_problem", lambda *a, **kw: problem)
    (dev,), (held,) = loop.split_dev_held_out(cases)
    cfg = loop.AgentConfig(runs_root=tmp_path / "runs", out_root=tmp_path / "out", min_mem_mb=0,
                           held_out=0, ood_fallback=False, use_frozen_references=False, iterations=3)
    observations = []

    def evaluate(snapshot, problem, instances, **kwargs):
        observations.append((snapshot.name, [i.name for i in instances]))
        cost = {"iter-2": 50, "partner": 70}.get(snapshot.name, 100)
        return [InstanceEval(problem.slug, i.name, i.public, "feasible", 1, cost, 50, None, 1, 0.1, 10)
                for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)

    def run(edit, **options):
        backend = Backend()
        backend.run = Mock(side_effect=edit)
        result = loop.run_agent(problem.slug, replace(cfg, **options), backend)
        root = Path(result["workdir"])
        assert all(held.name not in call.args[0] for call in backend.run.call_args_list)
        return result, root, read(root / "history.json")

    return run, observations, dev.name, held.name


def test_island_timeout_persists_before_next_call_and_competes_normally(harness, tmp_path):
    run, observations, dev, held = harness
    workspaces = []

    def edit(prompt, workdir, **kwargs):
        workspaces.append(workdir)
        folder = workdir / "candidate"
        (folder / "solve.py").write_text(SOLVER + f"# child {len(workspaces)}")
        if len(workspaces) == 2:
            assert workdir != workspaces[0]
            (folder / "search.py").write_text("raise AssertionError('must never be imported')")
            return TIMEOUT
        if len(workspaces) == 3:
            assert not workspaces[1].exists()
            (saved,) = (tmp_path / "runs").glob("maxcut/*/timeout-candidates/iter-2")
            assert (saved / "candidate/search.py").is_file() and (saved / "timeout.json").is_file()
        return OK

    result, root, history = run(edit, evolutionary=True, iterations=1, population_size=3, confirm_all=True)
    assert result["stopped"] is None and result["iterations_run"] == 3
    assert result["best"]["iteration"] == 2 and result["promotion_locked"] and not result["promoted"]
    assert result["promotion_gates"]["gates"]["confirmation"]["passed"]
    assert observations == [(f"iter-{it}", ["tiny_instance", dev]) for it in (1, 2, 3)] + [("iter-2", [held])] * 3
    entry = history[1]
    assert entry["agent_timeout"] and entry["timed_out_candidate_evaluated"] and not entry["agent_ok"]
    assert [row["instance"] for row in entry["eval"]] == ["tiny_instance", dev]
    saved = root / "timeout-candidates/iter-2"
    metadata = read(saved / "timeout.json")
    assert metadata["iteration"] == 2 and metadata["changed"] and metadata["error"] == TIMEOUT.error
    assert dt.datetime.fromisoformat(metadata["timestamp"]).tzinfo
    assert metadata["solve_py_sha256"] == entry["solve_py_sha256"] == loop.sha256_file(saved / "candidate/solve.py")
    for name in ("solve.py", "search.py"):
        assert (saved / "candidate" / name).read_bytes() == (root / "iter-2" / name).read_bytes()
    assert not list(saved.rglob("*.pyc"))


def test_island_timeout_rejects_redirected_candidate_directory(harness, tmp_path):
    run, observations, _, _ = harness
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "solve.py").write_text(SOLVER + "# unrelated")
    calls = []

    def edit(prompt, workdir, **kwargs):
        calls.append(workdir)
        folder = workdir / "candidate"
        assert not list(folder.iterdir())
        if len(calls) == 2:
            folder.rename(workdir / "original")
            folder.symlink_to(outside)
            return TIMEOUT
        (folder / "solve.py").write_text(SOLVER)
        return OK

    result, root, history = run(edit, evolutionary=True, iterations=1, population_size=3)
    saved = root / "timeout-candidates/iter-2"
    assert result["stopped"] is None and len(calls) == 3
    assert history[1]["timeout_reason"] == read(saved / "timeout.json")["reason"] == "symlink"
    assert not (saved / "candidate").exists() and not (root / "iter-2").exists()
    assert all(name != "iter-2" for name, _ in observations)
    assert (outside / "solve.py").read_text() == SOLVER + "# unrelated"


@pytest.mark.parametrize("reason", ["unchanged", "compile_error", "missing_solve_py", "missing_candidate", "symlink"])
def test_skipped_timeout_resets_session_and_restores_last_good_package(harness, reason):
    run, observations, _, _ = harness
    sessions = []

    def edit(prompt, workdir, session_id, **kwargs):
        sessions.append(session_id)
        folder = workdir / "candidate"
        if len(sessions) == 1:
            (folder / "solve.py").write_text(SOLVER)
            return OK
        if len(sessions) == 2:
            if reason == "unchanged":
                (folder / "notes.txt").write_text("non-code edit")
            elif reason == "compile_error":
                (folder / "lib").mkdir()
                (folder / "lib/broken.py").write_text("def unfinished(")
            elif reason == "missing_solve_py":
                (folder / "solve.py").rename(folder / "draft.txt")
            elif reason == "missing_candidate":
                folder.rename(workdir / "draft")
            else:
                (folder / "redirect.py").symlink_to(workdir / "quicktest.py")
            return TIMEOUT
        assert list(folder.iterdir()) == [folder / "solve.py"]
        assert (folder / "solve.py").read_text() == SOLVER
        (folder / "solve.py").write_text(SOLVER + "# recovered")
        return OK

    result, root, history = run(edit)
    assert sessions == [None, "live", None] and result["stopped"] is None
    assert history[1]["agent_timeout"] and not history[1]["timed_out_candidate_evaluated"]
    assert history[1]["timeout_reason"] == reason and history[1]["eval"] is None
    assert not (root / "iter-2").exists() and all(name != "iter-2" for name, _ in observations)
    saved = root / "timeout-candidates/iter-2"
    metadata = read(saved / "timeout.json")
    assert metadata["reason"] == reason
    if reason == "unchanged":
        assert not metadata["changed"] and (saved / "candidate/notes.txt").is_file()
    elif reason == "compile_error":
        assert metadata["changed"] and (saved / "candidate/lib/broken.py").read_text() == "def unfinished("
    elif reason == "missing_solve_py":
        assert (saved / "candidate/draft.txt").read_text() == SOLVER
    else:
        assert not (saved / "candidate").exists()


@pytest.mark.parametrize("cooperative,copy_donor", [(False, False), (True, False), (True, True)])
def test_seed_helpers_and_timeout_match_against_all_parents(harness, tmp_path, monkeypatch, cooperative, copy_donor):
    run, _, _, held = harness
    override = tmp_path / "recovery"
    monkeypatch.setenv("FORLAB_TIMEOUT_SAVE_ROOT", str(override))
    seed = tmp_path / "initial"
    (seed / "__pycache__").mkdir(parents=True)
    (seed / "solve.py").write_text(SOLVER)
    (seed / "search.py").write_text("value = 1")
    (seed / "table.dat").write_bytes(b"\x00\xff")
    for name in ("provenance.json", "__pycache__/debug.py", "old.pyc"):
        (seed / name).write_text(held)
    (seed / "link.py").symlink_to(seed / "provenance.json")
    partner = tmp_path / "donor"
    partner.mkdir()
    (partner / "solve.py").write_text(SOLVER)
    (partner / "search.py").write_text("value = 3")

    def edit(prompt, workdir, **kwargs):
        assert (workdir / "partner").exists() == cooperative
        for folder in (workdir / "seed", workdir / "candidate"):
            assert {p.name for p in folder.iterdir()} == {"solve.py", "search.py", "table.dat"}
            assert (folder / "search.py").read_text() == "value = 1"
            assert (folder / "table.dat").read_bytes() == b"\x00\xff"
        helper = (workdir / "partner/search.py").read_text() if copy_donor else "value = 2"
        (workdir / "candidate/search.py").write_text(helper)
        return TIMEOUT

    result, root, (entry,) = run(edit, seed_from=str(seed), iterations=1, evolutionary=cooperative,
                                 partner_from=str(partner) if cooperative else None, population_size=1)
    assert entry["warm_started"] is not cooperative
    assert (root / "seed/search.py").read_text() == "value = 1"
    saved = override / "maxcut" / root.name / "timeout-candidates/iter-1"
    assert read(saved / "timeout.json")["changed"] is not copy_donor and not (root / "timeout-candidates").exists()
    assert entry["timed_out_candidate_evaluated"] is not copy_donor
    if copy_donor:
        assert entry["timeout_reason"] == "unchanged" and result["best"] is None
        assert not (root / "iter-1").exists()
    else:
        assert entry["identical_solve_py_inputs"] == (["seed", "partner"] if cooperative else ["seed"])
        assert (root / "iter-1/search.py").read_text() == "value = 2"


def test_consecutive_timeouts_preserve_seed_then_resume_recovered_edit(harness, tmp_path):
    run, _, _, _ = harness
    seed = tmp_path / "initial"
    seed.mkdir()
    (seed / "solve.py").write_text(SOLVER)
    (seed / "helper.py").write_text("value = 1")
    attempts = []

    def edit(prompt, workdir, session_id, **kwargs):
        assert session_id is None
        helper = workdir / "candidate/helper.py"
        attempts.append(helper.read_text())
        if len(attempts) == 2:
            (workdir / "candidate/solve.py").write_text("if")
        elif len(attempts) == 3:
            helper.write_text("value = 2")
        elif len(attempts) == 4:
            assert "Development evaluation" in prompt
            return OK
        return TIMEOUT

    result, root, history = run(edit, iterations=4, seed_from=str(seed))
    assert result["stopped"] is None and attempts == ["value = 1"] * 3 + ["value = 2"]
    assert [entry["timeout_reason"] for entry in history[:3]] == ["unchanged", "compile_error", None]
    assert history[2]["timed_out_candidate_evaluated"] and history[3]["parent_ids"] == ["iter-3"]
    assert len(list((root / "timeout-candidates").glob("*/timeout.json"))) == 3


@pytest.mark.parametrize("contaminated", ["helpers/search.py", "table.dat", "private_id.py"])
def test_contaminated_helper_withholds_whole_seed(tmp_path, contaminated):
    source = tmp_path / "initial"
    (source / "helpers").mkdir(parents=True)
    (source / "solve.py").write_text(SOLVER)
    (source / contaminated).write_bytes(b"" if "private_id" in contaminated else b"\xffprivate_id")
    with pytest.warns(UserWarning, match="Private identifier in seed"):
        loop._stage_seed(tmp_path, loop.AgentConfig(seed_from=str(source)), ["private_id"])
    assert not (tmp_path / "seed").exists()


@pytest.mark.parametrize("limited,stop", [(False, "backend_error"), (True, "usage_limit")])
def test_other_backend_failures_still_stop(harness, limited, stop):
    run, observations, _, _ = harness

    def edit(prompt, workdir, **kwargs):
        (workdir / "candidate/solve.py").write_text(SOLVER)
        return BackendResult("", False, usage_limited=limited, error="timed out / quota" if limited else "exit code 1")

    result, root, history = run(edit)
    assert len(history) == 1 and result["stopped"] == history[0]["stopped"] == stop
    assert not observations and not (root / "timeout-candidates").exists()
