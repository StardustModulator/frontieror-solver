"""Backend, evolutionary search and solver prompt contracts. No live model calls."""

import json
import os
import shutil
import signal
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab.agent import backends, prompts
from forlab.agent.backends import (
    BackendResult,
    ClaudeBackend,
    CodexBackend,
    FailoverBackend,
    MockBackend,
    make_backend,
)
from forlab.agent.evolution import CandidateRecord, EvolutionaryArchive, summarize_bottlenecks
from forlab.evaluate import InstanceEval

GUARD = "time_limit - max(3.5, 0.08 * time_limit)"


def mock_cli(monkeypatch, returncode=0, out="", err=""):
    proc = Mock(pid=12345, returncode=returncode)
    proc.communicate.return_value = (out, err)
    popen = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", popen)
    return popen


def test_codex_command_stdin_workdir_and_reply(tmp_path, monkeypatch):
    events = "\n".join([
        '{"type":"thread.started","thread_id":"thread-1"}',
        '{"type":"error","message":"rate limit, reconnecting"}',
        '{"type":"item.completed","item":{"type":"agent_message","text":"Starting"}}',
        '{"type":"item.completed","item":{"type":"command_execution","aggregated_output":"test output"}}',
        '{"type":"item.completed","item":{"type":"agent_message","text":"All done"}}',
        '{"type":"turn.completed","usage":{"input_tokens":123}}',
    ])
    popen = mock_cli(monkeypatch, 0, events, "diagnostic")
    which = Mock(return_value="/opt/bin/codex")
    monkeypatch.setattr(shutil, "which", which)
    prompt = 'Long prompt\n--help\n"quoted"'
    log = tmp_path / "agent.log"
    backend = CodexBackend(timeout_s=17)
    result = backend.run(prompt, tmp_path, log_path=log)

    which.assert_called_once_with("codex")
    cmd = popen.call_args.args[0]
    assert cmd == [
        "/opt/bin/codex", "exec", "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="xhigh"',
        "-s", "workspace-write", "--skip-git-repo-check", "--json", "-",
    ]
    options = popen.call_args.kwargs
    assert options["cwd"] == tmp_path and options["start_new_session"] is True and options["text"]
    assert options["stdin"] == options["stdout"] == options["stderr"] == subprocess.PIPE
    popen.return_value.communicate.assert_called_once_with(input=prompt, timeout=17)
    assert result.ok and not result.usage_limited and result.text == "All done" and result.session_id == "thread-1"
    assert events in log.read_text() and "diagnostic" in log.read_text()
    backend.run("continue", tmp_path, session_id=result.session_id)
    assert popen.call_args.args[0] == [*cmd[:-1], "resume", "thread-1", "-"]


def test_codex_fallback_binary_and_explicit_sandbox_bypass(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert make_backend("codex").command()[0] == "/home/box/.local/bin/codex"
    bypass = "--dangerously-bypass-approvals-and-sandbox"
    assert bypass not in make_backend("auto").primary.command()
    cmd = CodexBackend(bypass_sandbox=True).command()
    assert bypass in cmd and "-s" not in cmd and "workspace-write" not in cmd


def test_codex_custom_configuration_and_plain_reply(tmp_path, monkeypatch):
    popen = mock_cli(monkeypatch, out="plain reply\n")
    backend = CodexBackend(model="other", reasoning_effort="low", codex_bin="/opt/custom codex")
    result = backend.run("test", tmp_path)
    assert result.ok and result.text == "plain reply"
    assert popen.call_args.args[0][:6] == ["/opt/custom codex", "exec", "-m", "other", "-c", 'model_reasoning_effort="low"']
    assert backend.effort == backend.reasoning_effort == "low"


@pytest.mark.parametrize("exit_code,out,err,expected,limited", [
    (2, "", "bad option", "bad option", False),
    (1, '{"type":"thread.started","thread_id":"t"}\n{"type":"error","message":"quota exhausted"}',
     "CLI stopped", "quota exhausted", True),
    (1, "quota exhausted", "", "quota exhausted", True),
    (0, '{"type":"turn.failed","error":{"message":"rate limit"}}', "", "rate limit", True),
])
def test_codex_errors(tmp_path, monkeypatch, exit_code, out, err, expected, limited):
    mock_cli(monkeypatch, exit_code, out, err)
    result = CodexBackend().run("task", tmp_path)
    assert not result.ok and expected in result.error
    assert result.usage_limited is limited and result.raw["returncode"] == exit_code


@pytest.mark.parametrize("backend_type", [CodexBackend, ClaudeBackend])
@pytest.mark.parametrize("already_exited", [False, True])
def test_timeout_kills_group_and_reaps_process(tmp_path, monkeypatch, backend_type, already_exited):
    monkeypatch.setattr(shutil, "which", lambda name: name)
    popen = mock_cli(monkeypatch)
    proc = popen.return_value
    proc.communicate.side_effect = subprocess.TimeoutExpired([backend_type.name], 9, output=b"partial\xff", stderr=b"stalled")
    killpg = Mock(side_effect=ProcessLookupError if already_exited else None)
    monkeypatch.setattr(os, "killpg", killpg)
    log = tmp_path / "timeout.log"
    result = backend_type(timeout_s=9).run("task", tmp_path, log_path=log)
    assert popen.call_args.kwargs["start_new_session"] is True
    killpg.assert_called_once_with(proc.pid, signal.SIGKILL)
    proc.wait.assert_called_once_with()
    assert not result.ok and "timed out" in result.error and "9s" in result.error
    if backend_type is CodexBackend:
        assert "partial" in log.read_text() and "stalled" in log.read_text()


def test_failover_success_keeps_primary_session(tmp_path, monkeypatch):
    popen = mock_cli(monkeypatch, out="ok")
    fallback = MockBackend("example")
    backend = FailoverBackend(CodexBackend(), fallback)
    result = backend.run("task", tmp_path, session_id="codex-id")
    assert result.ok and result.text == "ok" and fallback.calls == 0
    assert "codex-id" in popen.call_args.args[0]
    assert backend.model == backend.primary.model


@pytest.mark.parametrize("failure,expected", [
    (subprocess.CompletedProcess([], 12, "", "failed"), "exit code 12"),
    (subprocess.TimeoutExpired(["codex"], 42), "timed out"),
    (FileNotFoundError("codex missing"), "codex missing"),
])
def test_failover_retries_once_and_resumes_with_right_provider(tmp_path, monkeypatch, failure, expected):
    run = Mock(side_effect=[failure])
    monkeypatch.setattr(backends, "_run_cli", run)
    fallback = ClaudeBackend()
    fallback.run = Mock(return_value=BackendResult("fixed", True, session_id="claude-id", cost_usd=0.2))
    backend = FailoverBackend(CodexBackend(timeout_s=42), fallback)
    result = backend.run("task", tmp_path, session_id="codex-id", log_path=tmp_path / "agent.log")
    fallback.run.assert_called_once_with("task", tmp_path, session_id=None, log_path=tmp_path / "agent.fallback.log")
    assert result.ok and result.text == "fixed" and result.cost_usd == 0.2
    assert expected in result.raw["primary_error"] and result.error is None
    assert backend.model == fallback.model and backend.effort == fallback.effort
    backend.run("continue", tmp_path, session_id=result.session_id)
    fallback.run.assert_called_with("continue", tmp_path, session_id="claude-id", log_path=None)
    run.assert_called_once()


def test_failover_both_fail_preserves_last_usage_limit(tmp_path):
    primary, fallback = CodexBackend(), ClaudeBackend()
    primary.run = Mock(side_effect=subprocess.CalledProcessError(3, ["codex"]))
    fallback.run = Mock(return_value=BackendResult("", False, usage_limited=True, error="quota reached"))
    result = FailoverBackend(primary, fallback).run("task", tmp_path)
    assert not result.ok and result.usage_limited
    assert "exit code 3" in result.error and "quota reached" in result.error
    primary.run.assert_called_once()
    fallback.run.assert_called_once()


@pytest.mark.parametrize("kind", ["auto", "failover"])
def test_backend_factory(kind):
    backend = make_backend(kind=kind, timeout_s=55, max_budget_usd=1.5, reasoning_effort="high",
                           model="custom-model", codex_bin="./custom", claude_model="other")
    assert isinstance(backend, FailoverBackend)
    assert isinstance(backend.primary, CodexBackend) and isinstance(backend.fallback, ClaudeBackend)
    assert backend.primary.codex_bin == "./custom"
    assert (backend.model, backend.effort) == ("custom-model", "high")
    assert backend.fallback.model == "other" and backend.fallback.max_budget_usd == 1.5
    assert backend.primary.timeout_s == backend.fallback.timeout_s == 55


def test_backend_factory_defaults_and_loop_compatibility():
    backend = make_backend("codex")
    assert isinstance(backend, CodexBackend)
    assert (backend.model, backend.effort) == ("gpt-6.3-astra", "xhigh")
    legacy = make_backend("auto", "task", "claude-opus-5-5", "medium", 19, None)
    assert legacy.primary.command() == backend.command()
    assert isinstance(make_backend("mock", "task"), MockBackend)
    claude = make_backend(name="claude", slug="task", model="custom", effort="low", timeout_s=9, max_budget_usd=2)
    assert isinstance(claude, ClaudeBackend) and claude.max_budget_usd == 2
    assert (claude.model, claude.effort, claude.timeout_s) == ("custom", "low", 9)
    with pytest.raises(ValueError, match="unknown backend"):
        make_backend("random")


def candidate(name, paradigm="exact_mip", dev=0.7, held=None, feasible=1.0, wall=0.5):
    return CandidateRecord(name, 1, paradigm, Path(name) / "solve.py", dev, held, feasible, wall)


def test_island_elites_migration_and_crossover():
    archive = EvolutionaryArchive()
    assert set(archive.islands) == {"exact_mip", "matheuristic", "metaheuristic"}
    assert archive.best_candidate() is None and archive.select_parents("exact_mip") == []
    a = candidate("a", dev=0.9)
    b = candidate("b", dev=0.8)
    c = candidate("c", "metaheuristic", dev=1.2)
    d = candidate("d", "matheuristic", dev=1.0)
    for record in [b, c, a, d, candidate("failed", dev=0.8, feasible=0.9)]:
        archive.add_candidate(record)
    assert archive.select_parents("exact_mip") == [a, b]
    assert archive.select_parents("exact_mip", k=1) == [a]
    assert archive.select_parents("exact_mip", cross_island=True) == [a, c]
    assert archive.select_parents("matheuristic") == [d, c]
    assert archive.select_parents("metaheuristic", k=0) == []
    assert len(archive.select_parents("metaheuristic", k=10)) == 5
    with pytest.raises(ValueError, match="duplicate"):
        archive.add_candidate(candidate("a", "metaheuristic"))
    with pytest.raises(ValueError, match="unknown paradigm"):
        archive.select_parents("unknown")


def test_archive_ranks_only_on_dev_even_with_legacy_held_out_flag():
    archive = EvolutionaryArchive()
    fast = candidate("fast", dev=0.9, held=0.0, wall=0.2)
    slow = candidate("slow", dev=0.9, held=0.6, wall=0.6)
    for record in [candidate("risky", dev=0.9, held=1.4, feasible=0.99), slow, fast]:
        archive.add_candidate(record)
    assert archive.best_candidate() == fast
    assert archive.best_candidate(use_held_out=True) == fast
    assert fast.rank(use_held_out=True) == fast.rank()
    assert archive.select_parents("exact_mip") == [fast, slow]
    unscored = candidate("no-holdout", dev=1.1, feasible=0.95)
    archive.add_candidate(unscored)
    assert archive.best_candidate() == unscored


def test_archive_json_round_trip_and_lineage():
    archive = EvolutionaryArchive()
    parents = [candidate("a"), candidate("b", "metaheuristic")]
    child = replace(candidate("child", "matheuristic", dev=0.8, held=0.1), generation=2, parent_ids=["a", "b"],
                    backend_name="codex", bottleneck_summary="slow repair", metadata={"seed": 42, "history": [1, 2]})
    for record in [*parents, child]:
        archive.add_candidate(record)
    data = json.loads(json.dumps(archive.to_dict(), allow_nan=False))
    restored = EvolutionaryArchive.from_dict(data)
    assert restored == archive and restored.best_candidate() == child
    assert restored.select_parents("exact_mip", k=1) == parents[:1]
    restored.add_candidate(candidate("later"))
    assert archive != restored
    data["islands"]["matheuristic"]["candidates"][0]["paradigm"] = "exact_mip"
    with pytest.raises(ValueError, match="different island"):
        EvolutionaryArchive.from_dict(data)


def test_bottlenecks_handle_live_and_saved_rows():
    feasible = InstanceEval("task", "large", False, "feasible", 0.75, 12, 9, None, 57, 0.95, 175)
    rows = [
        feasible, {"instance": "a", "status": "timeout", "runtime_s": 60},
        {"instance": "b", "status": "infeasible", "violations": ["bad load"], "time_share": 1},
        {"instance": "c", "status": "memory", "peak_rss_mb": 4050},
        {"instance": "d", "status": "feasible", "score": None},
    ]
    summary = EvolutionaryArchive().summarize_bottlenecks(rows, time_limit=60)
    assert "1/5 timed out" in summary and "0.0% on a" in summary
    assert "1 infeasible" in summary and "bad load" in summary
    assert "25.0%" in summary and "absolute gap 3 on large" in summary and "objective 12 vs reference 9" in summary
    assert "past the internal deadline" in summary
    assert "1 memory" in summary and "4050.0 MB on c" in summary
    # time_share=1 is a penalty for failures, never evidence of wall-clock pressure.
    assert "5.0% on large" in summarize_bottlenecks([feasible.to_dict(), rows[2]])
    assert "No scored" in summarize_bottlenecks([rows[-1]])
    assert "No evaluation" in summarize_bottlenecks([])


@pytest.mark.parametrize("name,terms", [
    ("combinatorial", ("ALNS", "HGS", "numba", "delta")),
    ("mixed_integer", ("NEVER import highspy and ortools", "pyscipopt", "CP-SAT", "reduced-cost", "column generation")),
    ("quadratic", ("QUBO", "MaxCut", "MIQP", "McCormick", "Fortet", "tabu")),
    ("stochastic", ("SAA", "L-shaped", "Benders", "scenario", "Wait-and-see")),
    ("robust_bilevel", ("KKT", "dualization", "cutting-plane", "column-and-constraint generation")),
])
def test_formulation_notes(name, terms):
    note = prompts.load_formulation_notes(name)
    assert all(term in note for term in terms)
    assert all(term in note for term in (GUARD, "solution.json", "os.replace", "temporary", "incumbent"))
    assert prompts.load_formulation_notes(name.replace("_", "-")) == note


def test_general_notes_and_unknown_formulation():
    general = prompts.load_formulation_notes()
    assert GUARD in general and "0.07*limit" not in general
    assert prompts.load_formulation_notes("../prompts") == general


@pytest.mark.parametrize("paradigm,term", [("exact_mip", "CP-SAT"), ("matheuristic", "fix-and-optimize"),
                                          ("metaheuristic", "ALNS")])
def test_paradigm_prompts(paradigm, term):
    prompt = prompts.build_paradigm_prompt(paradigm, "quadratic", base_prompt="task details")
    assert prompt.startswith("task details") and paradigm in prompt and term in prompt
    assert GUARD in prompt and "QUBO" in prompt and "os.replace(tmp, output)" in prompt


def test_evolution_prompts_and_held_out_isolation(tmp_path):
    a = replace(candidate("first", held=0.12345), solver_path=tmp_path / "repo" / "first" / "solve.py",
                bottleneck_summary="bad route", metadata={"private": "secret data"})
    b = candidate("second", "matheuristic")
    prompt = prompts.build_evolution_prompt([a, b], "slow pricing", "metaheuristic")
    assert all(s in prompt for s in ("crossover", "first/solve.py", "second/solve.py", "bad route", "slow pricing"))
    assert str(tmp_path) not in prompt
    assert "0.12345" not in prompt and "secret data" not in prompt
    assert "mutation" in prompts.build_evolution_prompt([a], "", "exact_mip")
    assert "Seed" in prompts.build_evolution_prompt([], "", "exact_mip")
    with pytest.raises(ValueError, match="unknown paradigm"):
        prompts.build_paradigm_prompt("unknown")


def test_prompt_contracts_and_synthesis():
    generator = prompts.build_generator_synthesis_prompt("sample", "public description", "input schema")
    checker = prompts.build_self_checker_prompt("sample", "public description", "input schema", "output schema")
    assert "generate(seed:" in generator and "large" in generator
    assert "output schema" in checker and "--result_path" in checker and "computed_objective_value" in checker
    for helper in (generator, checker):
        assert "sample" in helper and "public description" in helper and "input schema" in helper
    for prompt in (prompts.TASK, prompts.FEEDBACK, prompts.build_evolution_prompt([], "", "exact_mip"), generator, checker):
        for term in (GUARD, "time.monotonic()", "solution.json", "incumbent", "temporary", "os.replace(tmp, output)"):
            assert term in prompt
        assert "7%" not in prompt


@pytest.mark.parametrize("limit,deadline", [(10, 6.5), (60, 55.2), (300, 276)])
def test_advice_uses_internal_deadline(limit, deadline):
    row = InstanceEval("task", "sample", False, "feasible", None, 1, None, None, deadline - 0.1, 0.5, 100)
    assert prompts.advice_for([row], limit) == ""
    assert f"{deadline:g} s" in prompts.advice_for([replace(row, runtime_s=deadline + 0.1)], limit)
