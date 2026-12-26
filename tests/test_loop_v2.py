"""End-to-end agent tests. All model calls are local stand-ins."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab import paths
from forlab.agent import loop
from forlab.agent.backends import Backend, BackendResult, ClaudeBackend, CodexBackend, FailoverBackend, MockBackend
from forlab.agent.evolution import PARADIGMS, EvolutionaryArchive
from forlab.agent.loop import AgentConfig, run_agent
from forlab.agent.synthesis import assert_no_leakage, split_dev_held_out
from forlab.cli import main
from forlab.evaluate import InstanceEval
from forlab.problems import load_problem

SLUG = "barnhart2000"


def config(tmp_path, **kwargs):
    defaults = dict(backend="mock", iterations=2, time_limit=10, held_out=0, min_mem_mb=0, jobs=1,
                    runs_root=tmp_path / "runs", out_root=tmp_path / "algorithms")
    return AgentConfig(**(defaults | kwargs))


def read(path):
    return json.loads(path.read_text())


def artifacts(result):
    work = Path(result["workdir"])
    return work, read(work / "history.json"), read(Path(result["best"]["path"]) / "provenance.json")


class RecordingMock(MockBackend):
    def __init__(self):
        super().__init__(SLUG)
        self.prompts = []
        self.sessions = []
        self.parents = []

    def run(self, prompt, workdir, session_id=None, log_path=None):
        self.prompts.append(prompt)
        self.sessions.append(session_id)
        marker = workdir / "candidate" / "parent.txt"
        self.parents.append(marker.read_text() if marker.exists() else None)
        assert not (workdir / "heldout").exists()
        assert not (workdir / "synthesis").exists()
        result = super().run(prompt, workdir, session_id, log_path)
        marker.write_text(f"iter-{self.calls}")
        return result


def test_evolutionary_archive_and_elite_lineage(tmp_path):
    backend = RecordingMock()
    cfg = config(tmp_path, evolutionary=True, population_size=3, eval_instances=["tiny_instance"])
    result = run_agent(SLUG, cfg, backend)
    work, history, prov = artifacts(result)
    archive = EvolutionaryArchive.from_dict(read(work / "archive.json"))
    assert len(history) == 6
    assert [step["generation"] for step in history] == [1, 1, 1, 2, 2, 2]
    assert [step["paradigm"] for step in history] == list(PARADIGMS) * 2
    assert backend.sessions == [None] * len(history)
    assert "Seed this island" in backend.prompts[0]
    assert "targeted mutation" in backend.prompts[1]
    assert "Perform crossover" in backend.prompts[2]
    assert "Timeout margin" in backend.prompts[2]
    assert prov["paradigm"] == history[prov["iteration"] - 1]["paradigm"]
    assert prov["held_out_score"] is None
    for paradigm, island in archive.islands.items():
        assert len(island.candidates) == 2
        for record in island.candidates:
            assert record.paradigm == paradigm and record.backend_name == "mock"
            index = int(record.id.split("-")[1]) - 1
            assert Path(record.solver_path).is_file()
            assert Path(record.solver_path).with_name("parent.txt").read_text() == record.id
            assert record.parent_ids == history[index]["parent_ids"]
            assert backend.parents[index] == (record.parent_ids[0] if record.parent_ids else None)
            assert f"Solver paradigm `{paradigm}`" in backend.prompts[index]
            assert "Objective gap" in record.bottleneck_summary


def row(problem, inst, score, objective=None, reference=1.0, status="feasible"):
    return InstanceEval(problem.slug, inst.name, inst.public, status, score, objective, reference, None, 1, 0.1, 10)


@pytest.mark.parametrize("evolutionary", [False, True])
def test_only_dev_reaches_backend_and_held_out_picks_winner(tmp_path, monkeypatch, evolutionary):
    backend = RecordingMock()
    cfg = config(tmp_path, evolutionary=evolutionary, population_size=1, iterations=3)
    dev, held = split_dev_held_out(load_problem(SLUG).instances)
    held_names = [i.name for i in held]
    evaluations = []
    guard = Mock(wraps=assert_no_leakage)
    monkeypatch.setattr(loop, "assert_no_leakage", guard)

    def evaluate(snap, problem, instances, **kwargs):
        it = int(snap.name.split("-")[1])
        names = [i.name for i in instances]
        evaluations.append((it, names))
        if set(names) & set(held_names):
            assert names == held_names
            assert backend.calls == cfg.iterations
            return [row(problem, i, [0.1234, 0.9876, 0.5678][it - 1], 7654321) for i in instances]
        return [row(problem, i, [0.9, 0.2, 0.4][it - 1], 10) for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    result = run_agent(SLUG, cfg, backend)
    work, history, prov = artifacts(result)
    assert guard.call_count == len(backend.prompts) == 3
    assert backend.sessions == ([None] * 3 if evolutionary else [None, "mock-session", "mock-session"])
    assert [it for it, _ in evaluations] == [1, 2, 3, 1, 2, 3]
    for prompt, call in zip(backend.prompts, guard.call_args_list, strict=True):
        assert call.args == (prompt, held_names)
        assert all(value not in prompt for value in [*held_names, "0.1234", "0.9876", "0.5678", "7654321"])
    for record in [prov, *history]:
        assert record["public_instances"] == ["tiny_instance"]
        assert set(record["dev_instances"]) == {i.name for i in dev}
        assert record["held_out_instances"] == held_names
        assert set(record["dev_instances"]).isdisjoint(held_names)
    assert result["best"]["iteration"] == prov["iteration"] == 2
    assert (Path(result["best"]["path"]) / "parent.txt").read_text() == "iter-2"
    assert prov["dev_score"] == pytest.approx(0.2)
    assert prov["held_out_score"] == pytest.approx(0.9876)
    assert history[0]["dev_score"] > history[1]["dev_score"]
    if evolutionary:
        archive = EvolutionaryArchive.from_dict(read(work / "archive.json"))
        assert archive.best_candidate().id == "iter-2"
        assert archive.best_candidate(use_held_out=False).id == "iter-1"


def test_leaking_feedback_blocked_before_dispatch(tmp_path, monkeypatch):
    backend = RecordingMock()
    _, held = split_dev_held_out(load_problem(SLUG).instances)

    def evaluate(snap, problem, instances, **kwargs):
        rows = [row(problem, i, 1.0) for i in instances]
        rows[0].message = f"bad diagnostic /data/{held[0].name}.json"
        return rows

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    with pytest.raises(ValueError, match="held-out instance in feedback"):
        run_agent(SLUG, config(tmp_path), backend)
    assert backend.calls == 1


def test_frozen_generated_cases_are_separate_from_practice(tmp_path):
    cfg = config(tmp_path, held_out=2, eval_instances=["tiny_instance"], held_out_size="tiny")
    backend = RecordingMock()
    work, history, prov = artifacts(run_agent(SLUG, cfg, backend))
    practice = {p.stem for p in (work / "practice").glob("*.json")}
    frozen = {p.stem for p in (work / "heldout").glob("*.json")}
    assert len(frozen) == 2 and practice and frozen.isdisjoint(practice)
    assert set(prov["dev_instances"]) == practice
    assert set(prov["held_out_instances"]) == frozen
    assert all(set(e["held_out_instances"]) == frozen for e in history)
    for prompt in backend.prompts:
        assert_no_leakage(prompt, list(frozen))
    assert prov["held_out_score"] == 1.0


@pytest.fixture
def unseen(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TASKS", tmp_path / "tasks")
    monkeypatch.setattr(paths, "RUNS", tmp_path / "evaluation")
    root = paths.TASKS / "new_packet"
    (root / "instances").mkdir(parents=True)
    (root / "problem.json").write_text(json.dumps({
        "objective": "maximize", "description": "Maximize the number of selected items.",
        "instance_schema": {"n": "<int>", "weights": "<list[int], length n>"},
        "solution_schema": {"objective_value": "<float>", "selected": "<list[int]>"},
    }))
    (root / "instances" / "index.json").write_text(json.dumps([{"name": "sample", "file": "demo.json"}]))
    (root / "instances" / "demo.json").write_text(json.dumps({"n": 2, "weights": [3, 5]}))
    (root / "instances" / "secret_packet.json").write_text(json.dumps({"n": 1, "weights": [11]}))
    return root


class PacketBackend(Backend):
    name = "packet"

    def __init__(self):
        self.prompts = []

    def run(self, prompt, workdir, **kwargs):
        self.prompts.append(prompt)
        if "Write gen_instances.py" in prompt:
            (workdir / "gen_instances.py").write_text("""
def generate(seed, size="medium"):
    n = 10 if size == "medium" else 40
    return {"n": n, "weights": [seed] * n}
""")
        elif "Write self_checker.py" in prompt:
            (workdir / "self_checker.py").write_text("""
def check_decisions(instance, solution):
    count = len(solution["selected"])
    return count, [] if count <= instance["n"] else ["too many items"]
""")
        else:
            assert (workdir / "instances" / "demo.json").exists()
            assert not (workdir / "instances" / "secret_packet.json").exists()
            assert (workdir / "problem" / "feasibility_check.py").exists()
            assert (workdir / "problem" / "problem_description.txt").read_text().startswith("Maximize")
            assert not (workdir / "synthesis").exists()
            (workdir / "candidate" / "solve.py").write_text("""
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output") + 1])
out.write_text(json.dumps({"objective_value": 2, "selected": [0, 1]}))
""")
        return BackendResult("done", True, cost_usd=0.125)


def test_unseen_synthesizes_validated_stress_and_checks_real_solutions(unseen, tmp_path, monkeypatch):
    backend = PacketBackend()
    cfg = config(tmp_path, iterations=1, held_out=1)
    guard = Mock(wraps=assert_no_leakage)
    monkeypatch.setattr(loop, "assert_no_leakage", guard)
    result = run_agent(unseen.name, cfg, backend)
    work, _, prov = artifacts(result)
    assert len(backend.prompts) == guard.call_count == 3
    assert result["total_cost_usd"] == 0.375
    for prompt, call in zip(backend.prompts, guard.call_args_list, strict=True):
        assert call.args == (prompt, prov["held_out_instances"])
        assert_no_leakage(prompt, prov["held_out_instances"])
    assert prov["public_instances"] == ["sample"]
    assert "secret_packet" in prov["held_out_instances"]
    assert (work / "synthesis" / "gen_instances.py").exists()
    assert sorted(read(p)["n"] for p in (work / "synthesis").glob("*.json")) == [10, 40]
    assert sorted(read(p)["n"] for p in (work / "practice").glob("*.json")) == [10, 40]
    assert (work / "problem" / "feasibility_check.py").read_bytes() == (work / "self_checker.py").read_bytes()
    assert not (unseen / "feasibility_check.py").exists()
    rows = {r["instance"]: r for r in prov["eval"]}
    assert rows["sample"]["status"] == "feasible"
    assert rows["secret_packet"]["status"] == "infeasible"
    assert "too many items" in rows["secret_packet"]["violations"]
    assert prov["dev_score"] == 1.0
    assert prov["held_out_score"] == 0.5


def test_synthesis_usage_limit_stops_all_calls(unseen, tmp_path):
    backend = PacketBackend()
    backend.run = Mock(return_value=BackendResult("", False, usage_limited=True))
    result = run_agent(unseen.name, config(tmp_path), backend)
    assert result["stopped"] == "usage_limit" and not result["best"]
    assert backend.run.call_count == 1


def test_offline_synthesis_never_exposes_seed_independent_holdout(unseen, tmp_path):
    # With constant weights every permutation of the scaled vector yields the same case.
    (unseen / "instances" / "demo.json").write_text(json.dumps({"n": 2, "weights": [3, 3]}))
    cfg = config(tmp_path, iterations=1, held_out=1)
    work, _, prov = artifacts(run_agent(unseen.name, cfg))
    frozen = read(next((work / "heldout").glob("*.json")))
    assert frozen == read(next((work / "synthesis").glob("*_large.json")))
    assert {p.stem for p in (work / "practice").glob("*.json")} == set(prov["dev_instances"])
    assert [read(p)["n"] for p in (work / "practice").glob("*.json")] == [10]
    assert "Schema-only" in (work / "self_checker.py").read_text()


def test_repeated_runs_keep_previous_files_out_of_the_new_winner(tmp_path):
    cfg = config(tmp_path, iterations=1, eval_instances=["tiny_instance"])
    previous = cfg.out_root / SLUG
    previous.mkdir(parents=True)
    (previous / "old.py").write_text("# original")
    work, _, prov = artifacts(run_agent(SLUG, cfg))
    assert next(work.glob("previous-*/old.py")).read_text() == "# original"
    assert "old.py" not in prov["files"]


@pytest.mark.parametrize("direction,values", [("min", [8, 2, 1]), ("max", [2, 8, 16])])
def test_pairwise_rebases_previous_scores_ignoring_infeasible_objectives(tmp_path, monkeypatch, direction, values):
    problem = load_problem(SLUG)
    problem.direction = direction
    monkeypatch.setattr(loop, "load_problem", lambda slug: problem)

    def evaluate(snap, problem, instances, **kwargs):
        index = int(snap.name.split("-")[1]) - 1
        return [row(problem, i, None, values[index], None, "infeasible" if index == 2 else "feasible")
                for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    cfg = config(tmp_path, evolutionary=True, population_size=1, paradigms=("exact_mip",), iterations=3)
    backend = RecordingMock()
    work, history, prov = artifacts(run_agent(SLUG, cfg, backend))
    assert prov["iteration"] == 2
    assert [s["dev_score"] for s in history] == [0.25, 1.0, 0.0]
    assert [s["held_out_score"] for s in history] == [0.25, 1.0, 0.0]
    assert all(r["reference"] is None and r["score"] == 0.25 for r in history[0]["eval"])
    assert "dev score 0.2500" in backend.prompts[2]
    assert history[2]["parent_ids"][0] == "iter-2"
    archive = EvolutionaryArchive.from_dict(read(work / "archive.json"))
    assert archive.islands["exact_mip"].candidates[0].dev_score == 0.25


@pytest.mark.parametrize("kind", ["codex", "failover", "auto"])
def test_config_selects_codex_and_preserves_claude_settings(kind, tmp_path):
    backend = config(tmp_path, backend=kind, model="claude-custom", effort="low", agent_timeout_s=12,
                     codex_model="codex-custom", codex_effort="high", max_budget_usd=0.75).build_backend(SLUG)
    if kind != "codex":
        assert isinstance(backend, FailoverBackend)
        assert isinstance(backend.fallback, ClaudeBackend)
        assert (backend.fallback.model, backend.fallback.effort) == ("claude-custom", "low")
        assert backend.fallback.max_budget_usd == 0.75
        backend = backend.primary
    assert isinstance(backend, CodexBackend)
    assert (backend.model, backend.effort, backend.timeout_s) == ("codex-custom", "high", 12)
    default = AgentConfig(backend="codex").build_backend(SLUG)
    assert (default.model, default.effort) == ("gpt-6.3-astra", "xhigh")


def test_auto_loop_resumes_fallback_and_records_its_model(tmp_path, monkeypatch):
    primary = Mock(return_value=BackendResult("", False, error="unavailable"))
    fallback = RecordingMock()
    monkeypatch.setattr(CodexBackend, "run", primary)
    monkeypatch.setattr(ClaudeBackend, "run", fallback.run)
    cfg = config(tmp_path, backend="auto", model="fallback-model", effort="low", eval_instances=["tiny_instance"])
    _, _, prov = artifacts(run_agent(SLUG, cfg))
    primary.assert_called_once()
    assert fallback.sessions == [None, "mock-session"]
    assert (prov["backend"], prov["model"], prov["effort"]) == ("failover", "fallback-model", "low")


def test_public_failure_cannot_win_with_high_frozen_score(tmp_path, monkeypatch):
    def evaluate(snap, problem, instances, **kwargs):
        first = snap.name == "iter-1"
        return [row(problem, i, 0.0, status="timeout") if first and i.public else row(problem, i, 1.0 if first else 0.5)
                for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    _, history, prov = artifacts(run_agent(SLUG, config(tmp_path)))
    assert history[0]["held_out_score"] == history[0]["dev_score"] == 0.0
    assert prov["iteration"] == 2 and prov["held_out_score"] == 0.5


def test_agent_cli_forwards_search_flags(monkeypatch):
    run = Mock(return_value={"best": {"iteration": 1}})
    monkeypatch.setattr(loop, "run_agent", run)
    assert main(["agent", SLUG, "--backend", "auto", "--codex-model", "custom", "--codex-effort", "low",
                 "--evolutionary", "--population-size", "4", "--paradigms", "metaheuristic", "exact_mip"]) == 0
    slug, cfg = run.call_args.args
    assert slug == SLUG and cfg.evolutionary and cfg.population_size == 4
    assert cfg.paradigms == ("metaheuristic", "exact_mip")
    assert (cfg.backend, cfg.codex_model, cfg.codex_effort) == ("auto", "custom", "low")
