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
from forlab.audit import audit_watchdog
from forlab.cli import main
from forlab.evaluate import InstanceEval
from forlab.problems import Instance, load_problem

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
        self.workdirs = []

    def run(self, prompt, workdir, session_id=None, log_path=None):
        self.prompts.append(prompt)
        self.sessions.append(session_id)
        self.workdirs.append(workdir)
        marker = workdir / "candidate" / "parent.txt"
        self.parents.append(marker.read_text() if marker.exists() else None)
        assert not (workdir / "heldout").exists()
        assert not (workdir / "synthesis").exists()
        result = super().run(prompt, workdir, session_id, log_path)
        marker.write_text(f"iter-{self.calls}")
        return result


@pytest.mark.parametrize("evolutionary", [False, True])
def test_configured_mock_warm_start_uses_the_right_initial_candidate(tmp_path, evolutionary):
    """Check the exact bytes sent for evaluation without executing any solver."""
    cfg = config(tmp_path, iterations=1, evolutionary=evolutionary)
    provider = cfg.build_backend(SLUG)
    work, snapshots = tmp_path / "workspace", tmp_path / "snapshots"
    (work / "candidate").mkdir(parents=True)
    (work / "seed").mkdir()
    snapshots.mkdir()
    seed = work / "seed/solve.py"
    seed.write_text("# previous placeholder")
    original = seed.read_bytes()
    fallback = (paths.ROOT / "fallbacks" / SLUG / "solve.py").read_bytes()
    sample = Instance("sample", tmp_path / "sample.json", is_public=True)
    sample.path.write_text("{}")
    observed = []

    def measure(snapshot, batch):
        observed.append((snapshot / "solve.py").read_bytes())
        return [InstanceEval(SLUG, i.name, True, "feasible", 1, 10, 10, None, 1, 0.1, 10) for i in batch]

    history, _, stopped = loop._search(
        cfg, loop._CheckedBackend(provider, []), work, snapshots, "Practice", "min", measure, [sample])
    assert stopped is None and seed.read_bytes() == original
    assert [e["warm_started"] for e in history] == ([True, False, False] if evolutionary else [True])
    if evolutionary:
        assert observed[0] == original
        assert observed[1] == observed[2]
    for source in observed[1:] if evolutionary else observed:
        assert source.endswith(fallback)
        assert audit_watchdog(source)["passed"]


def test_single_session_mock_preserves_resumed_candidate(tmp_path):
    provider = config(tmp_path).build_backend(SLUG)
    first = provider.run("initial", tmp_path)
    target = tmp_path / "candidate/solve.py"
    target.write_text("# session edit")
    provider.run("continue", tmp_path, session_id=first.session_id)
    assert target.read_text() == "# session edit"


@pytest.mark.parametrize("seeded", [False, True])
def test_mock_fills_each_fresh_island_and_preserves_local_parent(tmp_path, seeded):
    """Exercise the actual archive and workspace copies with synthetic measurements only."""
    backend = RecordingMock()
    work, snapshots = tmp_path / "workspace", tmp_path / "snapshots"
    (work / "candidate").mkdir(parents=True)
    snapshots.mkdir()
    if seeded:
        (work / "seed").mkdir()
        (work / "seed/solve.py").write_text("# fixture seed")
    cfg = config(tmp_path, evolutionary=True, population_size=3, formulation="quadratic")
    practice = Instance("practice", tmp_path / "practice.json")
    practice.path.write_text("{}")

    def measure(snapshot, batch):
        assert (snapshot / "solve.py").is_file()
        assert (snapshot / "parent.txt").read_text() == snapshot.name
        return [InstanceEval(SLUG, i.name, False, "feasible", 1, 10, 10, None, 1, 0.1, 10) for i in batch]

    history, candidates, stopped = loop._search(
        cfg, loop._CheckedBackend(backend, []), work, snapshots, "Practice", "min", measure, [practice])
    assert stopped is None
    assert backend.parents == [None, None, None, "iter-1", "iter-2", "iter-3"]
    assert list(candidates) == [f"iter-{i}" for i in range(1, 7)]
    assert [step["paradigm"] for step in history[:3]] == [step["paradigm"] for step in history[3:]]
    assert [step["identical_solve_py_inputs"] for step in history[3:]] == [
        ["iter-1"], ["iter-2"], ["iter-3"]]
    assert history[0]["identical_solve_py_inputs"] == (["seed"] if seeded else [])
    if not seeded:
        _assert_unseeded_lineage(work, history, backend)


def test_evolutionary_archive_and_elite_lineage(tmp_path):
    backend = RecordingMock()
    cfg = config(tmp_path, evolutionary=True, population_size=3, eval_instances=["tiny_instance"], formulation="quadratic")
    result = run_agent(SLUG, cfg, backend)
    work, history, prov = artifacts(result)
    _assert_unseeded_lineage(work, history, backend)
    assert prov["paradigm"] == history[prov["iteration"] - 1]["paradigm"]
    assert prov["held_out_score"] is not None
    assert all(name.startswith("ood_") for name in prov["held_out_instances"])


def _assert_unseeded_lineage(work, history, backend):
    archive = EvolutionaryArchive.from_dict(read(work / "archive.json"))
    assert len(history) == 6
    assert [step["generation"] for step in history] == [1, 1, 1, 2, 2, 2]
    assert [step["paradigm"] for step in history] == list(PARADIGMS) * 2
    assert backend.sessions == [None] * len(history)
    assert "Seed this island" in backend.prompts[0]
    assert all("QUBO" in prompt for prompt in backend.prompts)
    assert all("Seed this island" in prompt and "iter-1/solve.py" not in prompt
               for prompt in backend.prompts[:3])
    assert "iter-1/solve.py" in backend.prompts[3]
    assert "targeted mutation" in backend.prompts[3]
    assert "Timeout margin" in backend.prompts[3]
    assert backend.parents == [None, None, None, "iter-1", "iter-2", "iter-3"]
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
def test_only_dev_selects_winner_then_held_out_runs_once(tmp_path, monkeypatch, evolutionary):
    backend = RecordingMock()
    cfg = config(tmp_path, evolutionary=evolutionary, population_size=1, iterations=3, enforce_promotion_gates=False)
    dev, held = split_dev_held_out(load_problem(SLUG).instances)
    held_names = [i.name for i in held]
    evaluations = []
    guard = Mock(wraps=assert_no_leakage)
    monkeypatch.setattr(loop, "assert_no_leakage", guard)

    def evaluate(snap, problem, instances, **kwargs):
        it = int(snap.name.split("-")[1])
        names = [i.name for i in instances]
        evaluations.append((it, names))
        if set(names) & set(held_names) or any(n.startswith("ood_") and "_heldout_" in n for n in names):
            assert set(held_names) <= set(names)
            assert backend.calls == cfg.iterations
            return [row(problem, i, [0.1234, 0.9876, 0.5678][it - 1], 7654321) for i in instances]
        return [row(problem, i, [0.9, 0.2, 0.4][it - 1], 10) for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    result = run_agent(SLUG, cfg, backend)
    work, history, prov = artifacts(result)
    assert guard.call_count == len(backend.prompts) == 3
    assert backend.sessions == ([None] * 3 if evolutionary else [None, "mock-session", "mock-session"])
    dev_names = ["tiny_instance", *(i.name for i in dev)]
    for _it, names in evaluations[:3]:
        assert [n for n in names if not n.startswith("ood_")] == dev_names
        assert sum(n.startswith("ood_") and "_dev_" in n for n in names) == 5
    assert [it for it, _ in evaluations[:3]] == [1, 2, 3]
    assert len(evaluations) == 4 and evaluations[3][0] == 1
    assert set(held_names) <= set(evaluations[3][1])
    assert any(n.startswith("ood_") and "_heldout_" in n for n in evaluations[3][1])
    for prompt, call in zip(backend.prompts, guard.call_args_list, strict=True):
        assert call.args[0] == prompt
        assert set(held_names) <= set(call.args[1])
        assert all(value not in prompt for value in [*call.args[1], "0.1234", "0.9876", "0.5678", "7654321"])
    for record in [prov, *history]:
        assert record["public_instances"] == ["tiny_instance"]
        assert {i.name for i in dev} <= set(record["dev_instances"])
        assert sum(n.startswith("ood_") and "_dev_" in n for n in record["dev_instances"]) == 5
        assert set(record["dev_instances"]).isdisjoint(held_names)
    assert set(held_names) <= set(prov["held_out_instances"])
    assert any(n.startswith("ood_") for n in prov["held_out_instances"])
    assert result["best"]["iteration"] == prov["iteration"] == 1
    assert (Path(result["best"]["path"]) / "parent.txt").read_text() == "iter-1"
    assert prov["dev_score"] == pytest.approx(0.9)
    assert prov["held_out_score"] == pytest.approx(0.1234)
    assert history[0]["dev_score"] > history[1]["dev_score"]
    assert all(e["held_out_score"] is None and "held_out_instances" not in e for e in history)
    assert all(r["instance"] in dev_names or (r["instance"].startswith("ood_") and "_dev_" in r["instance"])
               for e in history for r in e["eval"])
    assert [r["instance"] for r in prov["eval"] if not r["instance"].startswith("ood_")] == dev_names + held_names
    if evolutionary:
        archive = EvolutionaryArchive.from_dict(read(work / "archive.json"))
        assert archive.best_candidate().id == "iter-1"
        assert archive.best_candidate().held_out_score is None


def test_exact_dev_tie_keeps_original_snapshot_across_islands(tmp_path, monkeypatch):
    class EditingBackend(RecordingMock):
        def run(self, prompt, workdir, **kwargs):
            assert not cfg.runs_root.exists()
            if self.calls:
                (workdir / "iter-1" / "parent.txt").write_text("modified later")
            return super().run(prompt, workdir, **kwargs)

    cfg = config(tmp_path, evolutionary=True, population_size=1, paradigms=("metaheuristic", "exact_mip"))
    _, held = split_dev_held_out(load_problem(SLUG).instances)

    def evaluate(snapshot, problem, instances, **kwargs):
        if instances == held:
            assert (snapshot / "parent.txt").read_text() == "iter-1"
        return [row(problem, inst, 0.7) for inst in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    result = run_agent(SLUG, cfg, EditingBackend())
    work, _, prov = artifacts(result)
    archive = EvolutionaryArchive.from_dict(read(work / "archive.json"))
    assert archive.best_candidate().id == "iter-1" and prov["iteration"] == 1
    assert (Path(result["best"]["path"]) / "parent.txt").read_text() == "iter-1"
    assert (work / "iter-1" / "parent.txt").read_text() == "iter-1"


def test_rescore_keeps_pairwise_and_official_scales_separate(tmp_path, monkeypatch):
    backend = RecordingMock()
    cfg = config(tmp_path, held_out=1, held_out_size="tiny", enforce_promotion_gates=False)
    _, frozen = loop._stress_plan(SLUG, cfg)

    def evaluate(snapshot, problem, instances, **kwargs):
        first = snapshot.name == "iter-1"
        rows = []
        for inst in instances:
            if inst.name == frozen[0].name:
                rows.append(row(problem, inst, 0.0, reference=None, status="infeasible"))
            elif inst.name.startswith("gen_"):
                rows.append(row(problem, inst, None, 8 if first else 2, reference=None))
            else:
                rows.append(row(problem, inst, 1.6 if first else 1.4))
        return rows

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    _, history, prov = artifacts(run_agent(SLUG, cfg, backend))
    # Pooling the two practice cases with the official scores would reverse the winner.
    assert [e["dev_scores"] for e in history] == [
        {"official": pytest.approx(1.6), "pairwise": 0.25},
        {"official": pytest.approx(1.4), "pairwise": 1.0},
    ]
    assert [e["dev_score"] for e in history] == pytest.approx([1.6, 1.4])
    assert prov["iteration"] == 1 and prov["held_out_score"] == pytest.approx(1.6)
    assert prov["held_out_scores"] == {"official": pytest.approx(1.6), "unreferenced_feasible_rate": 0.0}
    for result in history[0]["eval"]:
        if result["reference"] is None:
            assert result["score"] is None and result["pairwise_score"] == 0.25
        else:
            assert result["score"] == 1.6 and result["pairwise_score"] is None
    assert "official 1.6000, pairwise 1.0000" in backend.prompts[1]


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


def test_isolated_workspace_publishes_only_dev_artifacts(tmp_path):
    cfg = config(tmp_path, held_out=2, eval_instances=["tiny_instance"], held_out_size="tiny",
                 evolutionary=True, population_size=1)
    backend = RecordingMock()
    work, history, prov = artifacts(run_agent(SLUG, cfg, backend))
    workspace = backend.workdirs[0]
    assert set(backend.workdirs) == {workspace}
    assert workspace.name.startswith(f"forlab-work-{SLUG}-")
    assert not workspace.is_relative_to(paths.ROOT.resolve()) and not workspace.is_relative_to(cfg.runs_root)
    assert not workspace.exists()
    assert work.parent == cfg.runs_root / SLUG
    assert (work / "agent-1.log").exists() and (work / "prompt-2.md").read_text() == backend.prompts[1]
    practice = {p.stem for p in (work / "practice").glob("*.json")}
    frozen = set(prov["held_out_instances"])
    assert len(frozen) >= 2 and practice and frozen.isdisjoint(practice)
    assert sum(name.startswith("ood_") for name in frozen) == 5
    assert set(prov["dev_instances"]) == practice
    assert not (work / "heldout").exists()
    assert not any(p.stem in frozen for p in cfg.runs_root.rglob("*"))
    assert all("held_out_instances" not in e for e in history)
    for prompt in backend.prompts:
        assert_no_leakage(prompt, list(frozen))
        assert str(paths.ROOT.resolve()) not in prompt and str(workspace) not in prompt
    assert prov["held_out_score"] == 1.0
    assert prov["held_out_scores"] == {"unreferenced_feasible_rate": 1.0}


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
import argparse, json
from pathlib import Path
parser = argparse.ArgumentParser()
for flag in ("--problem", "--instance", "--output", "--time-limit"):
    parser.add_argument(flag, required=True)
out = Path(parser.parse_args().output)
out.write_text(json.dumps({"objective_value": 2, "selected": [0, 1]}))
""")
        return BackendResult("done", True, cost_usd=0.125)


def test_unseen_synthesizes_validated_stress_and_checks_real_solutions(unseen, tmp_path, monkeypatch):
    backend = PacketBackend()
    monkeypatch.setattr(paths, "TASKS", tmp_path / "different-tasks")
    cfg = config(tmp_path, iterations=1, held_out=1, tasks_dir=unseen.parent, enforce_promotion_gates=False)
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
    assert prov["config"]["tasks_dir"] == str(unseen.parent)
    assert "secret_packet" in prov["held_out_instances"]
    assert not list(work.rglob("secret_packet.json"))
    assert (work / "synthesis" / "gen_instances.py").exists()
    assert sorted(read(p)["n"] for p in (work / "synthesis").glob("*.json")) == [10, 40]
    practice_n = sorted(read(p)["n"] for p in (work / "practice").glob("*.json"))
    assert 10 in practice_n and 40 in practice_n
    assert any(p.stem.startswith("ood_") for p in (work / "practice").glob("*.json"))
    assert (work / "problem" / "feasibility_check.py").read_bytes() == (work / "self_checker.py").read_bytes()
    assert not (unseen / "feasibility_check.py").exists()
    rows = {r["instance"]: r for r in prov["eval"]}
    assert rows["sample"]["status"] == "feasible"
    assert rows["secret_packet"]["status"] == "infeasible"
    assert "too many items" in rows["secret_packet"]["violations"]
    assert prov["dev_score"] == 1.0
    assert prov["held_out_score"] is not None and prov["held_out_score"] < 1.0


def test_synthesis_usage_limit_stops_all_calls(unseen, tmp_path):
    backend = PacketBackend()
    backend.run = Mock(return_value=BackendResult("", False, usage_limited=True))
    result = run_agent(unseen.name, config(tmp_path), backend)
    assert result["stopped"] == "usage_limit" and not result["best"]
    assert backend.run.call_count == 1


def test_offline_synthesis_never_exposes_seed_independent_holdout(unseen, tmp_path):
    # With constant weights every permutation of the scaled vector yields the same case.
    (unseen / "instances" / "demo.json").write_text(json.dumps({"n": 2, "weights": [3, 3]}))
    cfg = config(tmp_path, iterations=1, held_out=1, enforce_promotion_gates=False)
    work, _, prov = artifacts(run_agent(unseen.name, cfg))
    assert any(name.endswith("_large") for name in prov["held_out_instances"])
    assert not (work / "heldout").exists()
    assert not list(work.rglob("*_large.json"))
    assert {p.stem for p in (work / "practice").glob("*.json")} == set(prov["dev_instances"])
    practice_files = list((work / "practice").glob("*.json"))
    assert any(p.stem.startswith("gen_") and read(p)["n"] == 10 for p in practice_files)
    assert any(p.stem.startswith("ood_") for p in practice_files)
    assert "Schema-only" in (work / "self_checker.py").read_text()


def test_repeated_runs_keep_previous_files_out_of_the_new_winner(tmp_path):
    cfg = config(tmp_path, iterations=1, eval_instances=["tiny_instance"])
    previous = cfg.out_root / SLUG
    previous.mkdir(parents=True)
    (previous / "old.py").write_text("# original")
    work, _, prov = artifacts(run_agent(SLUG, cfg))
    assert next(work.glob("previous-*/old.py")).read_text() == "# original"
    assert "old.py" not in prov["files"]


def test_repeat_run_keeps_previous_private_provenance_out_of_agent_runs(tmp_path):
    cfg = config(tmp_path, iterations=1, eval_instances=["tiny_instance"])
    previous = cfg.out_root / SLUG
    previous.mkdir(parents=True)
    (previous / "solve.py").write_text("# old solver")
    (previous / "provenance.json").write_text('{"held_out_instances": ["private_case"]}')
    run_agent(SLUG, cfg)
    assert not list(cfg.runs_root.rglob("provenance.json"))
    backup = next((tmp_path / "runs-backups").glob("previous-*"))
    assert read(backup / "provenance.json")["held_out_instances"] == ["private_case"]
    assert (backup / "solve.py").read_text() == "# old solver"


@pytest.mark.parametrize("existing", [False, True])
def test_audit_failure_never_installs_or_replaces_algorithm(tmp_path, existing):
    root = tmp_path / "algorithms"
    dest = root / SLUG
    if existing:
        dest.mkdir(parents=True)
        (dest / "solve.py").write_text("# original")
    src = tmp_path / "candidate"
    src.mkdir()
    (src / "solve.py").write_text("import gurobipy\n")
    with pytest.raises(ValueError, match="blocked commercial solver import: gurobipy"):
        loop.save_algorithm(SLUG, src, root, {})
    assert dest.exists() == existing
    if existing:
        assert (dest / "solve.py").read_text() == "# original"
    assert not list(tmp_path.glob("previous-*"))


@pytest.mark.parametrize("direction,values", [("min", [8, 2, 1]), ("max", [2, 8, 16])])
def test_pairwise_rebases_previous_scores_ignoring_infeasible_objectives(tmp_path, monkeypatch, direction, values):
    problem = load_problem(SLUG)
    problem.direction = direction
    monkeypatch.setattr(loop, "load_problem", lambda slug, tasks_dir: problem)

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
    assert all(s["held_out_score"] is None for s in history)
    assert prov["held_out_score"] == 1.0
    assert all(r["reference"] is None and r["score"] is None and r["pairwise_score"] == 0.25 for r in history[0]["eval"])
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


def test_public_failure_zeroes_dev_score_before_selection(tmp_path, monkeypatch):
    def evaluate(snap, problem, instances, **kwargs):
        first = snap.name == "iter-1"
        return [row(problem, i, 0.0, status="timeout") if first and i.public else row(problem, i, 1.0 if first else 0.5)
                for i in instances]

    monkeypatch.setattr(loop, "evaluate_problem", evaluate)
    _, history, prov = artifacts(run_agent(SLUG, config(tmp_path)))
    assert history[0]["held_out_score"] is None and history[0]["dev_score"] == 0.0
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
