"""Offline integration checks with small synthetic round packets and the real sandbox CLI."""

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import networkx as nx
import pytest

from forlab import paths
from forlab.agent import loop, synthesis
from forlab.agent.backends import MOCK_WATCHDOG, BackendResult, CodexBackend, FailoverBackend
from forlab.agent.synthesis import (
    assert_no_leakage,
    split_dev_held_out,
    synthesize_generator,
    synthesize_self_checker,
)
from forlab.evaluate import InstanceEval, evaluate_problem, summarize
from forlab.problems import Instance, available_slugs, load_problem
from forlab.sandbox import CheckResult, run_checker
from forlab.scoring import rank_candidates_pairwise, score_relative

TINY = {"n": 3, "weights": [2, 3, 7], "budget": 6,
        "costs": [[0, 1, 2], [1, 0, 3], [2, 3, 0]], "items": [{"id": i} for i in range(3)]}
ANNOTATED = {"n": "<int> Number of items", "weights": "<list[int], length n> Weights",
             "budget": "<int>", "costs": "<list[list[int]]>", "items": [{"id": "<int>"}]}
SOLUTION = {"objective_value": "<float> Total weight", "selected": "<list[int]> Selected items"}
SAMPLE = {"objective_value": 5, "selected": [0, 1]}


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def packet(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    root = tmp_path / "tasks" / "unseen"
    (root / "instance").mkdir(parents=True)
    (root / "problem_description.txt").write_text("Respect the maximum budget. Maximise total weight.")
    write_json(root / "instance_schema.json", ANNOTATED)
    write_json(root / "solution_schema.json", SOLUTION)
    write_json(root / "instance" / "tiny_instance.json", TINY)
    write_json(root / "instance" / "private_1.json", {"private": "secret"})
    return load_problem("unseen", root.parent)


def test_minimal_packet_and_public_markers(packet):
    assert available_slugs(packet.root.parent) == ["unseen"]
    assert packet.direction == "max"
    assert not packet.checker.exists()
    assert [(i.name, i.is_public, i.reference) for i in packet.instances] == [
        ("tiny_instance", True, None), ("private_1", False, None)]
    (packet.root / "problem_description.txt").write_text("Select items within the budget.")
    assert load_problem(packet.slug, packet.root.parent).direction == "min"
    write_json(packet.root / "metadata.json", {"direction": "maximize"})
    assert load_problem(packet.slug, packet.root.parent).direction == "max"


def test_starter_packet_with_public_index_and_nested_checker(tmp_path):
    root = tmp_path / "barnhart2000"  # Same slug as a benchmark must not import frozen CSV objectives.
    (root / "instances").mkdir(parents=True)
    write_json(root / "problem.json", {"objective": "maximize", "description": "Choose a subset.",
                                        "instance_schema": ANNOTATED, "solution_schema": json.dumps(SOLUTION)})
    write_json(root / "instances" / "test.json", TINY)
    write_json(root / "instances" / "index.json", [{"name": "public_case", "file": "test.json", "time_limit_s": 60}])
    write_json(root / "large_instance_1.json", TINY)
    p = load_problem(root.name, tmp_path)
    assert p.direction == "max" and p.text("problem_description.txt") == "Choose a subset."
    assert json.loads(p.text("instance_schema.json")) == ANNOTATED
    assert len(p.instances) == 2 and p.instance("public_case").is_public
    assert p.instance("large_instance_1").reference is None
    assert synthesize_self_checker(p, tmp_path / "stage2").is_file()
    (root / "checker").mkdir()
    published = root / "checker" / "feasibility_check.py"
    published.write_text("# published")
    assert p.checker == synthesize_self_checker(p, tmp_path / "stage1") == published


def run_generator(path, size, seed=42):
    return json.loads(subprocess.check_output(
        [sys.executable, "-I", str(path), "--size", size, "--seed", str(seed)], cwd=path.parent))


def test_offline_generator_scales_aligned_vectors_ids_and_matrix(packet, tmp_path):
    path = synthesize_generator(packet, tmp_path / "generated")
    assert path.name == "gen_instances.py"
    medium, large = (run_generator(path, size) for size in ("medium", "large"))
    assert 5 * TINY["n"] <= medium["n"] < large["n"] <= 50 * TINY["n"]
    assert run_generator(path, "medium") == medium
    assert run_generator(path, "medium", seed=7) != medium
    for size, data in (("medium", medium), ("large", large)):
        assert data == json.loads((path.parent / f"unseen_s42_{size}.json").read_text())
        n = data["n"]
        assert n == len(data["weights"]) == len(data["costs"])
        assert data["budget"] == 2 * n
        assert [item["id"] for item in data["items"]] == list(range(n))
        assert all(len(row) == n and row[i] == 0 for i, row in enumerate(data["costs"]))
        assert data["costs"] == [list(row) for row in zip(*data["costs"], strict=True)]
    assert "secret" not in path.read_text()


PUBLISHED = """
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
for name in ("instance_path", "solution_path", "result_path"):
    p.add_argument("--" + name, type=Path)
a = p.parse_args()
data, solution = json.loads(a.instance_path.read_text()), json.loads(a.solution_path.read_text())
assert data["n"] == len(data["weights"])
with open("probes.txt", "a") as f:
    print(data["n"], file=f)
feasible = solution.get("selected") == [0, 1] and solution["objective_value"] == sum(data["weights"][:2])
a.result_path.write_text(json.dumps({"feasible": feasible, "violations": [] if feasible else ["wrong selection"]}))
"""


def test_generator_exercises_published_checker_and_tiny_witness(packet, tmp_path):
    packet.checker.write_text(PUBLISHED)
    write_json(packet.root / "tiny_solution.json", SAMPLE)
    synthesize_generator(packet, tmp_path / "output")
    assert (packet.root / "probes.txt").read_text().split() == ["3", "15", "60"]
    write_json(packet.root / "tiny_solution.json", dict(SAMPLE, objective_value=123))
    with pytest.raises(ValueError, match="tiny"):
        synthesize_generator(packet, tmp_path / "bad")
    assert not (tmp_path / "bad" / "gen_instances.py").exists()


class FakeBackend:
    def __init__(self, source):
        self.source = source

    def run(self, prompt, workdir):
        assert "Maximise total weight" in prompt
        assert json.loads((workdir / "tiny_instance.json").read_text()) == TINY
        assert json.loads((workdir / "solution_schema.json").read_text()) == SOLUTION
        assert "private_1" not in prompt and not (workdir / "private_1.json").exists()
        if "gen_instances.py" in prompt:
            (workdir / "gen_instances.py").write_text(self.source)
            return BackendResult("written", True)
        return BackendResult("```python\n" + self.source + "\n```", True)


def test_backend_generator_and_rejected_malformed_candidate(packet, tmp_path):
    code = """
def generate(seed, size="medium"):
    n = 18 if size == "medium" else 30
    return {"n": n, "weights": [seed] * n, "budget": n, "costs": [[0] * n for _ in range(n)],
            "items": [{"id": i} for i in range(n)]}
"""
    path = synthesize_generator(packet, tmp_path / "good", FakeBackend(code))
    assert run_generator(path, "medium")["n"] == 18
    with pytest.warns(UserWarning, match="offline generator"):
        fallback = synthesize_generator(packet, tmp_path / "bad", FakeBackend(code.replace("[seed]", "['bad']")))
    assert run_generator(fallback, "medium")["n"] == 15


def test_json_schema_validation_and_bounds(packet, tmp_path):
    schema = {"type": "object", "properties": {"n": {"type": "integer", "maximum": 30},
              "weights": {"type": "array", "items": {"type": "integer", "minimum": 1}}},
              "required": ["weights", "n"]}
    write_json(packet.root / "instance_schema.json", schema)
    data = run_generator(synthesize_generator(packet, tmp_path / "ok"), "large")
    assert data["n"] == len(data["costs"]) == len(data["weights"]) == 30
    write_json(packet.instance("tiny_instance").path, dict(TINY, weights=[0, 1, 2]))
    with pytest.raises(ValueError, match="weights"):
        synthesize_generator(packet, tmp_path / "bad")


def test_conditional_fields_and_matrix_with_depot(packet, tmp_path):
    schema = {"n": "<int>", "customers": [{"id": "<int>", "pickup": "<int> Present only for pickups"}],
              "distances": "<list[list[int]], shape [n+1][n+1]>", "extra": {"limit": "<int>"},
              "coords": "<list[list[float]], shape [n][2]>"}
    write_json(packet.root / "instance_schema.json", schema)
    write_json(packet.instance("tiny_instance").path, {
        "n": 2, "customers": [{"id": 1}, {"id": 2, "pickup": 1}], "distances": TINY["costs"], "extra": None,
        "coords": [[1, 2], [3, 4]]})
    data = run_generator(synthesize_generator(packet, tmp_path / "gen"), "medium")
    assert data["extra"] is None
    assert len(data["distances"]) == data["n"] + 1 == 11
    assert all(len(row) == 11 for row in data["distances"])
    assert data["distances"][0].count(0) == 1
    assert len(data["coords"]) == 10 and all(len(point) == 2 for point in data["coords"])


def test_self_checker_offline_with_sample_and_invalid_decisions(packet, tmp_path):
    tiny = packet.instance("tiny_instance").path
    sample = write_json(packet.root / "sample_solution.json", SAMPLE)
    checker = synthesize_self_checker(packet, tmp_path / "local")
    assert checker.name == "self_checker.py" and not packet.checker.exists()
    verdict = tmp_path / "schema_verdict.json"
    result = run_checker(checker, tiny, sample, result_path=verdict)
    assert not result.feasible and result.status == "infeasible"
    assert json.loads(verdict.read_text())["schema_only"] is True
    for bad in ({"objective_value": 1}, dict(SAMPLE, selected=["0"]), dict(SAMPLE, selected=[False])):
        result = run_checker(checker, tiny, write_json(tmp_path / "bad.json", bad))
        assert result.status == "infeasible" and result.violations
    write_json(sample, dict(SAMPLE, selected="0"))
    with pytest.raises(ValueError, match="tiny tests"):
        synthesize_self_checker(packet, tmp_path / "bad")


def test_formal_solution_schema_and_no_sample(packet, tmp_path):
    write_json(packet.root / "solution_schema.json", {
        "type": "object", "required": ["selected", "objective_value"], "additionalProperties": False,
        "properties": {"selected": {"type": "array", "uniqueItems": True, "items": {"type": "integer", "minimum": 0}},
                       "objective_value": {"type": "number"}}})
    checker = synthesize_self_checker(packet, tmp_path / "check")
    tiny = packet.instance("tiny_instance").path
    for bad in (dict(SAMPLE, extra=1), dict(SAMPLE, selected=[-1]), dict(SAMPLE, selected=[2, 2])):
        assert run_checker(checker, tiny, write_json(tmp_path / "bad.json", bad)).status == "infeasible"


def test_backend_checker_recomputes_objective_and_checks_constraints(packet, tmp_path):
    code = """
def check_decisions(instance, solution):
    weight = sum(instance["weights"][i] for i in solution["selected"])
    return weight, ["over budget"] if weight > instance["budget"] else []
"""
    tiny = packet.instance("tiny_instance").path
    sample = write_json(packet.root / "sample_solution.json", SAMPLE)
    checker = synthesize_self_checker(packet, tmp_path / "model", FakeBackend(code))
    result = run_checker(checker, tiny, sample)
    assert result.feasible and result.objective == 5
    for bad in (dict(SAMPLE, objective_value=0), {"selected": [2], "objective_value": 7}):
        assert run_checker(checker, tiny, write_json(tmp_path / "bad.json", bad)).status == "infeasible"
    with pytest.warns(UserWarning, match="schema-only"):
        fallback = synthesize_self_checker(packet, tmp_path / "bad", FakeBackend(code.replace("return weight,", "return 0,")))
    assert not run_checker(fallback, tiny, sample).feasible


@pytest.mark.parametrize("with_sample", [True, False])
def test_numeric_mismatch_rejects_rubber_stamp(packet, tmp_path, with_sample):
    if with_sample:
        write_json(packet.root / "sample_solution.json", SAMPLE)
    write_json(packet.root / "solution_json_schema.json", {
        "type": "object", "required": ["objective_value", "selected"],
        "properties": {"objective_value": {"type": "integer", "minimum": 0, "maximum": 6},
                       "selected": {"type": "array", "items": {"type": "integer"}}}})
    backend = FakeBackend("def check_decisions(instance, solution):\n    return solution['objective_value'], []")
    with pytest.warns(UserWarning, match="numeric objective mismatch"):
        checker = synthesize_self_checker(packet, tmp_path / "local", backend)
    result_path = tmp_path / "result.json"
    result = run_checker(checker, packet.instance("tiny_instance").path, write_json(tmp_path / "ok.json", SAMPLE),
                         result_path=result_path)
    assert not result.feasible
    assert json.loads(result_path.read_text())["schema_only"] is True


@pytest.mark.parametrize("direction,best,worse", [
    ("min", 2, 4), ("maximize", 4, 2), ("minimize", -4, -2), ("max", -2, -4),
])
def test_relative_scores(direction, best, worse):
    assert score_relative(best, best, direction) == 1
    assert score_relative(worse, best, direction) == pytest.approx(0.5)
    assert score_relative(0, 0, direction) == 1
    for bad in (None, float("nan"), float("inf")):
        assert score_relative(bad, best, direction) == score_relative(best, bad, direction) == 0


@pytest.mark.parametrize("direction,a,b", [("min", 2.5 / 3, 1.75 / 3), ("max", 1.75 / 3, 2.5 / 3)])
def test_pairwise_ranking_uses_each_incumbent_and_common_denominator(direction, a, b):
    objectives = {"a": {"one": 2, "two": 4, "three": 2}, "b": {"one": 4, "two": 2, "three": 8},
                  "partial": {"one": 2}, "failed": {"two": float("nan"), "three": None}}
    result = rank_candidates_pairwise(objectives, direction)
    assert result == pytest.approx({"a": a, "b": b, "partial": (1 if direction == "min" else 0.5) / 3, "failed": 0})
    assert rank_candidates_pairwise({"x": {}, "y": {"missing": None}}, direction) == {"x": 0, "y": 0}
    assert rank_candidates_pairwise({}, direction) == {}


def test_split_deterministic_disjoint_and_no_leakage(tmp_path):
    private = [Instance(f"private_{i}", tmp_path / f"{i}.json") for i in range(10)]
    public = [Instance("tiny_instance", tmp_path / "tiny.json"), Instance("demo", tmp_path / "d", is_public=True)]
    original = private + public
    dev, held = split_dev_held_out(original)
    assert original == private + public
    assert (dev, held) == split_dev_held_out(original[::-1])
    assert held != split_dev_held_out(original, seed=101)[1]
    assert len(held) == 4 and set(dev).isdisjoint(held) and set(dev + held) == set(private)
    assert split_dev_held_out(public) == ([], [])
    assert split_dev_held_out(["tiny_instance", "hold"]) == ([], ["hold"])
    assert split_dev_held_out(private[:1]) == ([], private[:1])
    assert len(split_dev_held_out(private, 0, min_held_out=2)[1]) == 2
    with pytest.raises(ValueError):
        split_dev_held_out(private, 1.1)
    with pytest.raises(ValueError, match="duplicate"):
        split_dev_held_out([private[0], private[0]])
    names = [i.name for i in held]
    assert_no_leakage("\n".join(i.name for i in dev), names)
    with pytest.raises(ValueError, match="held-out"):
        assert_no_leakage(f"trace /input/{held[-1].name}.json", names)


def row(slug, name, score, public=False, status="feasible"):
    return InstanceEval(slug, name, public, status, score, None, None, None, 1.0, 0.1, 1.0)


def test_private_headline_and_equal_problem_weighting():
    rows = [row("a", "tiny_instance", 2.0), row("a", "extra_public", 1, True),
            row("a", "large_1", 0.5), row("a", "large_2", 0.25), row("b", "only", 1.0)]
    result = summarize(rows)
    a = result["problems"]["a"]
    assert a["mean_score"] == a["private_mean"] == 0.375
    assert a["instances"] == 2
    assert a["all_mean"] == 0.9375
    assert result["overall_mean_score"] == result["private_mean"] == 0.6875
    assert result["all_mean"] == pytest.approx(0.9688)
    assert summarize(rows[:1])["overall_mean_score"] == 2
    assert summarize([rows[0], row("a", "private", None)])["overall_mean_score"] is None


@pytest.mark.parametrize("status", ["crash", "infeasible"])
@pytest.mark.parametrize("skip", [True, False])
def test_public_failure_gates_headline_even_when_private_runs(packet, make_algo, skip, status):
    packet.checker.write_text(PUBLISHED)
    write_json(packet.instance("private_1").path, dict(TINY, private=True))
    packet.instances = [replace(inst, reference=5) for inst in packet.instances]
    failure = "raise RuntimeError('crash')" if status == "crash" else "solution['selected'] = []"
    algo = make_algo(f"""
solution = {SAMPLE!r}
if not json.load(open(a.instance)).get("private"):
    {failure}
json.dump(solution, open(a.output, "w"))
""")
    rows = evaluate_problem(algo, packet, skip_after_public_failure=skip)
    assert [r.status for r in rows] == [status, "skipped" if skip else "feasible"]
    result = summarize(rows)
    p = result["problems"][rows[0].problem]
    assert p["public_failed"] and not p["all_feasible"]
    assert result["overall_mean_score"] == p["mean_score"] == p["private_mean"] == 0


def test_explicit_public_flag_also_gates_private_instances(packet, make_algo):
    packet.instances = [packet.instances[1], replace(packet.instances[0], name="demo")]
    algo = make_algo("raise SystemExit(1)")
    rows = evaluate_problem(algo, packet)
    assert [(r.instance, r.status) for r in rows] == [("demo", "crash"), ("private_1", "skipped")]
    assert summarize(rows)["overall_mean_score"] == 0


def test_reference_free_evaluation_uses_local_checker(packet, make_algo, tmp_path):
    algo = make_algo(f'json.dump({SAMPLE!r}, open(a.output, "w"))')
    rows = evaluate_problem(algo, packet)
    assert [r.status for r in rows] == ["infeasible", "skipped"]
    assert "unverified" in rows[0].message and summarize(rows)["overall_mean_score"] == 0
    write_json(packet.instance("private_1").path, TINY)
    code = """def check_decisions(instance, solution):
    return sum(instance['weights'][i] for i in solution['selected']), []
"""
    checker = synthesize_self_checker(packet, tmp_path / "decisions", FakeBackend(code))
    rows = evaluate_problem(algo, packet, checker=checker)
    assert all(r.status == "feasible" and r.score is None and r.objective == 5 for r in rows)
    assert all("unconfirmed" in r.message for r in rows)
    assert summarize(rows)["overall_mean_score"] is None
    bad = make_algo('json.dump({"objective_value": 1}, open(a.output, "w"))', "bad")
    assert [r.status for r in evaluate_problem(bad, packet)] == ["infeasible", "skipped"]


@pytest.mark.parametrize("published,backend", [(True, "failover"), (False, "codex")])
def test_starter_plugin_delegates_to_v2_without_reference_files(packet, tmp_path, monkeypatch, published, backend):
    monkeypatch.syspath_prepend(str(paths.ROOT / "starter_plugin"))
    from agent import main as plugin

    checker = packet.root / "checker"
    checker.mkdir()
    (checker / "feasibility_check.py").write_text(PUBLISHED)
    (checker / "helpers.py").write_text("# public helper")
    for name in ("gurobi_code.py", "gurobi_solution.py", "gurobi_solution_1.json", "solution_logger.py"):
        (checker / name).write_text("private reference")
    (checker / "gurobi_solution").mkdir()
    (checker / "gurobi_solution" / "tiny_solution.json").write_text("private reference")
    (checker / "alias.py").symlink_to(checker / "gurobi_code.py")
    problem = SimpleNamespace(slug="unseen", objective="maximize", description="Choose items.",
                              instance_schema=json.dumps(ANNOTATED), solution_schema=json.dumps(SOLUTION),
                              solution_json_schema='{"type":"object"}',
                              checker=checker / "feasibility_check.py" if published else None,
                              instances=[SimpleNamespace(name="public_demo", path=packet.instances[0].path,
                                                         time_limit_s=17), packet.instances[1]])
    tools = SimpleNamespace(runs_dir=tmp_path / "runs", log=Mock(), save=Mock(return_value=None))

    def run(slug, cfg, backend):
        assert isinstance(cfg, loop.AgentConfig) and slug == problem.slug
        assert cfg.evolutionary and cfg.population_size == 2 and cfg.iterations == 2
        assert cfg.held_out == 3 and cfg.time_limit == 17
        assert cfg.agent_timeout_s == 12
        if published:
            assert isinstance(backend, FailoverBackend)
            backend = backend.primary
        assert isinstance(backend, CodexBackend) and backend.model == "custom-model"
        staged = load_problem(slug, tasks_dir=cfg.tasks_dir)
        assert staged.direction == "max" and staged.text("solution_json_schema.json") == problem.solution_json_schema
        assert [(i.name, i.public) for i in staged.instances] == [("public_demo", True)]
        assert staged.checker.is_file() == published
        if published:
            assert {p.name for p in staged.checker.parent.iterdir()} == {"feasibility_check.py", "helpers.py"}
        assert all("private" not in p.read_text() for p in staged.root.rglob("*") if p.is_file())
        winner = cfg.out_root / slug
        winner.mkdir(parents=True)
        (winner / "solve.py").write_text("# v2 winner")
        return {"best": {"path": str(winner), "summary": "done"}}

    engine = Mock(side_effect=run)
    monkeypatch.setattr(loop, "run_agent", engine)
    plugin.find_algorithm(problem, tools, dict(backend=backend, codex_model="custom-model", timeout_s=12,
                                               population_size=2, max_attempts=4, held_out=3))
    engine.assert_called_once()
    tools.save.assert_called_once_with("# v2 winner", add_data_loader=False)


def test_starter_stage_two_evolves_and_saves_the_audited_winner(packet, tmp_path, monkeypatch, make_algo):
    monkeypatch.syspath_prepend(str(paths.ROOT / "starter_plugin"))
    from agent import find_algorithm

    problem = SimpleNamespace(slug=packet.slug, objective="maximize", description=packet.text("problem_description.txt"),
                              instance_schema=packet.text("instance_schema.json"),
                              solution_schema=packet.text("solution_schema.json"), instances=packet.instances, checker=None)
    # Empty selection stays feasible on OOD variants whose weights exceed the budget.
    solver = make_algo('json.dump({"objective_value": 0, "selected": []}, open(a.output, "w"))') / "solve.py"
    calls = []

    def model_call(self, prompt, workdir, **kwargs):
        calls.append(prompt)
        assert "private_1" not in prompt
        if "Write gen_instances.py" in prompt:
            (workdir / "gen_instances.py").write_text("""
def generate(seed, size='medium'):
    n = 15 if size == 'medium' else 60
    return {'n': n, 'weights': [2, 3] + [seed] * (n - 2), 'budget': 6,
            'costs': [[0] * n for _ in range(n)], 'items': [{'id': i} for i in range(n)]}
""")
        elif "Write self_checker.py" in prompt:
            (workdir / "self_checker.py").write_text("""
def check_decisions(instance, solution):
    total = sum(instance['weights'][i] for i in solution['selected'])
    return total, ['over budget'] if total > instance['budget'] else []
""")
        else:
            assert (workdir / "problem" / "feasibility_check.py").is_file()
            assert not (workdir / "instances" / "private_1.json").exists()
            (workdir / "candidate" / "solve.py").write_text(MOCK_WATCHDOG + solver.read_text())
        return BackendResult("ok", True)

    monkeypatch.setattr(CodexBackend, "run", model_call)
    tools = SimpleNamespace(runs_dir=tmp_path / "runs", log=Mock(), save=Mock(return_value=None))
    find_algorithm(problem, tools, {"backend": "codex", "held_out": 1, "max_attempts": 2, "min_mem_mb": 0})
    assert len(calls) == 4
    winner = tools.runs_dir / "winners" / problem.slug
    tools.save.assert_called_once_with((winner / "solve.py").read_text(), add_data_loader=False)
    proof = json.loads((winner / "provenance.json").read_text())
    assert len(proof["dev_instances"]) >= 2 and len(proof["held_out_instances"]) >= 1
    unavailable = set(
        proof.get("unavailable_buckets")
        or (proof.get("synthesis_status") or {}).get("unavailable_buckets")
        or []
    )
    ood_held = [name for name in proof["held_out_instances"] if name.startswith("ood_")]
    assert len(ood_held) == 5 - len(unavailable)
    assert len(ood_held) >= 1
    assert not any(any(bucket in name for bucket in unavailable) for name in ood_held)
    assert all(row["status"] == "feasible" for row in proof["eval"])
    for prompt in calls:
        assert_no_leakage(prompt, proof["held_out_instances"])
    assert next(tools.runs_dir.rglob("archive.json")).is_file()


def test_starter_preserves_existing_submission_on_permanent_synthesis_failure(packet, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(paths.ROOT / "starter_plugin"))
    from agent import find_algorithm

    problem = SimpleNamespace(slug=packet.slug, instances=packet.instances, checker=None)
    tools = SimpleNamespace(runs_dir=tmp_path / "runs", log=Mock(), save=Mock())
    monkeypatch.setattr(loop, "run_agent", Mock(side_effect=synthesis.SynthesisError("checker timed out")))
    find_algorithm(problem, tools, {})
    tools.save.assert_not_called()
    assert "checker timed out" in tools.log.call_args.args[0]


def test_tour_reindexes_all_city_fields_with_the_same_mapping():
    problem = load_problem("fischetti1998")
    original = json.loads(problem.instance("tiny_instance").path.read_text())
    cities = range(1, original["n"] + 1)
    original["nodes"] = [{"city_id": i, "prize": original["prizes"][str(i)]} for i in cities]
    original["labels"] = {str(i): f"prize-{original['prizes'][str(i)]}" for i in cities}
    original["ids"] = list(cities)
    data = synthesis._scale_tour(original, 7, 5)
    assert data["ids"] == list(range(1, data["n"] + 1))
    assert len(data["nodes"]) == len(data["labels"]) == data["n"]
    for i, node in enumerate(data["nodes"], 1):
        assert node == {"city_id": i, "prize": data["prizes"][str(i)]}
        assert data["labels"][str(i)] == f"prize-{node['prize']}"


def assert_relations(slug, data):
    if slug == "fischetti1998":
        n = data["n"]
        assert data["prizes"].keys() == {str(i) for i in range(1, n + 1)}
        assert data["prizes"][str(data["depot"])] == 0
        times = data["travel_times"]
        assert len(times) == n * (n - 1) // 2
        assert all(times[f"({i},{j})"] > 0 for i in range(1, n) for j in range(i + 1, n + 1))
    elif slug == "hoffman1993":
        dims = data["dimensions"]
        rows, cols = dims["num_rows"], dims["num_cols"]
        columns = data["constraint_matrix_A"]["columns"]
        assert cols == len(columns) == len(data["cost_vector"]) == len(set(map(tuple, columns)))
        assert all(c and c == sorted(set(c)) for c in columns)
        assert set().union(*columns) == set(range(rows))
        assert dims["num_nonzeroes"] == sum(map(len, columns))
        assert dims["density_percent"] == pytest.approx(100 * dims["num_nonzeroes"] / (rows * cols), abs=0.01)
    elif slug == "cordeau2006":
        n, nodes = data["num_users"], data["nodes"]
        assert len(nodes) == data["num_nodes"] == 2 * n + 2
        assert [v["node_id"] for v in nodes] == list(range(2 * n + 2))
        assert nodes[0]["node_type"] == "origin_depot" and nodes[-1]["node_type"] == "destination_depot"
        for i in range(1, n + 1):
            a, b = nodes[i], nodes[i + n]
            assert a["node_type"] == "pickup" and b["node_type"] == "dropoff"
            assert a["user_id"] == b["user_id"] == i
            assert a["paired_node"] == i + n and b["paired_node"] == i
            assert 0 < a["load"] == -b["load"] <= data["vehicle_capacity"]
    elif slug == "barnhart2000":
        network = data["network"]
        graph = nx.DiGraph()
        graph.add_nodes_from(network["nodes"])
        graph.add_edges_from((a["from_node"], a["to_node"]) for a in network["arcs"])
        assert len(graph) == network["num_nodes"] and graph.number_of_edges() == network["num_arcs"]
        assert nx.is_strongly_connected(graph)
        orders = data["commodities"]["commodity_list"]
        assert len(orders) == data["commodities"]["num_commodities"]
        for c in orders:
            assert c["origin"] != c["destination"] and nx.has_path(graph, c["origin"], c["destination"])
    elif slug == "bodur2017":
        customers = data["num_customers"]
        assert customers == len(data["customers"])
        assert len(data["transportation_costs"]) == data["num_facilities"] == len(data["facilities"])
        assert all(len(row) == customers for row in data["transportation_costs"])
        assert len(data["scenarios"]) == data["num_scenarios"]
        assert sum(s["probability"] for s in data["scenarios"]) == pytest.approx(1)
        capacity = sum(f["capacity"] for f in data["facilities"])
        for i, scenario in enumerate(data["scenarios"]):
            assert scenario["id"] == i and len(scenario["demands"]) == customers
            assert min(scenario["demands"]) >= 0 and sum(scenario["demands"]) <= capacity
    elif slug == "nagy2015":
        n = data["num_customers"]
        assert [c["id"] for c in data["customers"]] == list(range(1, n + 1))
        assert all(0 < c[key] <= data["vehicle_capacity"] for c in data["customers"]
                   for key in ("delivery_demand", "pickup_demand"))
        points = [(v["x"], v["y"]) for v in [data["depot"], *data["customers"]]]
        assert len(set(points)) == n + 1
        assert data["distance_matrix"] == [[round(math.dist(a, b)) for b in points] for a in points]


@pytest.mark.parametrize("slug", ["bodur2017", "fischetti1998", "hoffman1993", "cordeau2006", "barnhart2000", "nagy2015"])
def test_unseen_real_packets_scale_with_feasible_witnesses(slug, tmp_path, monkeypatch):
    original = load_problem(slug)
    tiny = original.instance("tiny_instance")
    problem = replace(original, slug=f"u_{slug}", instances=[replace(tiny, reference=None)])
    probes = []

    def record(checker, instance, solution, **kwargs):
        assert "gurobi_solution" not in str(solution)
        verdict = run_checker(checker, instance, solution, **kwargs)
        probes.append((instance.stem, verdict.status))
        return verdict

    monkeypatch.setattr(synthesis, "run_checker", record)
    path = synthesize_generator(problem, tmp_path, timeout=5)
    assert probes == [("tiny", "feasible"), ("medium", "feasible"), ("large", "feasible")]
    digests = set()
    original_data = json.loads(tiny.path.read_text())
    schema = synthesis._schema(json.loads(problem.text("instance_schema.json")), original_data)
    for seed in (42, 43):
        previous = 0
        for size in ("medium", "large"):
            data = run_generator(path, size, seed)
            if seed == 42:
                assert data == json.loads((tmp_path / f"u_{slug}_s42_{size}.json").read_text())
            growth = synthesis._growth(original_data, data, schema)
            assert 5 <= growth <= 50 and growth > previous
            previous = growth
            assert_relations(slug, data)
            digests.add(hashlib.sha256(json.dumps(data, sort_keys=True).encode()).digest())
    assert len(digests) == 4


def test_disconnected_graph_rejected_before_reject_all_witness():
    problem = replace(load_problem("barnhart2000"), slug="u_barnhart2000")
    tiny = problem.instance("tiny_instance")
    broken = json.loads(tiny.path.read_text())
    broken["network"]["nodes"].append(broken["network"]["num_nodes"])
    broken["network"]["num_nodes"] += 1
    with pytest.raises(ValueError, match="disconnected"):
        synthesis._probe_published_checker(problem, tiny, {"medium": broken}, 5)


@pytest.mark.parametrize("status", ["infeasible", "checker_error", "timeout"])
def test_checker_failures_never_publish_synthetics(packet, tmp_path, monkeypatch, status):
    packet.checker.write_text(PUBLISHED)
    write_json(packet.root / "tiny_solution.json", SAMPLE)

    def fail_on_stress(checker, path, solution, **kwargs):
        if path.stem == "tiny":
            return run_checker(checker, path, solution, **kwargs)
        if status == "timeout":
            raise subprocess.TimeoutExpired("checker", 1)
        return CheckResult(status, False, ["rejected"], None, "probe failed")

    monkeypatch.setattr(synthesis, "run_checker", fail_on_stress)
    target = tmp_path / "failed"
    if status == "timeout":
        with pytest.warns(UserWarning, match="Retrying synthesis"), pytest.raises(ValueError, match="timed out"):
            synthesize_generator(packet, target)
    else:
        with pytest.raises(ValueError, match="rejected probe"):
            synthesize_generator(packet, target)
    assert not target.exists()


def test_retry_synthesis_on_checker_timeout(packet, tmp_path, monkeypatch):
    packet.checker.write_text(PUBLISHED)
    write_json(packet.root / "tiny_solution.json", SAMPLE)

    def bounded_checker(checker, path, solution, **kwargs):
        if json.loads(path.read_text())["n"] > 30:
            return CheckResult("checker_error", False, ["checker timed out"], None, "Checker timed out")
        return run_checker(checker, path, solution, **kwargs)

    monkeypatch.setattr(synthesis, "run_checker", bounded_checker)
    with pytest.warns(UserWarning, match="Retrying synthesis"):
        generator = synthesize_generator(packet, tmp_path / "retry")
    assert run_generator(generator, "large")["n"] == 18


def test_duplicate_backend_seed_and_existing_outputs(packet, tmp_path):
    source = """
def generate(seed, size="medium"):
    n = 18 if size == "medium" else 30
    return {"n": n, "weights": [9] * n, "budget": n, "costs": [[0] * n for _ in range(n)],
            "items": [{"id": i} for i in range(n)]}
"""
    target = tmp_path / "gen"
    with pytest.warns(UserWarning, match="duplicate"):
        path = synthesize_generator(packet, target, FakeBackend(source))
    previous = run_generator(path, "medium", seed=7)
    write_json(target / "unseen_s2_medium.json", previous)
    path = synthesize_generator(packet, target, seed=7)
    current = run_generator(path, "medium", seed=7)
    assert current != previous and current == json.loads((target / "unseen_s7_medium.json").read_text())
