"""Offline integration checks with small synthetic round packets and the real sandbox CLI."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from forlab import paths
from forlab.agent.backends import BackendResult
from forlab.agent.synthesis import (
    assert_no_leakage,
    split_dev_held_out,
    synthesize_generator,
    synthesize_self_checker,
)
from forlab.evaluate import InstanceEval, evaluate_problem, summarize
from forlab.problems import Instance, available_slugs, load_problem
from forlab.sandbox import run_checker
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
    assert run_checker(checker, tiny, sample).feasible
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
    assert run_checker(checker, tiny, sample).objective == 5
    for bad in (dict(SAMPLE, objective_value=0), {"selected": [2], "objective_value": 7}):
        assert run_checker(checker, tiny, write_json(tmp_path / "bad.json", bad)).status == "infeasible"
    with pytest.warns(UserWarning, match="schema-only"):
        fallback = synthesize_self_checker(packet, tmp_path / "bad", FakeBackend(code.replace("return weight,", "return 0,")))
    assert run_checker(fallback, tiny, sample).feasible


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


def test_reference_free_evaluation_uses_local_checker(packet, make_algo):
    algo = make_algo(f'json.dump({SAMPLE!r}, open(a.output, "w"))')
    rows = evaluate_problem(algo, packet)
    assert all(r.status == "feasible" and r.score is None and r.objective == 5 for r in rows)
    assert all("unconfirmed" in r.message for r in rows)
    assert summarize(rows)["overall_mean_score"] is None
    bad = make_algo('json.dump({"objective_value": 1}, open(a.output, "w"))', "bad")
    assert [r.status for r in evaluate_problem(bad, packet)] == ["infeasible", "skipped"]


def test_starter_plugin_runs_bounded_helper(tmp_path, packet, monkeypatch, make_algo):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "starter_plugin"))
    from agent import main as plugin

    commands = []
    with monkeypatch.context() as patch:
        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            return SimpleNamespace(stdout='{"result":"ok"}', returncode=0)

        patch.setattr(plugin.subprocess, "run", fake_run)
        plugin._claude("prompt", tmp_path, {}, None)
    cmd = commands[0]
    assert "Bash" in cmd[cmd.index("--tools") + 1].split(",")
    assert "Bash(python3 quicktest.py:*)" in cmd and "Bash(python3:*)" not in cmd
    make_algo(f'assert a.time_limit == "20"\njson.dump({SAMPLE!r}, open(a.output, "w"))', "candidate")
    (tmp_path / "SLUG").write_text(packet.slug)
    (tmp_path / "quicktest.py").write_text(plugin.QUICKTEST)
    (tmp_path / "instances").mkdir()
    write_json(tmp_path / "instances" / "test.json", TINY)
    (tmp_path / "problem").mkdir()
    (tmp_path / "problem" / "feasibility_check.py").write_text(PUBLISHED)
    output = subprocess.check_output([sys.executable, "quicktest.py", "instances/test.json", "999"],
                                     text=True, cwd=tmp_path)
    assert '"feasible": true' in output
