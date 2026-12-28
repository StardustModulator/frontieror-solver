"""Generated fixtures only. Never use historical evaluation inputs."""

import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from forlab import evaluate
from forlab.agent import loop, prompts, synthesis
from forlab.agent.backends import BackendResult
from forlab.generators import inventory_tree as tree
from forlab.generators import perishable
from forlab.problems import Instance, Problem


def ordinary(seed):
    data = perishable.generate(seed, 3)
    data.update(days=6, demand=data["demand"][:126])
    for key in ("regular_capacity", "express_capacity"):
        data[key] = data[key][:6]
    assert tree.shape(data) == tree.ORDINARY
    return data


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    sample = Instance("public", tmp_path / "public.json", is_public=True)
    sample.path.write_text(json.dumps(ordinary(0)))
    problem = Problem("stocksim2026", tmp_path, "min", instances=[sample])
    problem.checker.write_text("# mock checker")
    (tmp_path / "instance_schema.json").write_text("{}")
    monkeypatch.setattr(synthesis, "OOD_BUCKETS", ("scale_up",))
    monkeypatch.setattr(synthesis, "_call_generate", lambda source, seed, scale, timeout, regime: ordinary(seed))
    seen = []

    def certify(task, data, policy, timeout):
        assert task == problem and policy == perishable.witness(data)
        seen.append(tree.shape(data))
        return True

    monkeypatch.setattr(synthesis, "_checker_accepts", certify)

    def generate(folder, seed=42, previous=None):
        reserved = set()
        suite = synthesis.synthesize_ood_suite(
            problem, tmp_path / folder, seed=seed, gen_source="def generate(seed, regime, scale): pass",
            reserved_digests=reserved, previous_digests=previous)
        assert not suite.unavailable_buckets and len(suite.dev) == len(suite.held_out) == 1
        # Inspect the digests and checker observations only.
        return reserved - {synthesis._digest(ordinary(0))}

    return generate, seen


def test_true_scale_pair_reproducible_distinct_and_fresh(inventory):
    generate, seen = inventory
    first = generate("a")
    assert len(first) == 2 and seen == [tree.Shape(8, 80)] * 2
    assert tree.Shape(8, 80).cells == 20_400
    assert generate("b") == first
    assert first.isdisjoint(generate("c", previous=first))
    assert first.isdisjoint(generate("d", seed=41))


@pytest.mark.parametrize("size", [tree.Shape(6, 220), tree.Shape(9, 40), tree.Shape(7, 99), tree.Shape(9, 101)])
def test_insufficient_or_excess_growth_rejected(size):
    with pytest.raises(ValueError, match="both axes"):
        tree.require_growth(size)


@pytest.mark.parametrize("fault", ["checker", "partial", "ignored", "ragged", "schema", "overflow"])
def test_incomplete_growth_aborts_before_publication(inventory, monkeypatch, tmp_path, fault):
    generate, _ = inventory
    if fault == "checker":
        monkeypatch.setattr(synthesis, "_checker_accepts", lambda *a: False)
    elif fault == "partial":
        answers = iter([True, False, False, False, False])
        monkeypatch.setattr(synthesis, "_checker_accepts", lambda *a: next(answers))
    elif fault == "ignored":
        monkeypatch.setattr(tree, "expand_tree", lambda data, *a: data)
    elif fault == "schema":
        (tmp_path / "instance_schema.json").write_text('{"properties":{"days":{"maximum":6}}}')
    else:
        data = ordinary(1)
        if fault == "ragged":
            data["demand"][-1].pop()
        else:
            data["cold_capacity"] = 0
        monkeypatch.setattr(synthesis, "_call_generate", lambda *a, **kw: data)
    with pytest.raises(synthesis.SynthesisError, match="scale_up"):
        generate("unavailable")
    assert not list((tmp_path / "unavailable/dev").iterdir())


def test_other_schema_uses_original_generator_path(tmp_path, monkeypatch):
    item = Instance("public", tmp_path / "sample.json", is_public=True)
    item.path.write_text('{"n":1,"costs":[1]}')
    (tmp_path / "instance_schema.json").write_text("{}")
    problem = Problem("other", tmp_path, "min", instances=[item])
    monkeypatch.setattr(synthesis, "OOD_BUCKETS", ("scale_up",))
    monkeypatch.setattr(synthesis, "_call_generate", lambda src, seed, *a, **kw: dict(n=2, costs=[1, seed]))
    monkeypatch.setattr(synthesis, "_certify_ood_instance", lambda *a, **kw: True)
    suite = synthesis.synthesize_ood_suite(problem, tmp_path / "output",
                                           gen_source="def generate(seed, regime, scale): pass")
    assert len(suite.dev) == len(suite.held_out) == 1


def test_inventory_history_uses_only_manifests(tmp_path):
    previous = tmp_path / ".evaluation-private/stocksim2026/old"
    previous.mkdir(parents=True)
    with pytest.raises(ValueError, match="history"):
        loop._previous_case_digests(tmp_path, "stocksim2026")
    digest = synthesis._digest(ordinary(7))
    (previous / "case-digests.json").write_text(json.dumps({"practice": [digest.hex()], "held": []}))
    assert loop._previous_case_digests(tmp_path, "stocksim2026") == ({digest}, set())


def test_inventory_shape_and_links_are_preserved():
    data = ordinary(5)
    larger = tree.expand_tree(data, random.Random(42))
    assert len(larger["demand"]) == 510
    assert all(len(row) == 80 for row in larger["demand"])
    assert [row[:40] for row in larger["demand"][:126]] == data["demand"]
    assert all(item in data["items"] for item in larger["items"])
    assert tree.shape(data) == tree.ORDINARY


def test_explicit_first_pair_includes_helpers_and_excludes_other_islands(tmp_path):
    source, partner = tmp_path / "primary", tmp_path / "external"
    work, artifacts = tmp_path / "work", tmp_path / "artifacts"
    for folder in (source, partner, work / "candidate", artifacts):
        folder.mkdir(parents=True)
    (source / "solve.py").write_text("# primary")
    for name in ("changes.py", "neighborhood.py", "network.py"):
        (source / name).write_text("# helper")
    (partner / "solve.py").write_text("# incumbent")
    cfg = loop.AgentConfig(seed_from=str(source), partner_from=str(partner), evolutionary=True,
                           iterations=1, population_size=2, time_limit=10)
    loop._stage_seed(work, cfg, [])
    case = Instance("practice", tmp_path / "practice.json")
    case.path.write_text("{}")
    calls = []

    def measure(snapshot, batch):
        return [evaluate.InstanceEval("synthetic", case.name, False, "feasible", 1, 100, 100, None, 1, 0.1, 5)]

    def edit(prompt, workdir, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            assert prompts.COOPERATION in prompt and "incumbent at `partner/solve.py`" in prompt
            for name in ("seed", "candidate"):
                assert loop._solver_hashes(workdir / name) == loop._solver_hashes(source)
            assert (workdir / "partner/solve.py").read_text() == "# incumbent"
            for key in ("partner", "seed"):
                assert not (workdir / key / "solve.py").stat().st_mode & 0o222
        else:
            assert not any((workdir / sub).exists() for sub in ("partner", "seed"))
            assert "paired guidance" not in prompt
        (workdir / "candidate/solve.py").write_text("# generated")
        return BackendResult("ok", True)

    backend = loop._CheckedBackend(SimpleNamespace(run=edit, name="synthetic"), [])
    history, _, _ = loop._search(cfg, backend, work, artifacts, loop.SEED_NOTE + "## Additional development guidance\npaired guidance",
                                 "min", measure, [case], incumbent_hash=loop._package_sha256(partner))
    assert len(calls) == 2 and history[0]["parent_ids"] == ["seed", "partner"]
    assert "cooperative_opportunity" not in history[0]
    assert history[0]["parent_package_sha256"]["seed"] == loop._package_sha256(source)
    assert history[1]["fresh_start"] and not history[1]["parent_ids"]


def test_synthetic_joint_growth_replays_with_pinned_public_checker(tmp_path):
    published = Path("/workspace/forlab-wave8/runs/agent/stocksim2026/20261228-033311-021701/problem")
    for name in ("instance_schema.json", "feasibility_check.py"):
        shutil.copyfile(published / name, tmp_path / name)
    problem = Problem("stocksim2026", tmp_path, "min")
    data = tree.expand_tree(ordinary(31), random.Random(9))
    synthesis._validate(data, synthesis._schema(json.loads(problem.text("instance_schema.json"))))
    assert synthesis._checker_accepts(problem, data, perishable.witness(data), 5)


def test_paired_seed_rejects_changed_helper_before_dispatch(tmp_path):
    work, artifacts = tmp_path / "work", tmp_path / "artifacts"
    source, partner = tmp_path / "primary", tmp_path / "external"
    for path in (work / "candidate", artifacts, source, partner):
        path.mkdir(parents=True)
    (source / "solve.py").write_text("# primary")
    (source / "lib.py").write_text("# initial")
    (partner / "solve.py").write_text("# partner")
    cfg = loop.AgentConfig(seed_from=str(source), partner_from=str(partner), evolutionary=True)
    loop._stage_seed(work, cfg, [])
    (source / "lib.py").write_text("# changed")
    with pytest.raises(ValueError, match="changed seed"):
        loop._search(cfg, loop._CheckedBackend(None, []), work, artifacts, "", "min", None, [])
