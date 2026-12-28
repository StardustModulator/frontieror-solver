"""Offline controller tests. Only synthetic public packets and in-memory verdicts."""

import json
import threading
from collections import Counter
from contextlib import contextmanager
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forlab import evaluate, paths, round_state
from forlab import orchestrator as rounds
from forlab.agent import loop, prompts, reference, synthesis
from forlab.agent.evolution import CandidateRecord
from forlab.evaluate import CpuSlots, InstanceEval
from forlab.problems import load_problem
from forlab.public_packet import stage_checker
from forlab.scoring import instance_score, mean


def row(name, value, ref, direction):
    return InstanceEval("demo", name, False, "feasible", instance_score(value, ref, direction),
                        value, ref, "published", 1.0, 0.1, 5.0)


@pytest.mark.parametrize("direction,sign", [("max", 1), ("min", -1)])
@pytest.mark.parametrize("second", [-1.0, -0.2])
def test_dominated_candidate_cannot_change_rank_or_stall(direction, sign, second):
    vectors = {"a": (1, 30), "b": (second, 100), "c": (-100, 1)}
    rows = {k: [row("x", sign*x, -1000*sign, direction), row("y", sign*y, 0.1*sign, direction)]
            for k, (x, y) in vectors.items()}
    scales = loop._dev_scales(rows["a"])
    assert all(r.score == 2 for k in ("a", "b") for r in rows[k])
    original = loop._rescore({k: rows[k] for k in "ab"}, direction, scales)
    for ordering in permutations("abc"):
        utilities = loop._rescore({k: rows[k] for k in ordering}, direction, scales)
        assert all(utilities[k] == original[k] for k in original)
        scores = {k: mean(v.values()) for k, v in utilities.items()}
        assert scores["a"] > scores["b"] > scores["c"]
        assert mean(loop._raw_delta(a, b, direction) for a, b in zip(rows["a"], rows["b"], strict=True)) > 0
        archive = [CandidateRecord(k, 1, "matheuristic", "", 2, metadata={
            "dev_utility": scores[k], "raw_dev_score": 0.5 if k == "a" else 1}) for k in ordering]
        assert max(archive, key=CandidateRecord.rank).id == "a"
        history = [{"best_score": max(scores[k] for k in "abc"[:n]), "best_time_share": 0.1}
                   for n in (1, 2, 3)]
        assert reference.should_early_stop(history)[0]


def test_fixed_scale_handles_extreme_values_and_failures():
    cases = {str(i): [row("x", x, 1, "max")] for i, x in enumerate([0, 1e308, -1e308, float("nan")])}
    cases["4"] = [row("x", 999, 1, "max")]
    cases["4"][0].status = "timeout"
    assert loop._dev_scales(cases["0"]) == {"x": 1.0}
    values = loop._rescore(cases, "max", {"x": 1e308})
    assert [v["x"] for v in values.values()] == [0.5, 0.75, 0.25, 0, 0]


@pytest.mark.parametrize("direction,sign", [("max", 1), ("min", -1)])
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("anchor", [None, 0, 1])
def test_unit_invariance_of_ranking_and_stall(direction, sign, failed, anchor):
    expected = None
    for unit in (1, 100, 1e6, 1e300, 1e-300):
        ref = None if anchor is None else sign * anchor * unit
        baseline = [row("x", 0, ref, direction), row("y", sign * 100, None, direction)]
        if failed:
            baseline[0].status = "timeout"
            baseline[0].objective = 7
        scales = loop._dev_scales(baseline)
        assert scales["x"] == (unit if anchor else None)
        history = [{"best_score": 0.0}] * 3
        revisions = {key: [row("x", sign * unit * x, ref, direction), row("y", sign * y, None, direction)]
                     for key, x, y in (("a", 2, 100), ("b", 1, 150), ("c", 4, 100))}
        assert loop._advance_scales(scales, revisions["a"], history) == (not anchor)
        assert bool(history) == bool(anchor)
        assert not loop._advance_scales(scales, revisions["b"], history)
        assert scales["x"] == (unit if anchor else 2 * unit)
        scores = loop._rescore({"base": baseline, **revisions}, direction, scales)
        assert scores["base"]["x"] == (0 if failed else 0.5)
        assert mean(scores["a"].values()) > mean(scores["b"].values())
        gains = [scores[k]["x"] for k in "bac"]
        assert not reference.should_early_stop([{"best_score": v, "best_time_share": 0.1} for v in gains])[0]
        if expected is None:
            expected = gains
        assert gains == pytest.approx(expected)


def packet(root, slug, checker=True):
    folder = root / slug
    (folder / "instances").mkdir(parents=True)
    (folder / "problem.json").write_text(json.dumps({"slug": slug, "objective": "maximize"}))
    index = []
    for t in [10, 60, 300]:
        name = f"public{t}"
        (folder / "instances" / f"{name}.json").write_text(json.dumps({"limit": t}))
        index.append({"file": f"{name}.json", "name": name, "time_limit_s": t})
    (folder / "instances" / "index.json").write_text(json.dumps(index))
    if checker:
        (folder / "checker").mkdir()
        (folder / "checker" / "feasibility_check.py").write_text("# published fixture")
    return folder


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    root, out = tmp_path / "packets", tmp_path / "reports"
    monkeypatch.setattr(round_state, "workflow_digest", lambda: "test-build-1")
    return root, out


@pytest.mark.parametrize("workers", [1, 2])
def test_ten_public_packets_restart_only_unfinished(rehearsal, workers):
    root, out = rehearsal
    for i in range(10):
        packet(root, f"p{i}")
    calls = Counter()

    def fake(folder, dest):
        calls[folder.name] += 1
        if folder.name == "p0" and calls[folder.name] == 1:
            raise TimeoutError()
        if folder.name == "p1":
            return {"status": "failed", "score": 0}
        return 1

    def run():
        return rounds.run_round(root, out, workers=workers, solver_fn=fake, resume_key="rehearsal")

    first = run()
    assert first["passed_problems"] == 8 and first["resumed_problems"] == 0
    assert first["worker_s"] >= 0
    after = run()
    assert after["passed_problems"] == 9 and after["resumed_problems"] == 8
    assert calls == Counter({f"p{i}": 2 if i < 2 else 1 for i in range(10)})
    assert after == json.loads((out / "round_summary.json").read_text())


def test_checkpoint_identity_and_partial_write(rehearsal, monkeypatch):
    root, out = rehearsal
    problem = packet(root, "trial")
    fake = Mock(return_value=1)
    settings = dict(solver_fn=fake, resume_key="one")

    def resumed():
        return rounds.run_round(root, out, **settings)["resumed_problems"]

    assert (resumed(), resumed()) == (0, 1)
    (problem / "instances" / "public60.json").write_text("{}")
    assert resumed() == 0
    nested = problem / "checker" / "nested"
    nested.mkdir()
    (nested / "costs.py").write_text("# changed")
    assert resumed() == 0
    settings["time_limit"] = 16
    assert resumed() == 0
    monkeypatch.setattr(round_state, "workflow_digest", lambda: "test-build-2")
    assert resumed() == 0
    settings["resume_key"] = "two"
    assert (resumed(), resumed()) == (0, 1)
    ledger = out / "trial" / "completion.json"
    ledger.write_text("{")
    assert resumed() == 0
    valid = ledger.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(round_state.os, "replace", Mock(side_effect=OSError("interrupted save")))
        with pytest.raises(OSError):
            round_state.atomic_json(ledger, {"partial": True})
    assert ledger.read_bytes() == valid and resumed() == 1


def test_resume_checks_partner_and_guidance_contents(rehearsal, affinity, monkeypatch, make_algo):
    root, out = rehearsal
    packet(root, "trial")
    partner = make_algo("# donor")
    guidance = root.parent / "guidance.md"
    guidance.write_text("initial")
    cfg = loop.AgentConfig(backend="mock", partner_from=str(partner), guidance_file=guidance)
    monkeypatch.setattr(rounds, "_evaluate", Mock(return_value={"status": "ok", "verification": "published"}))
    monkeypatch.setattr(rounds, "_artifacts", lambda *args: "verified")

    def resumed():
        return rounds.run_round(root, out, solve=True, agent_config=cfg, resume_key="coop")["resumed_problems"]

    assert (resumed(), resumed()) == (0, 1)
    (partner / "helper.py").write_text("# updated")
    assert (resumed(), resumed()) == (0, 1)
    guidance.write_text("updated")
    assert (resumed(), resumed()) == (0, 1)
    donor = make_algo("# second", name="second")
    cfg.evolutionary = True
    cfg.seed_from = str(make_algo("# incumbent", name="seed"))
    cfg.donor_from = str(donor)
    assert (resumed(), resumed()) == (0, 1)
    (donor / "helper.py").write_text("# new helper")
    assert (resumed(), resumed()) == (0, 1)


def test_checkpoint_survives_interruption_before_round_summary(rehearsal):
    root, out = rehearsal
    for slug in ["a", "b"]:
        packet(root, slug)
    fake = Mock(side_effect=[1, KeyboardInterrupt(), 1])
    with pytest.raises(KeyboardInterrupt):
        rounds.run_round(root, out, workers=1, solver_fn=fake, resume_key="interrupt")
    assert (out / "a" / "completion.json").exists()
    assert not (out / "round_summary.json").exists()
    result = rounds.run_round(root, out, workers=1, solver_fn=fake, resume_key="interrupt")
    assert result["resumed_problems"] == 1 and fake.call_count == 3


@pytest.mark.parametrize("role", ["input", "helper", "reverted", "snapshot"])
def test_packet_mutation_cannot_publish_a_mismatched_completion(rehearsal, role):
    root, out = rehearsal
    original = packet(root, "demo")
    relative = "checker/assets/cost.csv" if role == "helper" else "instances/public10.json"
    source = original / relative
    source.parent.mkdir(exist_ok=True)
    source.write_text("1")

    def drift(staged, dest):
        assert staged.name == original.name and staged != original
        copy = staged / relative
        assert copy.read_text() == "1" and copy.stat().st_mode & 0o222 == 0
        if role == "snapshot":
            copy.chmod(0o600)
            copy.write_text("2")
        else:
            source.write_text("2")
            assert copy.read_text() == "1"
            if role == "reverted":
                source.write_text("1")
        return 0.4

    first = rounds.run_round(root, out, solver_fn=drift, resume_key="stable")
    assert first["failed_problems"] == 1 and "changed" in first["problems"]["demo"]["error"]
    assert not (out / "demo" / "completion.json").exists()
    source.write_text("1")
    fake = Mock(return_value=1.0)
    for expected in (0, 1):
        result = rounds.run_round(root, out, solver_fn=fake, resume_key="stable")
        assert result["resumed_problems"] == expected and result["problems"]["demo"]["score"] == 1.0
    fake.assert_called_once()


def test_recovery_agent_reads_only_the_snapshot(rehearsal, monkeypatch, affinity):
    root, out = rehearsal
    packet(root, "demo")

    def fake(folder, dest, algorithms, limit, slots, cfg, ood):
        assert folder == cfg.tasks_dir / "demo" and cfg.tasks_dir != root
        assert round_state.packet_digest(folder) == round_state.packet_digest(root / "demo")
        return {"status": "ok", "verification": "published"}

    monkeypatch.setattr(rounds, "_evaluate", fake)
    monkeypatch.setattr(rounds, "_artifacts", lambda *args: "test")
    summary = rounds.run_round(root, out, solve=True, backend="mock", resume_key="test")
    assert summary["published_passes"] == 1


def test_charge_survives_failed_and_interrupted_attempts_and_resume(rehearsal, monkeypatch):
    root, out = rehearsal
    packet(root, "trial")
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(rounds, "time", SimpleNamespace(monotonic=lambda: clock.now))
    events = iter([(15, TimeoutError()), (20, KeyboardInterrupt()), (25, None)])

    def fake(*_):
        duration, error = next(events)
        clock.now += duration
        if error:
            raise error
        return 1

    def run():
        return rounds.run_round(root, out, solver_fn=fake, resume_key="budget")

    assert run()["campaign_worker_s"] == 15
    with pytest.raises(KeyboardInterrupt):
        run()
    monkeypatch.setattr(round_state, "workflow_digest", lambda: "new-build")
    success = run()
    assert success["worker_s"] == 25 and success["campaign_worker_s"] == 60
    assert success["unresolved_attempts"] == 0
    directory = out / "trial" / "attempts" / round_state.digest("budget")
    round_state.begin_attempt(directory)
    resumed = run()
    assert resumed["worker_s"] == 0 and resumed["campaign_worker_s"] == 60
    assert resumed["unresolved_attempts"] == 1 and resumed["resumed_problems"] == 1
    assert len(list(directory.glob("*.json"))) == 4


@pytest.mark.parametrize("fault", ["unreadable", "empty", "wrong_cost", "missing_index", "write_failure"])
def test_bad_accounting_disables_adaptation_without_repeating_verified_work(rehearsal, monkeypatch, fault):
    root, out = rehearsal
    packet(root, "demo")
    callback = Mock(return_value=1)
    directory = out / "demo" / "attempts" / round_state.digest("fixed")

    def run():
        return rounds.run_round(root, out, solver_fn=callback, resume_key="fixed")

    if fault == "write_failure":
        monkeypatch.setattr(round_state, "finish_attempt", Mock(side_effect=OSError()))
    first = run()
    charge = directory / (first["problems"]["demo"]["attempt_id"] + ".json")
    if fault in ("unreadable", "empty"):
        real = Path.iterdir

        def filtered(path):
            if path != directory:
                return real(path)
            if fault == "unreadable":
                raise PermissionError()
            return iter(())

        monkeypatch.setattr(Path, "iterdir", filtered)
    elif fault == "wrong_cost":
        data = json.loads(charge.read_text())
        charge.write_text(json.dumps({**data, "worker_s": 42.5}))
    elif fault == "missing_index":
        read = Path.read_text

        def missing(path, *args, **kwargs):
            if path == directory.with_suffix(".index.json"):
                raise FileNotFoundError()
            return read(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", missing)
    resumed = run()
    assert resumed["resumed_problems"] == 1 and resumed["unresolved_attempts"] == 1
    assert resumed["campaign_worker_s"] is None and resumed["worker_s"] == 0
    callback.assert_called_once()


def test_partial_accounting_loss_includes_prior_failed_attempt(rehearsal, monkeypatch):
    root, out = rehearsal
    packet(root, "demo")
    fake = Mock(side_effect=[TimeoutError(), 1])
    directory = out / "demo" / "attempts" / round_state.digest("key")
    for _ in range(2):
        rounds.run_round(root, out, solver_fn=fake, resume_key="key")
    old = next(p for p in directory.iterdir() if json.loads(p.read_text())["state"] == "failed")
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda path: (p for p in real(path) if p != old))
    resumed = rounds.run_round(root, out, solver_fn=fake, resume_key="key")
    assert resumed["resumed_problems"] == resumed["unresolved_attempts"] == 1
    assert resumed["campaign_worker_s"] is not None and fake.call_count == 2


def test_unindexed_public_packet_rejected_before_callback(rehearsal):
    root, out = rehearsal
    folder = packet(root, "bad")
    (folder / "instances" / "extra.json").write_text("{}")
    callback = Mock()
    result = rounds.run_round(root, out, solver_fn=callback, resume_key="reject")
    assert result["failed_problems"] == 1
    callback.assert_not_called()


@pytest.mark.parametrize("sample", synthesis.PUBLIC_SAMPLE_PATHS)
def test_public_sample_invalidates_checkpoint(rehearsal, sample):
    root, out = rehearsal
    path = packet(root, "trial") / sample
    path.parent.mkdir(exist_ok=True)
    fake = Mock(return_value=1)
    for version in ("{}", "{}", '{"units": 1}'):
        path.write_text(version)
        rounds.run_round(root, out, solver_fn=fake, resume_key="public")
    assert fake.call_count == 2


def test_public_checker_assets_require_explicit_manifest(tmp_path):
    folder = packet(tmp_path, "trial", checker=False)
    (folder / "feasibility_check.py").write_text("# root fixture")
    asset = folder / "costs" / "weights.csv"
    asset.parent.mkdir()
    asset.write_text("1")
    with pytest.raises(ValueError, match="Undeclared"):
        round_state.packet_digest(folder)
    manifest = folder / "public_checker_files.json"
    manifest.write_text('["costs/weights.csv"]')
    initial = round_state.packet_digest(folder)
    asset.write_text("2")
    assert round_state.packet_digest(folder) != initial
    for invalid in ("../outside", "/absolute", "instances/index.json", ".hidden"):
        manifest.write_text(json.dumps([invalid]))
        with pytest.raises(ValueError, match="Invalid public"):
            round_state.packet_digest(folder)
    (folder / "alias").symlink_to(asset.parent)
    manifest.write_text('["alias/weights.csv"]')
    with pytest.raises(ValueError, match="link"):
        round_state.packet_digest(folder)


@pytest.mark.parametrize("layout", ["archive", "archive_with_config", "declared"])
def test_checker_asset_invalidates_all_consumers(tmp_path, monkeypatch, layout):
    folder = packet(tmp_path, "demo", checker=layout != "declared")
    if layout == "archive_with_config":
        (folder / "checker" / "problem.json").write_text('{"units": "kg"}')
    if layout == "declared":
        (folder / "feasibility_check.py").write_text("# published fixture")
        (folder / "public_checker_files.json").write_text('["costs/table.csv"]')
    problem = rounds._downloaded_problem(folder)
    checker = problem.checker
    asset = checker.parent / "costs" / "table.csv"
    asset.parent.mkdir()
    asset.write_text("1")
    stage = tmp_path / "stage"
    stage_checker(checker, stage)
    if layout == "archive_with_config":
        assert (stage / "problem.json").read_bytes() == (checker.parent / "problem.json").read_bytes()
    assert (stage / "costs/table.csv").read_text() == "1"
    assert not (stage / "instances").exists()
    before = round_state.packet_digest(folder)
    item = problem.instances[0]
    refs = {item.name: reference.ReferenceEntry(item.name, 1,
            content_sha256=reference.content_sha256(item, checker),
            checker_helpers_sha256=reference.checker_helpers_sha256(checker))}
    assert reference.matching_overrides(refs, [item], checker) == refs

    incumbent = tmp_path / "test-package"
    solver = incumbent / "solve.py"
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p == solver or is_file(p))
    monkeypatch.setattr(loop, "_package_sha256", lambda _: "package")
    monkeypatch.setattr(loop, "sha256_file", lambda p: "code" if p == solver else round_state.file_digest(p))
    observations = [row(item.name, 1, 1, "max")]
    evaluate_stub = Mock(return_value=observations)

    def paired():
        return loop._paired_incumbent(incumbent, tmp_path / "test-cache", [item], observations,
                                      "fixed", {item.name: 10}, checker, "max", evaluate_stub)

    first = paired()
    assert first and paired() == first and evaluate_stub.call_count == 1
    asset.write_text("2")
    assert round_state.packet_digest(folder) != before
    assert not reference.matching_overrides(refs, [item], checker)
    assert paired() != first and evaluate_stub.call_count == 2


def test_checker_named_packet_never_stages_unrelated_files(tmp_path):
    folder = packet(tmp_path, "checker", checker=False)
    checker = folder / "feasibility_check.py"
    checker.write_text("# published fixture")
    (folder / "costs.py").write_text("# sibling module")
    (folder / "unrelated.txt").write_text("fixture")
    stage = tmp_path / "stage"
    stage_checker(checker, stage)
    assert {p.name for p in stage.iterdir()} == {"feasibility_check.py", "costs.py"}


@pytest.mark.parametrize("layout", ["instances", "assets/instance", "assets/nested/instances",
                                    "assets/nested/example_instance.json"])
def test_ambiguous_checker_tree_fails_before_staging(tmp_path, layout):
    folder = packet(tmp_path, "demo")
    archive = folder / "checker"
    nested = archive / layout
    nested.parent.mkdir(exist_ok=True, parents=True)
    if nested.suffix:
        nested.touch()
    else:
        nested.mkdir()
    for check in (lambda: round_state.packet_digest(folder),
                  lambda: stage_checker(archive, tmp_path / "dest"),
                  lambda: reference.checker_helpers_sha256(archive / "feasibility_check.py")):
        with pytest.raises(ValueError, match="Ambiguous"):
            check()
    assert not (tmp_path / "dest").exists()


def test_initial_inventory_write_can_be_retried(rehearsal, monkeypatch):
    root, out = rehearsal
    packet(root, "demo")
    fake = Mock(return_value=1)

    def run():
        return rounds.run_round(root, out, solver_fn=fake, resume_key="restart")

    with monkeypatch.context() as patch:
        patch.setattr(round_state, "_save_index", Mock(side_effect=OSError()))
        assert run()["failed_problems"] == 1
        fake.assert_not_called()
    assert run()["passed_problems"] == 1
    assert run()["resumed_problems"] == 1
    fake.assert_called_once()


@pytest.mark.parametrize("state", ["failed", "interrupted"])
def test_failed_attempt_is_charged_but_cannot_certify_completion(rehearsal, state):
    root, out = rehearsal
    packet(root, "demo")
    fake = Mock(return_value=1)

    def run():
        return rounds.run_round(root, out, solver_fn=fake, resume_key="restart")

    result = run()
    directory = out / "demo" / "attempts" / round_state.digest("restart")
    required = result["problems"]["demo"]["attempt_id"]
    round_state.finish_attempt(directory / f"{required}.json", state, 17.0)
    totals = round_state.attempt_totals(directory, required)
    assert totals["unresolved_attempts"] == 1 and totals["campaign_worker_s"] == 17.0
    assert run()["resumed_problems"] == 0 and fake.call_count == 2
    assert run()["resumed_problems"] == 1


@pytest.mark.parametrize("fault", ["source", "snapshot", "replay", "gate", "checkpoint", "success",
                                   "proposal_changed", "proposal_missing", "concurrent_winner", "installed_changed"])
def test_winner_is_provisional_until_recovery_checks_pass(rehearsal, affinity, monkeypatch, fault):
    root, out = rehearsal
    source = packet(root, "demo")
    winners = out / "winners"
    old = winners / "demo" / "tag.txt"
    old.parent.mkdir(parents=True)
    old.write_text("prior")
    real_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: (p.name == "solve.py" and
                        real_is_file(p.parent / "tag.txt")) or real_is_file(p))
    monkeypatch.setattr(loop, "_package_sha256", lambda folder: (folder / "tag.txt").read_text())
    seen = []

    def produce(slug, cfg):
        target = cfg.out_root / slug
        target.mkdir(exist_ok=True, parents=True)
        (target / "tag.txt").write_text("proposal")
        seen.append(old.read_text())
        return {"best": {"path": str(target)}, "promoted": True, "promotion_gates": {"passed": fault != "gate"}}

    def replay(folder, problem, **kwargs):
        assert (folder / "tag.txt").read_text() == "proposal"
        if fault in ("source", "snapshot"):
            path = (source if fault == "source" else problem.root) / "problem.json"
            path.chmod(0o600)
            path.write_text("{}")
        if fault == "proposal_changed":
            (folder / "tag.txt").write_text("drift")
        if fault == "proposal_missing":
            real_exists = Path.exists
            monkeypatch.setattr(Path, "exists", lambda p: p != folder and real_exists(p))
        if fault == "concurrent_winner":
            old.write_text("different winner")
        verdicts = [row(i.name, 1, 1, "max") for i in problem.instances]
        if fault == "replay":
            verdicts[0].status = "timeout"
        return verdicts

    monkeypatch.setattr(loop, "run_agent", produce)
    monkeypatch.setattr(rounds, "evaluate_problem", replay)
    if fault == "checkpoint":
        monkeypatch.setattr(round_state, "checkpoint", Mock(side_effect=OSError()))
    if fault == "installed_changed":
        install = round_state.install_checked

        @contextmanager
        def drift(proposal, winner):
            with install(proposal, winner):
                old.write_text("changed after replay")
                yield

        monkeypatch.setattr(round_state, "install_checked", drift)

    def run():
        return rounds.run_round(root, out, solve=True, backend="mock", out_root=winners, resume_key="safe")

    result = run()
    success = fault == "success"
    assert old.read_text() == {"success": "proposal", "concurrent_winner": "different winner"}.get(fault, "prior")
    assert seen == ["prior"]
    assert result["passed_problems"] == int(success)
    assert (out / "demo" / "completion.json").exists() == success
    if success:
        assert run()["resumed_problems"] == 1 and seen == ["prior"]


def test_promotion_lock_replays_only_the_incumbent(rehearsal, affinity, monkeypatch):
    root, out = rehearsal
    packet(root, "demo")
    incumbent = out / "mock/demo"
    incumbent.mkdir(parents=True)
    (incumbent / "solve.py").write_text("# incumbent")
    monkeypatch.setattr(loop, "run_agent", Mock(return_value={
        "promotion_locked": True, "best": {"held_out_score": 1.5},
        "promotion_gates": {"passed": True, "gates": {
            "incumbent_improvement": {"paired": True, "incumbent_score": 1.1}}},
    }))

    def replay(folder, problem, **kwargs):
        assert folder == incumbent
        return [row(i.name, 1, 1, "max") for i in problem.instances]

    monkeypatch.setattr(rounds, "evaluate_problem", replay)
    result = rounds.run_round(root, out, solve=True, backend="mock", out_root=incumbent.parent)
    summary = result["problems"]["demo"]
    assert summary["status"] == "kept_incumbent" and summary["held_out_score"] == 1.1


@pytest.mark.parametrize("fault", ["changed", "failed", "checkpoint", "changed_results"])
def test_retained_replay_preserves_previous_completion(rehearsal, affinity, monkeypatch, fault):
    root, out = rehearsal
    packet(root, "demo")
    winners = out / "mock"
    tag = winners / "demo" / "tag.txt"
    tag.parent.mkdir(parents=True)
    tag.write_text("first")
    real = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p == tag.with_name("solve.py") or real(p))
    monkeypatch.setattr(loop, "_package_sha256", lambda folder: (folder / "tag.txt").read_text())
    monkeypatch.setattr(loop, "_load_incumbent_metrics", lambda *_: (None, None))
    monkeypatch.setattr(loop, "run_agent", Mock(return_value={
        "blocked_candidate": {"failed_gates": ["incumbent_improvement"]}}))
    calls = []

    def replay(folder, problem, **kwargs):
        calls.append(folder)
        rows = [row(i.name, len(calls), 1, "max") for i in problem.instances]
        if len(calls) == 2:
            if fault == "changed":
                tag.write_text("second")
            if fault == "failed":
                rows[0].status = "timeout"
            if fault == "checkpoint":
                monkeypatch.setattr(round_state, "checkpoint", Mock(side_effect=OSError()))
            if fault == "changed_results":
                install = round_state.install_evidence

                @contextmanager
                def drift(staged, dest, include_ood):
                    with install(staged, dest, include_ood):
                        (dest / "results.json").write_text("[]")
                        yield

                monkeypatch.setattr(round_state, "install_evidence", drift)
        return rows

    monkeypatch.setattr(rounds, "evaluate_problem", replay)

    def run(key):
        return rounds.run_round(root, out, solve=True, backend="mock", out_root=winners, resume_key=key)

    assert run("prior")["passed_problems"] == 1
    files = [out / "demo" / name for name in ("completion.json", "results.json")]
    original = [p.read_bytes() for p in files]
    assert run("replacement")["failed_problems"] == 1
    assert original == [p.read_bytes() for p in files]
    tag.write_text("first")
    assert run("prior")["resumed_problems"] == 1 and len(calls) == 2


def test_both_replay_files_roll_back_together(tmp_path):
    staged = tmp_path / "new"
    staged.mkdir()
    files = ("results.json", "ood_results.json")
    for name in files:
        (staged / name).write_text("new")
        (tmp_path / name).write_text("prior")
    with pytest.raises(OSError):
        with round_state.install_evidence(staged, tmp_path, True):
            assert all((tmp_path / name).read_text() == "new" for name in files)
            raise OSError("checkpoint")
    assert all((tmp_path / name).read_text() == "prior" for name in files)


@pytest.mark.parametrize("flags", [{"public": "false"}, {"is_public": 1}, {"public": None},
                                   {"public": True, "is_public": False}, {"public": False, "is_public": True}])
def test_untrusted_visibility_rejected_before_any_source_access(tmp_path, monkeypatch, flags):
    monkeypatch.syspath_prepend(str(paths.ROOT / "starter_plugin"))
    from agent import main as adapter

    class Unreadable:
        @property
        def path(self):
            pytest.fail("inspected a source before validating visibility")

    bad = Unreadable()
    vars(bad).update(flags)
    problem = SimpleNamespace(slug="demo", instances=[Unreadable(), bad])
    with pytest.raises(ValueError, match="visibility"):
        adapter._public_packet(problem, tmp_path / "packet")


@pytest.mark.parametrize("route", ["fallback", "witness", "certificate", "trial_error"])
def test_synthesis_uses_one_shared_permit(tmp_path, monkeypatch, route):
    problem = rounds._downloaded_problem(packet(tmp_path, "demo"))
    sample = problem.instances[0]
    calls = []

    class Permit:
        active = False

        def __enter__(self):
            assert not self.active, "recursive permit acquisition"
            self.active = True

        def __exit__(self, *_):
            self.active = False

    permit = Permit()
    solution = tmp_path / "witness.json"
    solution.write_text('{"objective_value":1}')

    def sandbox_stub(*args, **kwargs):
        assert permit.active
        calls.append("sandbox")
        if route == "trial_error":
            raise TimeoutError()
        return SimpleNamespace(status="ok", solution_path=solution)

    def checker_stub(*args, **kwargs):
        assert permit.active
        calls.append("check")
        return SimpleNamespace(status="feasible", feasible=True, objective=1)

    monkeypatch.setattr(synthesis, "run_algorithm", sandbox_stub)
    monkeypatch.setattr(synthesis, "run_checker", checker_stub)
    monkeypatch.setattr(reference, "run_checker", checker_stub)
    token = evaluate.round_memory.set(permit)
    try:
        if route == "fallback":
            monkeypatch.setattr(synthesis, "_profile", lambda _: (None, "demo", None))
            monkeypatch.setattr(paths, "ROOT", tmp_path)
            (tmp_path / "fallbacks" / "demo").mkdir(parents=True)
            synthesis._probe_published_checker(problem, sample, {}, 1)
        elif route == "witness":
            assert reference._witness_reference(problem, sample, "# stub", problem.checker, 1)
        elif route == "certificate":
            assert synthesis._checker_accepts(problem, {}, {}, 1)
        else:
            with pytest.raises(TimeoutError):
                synthesis._trial("# stub", {}, "None", 1)
    finally:
        evaluate.round_memory.reset(token)
    assert not permit.active
    assert calls == {"certificate": ["check"], "trial_error": ["sandbox"]}.get(route, ["sandbox", "check"])


def test_deadline_diagnostics_use_per_row_limits_and_keep_replay_anonymous(tmp_path):
    rows = [row(f"role{i}", 1, 1, "max") for i in range(4)]
    for result, seconds, fraction in zip(rows, (9, 270, 54, 0), (0.9, 0.9, 1, 1), strict=True):
        result.runtime_s, result.time_share = seconds, fraction
    rows[2].status = "timeout"
    rows[3].status = "skipped"
    report = evaluate.deadline_profile(rows)
    assert report == {"near_limit": 2, "timeouts": 1, "min_feasible_margin": pytest.approx(0.10)}
    assert "role" not in json.dumps(report)
    candidate = loop._Candidate(tmp_path, {"iteration": 1}, rows)
    raw = {r.instance: 1 for r in rows}
    candidate.update(raw, 300, utilities=raw)
    assert candidate.entry["dev_deadlines"] == report
    margins = candidate.entry["dev_margin_fraction"]
    assert margins["role0"] == margins["role1"] == pytest.approx(0.10)
    assert margins["role2"] == 0 and margins["role3"] is None


@pytest.mark.parametrize("field,value", [
    ("name", ""), ("name", ".."), ("name", "bad/path"), ("name", "bad\\path"),
    ("name", "public60"), ("name", None), ("file", "public60.json"), ("file", "../escape.json"),
    ("time_limit_s", True), ("time_limit_s", 10.9), ("time_limit_s", 10.0), ("time_limit_s", "10"),
    ("time_limit_s", 0), ("time_limit_s", -1), ("is_public", 1),
])
def test_strict_public_index_before_round_or_recovery(tmp_path, field, value):
    folder = packet(tmp_path, "demo")
    index = folder / "instances" / "index.json"
    rows = json.loads(index.read_text())
    rows[0][field] = value
    index.write_text(json.dumps(rows))
    for validate in (rounds._downloaded_problem, round_state.packet_digest):
        with pytest.raises(ValueError):
            validate(folder)


@pytest.mark.parametrize("subdir", ["instances", "solution"])
def test_undeclared_sidecar_rejected_before_hashing(tmp_path, monkeypatch, subdir):
    folder = packet(tmp_path, "demo")
    (folder / subdir).mkdir(exist_ok=True)
    (folder / subdir / "extra.csv").write_text("test")
    hashed = Mock()
    monkeypatch.setattr(round_state, "file_digest", hashed)
    with pytest.raises(ValueError, match="Undeclared"):
        round_state.packet_digest(folder)
    hashed.assert_not_called()


@pytest.mark.parametrize("fault", ["empty", "partial", "overlap", "missing", "duplicate", "failure",
                                   "agent_gate", "public_gap", "exception", "installed_drift", "complete"])
def test_requested_ood_needs_current_complete_evidence(rehearsal, affinity, monkeypatch, fault):
    root, out = rehearsal
    packet(root, "demo")
    dest = out / "demo"
    dest.mkdir(parents=True)
    artifact = dest / "ood_results.json"
    artifact.write_text("[]")
    algorithms = out / "mock"
    real_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p == algorithms / "demo" / "solve.py" or real_is_file(p))
    monkeypatch.setattr(loop, "_package_sha256", lambda _: "mock")
    suite = synthesis.OodSuite()
    if fault != "empty":
        for i, bucket in enumerate(synthesis.OOD_BUCKETS):
            a, b = SimpleNamespace(name=f"a{i}"), SimpleNamespace(name=f"b{i}")
            suite.dev.append(a)
            suite.held_out.append(b)
            suite.buckets[bucket] = [a.name, b.name]
    if fault == "partial":
        suite.unavailable_buckets.append(synthesis.OOD_BUCKETS[-1])
    if fault == "overlap":
        suite.held_out[0] = suite.dev[0]
    if fault == "installed_drift":
        install = round_state.install_evidence

        @contextmanager
        def drift(staged, destination, include_ood):
            with install(staged, destination, include_ood):
                artifact.write_text("[{}]")
                yield

        monkeypatch.setattr(round_state, "install_evidence", drift)
    monkeypatch.setattr(synthesis, "synthesize_ood_suite", Mock(return_value=suite))
    monkeypatch.setattr(loop, "run_agent", Mock(return_value={
        "best": {"path": str(algorithms / "demo")},
        "promotion_gates": {"gates": {"ood_zero_tolerance": {"passed": fault != "agent_gate"}}}}))

    def simulate_replay(algo, problem, instances=None, **kwargs):
        if instances is None:
            assert evaluate._private_root.get() is None
            public = [row(i.name, 1, 1, "max") for i in problem.instances]
            return public[:-1] if fault == "public_gap" else public
        archive = evaluate._private_root.get()
        assert archive.parent == out / ".evaluation-private" / "demo"
        if fault == "exception":
            raise TimeoutError()
        results = [row(i.name, 1, 1, "max") for i in instances]
        if fault == "missing":
            return results[:-1]
        if fault == "duplicate":
            results[-1] = results[0]
        if fault == "failure":
            results[-1].status = "timeout"
        return results

    monkeypatch.setattr(rounds, "evaluate_problem", simulate_replay)

    def run():
        return rounds.run_round(root, out, workers=1, solve=True, out_root=algorithms,
                                include_ood=True, resume_key="trial")

    first = run()
    assert first["passed_problems"] == first["published_passes"] == int(fault == "complete")
    assert (dest / "completion.json").exists() == (fault == "complete")
    if fault in ("empty", "partial", "overlap"):
        assert first["problems"]["demo"]["ood_replay"] == "unavailable"
    if fault == "installed_drift":
        assert artifact.read_text() == "[]" and not (dest / "results.json").exists()
    assert run()["resumed_problems"] == int(fault == "complete")
    if fault == "complete":
        assert len(list((out / ".evaluation-private/demo").iterdir())) == 1
        artifact.write_text("[]")
        assert run()["resumed_problems"] == 0


@pytest.fixture
def affinity(monkeypatch):
    masks = threading.local()
    monkeypatch.setattr(rounds.os, "sched_getaffinity", lambda _: getattr(masks, "value", {0, 1, 2, 3}))
    monkeypatch.setattr(rounds.os, "sched_setaffinity", lambda _, cpus: setattr(masks, "value", cpus))
    monkeypatch.setattr(loop, "mem_available_mb", lambda: 16000)
    monkeypatch.setattr(rounds, "_cgroup_headroom_mb", lambda: None)


@pytest.mark.parametrize("v1", [False, True])
def test_container_admission_bounds_all_visible_ancestors(tmp_path, v1):
    membership = tmp_path / "membership"
    membership.write_text("5:memory:/team/job" if v1 else "0::/team/job")
    root = tmp_path / "controller"
    parent = (root / "memory" if v1 else root) / "team"
    child = parent / "job"
    child.mkdir(parents=True)
    ceiling, usage = ("memory.limit_in_bytes", "memory.usage_in_bytes") if v1 else ("memory.max", "memory.current")
    (parent / ceiling).write_text(str(8 << 30))
    (parent / usage).write_text(str(2 << 30))
    (child / ceiling).write_text(str(16 << 30) if v1 else "max")
    (child / usage).write_text(str(1 << 30))
    assert rounds._cgroup_headroom_mb(root, membership) == 6144
    (child / ceiling).write_text(str(1 << 30))
    assert rounds._cgroup_headroom_mb(root, membership) == 0
    (child / usage).write_text("unknown")
    with pytest.raises(ValueError):
        rounds._cgroup_headroom_mb(root, membership)


@pytest.mark.parametrize("inactive,dirty,writeback,headroom", [
    (6144, 8, 4, 9204),  # Only the clean portion of the inactive file cache is available.
    (0, 0, 0, 3072),     # Anonymous memory.
    (6144, 5500, 644, 3072),
    (6144, 6000, 500, 3072),
    (12288, 0, 0, 14336),  # Usage and stats are sampled separately.
])
def test_v2_headroom_credits_only_clean_inactive_files(tmp_path, inactive, dirty, writeback, headroom):
    membership = tmp_path / "membership"
    membership.write_text("0::/")
    (tmp_path / "memory.max").write_text(str(14 << 30))
    (tmp_path / "memory.current").write_text(str(11 << 30))
    (tmp_path / "memory.stat").write_text(
        f"anon {(11264 - min(inactive, 11264)) << 20}\ninactive_file {inactive << 20}\n"
        f"file_dirty {dirty << 20}\nfile_writeback {writeback << 20}\n"
    )
    available = rounds._cgroup_headroom_mb(tmp_path, membership)
    assert available == headroom
    if headroom < 4096:
        with pytest.raises(ValueError, match="Insufficient memory"):
            rounds._admit(1, available, 4096)


@pytest.mark.parametrize("total,headroom", [(None, 3072), (0, 2048), (5, 7168), (9, 8192)])
def test_v1_headroom_prefers_hierarchical_inactive_files(tmp_path, total, headroom):
    membership = tmp_path / "membership"
    membership.write_text("5:memory:/")
    group = tmp_path / "memory"
    group.mkdir()
    (group / "memory.limit_in_bytes").write_text(str(8 << 30))
    (group / "memory.usage_in_bytes").write_text(str(6 << 30))
    stats = f"inactive_file {1 << 30}\n"
    if total is not None:
        stats += f"total_inactive_file {total << 30}\n"
    (group / "memory.stat").write_text(stats)
    assert rounds._cgroup_headroom_mb(tmp_path, membership) == headroom


def test_unknown_host_memory_and_single_cpu_fail_closed(monkeypatch):
    for failure in ({"side_effect": OSError}, {"return_value": "MemAvailable: unknown kB"},
                    {"return_value": "MemAvailable:"}):
        monkeypatch.setattr(Path, "read_text", Mock(**failure))
        assert loop.mem_available_mb() == 0
        with pytest.raises(ValueError, match="memory"):
            rounds._admit(2, loop.mem_available_mb(), 4096)
    monkeypatch.setattr(rounds.os, "sched_getaffinity", lambda _: {0})
    with pytest.raises(ValueError, match="CPU pair"):
        rounds._admit(2, 16000, 4096)
    with pytest.raises(ValueError, match="CPU pair"), rounds._pipeline_slot(CpuSlots(1)):
        pytest.fail("missing CPU lease")


def test_container_and_budget_caps_only_reduce_admission(rehearsal, affinity, monkeypatch):
    root, out = rehearsal
    packet(root, "demo")
    monkeypatch.setattr(rounds, "_evaluate", Mock(return_value={"status": "ok"}))
    monkeypatch.setattr(rounds, "_cgroup_headroom_mb", lambda: 6144)
    assert rounds.run_round(root, out, workers=2, memory_budget_mb=16000)["admitted_workers"] == 1
    with pytest.raises(ValueError, match="memory"):
        rounds.run_round(root, out, workers=2, memory_budget_mb=4000)


def test_mock_dispatch_parallel_with_one_evaluation_slot(rehearsal, affinity, monkeypatch):
    root, out = rehearsal
    for slug in ("a", "b"):
        packet(root, slug)
    barrier = threading.Barrier(2, timeout=2)
    monkeypatch.setattr(rounds, "_cgroup_headroom_mb", lambda: 7774)
    fake = out / "virtual"
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p == fake / "solve.py" or is_file(p))
    leases = []

    def agent(slug, cfg):
        leases.append(evaluate.round_memory.get())
        barrier.wait()
        if slug == "b":
            return {"best": None, "stopped": "usage_limit"}
        return {"best": {"path": str(fake)}}

    def verdict(algo, problem, item, *args, **kwargs):
        assert problem.slug == "a"
        assert len(leases) == 2 and leases[0] is leases[1]
        assert not leases[0].acquire(blocking=False)
        result = row(item.name, 1, 1, "max")
        result.problem = problem.slug
        return result

    monkeypatch.setattr(loop, "run_agent", agent)
    monkeypatch.setattr(evaluate, "evaluate_instance", verdict)
    summary = rounds.run_round(root, out, solve=True, backend="mock", workers=2)
    assert summary["admitted_workers"] == 2 and summary["evaluation_slots"] == 1
    assert summary["passed_problems"] == 1 and summary["problems"]["a"]["status"] == "ok"
    assert "usage_limit" in summary["problems"]["b"]["error"]
    assert not (out / "b/results.json").exists()
    assert leases[0].acquire(blocking=False)
    leases[0].release()
    assert evaluate.round_memory.get() is None

    monkeypatch.setattr(rounds, "_evaluate", Mock(return_value={"status": "ok"}))
    actual = rounds.run_round(root, out, workers=2, solve=True, backend="codex")
    assert actual["admitted_workers"] == actual["evaluation_slots"] == 1
    with pytest.raises(ValueError, match="memory"):
        rounds.run_round(root, out, workers=2, solve=True, backend="mock", memory_budget_mb=4095)


def test_pipeline_admission_and_affinity_recovery(rehearsal, monkeypatch, affinity):
    root, out = rehearsal
    for name in ("a", "b"):
        packet(root, name)
    rendezvous = threading.Barrier(2, timeout=3)
    assigned = {}

    def fake(folder, output, algorithms, limit, slots, cfg, ood):
        nested = CpuSlots(2)
        assigned[folder.name] = set(nested.acquire())
        assert set(slots.acquire()) == assigned[folder.name]
        rendezvous.wait()
        return {"status": "ok"}

    monkeypatch.setattr(rounds, "_evaluate", fake)
    result = rounds.run_round(root, out, workers=6, memory_budget_mb=8192)
    assert result["passed_problems"] == result["admitted_workers"] == 2
    assert assigned["a"].isdisjoint(assigned["b"])
    assert rounds._admit(6, 8191, 4096) == 1
    with pytest.raises(ValueError, match="Insufficient memory"):
        rounds._admit(6, 4095, 4096)
    pool = CpuSlots(1)
    with pytest.raises(TimeoutError), rounds._pipeline_slot(pool):
        raise TimeoutError()
    assert rounds.os.sched_getaffinity(0) == {0, 1, 2, 3}
    assert pool.acquire() == [0, 1]


@pytest.mark.parametrize("override,expected", [(None, None), (25, 25)])
def test_adapter_preserves_public_limits_without_a_global_override(tmp_path, monkeypatch, override, expected):
    monkeypatch.syspath_prepend(str(paths.ROOT / "starter_plugin"))
    from agent import main as adapter

    problem = rounds._downloaded_problem(packet(tmp_path, "trial", checker=False))
    problem = SimpleNamespace(slug="trial", instances=problem.instances, objective="maximize")
    tools = SimpleNamespace(runs_dir=tmp_path / "runs", log=Mock(), save=Mock())

    def inspect_packet(slug, cfg, backend):
        assert cfg.time_limit == expected
        staged = load_problem(slug, tasks_dir=cfg.tasks_dir)
        assert sorted(i.time_limit_s for i in staged.instances) == [10, 60, 300]
        assert not staged.checker.exists()
        raise synthesis.SynthesisError("synthetic checker failure")

    monkeypatch.setattr(loop, "run_agent", inspect_packet)
    monkeypatch.setattr(loop.AgentConfig, "build_backend", lambda *args: None)
    adapter.find_algorithm(problem, tools, {"backend": "mock", "time_limit": override})
    tools.save.assert_not_called()


@pytest.mark.parametrize("mode", ["checker", "duplicate", "budget", "bool", "fraction", "parent", "empty"])
def test_malformed_packet_never_reaches_model_or_save(tmp_path, monkeypatch, mode):
    monkeypatch.syspath_prepend(str(paths.ROOT / "starter_plugin"))
    from agent import main as adapter

    folder = packet(tmp_path, "trial")
    instances = rounds._downloaded_problem(folder).instances
    problem = SimpleNamespace(slug="trial", instances=instances, checker=None)
    if mode == "checker":
        problem.checker = tmp_path / "missing" / "feasibility_check.py"
    elif mode == "duplicate":
        problem.instances = [instances[0], instances[0]]
    else:
        name = {"parent": "..", "empty": ""}.get(mode, "sample")
        limit = {"budget": 0, "bool": True, "fraction": 10.9}.get(mode, 10)
        problem.instances = [SimpleNamespace(name=name, path=instances[0].path, time_limit_s=limit)]
    tools = SimpleNamespace(runs_dir=tmp_path / "runs", log=Mock(), save=Mock())
    engine = Mock()
    monkeypatch.setattr(loop, "run_agent", engine)
    with pytest.raises(ValueError):
        adapter.find_algorithm(problem, tools, {})
    engine.assert_not_called()
    tools.save.assert_not_called()


def test_semantic_negative_controls_without_checker_execution():
    data = {"capacity": 2}
    schema = {"type": "object"}

    def decisions(instance, solution):
        units = solution["units"]
        return 3 * units, ["capacity"] if units > instance["capacity"] else []

    valid = {"units": 2, "objective_value": 6}
    assert synthesis._check(data, valid, schema, decisions)["feasible"]
    assert not synthesis._check(data, valid, schema, None)["feasible"]
    assert not synthesis._check(data, {**valid, "objective_value": 7}, schema, decisions)["feasible"]
    assert not synthesis._check(data, {"units": 3, "objective_value": 9}, schema, decisions)["feasible"]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("day", range(5))
def test_ten_problem_weekday_clock_and_retry_reserve(workers, day):
    from forlab.schedule import plan_day

    names = [f"p{i}" for i in range(10)]
    slots = plan_day(day, names, set(names[1:]), {}, workers=workers, adaptive=True)
    assert {s.problem for s in slots[:-2]} == set(names)
    assert slots[0].action == ("repair" if day else "baseline")
    assert [s.action for s in slots[-2:]] == ["retry", "retry"]
    assert max(s.start_s + s.duration_s for s in slots) == (6 if day == 4 else 12) * 3600 / workers
    assert sum(s.duration_s for s in slots) == (6 if day == 4 else 12) * 3600


def test_adaptive_exploration_charges_failures_and_respects_capacity():
    from forlab.schedule import Probe, plan_day

    names = [f"p{i}" for i in range(10)]
    history = {"p0": [Probe(0.05, 3600), Probe(None, 3600)], "p1": [Probe(0.02, 1800)]}
    slots = plan_day(2, names, set(names), history, workers=2, adaptive=True)
    assert slots[0].action == "explore" and slots[0].problem == "p2"
    assert slots[1].problem == "p1"
    assert len({(s.problem, s.start_s) for s in slots[:-2]}) == 10
    with pytest.raises(ValueError):
        plan_day(5, names, set(names), history)
    with pytest.raises(ValueError):
        plan_day(4, names, set(names), history, retries=27)
    with pytest.raises(ValueError):
        Probe(None, 0).rate()


@pytest.mark.parametrize("workers", [1, 2])
def test_duration_pooling_batch_feedback_and_repeat_cap(workers):
    from forlab.schedule import Probe, plan_day, pooled_rate

    names = [f"p{i}" for i in range(10)]
    history = {"p0": [Probe(0.01, 60), Probe(None, 3540)], "p1": [Probe(0.02, 3600)]}
    assert pooled_rate(history["p0"]) == pytest.approx(0.01)
    assert pooled_rate([Probe(1.0, 1), *history["p0"]]) == pytest.approx(0.01)
    control = plan_day(2, names, set(names), history, workers=workers)
    assert Counter(s.problem for s in control[:-2]) == Counter(names)
    assert plan_day(2, names, set(names), history, workers=workers, adaptive=True, unresolved_attempts=1) == control
    batches = []

    def observe(batch):
        batches.append(batch)
        return {s.problem: Probe(1.0 if s.action == "explore" else None, 3600) for s in batch}

    slots = plan_day(2, names, set(names), history, workers=workers, adaptive=True, observe_batch=observe)
    assert slots[0].action == "explore" and slots[0].problem == "p2"
    assert slots[workers].problem == "p2"
    assert slots[1 if workers == 2 else 2].problem == "p1"
    assert max(Counter(s.problem for s in slots[:-2]).values()) == 2
    assert len(batches) == 10 // workers and all(len(set(s.problem for s in b)) == workers for b in batches)
    assert set(history) == {"p0", "p1"} and len(history["p1"]) == 1
    with pytest.raises(ValueError, match="observation"):
        plan_day(2, names, set(names), history, observe_batch=lambda batch: {})
    with pytest.raises(ValueError, match="reserved slot"):
        plan_day(4, names, set(names), history, observe_batch=lambda batch: {batch[0].problem: Probe(None, 1801)})


def test_public_replay_resume_requires_bound_results_and_published_checker(rehearsal, monkeypatch, affinity):
    root, out = rehearsal
    packet(root, "local", checker=False)
    packet(root, "published")
    state = {"manifest": "one"}

    def fake(folder, *args):
        return {"status": "ok", "verification": folder.name}

    monkeypatch.setattr(rounds, "_evaluate", fake)
    monkeypatch.setattr(rounds, "_artifacts", lambda *args: state["manifest"])

    def run():
        return rounds.run_round(root, out, workers=1, resume_key="validated")

    first = run()
    assert first["passed_problems"] == 2 and first["published_passes"] == 1
    assert run()["resumed_problems"] == 1
    state["manifest"] = "two"
    assert run()["resumed_problems"] == 0
    assert not (out / "local" / "completion.json").exists()


def test_mutation_while_reading_completion_cannot_authorize_reuse(rehearsal, monkeypatch, affinity):
    root, out = rehearsal
    packet(root, "demo")
    state = {"manifest": "verified"}
    replay = Mock(return_value={"status": "ok", "verification": "published"})
    monkeypatch.setattr(rounds, "_evaluate", replay)
    monkeypatch.setattr(rounds, "_artifacts", lambda *args: state["manifest"])

    def run():
        return rounds.run_round(root, out, workers=1, resume_key="stable")

    assert run()["published_passes"] == 1
    read = round_state.read_completed

    def changed(*args):
        saved = read(*args)
        state["manifest"] = "changed"
        return saved

    with monkeypatch.context() as patch:
        patch.setattr(round_state, "read_completed", changed)
        failed = run()
        assert failed["published_passes"] == failed["resumed_problems"] == 0
        assert failed["failed_problems"] == 1
    state["manifest"] = "verified"
    assert run()["resumed_problems"] == replay.call_count == 1


def test_failure_status_beats_optimistic_score(rehearsal):
    root, out = rehearsal
    packet(root, "trial")
    result = rounds.run_round(root, out, solver_fn=lambda *_: {"score": 1.0, "ood_feasible": False},
                              resume_key="partial")
    assert result["failed_problems"] == 1 and not (out / "trial" / "completion.json").exists()


def test_round_cli_forwards_recovery_and_memory(monkeypatch, tmp_path):
    from forlab.cli import main

    fake = Mock(return_value={"failed_problems": 0})
    monkeypatch.setattr(rounds, "run_round", fake)
    assert main(["round-run", "--round-dir", str(tmp_path), "--resume-key", "test",
                 "--memory-budget-mb", "8192"]) == 0
    assert fake.call_args.kwargs["resume_key"] == "test"
    assert fake.call_args.kwargs["memory_budget_mb"] == 8192


def test_selection_uses_utility_instead_of_moving_diagnostic(tmp_path):
    # Diagnostic ratios can disagree with the fixed-scale objective on a zero crossing.
    candidates = []
    for i, (ratio, utility) in enumerate([(0.2, 0.75), (0.9, 0.6)], 1):
        candidate = loop._Candidate(tmp_path, {"iteration": i}, [row("x", i, 1, "max")])
        candidate.update({"x": ratio}, 60, utilities={"x": utility})
        candidates.append(candidate.entry)
    assert max(candidates, key=lambda e: e["key"])["iteration"] == 1


def test_mixed_limit_selection_and_prompt_expose_only_development_utility(tmp_path):
    result = row("x", 5, 4, "max")
    result.runtime_s, result.time_share = 9, 0.9
    entry = dict(iteration=1, generation=1, paradigm="matheuristic", parent_ids=[], backend="mock",
                 solve_py_sha256="stub")
    candidate = loop._Candidate(tmp_path / "first", entry, [result])
    candidate.update({"x": 1}, 300, utilities={"x": 0.75})
    assert candidate.entry["max_wall_ratio"] == 0.9
    record = candidate.record(300, tmp_path)
    record.metadata["unrelated"] = "do not forward"
    prompt = prompts.build_evolution_prompt([record], "", "matheuristic")
    assert "Fixed-scale dev utility 0.750000" in prompt and "do not forward" not in prompt
