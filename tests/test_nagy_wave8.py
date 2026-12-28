"""Public Nagy schema and checker, synthetic history, and offline development parents."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab import evaluate, paths
from forlab.agent import loop, prompts, regimes, synthesis
from forlab.agent.backends import MOCK_WATCHDOG, STUB, BackendResult
from forlab.cli import main
from forlab.evaluate import InstanceEval
from forlab.generators import nagy2015
from forlab.problems import Instance, Problem


@pytest.fixture
def problem():
    root = paths.TASKS / "nagy2015"
    tiny = Instance("tiny_instance", root / "instance/tiny_instance.json")
    return Problem("nagy2015", root, "min", instances=[tiny])


def test_route_note_preserves_stalled_small_gap_exit():
    text = (loop.HERE / "notes/route_portfolio.md").read_text()
    assert "Curtail only" not in text
    for phrase in ("immediately on proven optimality", "heuristic early stop", "stalled",
                   "valid LP or dual lower bound", "still improving", "measured shutdown reserve"):
        assert phrase in text


@pytest.mark.parametrize("size,seed", [("medium", 1), ("large", 4)])
def test_default_duration_matches_original_cmt10_draws(problem, size, seed):
    # Both draws in b345ab8 have a distant customer whose two services would exceed 200.
    data = nagy2015.generate(seed, size)
    assert data["max_route_time"] == 200
    assert data["service_time"] == 10
    assert 2 * (max(data["distance_matrix"][0]) + data["service_time"]) > 200
    assert "max_route_time=200 " in data["notes"]["route_duration_constraint"]
    controls = {"duration": True, "vehicle_capacity": 100, "coordinate_scale": 10, "collinear": True}
    assert nagy2015.generate(seed, size, development=controls) == data
    synthesis.certify_nagy(problem, data)


def test_stress_certification_rejects_shortened_limit(problem):
    data = nagy2015.generate(1, "medium", development={"num_customers": 100, "duration": True})
    data["max_route_time"] -= 1
    with pytest.raises(ValueError, match="Singleton exceeds route duration"):
        synthesis.certify_nagy(problem, data, check_duration=True)


def _four_customer_duration(data, current):
    # Start with a delivery, then visit the three nearest eligible pickups in turn.
    # The vehicle is empty after delivery and each pickup uses at most a third of capacity.
    distances = data["distance_matrix"]
    pickups = {c["id"] for c in data["customers"]
               if c["id"] != current and 3 * c["pickup_demand"] <= data["vehicle_capacity"]}
    travel = distances[0][current]
    for _ in range(3):
        nearest = min(pickups, key=distances[current].__getitem__)
        travel += distances[current][nearest]
        pickups.remove(nearest)
        current = nearest
    return travel + distances[current][0] + 4 * data["service_time"]


def test_expanded_stress_checks_every_witness_and_distance(problem, tmp_path, monkeypatch):
    check = Mock(wraps=synthesis._checker_accepts)
    monkeypatch.setattr(synthesis, "_checker_accepts", check)
    reserved = set()
    suite = synthesis.synthesize_ood_suite(problem, tmp_path, seed=87, expand_development=True,
                                           reserved_digests=reserved)
    assert not suite.unavailable_buckets and not suite.warnings
    assert len(suite.held_out) == len(synthesis.OOD_BUCKETS)
    cases = suite.dev + suite.held_out
    assert check.call_count == len(cases)
    digests = {loop._case_digest(i.path) for i in cases}
    assert len(digests) == len(cases) and digests <= reserved
    assert all(sum(i.name in names for names in suite.buckets.values()) == 1 for i in cases)
    for group, folder in ((suite.dev, "dev"), (suite.held_out, "heldout")):
        assert all(i.path.parent == tmp_path / folder for i in group)
        data = [json.loads(i.path.read_bytes()) for i in group]
        sizes = [d["num_customers"] for d in data]
        if group is suite.dev:
            assert sizes.count(10) >= 2 and 8 <= sum(n >= 300 for n in sizes) <= 12
            assert sum(300 <= n <= 500 for n in sizes) >= 4
            assert sum(950 <= n <= 1000 for n in sizes) >= 2
        else:
            assert min(sizes) >= 199 and max(sizes) >= 900
        large = [d for d in data if d["num_customers"] >= 199]
        assert {d["demand_set"] for d in large} == {"set1", "set2", "set3"}
        assert {d["clustered"] for d in large} == {False, True}
        loads = [sum(c["delivery_demand"] for c in d["customers"]) / d["num_customers"]
                 / d["vehicle_capacity"] for d in large]
        assert min(loads) < 0.15 and max(loads) > 0.55
        assert min(d["vehicle_capacity"] for d in large) < 200 < max(d["vehicle_capacity"] for d in large)
        timed = [d for d in data if "max_route_time" in d]
        assert len(timed) == (5 if group is suite.dev else 2)
        for d in timed:
            distances = d["distance_matrix"][0]
            customers = range(1, len(distances))
            near = min(customers, key=distances.__getitem__)
            far = max(customers, key=distances.__getitem__)
            limit = d["max_route_time"]
            assert d["service_time"] > 0
            assert limit == 2 * (distances[far] + d["service_time"])
            assert _four_customer_duration(d, near) < limit < _four_customer_duration(d, far)
    broken = nagy2015.generate(17, "tiny")
    broken["distance_matrix"][0][2] += 1
    with pytest.raises(ValueError, match="distance matrix"):
        synthesis.certify_nagy(problem, broken)


def test_native_and_regime_draws_are_certified_and_retire_old_practice(problem, tmp_path, monkeypatch):
    check = Mock(wraps=synthesis._checker_accepts)
    monkeypatch.setattr(synthesis, "_checker_accepts", check)
    plan = loop._stress_plan(problem.slug, loop.AgentConfig(split_seed=17))
    reserved = set()
    dev, held = loop._generate(problem, None, tmp_path, tmp_path, *plan, reserved)
    # Reserve the first proposed medium draw under another identity.
    seed = plan[0][0].seed
    proposed, _ = regimes.expand(seed, {}, [("large", {})],
                                  lambda s, size, controls: nagy2015.generate(s, size), lambda d: {}, set())
    previous = synthesis._digest(proposed[0][1])
    reserved.add(previous)
    report = regimes.augment(problem, plan[0], tmp_path, dev, reserved, None, None)
    assert report["rejected"] >= 1 and not report["missing_sizes"]
    assert check.call_count == len(dev + held)
    cases = {loop._case_digest(i.path) for i in dev + held}
    assert len(cases) == len(dev + held) and previous not in cases and cases <= reserved


def test_redraws_both_splits_from_digest_only_history(problem, tmp_path, monkeypatch):
    # Speed up repeated draws. Full-size validation runs separately.
    monkeypatch.setattr(synthesis._NagyDraw, "generate", lambda self, seed: nagy2015.generate(seed, "tiny"))
    monkeypatch.setattr(synthesis, "_checker_accepts", lambda *a: True)
    cfg = loop.AgentConfig(held_out=2, split_seed=32, held_out_size="small")
    plan = loop._stress_plan(problem.slug, cfg)
    assert plan == loop._stress_plan(problem.slug, cfg)
    assert plan[1] != loop._stress_plan(problem.slug, replace(cfg, split_seed=33))[1]

    def generate(folder):
        folder.mkdir()
        practice, frozen = loop._stress_plan(problem.slug, cfg)
        old, hidden = loop._previous_case_digests(tmp_path, problem.slug)
        reserved = set()
        dev, held = loop._generate(problem, None, folder, folder, practice, frozen,
                                   reserved, previous_digests=old | hidden)
        assert [c.name for c in dev] == [c.name for c in practice]
        suite = synthesis.synthesize_ood_suite(problem, folder / "ood", seed=cfg.split_seed,
                                               expand_development=True, reserved_digests=reserved,
                                               previous_digests=old | hidden)
        return dev + suite.dev, held + suite.held_out

    def hashes(cases):
        return {loop._case_digest(i.path) for i in cases}

    dev, held = generate(tmp_path / "first")
    repeat = generate(tmp_path / "repeat")
    assert hashes(dev) == hashes(repeat[0]) and hashes(held) == hashes(repeat[1])
    record = tmp_path / ".evaluation-private" / problem.slug / "historical-inventory"
    record.mkdir(parents=True)
    # Ensure each stream is protected against both kinds of prior content.
    loop._save_case_digests(record, dev[::2] + held[::2], dev[1::2] + held[1::2])
    fresh_dev, fresh_held = generate(tmp_path / "after")
    assert len(fresh_dev) == len(dev) and len(fresh_held) == len(held)
    fresh = hashes(fresh_dev + fresh_held)
    assert len(fresh) == len(dev + held) and fresh.isdisjoint(hashes(dev + held))


@pytest.mark.parametrize("source", ["reserved_digests", "previous_digests"])
def test_collisions_cannot_silently_shrink_nagy_holdout(problem, tmp_path, monkeypatch, source):
    repeated = nagy2015.generate(37, "tiny")
    draw = Mock(return_value=repeated)
    monkeypatch.setattr(synthesis._NagyDraw, "generate", draw)
    with pytest.raises(ValueError, match="distinct.*retry budget"):
        synthesis.synthesize_ood_suite(problem, tmp_path, **{source: {synthesis._digest(repeated)}})
    assert len({call.args[0] for call in draw.call_args_list}) > 1
    assert not list(tmp_path.rglob("*.json"))


def test_other_problem_retains_one_pair_per_bucket(tmp_path):
    path = tmp_path / "tiny.json"
    path.write_text('{"n": 3, "weights": [2, 3, 7], "budget": 6}')
    task = Problem("other", tmp_path, "max", instances=[Instance("tiny_instance", path)])
    a = synthesis.synthesize_ood_suite(task, tmp_path / "original")
    b = synthesis.synthesize_ood_suite(task, tmp_path / "expanded", expand_development=True)
    assert len(b.dev) == len(b.held_out) == len(synthesis.OOD_BUCKETS)
    assert a.buckets == b.buckets
    assert [i.path.read_bytes() for i in a.dev + a.held_out] == [i.path.read_bytes() for i in b.dev + b.held_out]


def test_agent_stages_three_parents_and_keeps_generated_cases_private(problem, tmp_path, monkeypatch, make_algo):
    # Exercise the real split, panel, selection and confirmation with offline measurements.
    monkeypatch.setattr(loop, "load_problem", lambda *a, **kw: problem)
    monkeypatch.setattr(paths, "ROOT", tmp_path / "fixture")
    monkeypatch.setattr(loop, "git_commit", lambda: None)
    monkeypatch.setattr(synthesis._NagyDraw, "generate", lambda self, seed: nagy2015.generate(seed, "tiny"))
    monkeypatch.setattr(synthesis, "_checker_accepts", lambda *a: True)
    incumbent = make_algo("# incumbent", problem.slug)
    partner = make_algo("# first", "first")
    donor = make_algo("# second", "second")
    (donor / "helper.py").write_text("# original helper")
    (donor / "provenance.json").write_text("discard")
    cfg = loop.AgentConfig(
        partner_from=str(partner), donor_from=str(donor), evolutionary=True, paradigms=("exact_mip",),
        iterations=1, population_size=1, min_mem_mb=0, out_root=tmp_path / "proposals",
        incumbent_root=tmp_path, runs_root=tmp_path / "runs", use_frozen_references=False, confirm_all=True,
    )
    external = {}
    confirmed = set()
    private_names = set()
    islands = []

    def measure(snapshot, task, cases, **kwargs):
        names = {i.name for i in cases}
        if evaluate._private_root.get():
            confirmed.add(snapshot.name)
            private_names.update(names)
        if snapshot.name in ("partner", "donor2"):
            assert snapshot not in (partner, donor)
            assert not (snapshot / "provenance.json").exists()
            external[snapshot.name] = names
            if snapshot.name == "donor2":
                (donor / "helper.py").write_text("# changed after staging")
        cost = {"partner": 115, "donor2": 123, "iter-1": 90}.get(snapshot.name, 100)
        return [InstanceEval(task.slug, c.name, c.public, "feasible", None, cost, None, None, 3, 0.05, 20)
                for c in cases]

    monkeypatch.setattr(loop, "evaluate_problem", measure)

    class Editor:
        name = "offline"

        def run(self, prompt, workdir, **kwargs):
            islands.append(workdir)
            assert prompts.HYBRID in prompt and "route_portfolio.md" in prompt
            assert "exit early only" not in prompt.lower() and "heuristic early stop" in prompt
            assert prompt.count("## Hard wall-clock guard") == 1
            for key in ("seed", "partner", "donor2"):
                folder = workdir / key
                assert f"{key}/solve.py" in prompt and (folder / "solve.py").is_file()
                assert all(p.stat().st_mode & 0o222 == 0 for p in [folder, *folder.rglob("*")])
            assert "partner development feedback" in prompt and "| 115 |" in prompt
            assert "donor2 development feedback" in prompt and "| 123 |" in prompt
            assert (workdir / "donor2/helper.py").read_text() == "# original helper"
            assert not list(workdir.rglob("provenance.json"))
            child = workdir / "candidate/solve.py"
            assert child.read_bytes() == (incumbent / "solve.py").read_bytes()
            child.write_text(MOCK_WATCHDOG + STUB)
            return BackendResult("ok", True)

    out = loop.run_agent(problem.slug, cfg, Editor())
    assert len(islands) == 1 and not islands[0].exists()
    run = Path(out["workdir"])
    assert out["promoted"] and confirmed == {"iter-1", problem.slug}
    entry, = json.loads((run / "history.json").read_text())
    assert entry["parent_ids"] == ["seed", "partner", "donor2"]
    assert entry["input_sha256"]["donor2"] == loop.sha256_file(donor / "solve.py")
    families = json.loads((run / "development_panel.json").read_text())["families"]
    assert set(families) == set(entry["dev_instances"])
    assert sum(v.startswith("stress/") for v in families.values()) == 13
    assert set(families.values()) == set(entry["development_selection"]["family_means"])
    assert external == dict.fromkeys(("partner", "donor2"), set(families) | {"tiny_instance"})
    assert len(private_names) == cfg.held_out + len(synthesis.OOD_BUCKETS)
    synthesis.assert_no_leakage(json.dumps(out), list(private_names))
    for path in run.rglob("*"):
        if path.is_file():
            synthesis.assert_no_leakage(path.name + path.read_text(), list(private_names))


@pytest.mark.parametrize("filename,content", [("hidden_label.py", "# helper"), ("helper.py", "# hidden_label")])
def test_second_donor_rejects_private_identifiers(tmp_path, make_algo, filename, content):
    donor = make_algo("# second")
    (donor / filename).write_text(content)
    with pytest.raises(ValueError, match="Private identifier"):
        loop._stage_partner(donor, tmp_path, ["hidden_label"], name="donor2")


def test_donor_option_reaches_both_entry_points(tmp_path, monkeypatch):
    agent = Mock(return_value={"best": {"iteration": 1}})
    run = Mock(return_value={"failed_problems": 0})
    monkeypatch.setattr(loop, "run_agent", agent)
    monkeypatch.setattr("forlab.orchestrator.run_round", run)
    options = ["--partner-from", "first", "--donor-from", "second"]
    assert main(["agent", "nagy2015", *options]) == 0
    assert main(["round-run", "--round-dir", str(tmp_path), "--solve", *options]) == 0
    for cfg in (agent.call_args.args[1], run.call_args.kwargs["agent_config"]):
        assert (cfg.partner_from, cfg.donor_from) == ("first", "second")


def test_nagy_followup_keeps_heuristic_rule_and_ordinary_prompts_keep_default():
    row = InstanceEval("nagy2015", "practice", False, "feasible", None, 85, None, None, 1, 0.1, 10)
    candidate = loop._Candidate(Path("child"), {"iteration": 1, "summary": "summary"}, [row])
    cfg = loop.AgentConfig(time_limit=10)
    assert prompts.NAGY_GUARD in loop._feedback(candidate, candidate, cfg)
    candidate.dev = [replace(row, problem="other")]
    ordinary = loop._feedback(candidate, candidate, cfg)
    assert prompts.SOLVER_GUARD in ordinary and "Exit early only" in ordinary
