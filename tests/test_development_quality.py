"""Synthetic practice signals and mock archive updates only. No solver or agent processes."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forlab import evaluate
from forlab.agent import difficulty, loop, prompts, reference
from forlab.agent.backends import BackendResult
from forlab.generators import perishable
from forlab.problems import Instance


def case(folder, name):
    path = folder / name
    path.write_text(json.dumps({"label": name}))
    return Instance(name, path)


def result(name, cost, share=0.4):
    return evaluate.InstanceEval("synthetic", name, False, "feasible", 2, cost, 1000, None, 10 * share, share, 25)


def panel(folder, items, measure=None, direction="min"):
    checker = folder / "checker.py"
    checker.write_text("# fixture")
    return difficulty.Panel(checker, direction, folder / "report.json", iter(items), measure)


def test_tree_families_are_reproducible_and_have_capacity_safe_initial_stock():
    a, b, c = [perishable.generate(18, level) for level in range(3)]
    assert a == perishable.generate(18, 0) and a != perishable.generate(19, 0)
    assert a["days"] < c["days"] and len(a["items"]) < len(b["items"])
    assert len(a["suppliers"]) > 1 and a["express_days"] < b["express_days"]
    for data in (a, b, c):
        assert perishable.supports(data)
        assert all(len(edge) == len(data["items"]) for edge in data["demand"])
        assert len(data["regular_capacity"]) == len(data["express_capacity"]) == data["days"]
        assert all(item["regular"] > data["suppliers"][item["supplier"]]["rebate"] for item in data["items"])
        witness = perishable.witness(data)
        assert len(witness["express"]) == 2 ** data["days"] - 1
        assert witness["objective_value"] > 0 and not any(map(any, witness["regular"]))
    with pytest.raises(ValueError, match="storage overflow"):
        perishable.witness({**a, "cold_capacity": 0})


def test_zero_policy_charges_terminal_holding_disposal_and_shared_prefixes():
    data = dict(days=2, cold_capacity=3, demand=[[0], [0], [0], [0], [0], [0]],
                items=[dict(initial=[1, 1, 1], volume=1, lost=10, expire=5, hold=2)])
    # Each of four paths expires all three units, holding two on day one and one on day two.
    assert perishable.witness(data)["objective_value"] == 4 * (3 * 5 + 3 * 2)
    data["demand"][0] = [4]
    assert perishable.witness(data)["objective_value"] == 2 * (10 + 21)


@pytest.mark.parametrize("regime", perishable.SHIFT_REGIMES)
def test_demand_shifts_have_scarce_storage_staggered_leads_and_pooled_rebates(regime):
    data = perishable.generate_shift(29, regime)
    assert data == perishable.generate_shift(29, regime) != perishable.generate_shift(30, regime)
    assert perishable.supports(data)
    items = data["items"]
    assert 0 < data["express_days"] < data["days"] // 2
    assert perishable.witness(data)["objective_value"] > 0
    for group, terms in enumerate(data["suppliers"]):
        block = [item for item in items if item["supplier"] == group]
        assert {item["lead"] for item in block} == {1, 2, 3}
        assert max(item["minimum"] for item in block) < terms["threshold"]
        assert min(item["regular"] for item in block) > terms["rebate"] > 0
        volume = min(item["volume"] * item["pack"] for item in block) * terms["threshold"]
        assert volume <= min(data["regular_capacity"])
    demand = data["demand"]
    assert max(sum(q * item["volume"] for item, q in zip(items, row, strict=True))
               for row in demand) > data["cold_capacity"]
    if regime == "substitution":
        for j in range(0, len(items), 2):
            assert items[j]["supplier"] != items[j + 1]["supplier"]
            assert len({row[j] + row[j + 1] for row in demand}) == 1
            assert demand[0][j] != demand[1][j]
    else:
        # Average over both day-two outcomes and both intermediate branches.
        high = int(sum(demand[1]) > sum(demand[0]))
        future = [sum(map(sum, demand[start:start + 4])) for start in (6, 10)]
        assert future[high] < future[1 - high]


@pytest.mark.parametrize("regime", perishable.SHIFT_REGIMES)
def test_storage_pair_changes_only_capacity_and_preserves_the_witness(regime):
    data = perishable.generate_shift(51, regime)
    before = json.dumps(data, sort_keys=True)
    tight, loose = perishable.storage_pair(data)
    initial = sum(sum(item["initial"]) * item["volume"] for item in data["items"])
    assert initial <= tight["cold_capacity"] < data["cold_capacity"] < loose["cold_capacity"]
    assert tight["cold_capacity"] - initial == (data["cold_capacity"] - initial) // 2
    for control in (tight, loose):
        assert {**control, "cold_capacity": data["cold_capacity"]} == data
        assert perishable.witness(control) == perishable.witness(data)
    tight["demand"][0][0] += 1
    assert loose["demand"] == data["demand"]
    assert json.dumps(data, sort_keys=True) == before
    with pytest.raises(ValueError, match="headroom"):
        perishable.storage_pair(dict(data, cold_capacity=initial))


def test_loose_storage_counts_surviving_receipts_once_per_release_and_respects_quota():
    # On day two both releases can still be present despite different leads.
    # Only one express day is available and only the youngest initial lot survives.
    data = dict(days=3, cold_capacity=9, express_days=1,
                regular_capacity=[10, 20, 100], express_capacity=[6, 4, 7],
                items=[dict(lead=1, initial=[2, 0], volume=1),
                       dict(lead=2, initial=[0, 0, 2], volume=2)])
    tight, loose = perishable.storage_pair(data)
    assert tight["cold_capacity"] == 7
    assert loose["cold_capacity"] == 4 + 10 + 20 + 7 + 1
    # No terminal-day regular release can arrive, and an expired pack makes no contribution.
    data.update(regular_capacity=[20, 2, 1000], express_days=0)
    data["items"] = [dict(lead=1, initial=[0], volume=1)]
    _, loose = perishable.storage_pair(data)
    assert loose["cold_capacity"] == 20 + 1


def test_tree_calibration_keeps_controls_adds_shifts_and_reserves_growth(tmp_path, monkeypatch):
    sample = replace(case(tmp_path, "sample"), is_public=True)
    sample.path.write_text(json.dumps(perishable.generate(0, 0)))
    problem = SimpleNamespace(instances=[sample], text=lambda _: "{}")
    checked = []

    def check(checker, instance, answer, timeout):
        data = json.loads(instance.read_bytes())
        policy = json.loads(answer.read_bytes())
        assert policy == perishable.witness(data)
        checked.append(data)
        return SimpleNamespace(feasible=True, objective=policy["objective_value"])

    monkeypatch.setattr(difficulty, "run_checker", check)
    events, reserved = [], set()
    initial, offers = difficulty.calibration_plan(problem, tmp_path / "checker.py", tmp_path, reserved,
                                                  None, events)
    p = panel(tmp_path, offers, lambda items: [result(c.name, 50) for c in items])
    cases = [case(tmp_path, "original")]
    p.prepare(cases, initial=initial)
    controls = [perishable.generate(74_193_000 + i, i) for i in range(3)]
    shifts = [perishable.generate_shift(74_194_000 + i, mode)
              for i, mode in enumerate(perishable.SHIFT_REGIMES)]
    assert checked == controls + shifts and not events and len(reserved) == 5
    assert checked == [json.loads(c.path.read_bytes()) for c in cases[1:]]
    assert len(p.anchors) == 6 and len(list(offers)) == 2


def test_challenge_requires_checker_acceptance_and_content_uniqueness(tmp_path, monkeypatch):
    example = case(tmp_path, "sample")
    example = replace(example, is_public=True)
    example.path.write_text(json.dumps({"n": 1, "values": [1]}))
    task = SimpleNamespace(instances=[example], text=lambda _: "{}")
    events, reserved = [], set()
    source = "def generate_difficult(seed, level): pass"

    def trial(source, data, expr, timeout):
        if "generate_difficult" in expr:
            n = 10 if data["level"] == 0 else 20
            return {"n": n, "values": list(range(n))}
        return {"objective_value": 42}

    monkeypatch.setattr(difficulty.synthesis, "_trial", trial)
    check = Mock(side_effect=[SimpleNamespace(feasible=False), SimpleNamespace(feasible=True, objective=42)])
    monkeypatch.setattr(difficulty, "run_checker", check)
    proposed = list(difficulty.proposals(task, tmp_path / "unused", tmp_path, reserved, source, events))
    assert len(reserved) == len(proposed) == 1 and len(events) == 4 and check.call_count == 2
    assert json.loads(proposed[0].path.read_text())["n"] == 20
    assert proposed[0].path.parent == tmp_path / "practice"
    larger = case(tmp_path, "larger")
    larger.path.write_text(json.dumps({"n": 25, "values": list(range(25))}))
    assert not list(difficulty.proposals(task, tmp_path / "unused", tmp_path, set(), source, [],
                                         large_examples=[larger]))
    assert check.call_count == 2


@pytest.mark.parametrize("mode", ["matched", "confounded", "reversed", "rejected", "undeclared"])
def test_synthesized_capacity_pair_needs_two_checked_controls(tmp_path, monkeypatch, mode):
    sample = replace(case(tmp_path, "sample"), is_public=True)
    sample.path.write_text(json.dumps({"n": 1, "values": [1], "budget": 2}))
    task = SimpleNamespace(instances=[sample], text=lambda _: "{}")
    source = "def generate_difficult(seed, level): pass"
    if mode != "undeclared":
        source += "\nDEVELOPMENT_CAPACITY_FIELD = 'budget'"
    seeds = []

    def trial(source, data, expr, timeout):
        if "generate_difficult" not in expr:
            return {"objective_value": 0}
        seeds.append(data["seed"])
        level = data["level"]
        n = 10 + level if mode == "confounded" else 10
        return {"n": n, "values": list(range(n)), "budget": 20 + (level if mode == "reversed" else -level)}

    def check(checker, instance, answer, timeout):
        reject = mode == "rejected" and json.loads(instance.read_bytes())["budget"] == 19
        return SimpleNamespace(feasible=not reject, objective=0)

    monkeypatch.setattr(difficulty.synthesis, "_trial", trial)
    monkeypatch.setattr(difficulty, "run_checker", check)
    p = panel(tmp_path, [], lambda batch: [result(c.name, 9) for c in batch])
    count, p.offers = difficulty.calibration_plan(task, p.checker, tmp_path, set(), source, p.events)
    cases = []
    p.prepare(cases, initial=count)
    assert len(cases) == count == 3
    assert (seeds[0] == seeds[1]) == (mode != "undeclared")
    assert seeds[2] not in seeds[:2]
    assert ("loose then tight" in p.feedback()) == (mode == "matched")
    events = [event for event in p.events if "capacity_pair" in event]
    if mode in ("rejected", "undeclared"):
        assert not events
    else:
        assert events == [{"capacity_pair": [c.name for c in cases[:2]], "matched": mode == "matched"}]


def test_unseen_problem_freezes_one_first_feasible_comparator(tmp_path):
    p = panel(tmp_path, [])
    base = case(tmp_path, "base")
    p.bind([base])
    p.anchor_first("first", [replace(result("base", 10), status="timeout")])
    assert not p.anchors
    p.anchor_first("second", [result("base", 10)])
    p.anchor_first("third", [result("base", 9)])
    assert p.first_feasible == "second" and p.anchors["base"].objective == 10
    assert "first_feasible=10" in p.feedback()
    assert p.comparison([result("base", 9)])["wins"] == 1
    assert p.comparison([replace(result("base", 9), status="timeout")])["matched"] == 0


def test_partial_vector_cannot_lock_the_first_comparator_or_supply_a_row_best(tmp_path):
    p = panel(tmp_path, [case(tmp_path, "shift")])
    cases = [case(tmp_path, name) for name in ("a", "b")]
    p.bind(cases)
    incomplete = [result("a", 1), result("b", None)]
    p.anchor_first("partial", incomplete)
    assert not p.first_feasible and not p.anchors
    archive = {key: SimpleNamespace(snapshot=key, dev=[result("a", 9), result("b", 10)])
               for key in ("first", "second")}
    p.anchor_first("first", archive["first"].dev)
    p.escalate(cases, archive, lambda key, batch: [result("shift", 20 if key == "first" else 17)])
    assert p.anchors["shift"].objective == 20
    text = p.feedback(archive["first"].dev, archive=[incomplete, archive["second"].dev])
    assert "archive_best=9" in text and "archive_best=17" in text


@pytest.mark.parametrize("direction,best", [("min", 8), ("max", 11)])
def test_archive_targets_survive_missing_incumbent_without_fabricating_lift(tmp_path, direction, best):
    def timed_out(batch):
        return [replace(result(c.name, None), status="timeout") for c in batch]

    p = panel(tmp_path, [], timed_out, direction)
    p.bind([case(tmp_path, "difficult")])
    parent = [result("difficult", 11)]
    failed = [result("difficult", -1 if direction == "min" else 99),
              replace(result("demo", 10), public=True, status="timeout")]
    assert not p.feedback(parent, archive=[failed])
    text = p.feedback(parent, archive=[failed, parent, [result("difficult", 8)]])
    assert f"difficult no_frozen_target archive_best={best}" in text
    assert not p.anchors and p.comparison(parent)["matched"] == 0
    assert "lift=" not in text and "bound=" not in text


def test_fast_incumbent_escalates_preserving_original_cases_and_checker_binding(tmp_path):
    cases = [case(tmp_path, "original")]
    offers = [case(tmp_path, f"new{i}") for i in range(5)]
    p = panel(tmp_path, offers, lambda batch: [result(c.name, 25, 0.1) for c in batch])
    p.prepare(cases)
    assert [c.name for c in cases] == ["original", "new0", "new1", "new2", "new3"]
    assert len(p.anchors) == len(cases)
    p.verify(cases)
    assert reference.matching_overrides(p.anchors, cases, p.checker) == p.anchors
    for path in (cases[1].path, p.checker):
        before = path.read_bytes()
        path.write_bytes(before + b" ")
        with pytest.raises(ValueError, match="changed"):
            p.verify(cases)
        path.write_bytes(before)


def test_archive_ties_trigger_paired_replay_until_objectives_separate(tmp_path):
    cases = [case(tmp_path, "base")]
    offers = [case(tmp_path, f"extra{i}") for i in range(2)]
    p = panel(tmp_path, offers)
    p.bind(cases)
    archive = {i: SimpleNamespace(snapshot=i, dev=[result("base", 5, i / 10)]) for i in (1, 2, 3)}
    replay = Mock(side_effect=lambda i, batch: [result(batch[0].name, 4 if batch == offers[:1] else i)])
    spread = p.escalate(cases, archive, replay)
    assert spread["distinct_vectors"] == 3 and spread["separating_rows"] == 1
    assert replay.call_count == 6
    assert all([r.instance for r in c.dev] == [i.name for i in cases] for c in archive.values())
    assert p.events[0]["saturated"] and p.events[1]["saturated"] and not p.events[-1]["saturated"]


def test_no_variance_credit_for_public_timing_failure_or_missing_data():
    baseline = result("common", 10)
    spread = difficulty.objective_spread([
        [baseline, replace(result("demo", 20), public=True)],
        [replace(result("demo", 30), public=True), replace(baseline, time_share=0.99)],
        [replace(baseline, status="timeout", objective=None)], [result("other", 40)], []])
    assert spread == {"saturated": True, "feasible_vectors": 2, "distinct_vectors": 1, "separating_rows": 0}


def test_easy_variation_and_public_failures_cannot_mask_a_flat_challenge(tmp_path):
    p = panel(tmp_path, [case(tmp_path, "hard"), case(tmp_path, "shift")])
    cases = [case(tmp_path, "easy")]
    p.prepare(cases, initial=1)
    archive = {}
    for i in range(3):
        public = replace(result("demo", 9), public=True, status="timeout" if i == 2 else "feasible")
        archive[i] = SimpleNamespace(snapshot=i, dev=[public, result("easy", 5 + i),
                                                      result("hard", 2 if i == 2 else 10)])
    replay = Mock(side_effect=lambda i, batch: [result(batch[0].name, 8 - i)])
    report = p.escalate(cases, archive, replay)
    assert p.events[0]["challenge_saturated"] and not p.events[0]["saturated"]
    assert replay.call_count == 3 and report["feasible_vectors"] == 2
    assert report["challenge_ranges"] == {"hard": [10, 10], "shift": [7, 8]}
    assert report["challenge_vectors"] == 2 and not report["challenge_saturated"]
    assert report["crossing_pairs"] == 0


@pytest.mark.parametrize("direction,best", [("min", (-3, 6)), ("max", (-2, 8))])
def test_crossing_pairs_offer_row_targets_without_moving_the_anchor(tmp_path, direction, best):
    p = panel(tmp_path, [case(tmp_path, name) for name in ("first", "second")],
              lambda items: [result(c.name, 9) for c in items], direction)
    cases = []
    p.prepare(cases)
    a = [result("first", -3), result("second", 8)]
    b = [result("second", 6), result("first", -2)]
    failed = [result("first", -100), result("second", 100),
              replace(result("demo", 10), public=True, status="timeout")]
    archive = [a, b, failed, [result("second", -100)]]
    spread = difficulty.objective_spread(archive, cases=p.identities, challenges=p.challenges)
    assert spread["crossing_pairs"] == 1 and spread["challenge_vectors"] == 2
    text = p.feedback(a, archive=archive)
    for name, target in zip(p.challenges, best, strict=True):
        assert any(line.startswith(name) and f"archive_best={target}" in line for line in text.splitlines())
    assert "100" not in text and "demo" not in text
    assert all(anchor.objective == 9 for anchor in p.anchors.values())


@pytest.mark.parametrize("direction,cost,bound", [("min", 9, 8), ("max", -9, -8)])
def test_incumbent_lift_is_directional_with_matched_dual_only(tmp_path, direction, cost, bound):
    p = panel(tmp_path, [], lambda items: [result("example", 10 if cost > 0 else -10)], direction)
    p.bind([case(tmp_path, "example")])
    ref = replace(p.anchors["example"], dual_bound=bound)
    text = p.feedback([result("example", cost)], {"example": ref})
    assert "lift=+10.0000%" in text and "gap=12.500%" in text
    for edited in (replace(ref, content_sha256="changed"), replace(ref, dual_bound=cost * 2)):
        assert "gap=" not in p.feedback([result("example", cost)], {"example": edited})


def test_profile_only_forwards_known_bounded_numbers(tmp_path):
    folder = tmp_path / "tmp"
    folder.mkdir()
    profile = folder / "practice_profile.json"
    profile.write_text(json.dumps(dict(branch="repair", first_s=0.2, model_s=-1, last_gain_s=30,
                                       search_s=True, replay_s="ignore", arbitrary="ignore", gap_pct=3)))
    assert evaluate.practice_profile(tmp_path, 10) == "self-report repair first_s=0.2 gap_pct=3"
    for malformed in ("{", "[]" * 1024, '{"branch":"untrusted", "model_s":NaN}'):
        profile.write_text(malformed)
        assert evaluate.practice_profile(tmp_path, 10) == ""


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("baseline", ["incumbent", "first_feasible", "timeout"])
def test_simulated_search_isolates_fresh_children_and_rescores_all_snapshots(tmp_path, tie, baseline):
    incumbent = baseline != "first_feasible"
    work = tmp_path / "work"
    work.mkdir()
    for name in ("candidate", "practice", "notes"):
        (work / name).mkdir()
    if incumbent:
        (work / "seed").mkdir()
        (work / "seed/solve.py").write_text("# fixture seed")
    (work / "notes/example.md").write_text("public methodology")
    output = tmp_path / "snapshots"
    output.mkdir()
    calls = []

    class Simulated:
        name = "offline"

        def run(self, prompt, workdir, **kwargs):
            calls.append(prompt)
            child = workdir / "candidate/solve.py"
            if len(calls) in (2, 3):
                assert workdir != work and not child.exists()
                assert not (workdir / "seed").exists() and not list(workdir.glob("iter-*"))
                assert not list(workdir.glob("prompt-*")) and (workdir / "notes/example.md").exists()
                assert "seed/solve.py" not in prompt and "fixture seed" not in prompt
                assert "Do not rewrite from scratch" not in prompt and "from scratch" in prompt
            child.write_text(f"# inert marker {len(calls)}")
            return BackendResult("ok", True)

    def simulated(snapshot, batch):
        return [result(c.name, 10 if tie or c.name == "base" else 11 - int(snapshot.name[5:])) for c in batch]

    cases = [case(tmp_path, "base")]

    def benchmark(batch):
        if baseline == "timeout":
            return [replace(result(c.name, None), status="timeout") for c in batch]
        return [result(c.name, 10) for c in batch]

    p = panel(tmp_path, [case(tmp_path, "hard")], benchmark if incumbent else None)
    p.bind(cases)
    cfg = loop.AgentConfig(iterations=2, population_size=3, evolutionary=True, time_limit=10)
    history, candidates, stopped = loop._search(cfg, loop._CheckedBackend(Simulated(), []), work, output,
                                                loop.SEED_NOTE if incumbent else "", "min", simulated, cases, panel=p)
    assert [r["warm_started"] for r in history[:3]] == [incumbent, False, False]
    order = ["metaheuristic", "exact_mip", "matheuristic"] if incumbent else list(loop.PARADIGMS)
    assert [r["paradigm"] for r in history[:3]] == order
    assert all(not r["parent_ids"] for r in history[:3])
    assert all(len(c.dev) == len(c.entry["eval"]) == 2 for c in candidates.values())
    assert all(("incumbent=10" in text) == (baseline == "incumbent") for text in calls[:3])
    assert all("first_feasible=" not in text and "archive_best" not in text for text in calls[:3])
    if baseline == "timeout":
        assert not p.anchors
    else:
        assert p.anchors["base"].objective == 10
    if tie:
        assert stopped == "development_saturated" and len(calls) == 3
    else:
        assert len(calls) == 6 and "archive_best=8" in calls[3]
        if baseline == "timeout":
            assert all("no_frozen_target" in text and "lift=" not in text for text in calls[3:])
        else:
            assert "candidate=9" in calls[4]
            assert all(f"{baseline}=10" in text for text in calls[3:])
        assert history[2]["dev_utility"] > history[0]["dev_utility"]
        assert history[4]["parent_ids"] == ["iter-2"]
        assert all(h["dev_score"] == 2 for h in history)


def test_prompt_contract_limits_portfolio_and_requires_a_global_proof():
    assert "matched full budgets" in prompts.TASK
    assert "anywhere in one candidate package" in prompts.SOLVER_GUARD
    assert "global certificate" in prompts.SOLVER_GUARD and "next better integer" in prompts.SOLVER_GUARD
    assert "global certificate" in prompts.PARADIGM_GUIDANCE["exact_mip"]
    assert "generate_difficult" in prompts.build_generator_synthesis_prompt("sample", "public", "{}")
    assert prompts.CAPACITY_CONTROL in prompts.build_generator_synthesis_prompt("sample", "public", "{}")
