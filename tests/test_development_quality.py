"""Synthetic practice signals and mock archive updates only. No solver or agent processes."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forlab import evaluate
from forlab.agent import difficulty, loop, prompts, reference, synthesis
from forlab.agent.backends import MOCK_WATCHDOG, STUB, BackendResult
from forlab.cli import main
from forlab.generators import perishable
from forlab.problems import Instance, Problem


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
    profile.write_text(json.dumps(dict(replay_s=0.8, write_s=0.12, shutdown_s=0.3)))
    assert evaluate.practice_profile(tmp_path, 10) == "self-report replay_s=0.8 write_s=0.12 shutdown_s=0.3"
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


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_family_balance_protects_single_original_against_many_capped_wins(tmp_path, direction, sign):
    cases = [case(tmp_path, name) for name in ("original", "a", "b", "c", "d")]
    p = panel(tmp_path, [], lambda batch: [result(i.name, sign * 100) for i in batch], direction)
    p.bind(cases)
    p.families.update(dict.fromkeys("abcd", "challenge"))

    def selection(costs, failed=False):
        rows = [result(i.name, sign * value) for i, value in zip(cases, costs, strict=True)]
        if failed:
            rows[0] = replace(rows[0], status="timeout", objective=None)
        assert all(row.score == 2 for row in rows)
        return p.selection(rows, loop._rescore({"id": rows}, direction, dict.fromkeys(p.identities, 100))["id"])

    ordinary = selection([80, 100, 100, 100, 100])
    many = selection([100, 80, 80, 80, 80])
    assert ordinary["utility"] == pytest.approx(many["utility"])
    loss = selection([101, 1, 1, 1, 1])
    assert loss["worst_loss"] == pytest.approx(1 / 101)
    assert ordinary["utility"] > loss["utility"] > selection([100, 1, 1, 1, 1], failed=True)["utility"]
    assert loss["utility"] > selection([120, 1, 1, 1, 1])["utility"]


def test_cooperation_uses_frozen_seed_and_best_complement_in_isolation(tmp_path):
    work, output = tmp_path / "workspace", tmp_path / "snapshots"
    (work / "candidate").mkdir(parents=True)
    (work / "seed").mkdir()
    output.mkdir()
    seed = work / "seed/solve.py"
    seed.write_text("# frozen")
    cases = [case(tmp_path, name) for name in ("original", "a", "b", "c")]
    p = panel(tmp_path, [], lambda batch: [result(i.name, 100) for i in batch])
    p.bind(cases)
    p.families.update(dict.fromkeys("abc", "challenge"))
    p.incumbent_digest = loop.sha256_file(seed)
    calls = []

    class Synthetic:
        name = "mock"

        def run(self, prompt, workdir, **kwargs):
            calls.append(prompt)
            child = workdir / "candidate/solve.py"
            if len(calls) == 3:
                # Mutable workspace history cannot replace either frozen input.
                seed.write_text("# changed")
                (work / "iter-2/solve.py").write_text("# changed")
            if len(calls) == 4:
                assert work != workdir
                assert child.read_text() == (workdir / "seed/solve.py").read_text() == "# frozen"
                assert (workdir / "iter-2/solve.py").read_text() == "# 2"
                assert not (workdir / "iter-1").exists() and not (workdir / "iter-3").exists()
                assert not list(workdir.glob("prompt-*"))
                for term in ("seed/solve.py", "iter-2/solve.py", "two isolated spawned", "one thread each",
                             "adopts a better shared plan", "fully replay", "one worker on tiny", "Reap both"):
                    assert term in prompt
            child.write_text(f"# {len(calls)}")
            return BackendResult("ok", True)

    def measure(snapshot, batch):
        costs = {"iter-1": [100] * 4, "iter-2": [60, 130, 130, 130], "iter-3": [100, 77, 77, 77],
                 "iter-4": [60, 77, 77, 77]}.get(snapshot.name, [101] * 4)
        return [result(c.name, v) for c, v in zip(batch, costs, strict=True)]

    cfg = loop.AgentConfig(iterations=2, population_size=3, evolutionary=True, time_limit=10)
    history, candidates, stopped = loop._search(cfg, loop._CheckedBackend(Synthetic(), []), work, output,
                                                loop.SEED_NOTE, "min", measure, cases, panel=p)
    assert stopped is None and len(calls) == 6
    assert sum(prompts.COOPERATION in text for text in calls) == 1
    coop = history[3]
    assert coop["parent_ids"] == ["seed", "iter-2"]
    assert coop["cooperative_opportunity"] == pytest.approx(0.2)
    assert coop["input_sha256"] == {"seed": p.incumbent_digest, "iter-2": history[1]["solve_py_sha256"]}
    assert history[1]["key"] < history[2]["key"] < coop["key"]
    assert max(candidates, key=lambda k: candidates[k].entry["key"]) == "iter-4"
    assert loop._write_archive(candidates, cfg, work).best_candidate().id == "iter-4"


@pytest.mark.parametrize("failed", [False, True])
def test_external_partner_cooperates_first_but_never_enters_confirmation(tmp_path, monkeypatch, failed):
    cases = [case(tmp_path, name) for name in ("tiny_instance", "private_one", "private_two")]
    problem = Problem("maxcut", tmp_path, "min", instances=cases)
    problem.checker.write_text("# simulated checker")
    monkeypatch.setattr(loop, "load_problem", lambda *a, **kw: problem)
    partner = tmp_path / "external"
    cfg = loop.AgentConfig(partner_from=str(partner), out_root=tmp_path / "out", runs_root=tmp_path / "runs",
                           evolutionary=True, iterations=2, population_size=1, min_mem_mb=0, confirm_all=True,
                           held_out=0, ood_fallback=False, use_frozen_references=False)
    (dev,), (held,) = synthesis.split_dev_held_out(cases, seed=cfg.split_seed)
    incumbent = cfg.out_root / problem.slug
    incumbent.mkdir(parents=True)
    (incumbent / "solve.py").write_text("# incumbent")
    partner.mkdir()
    (partner / "solve.py").write_text("# donor")
    (partner / "helper.py").write_text("# frozen helper")
    (partner / "provenance.json").write_text(json.dumps({"private": held.name}))
    evaluations = []

    def measure(snapshot, problem, batch, **kwargs):
        evaluations.append((snapshot.name, [i.name for i in batch]))
        if snapshot.name == "partner":
            assert snapshot != partner and not (snapshot / "provenance.json").exists()
            (partner / "helper.py").write_text("# changed after staging")
        # The donor outranks both children, which both improve the incumbent.
        cost = {"partner": 40, "iter-1": 90, "iter-2": 80}.get(snapshot.name, 100)
        return [replace(result(i.name, cost), public=i.public, reference=None, score=None) for i in batch]

    monkeypatch.setattr(loop, "evaluate_problem", measure)
    calls = []

    class Editor:
        name = "offline"

        def run(self, prompt, workdir, **kwargs):
            calls.append(prompt)
            assert held.name not in prompt and prompts.COOPERATION in prompt
            assert "Do not rewrite from scratch" not in prompt
            assert (workdir / "candidate/solve.py").read_text() == (workdir / "seed/solve.py").read_text()
            if len(calls) == 1:
                assert evaluations[-1] == ("partner", ["tiny_instance", dev.name])
                assert "partner/solve.py" in prompt and "lift=+60.0000%" in prompt
                assert (workdir / "partner/helper.py").read_text() == "# frozen helper"
                assert not (workdir / "partner/provenance.json").exists()
            else:
                assert "iter-1/solve.py" in prompt and not (workdir / "partner").exists()
            if failed:
                return BackendResult("failed", False)
            (workdir / "candidate/solve.py").write_text(MOCK_WATCHDOG + STUB + f"# child {len(calls)}")
            return BackendResult("ok", True)

    out = loop.run_agent(problem.slug, cfg, Editor())
    run = Path(out["workdir"])
    assert (run / "partner/helper.py").read_text() == "# frozen helper"
    assert [batch for key, batch in evaluations if key == "partner"] == [["tiny_instance", dev.name]]
    confirmed = [key for key, batch in evaluations if held.name in batch]
    if failed:
        assert not confirmed and not out["promoted"] and out["best"] is None
        return
    assert confirmed.count("iter-2") == 3 and set(confirmed) == {"iter-2", problem.slug}
    assert out["promoted"] and out["best"]["iteration"] == 2
    assert (incumbent / "solve.py").read_text().endswith("# child 2")
    first, second = json.loads((run / "history.json").read_text())
    assert not first["warm_started"] and not first["fresh_start"]
    assert first["parent_ids"] == ["seed", "partner"] and second["parent_ids"] == ["seed", "iter-1"]
    assert first["input_sha256"]["partner"] == loop.sha256_file(run / "partner/solve.py")


def test_partner_without_initial_gain_keeps_warm_start_and_replays_challenges(tmp_path, make_algo):
    work, artifacts = tmp_path / "work", tmp_path / "snapshots"
    (work / "candidate").mkdir(parents=True)
    (work / "seed").mkdir()
    artifacts.mkdir()
    seed = work / "seed/solve.py"
    seed.write_text("# seed")
    cases = [case(tmp_path, "base")]
    p = panel(tmp_path, [case(tmp_path, "challenge")], lambda batch: [result(i.name, 100) for i in batch])
    p.bind(cases)
    p.incumbent_digest = loop.sha256_file(seed)
    cfg = loop.AgentConfig(partner_from=str(make_algo("# donor")), evolutionary=True,
                           iterations=1, population_size=1, time_limit=10)

    def measure(snapshot, batch):
        cost = 70 if snapshot.name == "partner" else 90
        return [replace(result(i.name, 100 if i.name == "base" else cost), reference=None, score=None)
                for i in batch]

    provider = SimpleNamespace(name="offline", run=Mock(return_value=BackendResult("ok", True)))
    history, candidates, _ = loop._search(cfg, loop._CheckedBackend(provider, []), work, artifacts,
                                          loop.SEED_NOTE, "min", measure, cases, panel=p)
    assert history[0]["warm_started"] and prompts.COOPERATION not in provider.run.call_args.args[0]
    donor = candidates["partner"]
    assert donor.pairwise == {"base": 1, "challenge": 1}
    assert donor.entry["paired_dev"]["wins"] == 1 and donor.entry["paired_dev"]["matched"] == 2
    assert donor.entry["dev_utility"] > history[0]["dev_utility"]
    assert [row["instance"] for row in donor.entry["eval"]] == ["base", "challenge"]


def test_external_partner_requires_solver_and_checks_helper_files(tmp_path, make_algo):
    with pytest.raises(ValueError, match="solve.py"):
        loop._stage_partner(tmp_path / "missing", tmp_path, [])
    partner = make_algo("# donor")
    (partner / "helper.py").write_text("# private_case")
    with pytest.raises(ValueError, match="Private identifier"):
        loop._stage_partner(partner, tmp_path, ["private_case"])


def test_guidance_is_run_local_utf8_and_subject_to_prompt_guard(tmp_path):
    problem = Problem("synthetic", tmp_path, "min")
    cfg = loop.AgentConfig(time_limit=10)
    original = loop._task(problem, cfg, tmp_path, [])
    guidance = tmp_path / "guidance.md"
    text = "Preserve α and {capacity} in the local repair."
    guidance.write_text(text, encoding="utf-8")
    task = loop._task(problem, replace(cfg, guidance_file=guidance), tmp_path, [])
    assert task == original + "\n\n## Additional development guidance\n" + text
    assert loop._task(problem, cfg, tmp_path, []) == original
    backend = loop._CheckedBackend(Mock(), ["private_case"])
    guidance.write_text("inspect private_case", encoding="utf-8")
    with pytest.raises(ValueError, match="held-out"):
        backend.run(loop._task(problem, replace(cfg, guidance_file=guidance), tmp_path, []), tmp_path)
    backend.provider.run.assert_not_called()


def test_agent_and_round_forward_partner_and_guidance(monkeypatch, tmp_path):
    agent = Mock(return_value={"best": {"iteration": 1}})
    run = Mock(return_value={"failed_problems": 0})
    monkeypatch.setattr(loop, "run_agent", agent)
    monkeypatch.setattr("forlab.orchestrator.run_round", run)
    options = ["--partner-from", "external", "--guidance-file", "notes.md"]
    assert main(["agent", "maxcut", *options]) == 0
    assert main(["round-run", "--round-dir", str(tmp_path), "--solve", *options]) == 0
    for cfg in (agent.call_args.args[1], run.call_args.kwargs["agent_config"]):
        assert cfg.partner_from == "external" and cfg.guidance_file == Path("notes.md")


def test_private_indexes_prevent_reusing_practice_and_held_draws_in_both_generators(tmp_path, monkeypatch):
    cfg = loop.AgentConfig(backend="mock", iterations=1, held_out=1, held_out_size="small",
                           out_root=tmp_path / "out", runs_root=tmp_path / "runs", min_mem_mb=0)
    tiny = case(tmp_path, "tiny_instance")
    tiny.path.write_text('{"cost": 1}')
    problem = Problem("maxcut", tmp_path, "min", instances=[tiny])
    problem.checker.write_text("# simulated checker")
    monkeypatch.setattr(loop, "load_problem", lambda *a, **kw: problem)
    private = cfg.runs_root / ".evaluation-private" / problem.slug
    for key, cost in (("practice", 11), ("held", 22)):
        record = private / f"prior-{key}"
        record.mkdir(parents=True)
        data = {"practice": [], "held": []}
        data[key].append(synthesis._digest({"cost": cost}).hex())
        (record / "case-digests.json").write_text(json.dumps(data))

    # Both generators draw the old practice and held cases before a fresh holdout.
    monkeypatch.setattr(loop.generators, "make", Mock(side_effect=[{"cost": v} for v in (11, 22, 33, 44, 55)]))
    monkeypatch.setattr(synthesis, "_certify_ood_instance", lambda *a, **kw: True)
    monkeypatch.setattr(synthesis, "_deterministic_ood_variant",
                        Mock(side_effect=[{"cost": v} for v in (11, 22, *range(66, 86))]))
    monkeypatch.setattr(loop, "evaluate_problem", lambda folder, problem, batch, **kw: [
        replace(result(i.name, 100), public=i.public) for i in batch])
    out = loop.run_agent(problem.slug, cfg)
    record = private / Path(out["workdir"]).name / "case-digests.json"
    held = set(json.loads(record.read_text())["held"])
    assert len(held) == 1 + len(synthesis.OOD_BUCKETS)
    assert held.isdisjoint(synthesis._digest({"cost": v}).hex() for v in (11, 22))
    assert held.issuperset(synthesis._digest({"cost": v}).hex() for v in (33, 66))


def test_density_splits_remain_distinct_when_dense_weights_are_reserved(tmp_path):
    tiny = case(tmp_path, "tiny_instance")
    data = {"n": 3, "weights": [2, 3, 7], "budget": 6}
    tiny.path.write_text(json.dumps(data))
    problem = Problem("fresh", tmp_path, "max", instances=[tiny])
    reserved = {synthesis._digest({**data, "weights": [1, 1, 1]})}
    suite = synthesis.synthesize_ood_suite(problem, tmp_path / "suite", reserved_digests=reserved)
    density = [i for i in suite.dev + suite.held_out if i.name.startswith("ood_density_extreme_")]
    assert len({loop._case_digest(i.path) for i in density}) == 2
    assert all(min(json.loads(i.path.read_text())["weights"]) > data["budget"] for i in density)


@pytest.mark.parametrize("name", ["notes", "quicktest.py"])
def test_fresh_island_rejects_redirected_workspace_inputs(tmp_path, name):
    work = tmp_path / "workspace"
    (work / "seed").mkdir(parents=True)
    (work / "seed/solve.py").write_text("# unrelated parent")
    target = work / ("seed" if name == "notes" else "seed/solve.py")
    (work / name).symlink_to(target)
    backend = Mock()
    backend.run.return_value = BackendResult("ok", True)
    with pytest.raises(ValueError, match="symbolic link"):
        loop._fresh_island(backend, "synthetic", work, None)
    backend.run.assert_not_called()


@pytest.mark.parametrize("complement", [False, True])
def test_tied_islands_can_still_complement_the_incumbent(tmp_path, complement):
    work, output = tmp_path / "workspace", tmp_path / "snapshots"
    (work / "candidate").mkdir(parents=True)
    (work / "seed").mkdir()
    output.mkdir()
    seed = work / "seed/solve.py"
    seed.write_text("# frozen")
    cases = [case(tmp_path, name) for name in ("ordinary", "stress")]
    p = panel(tmp_path, [], lambda batch: [result(i.name, 100) for i in batch])
    p.bind(cases)
    p.incumbent_digest = loop.sha256_file(seed)
    calls = []

    class Synthetic:
        name = "mock"

        def run(self, prompt, workdir, **kwargs):
            calls.append(prompts.COOPERATION in prompt)
            (workdir / "candidate/solve.py").write_text(f"# island {len(calls)}")
            return BackendResult("ok", True)

    def measure(snapshot, batch):
        costs = [90 if complement else 100, 120]
        if snapshot.name == "iter-3":
            costs = [90, 100]
        return [result(c.name, v) for c, v in zip(batch, costs, strict=True)]

    cfg = loop.AgentConfig(iterations=2, population_size=2, evolutionary=True, time_limit=10)
    history, _, stopped = loop._search(cfg, loop._CheckedBackend(Synthetic(), []), work, output,
                                      loop.SEED_NOTE, "min", measure, cases, panel=p)
    assert history[1]["development_spread"]["saturated"]
    if complement:
        assert calls == [False, False, True, False]
        assert history[2]["parent_ids"] == ["seed", "iter-1"]
        assert history[2]["development_selection"]["tier"] == 2
        assert stopped is None
    else:
        assert calls == [False, False]
        assert stopped == "development_saturated"


@pytest.mark.parametrize("distinct", [False, True])
def test_first_feasible_donors_compare_helpers_even_with_shared_launcher(tmp_path, distinct):
    work, output = tmp_path / "workspace", tmp_path / "snapshots"
    (work / "candidate").mkdir(parents=True)
    output.mkdir()
    cases = [case(tmp_path, "practice")]
    p = panel(tmp_path, [])
    p.bind(cases)
    calls = []

    class Synthetic:
        name = "mock"

        def run(self, prompt, workdir, **kwargs):
            calls.append(prompts.COOPERATION in prompt)
            if calls[-1]:
                assert not (workdir / "seed").exists()
                assert (workdir / "iter-1/search.py").read_text() == "# first"
                assert (workdir / "iter-2/search.py").read_text() == "# second"
            (workdir / "candidate/solve.py").write_text("# shared launcher")
            label = "# second" if len(calls) == 2 and distinct else "# first"
            (workdir / "candidate/search.py").write_text(label)
            return BackendResult("ok", True)

    def measure(snapshot, batch):
        return [result(c.name, 100 if snapshot.name == "iter-1" else 80) for c in batch]

    cfg = loop.AgentConfig(iterations=2, population_size=2, evolutionary=True, time_limit=10)
    history, _, _ = loop._search(cfg, loop._CheckedBackend(Synthetic(), []), work, output, "", "min",
                                 measure, cases, panel=p)
    assert history[0]["solve_py_sha256"] == history[1]["solve_py_sha256"]
    assert calls == [False, False, distinct, False]
    if distinct:
        assert history[2]["parent_ids"] == ["iter-1", "iter-2"]


def test_no_cooperation_on_contaminated_or_unmatched_comparisons(tmp_path):
    p = panel(tmp_path, [], lambda batch: [result(i.name, 10) for i in batch])
    p.bind([case(tmp_path, "practice")])
    p.incumbent_digest = "frozen"
    good = result("practice", 8)
    bad = replace(result("public", 1), public=True, status="timeout")

    def donor(rows, digest="new"):
        return {"trial": SimpleNamespace(dev=rows, entry=dict(solve_py_sha256=digest, key=(1,)))}

    for invalid in (donor([good, bad]), donor([]), donor([good], "frozen"),
                    donor([replace(good, status="timeout")]), donor([result("practice", 12)])):
        assert p.complement(invalid, "frozen") is None
    assert not p.complement(donor([good]), "mismatch")
    assert p.complement(donor([good]), "frozen")[:2] == ("seed", "trial")
    p.anchors.clear()
    assert not p.complement(donor([good]), "frozen")


def test_unseen_large_draws_and_stresses_keep_originals_and_require_witnesses(tmp_path, monkeypatch):
    public = replace(case(tmp_path, "public"), is_public=True)
    original = case(tmp_path, "original")
    task = SimpleNamespace(slug="synthetic", instances=[public], text=lambda _: "{}")

    def payload(seed, count=12):
        return dict(n=count, costs=[seed + 1] * count, demand=[3] * count, capacity=1000)

    public.path.write_text(json.dumps(payload(0, 1)))
    original.path.write_text(json.dumps(payload(7)))
    before = original.path.read_bytes()
    seen = []

    def draw(source, seed, size, timeout):
        assert size == "large" and source == "generator" and seed not in seen
        seen.append(seed)
        if len(seen) == 1:
            return payload(7)
        if len(seen) == 3:
            return payload(seed, 6)
        return payload(seed)

    monkeypatch.setattr(difficulty.synthesis, "_call_generate", draw)
    monkeypatch.setattr(difficulty.synthesis, "_trial", lambda *args: {"objective_value": 1})
    checked = []

    def checker(path, instance, solution, timeout):
        checked.append(json.loads(instance.read_text()))
        assert json.loads(solution.read_text())["objective_value"] == 1
        return SimpleNamespace(feasible=len(checked) != 3, objective=1)

    monkeypatch.setattr(difficulty, "run_checker", checker)
    events, reserved = [], {difficulty.synthesis._digest(payload(7))}
    additions = list(difficulty.expand_large(task, tmp_path / "checker.py", tmp_path, reserved,
                                             "generator", "witness", events, [original]))
    assert original.path.read_bytes() == before
    assert len(additions) == 8 and len(reserved) == 9
    assert len(seen) == 11 and len(checked) == 9
    assert all("rejected_large" in event for event in events)
    assert [role for _, role in additions] == ["native"] * 3 + [
        "stress/" + b for b in difficulty.synthesis.OOD_BUCKETS]
    values = {family: json.loads(c.path.read_text()) for c, family in additions}
    scaled = values.pop("stress/scale_up")
    assert scaled["n"] == len(scaled["costs"]) == len(scaled["demand"]) == 24
    assert all(type(v) is int for v in scaled["costs"] + scaled["demand"])
    assert all(data["n"] == 12 for data in values.values())
    assert values["stress/tight_cliff"]["capacity"] < 1000
    assert values["stress/density_extreme"]["demand"] != [3] * 12


def test_large_matrix_expansion_preserves_the_default_public_recipe():
    data = {"n": 2, "costs": [[10, 12], [14, 16]], "scale": "large"}
    schema = {"properties": {"scale": {"enum": ["medium", "large"]}}}
    variant = difficulty.synthesis._deterministic_ood_variant
    default = variant(data, schema, "scale_up", 23)
    scaled = variant(data, schema, "scale_up", 23, scale_factor=2)
    assert default["n"] == 10 and default["scale"] == "medium"
    assert scaled["n"] == 4 and scaled["scale"] == "large"
    assert len(scaled["costs"]) == 4 and all(len(row) == 4 for row in scaled["costs"])
    assert all(type(cost) is int for row in scaled["costs"] for cost in row)
    assert any(row[:2] != row[2:] for row in scaled["costs"])
    assert data["n"] == 2 and default == variant(data, schema, "scale_up", 23)


def test_cost_only_change_cannot_claim_structural_growth(tmp_path, monkeypatch):
    public = replace(case(tmp_path, "public"), is_public=True)
    public.path.write_text(json.dumps(dict(n=1, costs=[1])))
    task = SimpleNamespace(slug="synthetic", instances=[public], text=lambda _: "{}")
    monkeypatch.setattr(difficulty.synthesis, "_call_generate",
                        lambda source, seed, size, timeout: dict(n=12, costs=[seed] * 12))
    monkeypatch.setattr(difficulty.synthesis, "OOD_BUCKETS", ("scale_up",))
    monkeypatch.setattr(difficulty.synthesis, "_scale",
                        lambda data, *args: dict(data, costs=[1] * data["n"]))
    certify = Mock()
    monkeypatch.setattr(difficulty, "_certify", certify)
    events = []
    additions = list(difficulty.expand_large(task, None, tmp_path, set(), "generator", "witness", events, []))
    assert [family for _, family in additions] == ["native"] * 3
    assert certify.call_count == 3
    assert len(events) == 3 and events[-1] == {"unavailable_large": "stress/scale_up"}


def test_bounded_tree_expansion_preserves_depth_and_witness(tmp_path, monkeypatch):
    public = replace(case(tmp_path, "public"), is_public=True)
    public.path.write_text(json.dumps(perishable.generate(0, 0)))
    large = case(tmp_path, "native")
    original = perishable.generate(1, 2)
    large.path.write_text(json.dumps(original))
    problem = SimpleNamespace(slug="synthetic", instances=[public], text=lambda _: "{}")

    def verify(checker, instance, answer, timeout):
        data = json.loads(instance.read_text())
        witness = json.loads(answer.read_text())
        assert witness == perishable.witness(data)
        return SimpleNamespace(feasible=True, objective=witness["objective_value"])

    monkeypatch.setattr(difficulty, "run_checker", verify)
    monkeypatch.setattr(difficulty.synthesis, "OOD_BUCKETS", ("scale_up",))
    events = []
    rows = list(difficulty.expand_large(problem, None, tmp_path, set(), None, None, events, [large]))
    assert not events and [family for _, family in rows] == ["native"] * 3 + ["stress/scale_up"]
    scaled = json.loads(rows[-1][0].path.read_text())
    assert scaled["days"] == original["days"] and len(scaled["demand"]) == len(original["demand"])
    assert len(scaled["items"]) == 2 * len(original["items"])
    assert all(len(row) == len(scaled["items"]) for row in scaled["demand"])
