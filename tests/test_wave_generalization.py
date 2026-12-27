"""Only synthetic observations, generated toy structures and simulated evaluation calls."""

import json
import threading
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from forlab import evaluate, generators, sandbox
from forlab.agent import confirmation, loop, prompts, regimes, synthesis
from forlab.problems import Instance, Problem


def test_marginal_coverage_at_largest_scale_is_seeded_and_bounded():
    axes = {"load": ("low", "mid", "high"), "skew": (True, False)}
    existing = [("medium", {"load": "low", "skew": True}), ("large", {"load": "mid", "skew": False})]

    def plan(seed):
        return regimes.expand(seed, axes, existing, lambda s, _, controls: dict(controls, seed=s),
                              lambda data: data, set())

    rows, report = plan(25)
    assert (rows, report) == plan(25) and rows != plan(26)[0]
    assert report["added"] == 2 and not report["missing_large"] and not report["missing_sizes"]
    assert {r["load"] for size, r in rows if size == "large"} == {"low", "high"}
    assert len({r["seed"] for _, r in rows if r["seed"] >= 100_000_000}) == 2


def test_collisions_and_ignored_controls_cannot_claim_coverage():
    reserved = {synthesis._digest({"density": "high"})}
    rows, report = regimes.expand(10, {"density": ("low", "high")}, [],
                                  lambda _, size, __: {"density": "high" if size == "medium" else "low"},
                                  lambda data: data, reserved)
    assert rows == [("large", {"density": "low"})]
    assert report["missing_large"] == {"density": ["high"]}
    assert report["missing_sizes"] == ["medium"] and report["rejected"] == 4


def test_bounded_retries_cover_coupled_axes_when_diagonal_is_impossible():
    calls = []

    def produce(seed, size, controls):
        calls.append(dict(controls))
        if (controls["load"] == "low") == (controls["density"] == "sparse"):
            raise ValueError("Incompatible controls")
        return dict(controls, seed=seed)

    axes = {"load": ("low", "high"), "density": ("sparse", "dense")}
    rows, report = regimes.expand(23, axes, [("medium", {})], produce, lambda x: x, set())
    assert len(rows) == 2 and len(calls) <= 4
    assert not report["missing_large"] and not report["missing_sizes"]
    assert {data["density"] for _, data in rows} == {"sparse", "dense"}


@pytest.mark.parametrize("mask", range(1, 16))
def test_every_reachable_level_in_two_binary_axes_fits_the_original_budget(mask):
    axes = {"load": ("low", "high"), "density": ("sparse", "dense")}
    allowed = {pair for i, pair in enumerate(product(*axes.values())) if mask & (1 << i)}
    calls = []

    def produce(seed, size, controls):
        calls.append(seed)
        if (controls["load"], controls["density"]) not in allowed:
            raise ValueError("Unavailable combination")
        return dict(controls, seed=seed)

    reserved = set()
    rows, report = regimes.expand(17, axes, [("medium", {})], produce, lambda x: x, reserved)
    assert len(rows) <= 2 and len(calls) == len(set(calls)) <= 4
    assert reserved == {synthesis._digest({}), *(synthesis._digest(data) for _, data in rows)}
    for i, (axis, levels) in enumerate(axes.items()):
        expected = {pair[i] for pair in allowed}
        assert {data[axis] for _, data in rows} == expected
        assert set(report["missing_large"].get(axis, [])) == set(levels) - expected


def test_rejected_classification_never_partially_credits_an_axis():
    axes = {"load": ("light", "heavy"), "clustered": (False, True)}
    existing = [("medium", {}), ("large", {"load": "light", "clustered": []})]
    rows, report = regimes.expand(7, axes, existing, lambda *_: None, lambda x: x, set())
    assert not rows
    assert report["missing_large"] == {"load": ["light", "heavy"], "clustered": [False, True]}


def test_unreachable_first_level_does_not_starve_later_requests():
    def produce(seed, size, controls):
        if controls["load"] == "light":
            raise ValueError("Unsupported level")
        return dict(controls, seed=seed)

    rows, report = regimes.expand(1, {"load": ("light", "heavy")}, [("medium", {})],
                                  produce, lambda x: x, set())
    assert len(rows) == 1 and report["missing_large"] == {"load": ["light"]}


def test_missing_medium_slot_cannot_expand_the_large_evaluation_budget():
    def produce(seed, size, controls):
        if size == "medium" or controls == {"load": "high", "density": "dense"}:
            raise ValueError("Unavailable")
        return dict(controls, seed=seed)

    axes = {"load": ("low", "high"), "density": ("sparse", "dense")}
    rows, report = regimes.expand(13, axes, [], produce, lambda x: x, set())
    assert report["missing_sizes"] == ["medium"] and not report["missing_large"]
    assert len(rows) == 2


def test_development_variants_cannot_duplicate_a_different_size():
    medium = {"load": "low"}
    rows, report = regimes.expand(1, {"load": ("low",)}, [("medium", medium)],
                                  lambda *_: medium.copy(), lambda x: x, set())
    assert not rows and report["missing_large"] == {"load": ["low"]}
    assert report["missing_sizes"] == ["large"]


def test_augmented_practice_only_uses_development_seeds(tmp_path, monkeypatch):
    module = SimpleNamespace(DEV_AXES={"bias": ("low", "high")},
                             generate=lambda seed, size, development=None: {"seed": seed, **(development or {})})
    monkeypatch.setattr(generators, "KINDS", ["demo"])
    monkeypatch.setattr(generators, "module", lambda _: module)
    existing = []
    practice = [SimpleNamespace(name="practice", size="large", seed=17)]
    report = regimes.augment(SimpleNamespace(slug="demo"), practice, tmp_path, existing, set(), None, None)
    assert report["added"] == len(existing) == 3
    data = [json.loads(i.path.read_text()) for i in existing]
    assert all(i.path.parent == tmp_path / "practice" for i in existing)
    assert {item["bias"] for item in data if "bias" in item} == {"high", "low"}
    assert all(item["seed"] != 17 for item in data)


@pytest.mark.parametrize("kind", ["maxcut", "cvrp"])
def test_generic_controls_are_measured_from_the_development_payload(kind):
    module = generators.module(kind)
    original = module.generate(31, "large")
    assert original == module.generate(31, "large", development={})
    variants, report = regimes.expand(
        31, module.DEV_AXES, [("medium", module.generate(31)), ("large", original)],
        lambda seed, size, controls: module.generate(seed, size, development=controls),
        module.dev_features, set())
    assert variants and not report["missing_large"] and not report["rejected"]
    cohort = [original, *(data for _, data in variants)]
    for axis, levels in module.DEV_AXES.items():
        assert {module.dev_features(data)[axis] for data in cohort} == set(levels)
    for _, data in variants:
        assert data.keys() == original.keys() and data["n"] == original["n"]
        if kind == "cvrp":
            # Enough vehicles even when grouping the largest demands together.
            assert data["num_vehicles"] * (data["capacity"] // max(data["demand"])) >= data["n"]
        else:
            assert len({(u, v) for u, v, _ in data["edges"]}) == len(data["edges"])


def test_synthesized_controls_require_a_literal_and_observed_features(tmp_path, monkeypatch):
    assert not regimes.declared_regimes("DEVELOPMENT_REGIMES = tuple(range(500))")
    assert not regimes.declared_regimes("DEVELOPMENT_REGIMES = ['../path']")
    source = "DEVELOPMENT_REGIMES = ('sparse', 'dense')"
    tiny = tmp_path / "example"
    tiny.write_text('{"n":1}')
    monkeypatch.setattr(synthesis, "_tiny", lambda _: SimpleNamespace(path=tiny))
    monkeypatch.setattr(synthesis, "_call_generate",
                        lambda _, seed, size, timeout, regime: {"n": 6 if size == "medium" else 15,
                                                                "edges": 5, "seed": seed})
    monkeypatch.setattr(synthesis, "_growth", lambda _, data, __: data["n"])
    monkeypatch.setattr(synthesis, "_validate_relations", Mock())
    probe = Mock()
    monkeypatch.setattr(synthesis, "_probe_published_checker", probe)
    monkeypatch.setattr(synthesis, "_trial", lambda _, data, expr, timeout: "sparse" if data["edges"] < 8 else "dense")
    problem = SimpleNamespace(slug="new", text=lambda _: "{}")
    plan = [SimpleNamespace(name="practice", size="large", seed=77)]
    report = regimes.augment(problem, plan, tmp_path, [], set(), source, source)
    assert report["missing_large"] == {"regime": ["dense"]} and probe.call_count >= 2


def test_smaller_synthesized_variant_cannot_claim_large_scale_coverage(tmp_path, monkeypatch):
    source = "DEVELOPMENT_REGIMES = ('sparse', 'dense')"
    tiny = tmp_path / "example.json"
    tiny.write_text('{"n": 1}')
    cases, plan = [], []
    for size, count in (("medium", 5), ("large", 20)):
        path = tmp_path / f"{size}.json"
        path.write_text(json.dumps({"n": count, "edges": 2}))
        cases.append(Instance(size, path))
        plan.append(SimpleNamespace(name=size, size=size, seed=37))
    monkeypatch.setattr(synthesis, "_tiny", lambda _: SimpleNamespace(path=tiny))
    monkeypatch.setattr(synthesis, "_call_generate", lambda *a, **k: {"n": 6, "edges": 12})
    monkeypatch.setattr(synthesis, "_trial", lambda _, data, *args: "sparse" if data["edges"] < 5 else "dense")
    probe = Mock()
    monkeypatch.setattr(synthesis, "_probe_published_checker", probe)
    problem = SimpleNamespace(slug="demo", text=lambda _: "{}")
    report = regimes.augment(problem, plan, tmp_path, cases, set(), source, source)
    assert report["missing_large"] == {"regime": ["dense"]} and report["added"] == 0
    probe.assert_not_called()


def sample(obj=100, share=0.2, status="feasible"):
    return evaluate.InstanceEval("demo", "toy", False, status, 2.0 if obj else 0, obj,
                                 300, None, share * 10, share, 30)


def run_review(tmp_path, left, right, replay, direction="min", **kwargs):
    directory = tmp_path / "evidence"
    policy = confirmation.Policy()
    policy.freeze(directory)
    assert json.loads((directory / "policy.json").read_text())["repeats"] == 2
    assert directory.stat().st_mode & 0o077 == 0
    return confirmation.confirm([SimpleNamespace(name="toy")], [left], [right] if right else None,
                                direction, policy, replay, directory, **kwargs)


@pytest.mark.parametrize("direction,initial", [("min", 102), ("max", 99)])
def test_raw_regression_despite_cap_triggers_alternating_observed_medians(tmp_path, direction, initial):
    observations = iter([sample(101), sample(99), sample(102), sample(100)])
    replay = Mock(side_effect=lambda *_: [next(observations)])
    left, right, review = run_review(tmp_path, sample(initial), sample(), replay, direction)
    assert review["passed"] and review["affected"] == review["disagreements"] == 1
    assert [c.args[0] for c in replay.call_args_list] == ["candidate", "incumbent", "incumbent", "candidate"]
    assert left[0].objective == (101 if direction == "min" else 100) and right[0].objective == 100
    assert all(r.score == 2 for r in left + right)


@pytest.mark.parametrize("challenger", [True, False])
@pytest.mark.parametrize("repeated", [True, False])
def test_timeout_requires_two_fresh_successes_and_keeps_evidence(tmp_path, challenger, repeated):
    timeout = sample(None, 1, "timeout")
    target = "candidate" if challenger else "incumbent"
    trials = iter([timeout if repeated else sample(98), sample(101)])
    left, right, review = run_review(
        tmp_path, timeout if challenger else sample(), sample() if challenger else timeout,
        lambda side, _: [next(trials) if side == target else sample()])
    assert review["passed"] == (not repeated)
    evidence = json.loads((tmp_path / "evidence/row-0000.json").read_text())
    assert len(evidence["attempts"]) == 6 and "toy" not in json.dumps(evidence)
    assert review["timeouts"] == sum(r["status"] == "timeout" for r in evidence["attempts"]) == 1 + repeated
    if not repeated:
        assert (left[0].objective if challenger else right[0].objective) == (101 if challenger else 98)


@pytest.mark.parametrize("fault", ["mismatch", "missing", "exception", "timeout", "invalid_time", "invalid_objective"])
def test_invalid_confirmation_vetoes_first_candidate(tmp_path, fault):
    def replay(*_):
        if fault == "exception":
            raise TimeoutError()
        return {"missing": [], "mismatch": [replace(sample(), reference=0)],
                "invalid_time": [replace(sample(), runtime_s=float("nan"))],
                "invalid_objective": [sample(float("inf"))],
                "timeout": [sample(None, 1, "timeout")]}[fault]

    _, _, review = run_review(tmp_path, sample(share=0.90), None, replay)
    assert not review["passed"]
    text = (tmp_path / "evidence/row-0000.json").read_text()
    assert "Infinity" not in text and "NaN" not in text


def test_variability_requires_same_code_and_repeated_observation(tmp_path):
    winner = {"solve_py_sha256": "one", "eval": [sample().to_dict()]}
    changed = {"solve_py_sha256": "two", "eval": [sample(99).to_dict()]}
    assert not confirmation.unstable([winner, changed], winner)
    changed["solve_py_sha256"] = "one"
    variable = confirmation.unstable([winner, changed], winner)
    replay = Mock(return_value=[sample()])
    run_review(tmp_path, sample(), None, replay, variable=variable)
    assert replay.call_count == 2


def test_stable_fast_comparison_costs_no_extra_passes(tmp_path):
    replay = Mock()
    _, _, status = run_review(tmp_path, sample(share=0.8999), sample(), replay)
    replay.assert_not_called()
    assert status["passed"] and not status["affected"]


@pytest.mark.parametrize("shares,expected,passes", [
    ((0.95, 0.05, 0.96), -0.35, False),
    ((0.20, 0.95, 0.25), 0.35, True),
])
def test_speed_gate_uses_paired_repetitions_not_time_of_median_objective(
        tmp_path, monkeypatch, shares, expected, passes):
    # The middle objective's timing is an outlier in either direction.
    incumbent = sample(100, 0.60)
    trials = iter([sample(100, shares[1]), incumbent, incumbent, sample(101, shares[2])])
    left, right, review = run_review(tmp_path, sample(99, shares[0]), incumbent,
                                     lambda *_: [next(trials)], variable=True)
    assert review["passed"] and left[0].objective == 100 and left[0].time_share == shares[1]
    monkeypatch.setattr(loop, "audit_dir", lambda _: {"passed": True})
    monkeypatch.setattr(loop, "audit_watchdog", lambda _: {"passed": True})
    monkeypatch.setattr(loop, "sha256_file", lambda _: "same")
    solver = tmp_path / "demo" / "solve.py"
    real = type(solver).is_file
    monkeypatch.setattr(type(solver), "is_file", lambda p: p == solver or real(p))
    pair = {"incumbent_sha256": "same", "held_suite_sha256": "fixed",
            "direction": "min", "rows": [r.to_dict() for r in right]}
    verdict = loop.evaluate_promotion_gates(
        slug="demo", snapshot=tmp_path, out_root=tmp_path, public_ok=True,
        dev_rows=[sample()], held_rows=left, dev_score=2, dev_scores={"official": 2},
        held_score=2, held_scores={"official": 2}, cfg=loop.AgentConfig(),
        paired_incumbent=pair, confirmation_review=review)
    gate = verdict["gates"]["incumbent_improvement"]
    assert gate["decision_time_share_reduction"] == pytest.approx(expected)
    assert gate["passed"] is passes


def test_timeout_exceptions_remain_counted_in_private_review(tmp_path):
    _, _, review = run_review(tmp_path, sample(share=0.95), None, Mock(side_effect=TimeoutError()))
    assert not review["passed"] and review["timeouts"] == 2


def test_recovered_timeout_and_stable_pairs_each_get_one_speed_vote(tmp_path):
    stable = replace(sample(share=0.4), instance="second")
    incumbent = [sample(None, 1, "timeout"), replace(stable, time_share=0.5)]
    policy = confirmation.Policy()
    archive = tmp_path / "archive"
    policy.freeze(archive)
    trials = iter([sample(share=t) for t in (0.2, 0.8, 0.5, 0.7)])
    _, _, review = confirmation.confirm(
        [SimpleNamespace(name=r.instance) for r in incumbent], [sample(), stable], incumbent,
        "min", policy, lambda *_: [next(trials)], archive)
    # The timed-out pair counts the worse fresh difference (-0.2). The other gets +0.1.
    assert review["passed"] and review["timeouts"] == 1
    assert review["paired_time_share_cut"] == pytest.approx(-0.05)


def test_repeated_development_crossing_deadline_risk_triggers_confirmation():
    def entry(share):
        return {"solve_py_sha256": "same", "eval": [sample(100, share).to_dict()]}

    assert confirmation.unstable([entry(0.4), entry(0.95)], entry(0.4))
    assert not confirmation.unstable([entry(0.4), entry(0.41)], entry(0.4))


def test_confirmation_rejects_mismatched_unflagged_pairs(tmp_path):
    replay = Mock()
    with pytest.raises(ValueError, match="cohort"):
        run_review(tmp_path, sample(), replace(sample(), problem="different"), replay)
    replay.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("objective", float("nan")), ("runtime_s", -1), ("time_share", float("nan")),
    ("peak_rss_mb", float("inf")), ("score", float("nan")),
])
def test_malformed_fast_measurements_cannot_bypass_review(tmp_path, field, value):
    replay = Mock()
    _, _, review = run_review(tmp_path, replace(sample(), **{field: value}), None, replay)
    assert not review["passed"]
    replay.assert_not_called()


def test_confirmation_veto_blocks_otherwise_passing_first_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "audit_dir", lambda _: {"passed": True})
    monkeypatch.setattr(loop, "audit_watchdog", lambda _: {"passed": True})
    _, _, review = run_review(tmp_path, sample(share=0.99), None, lambda *_: [sample(None, 1, "timeout")])
    verdict = loop.evaluate_promotion_gates(
        slug="demo", snapshot=tmp_path, out_root=tmp_path, public_ok=True,
        dev_rows=[sample()], held_rows=[sample()], dev_score=2, dev_scores={"official": 2},
        held_score=2, held_scores={"official": 2}, cfg=loop.AgentConfig(), confirmation_review=review)
    assert not verdict["passed"] and verdict["failed_gates"] == ["confirmation"]
    assert verdict["gates"]["confirmation"]["timeouts"] == 2


def test_repeated_measurements_cannot_erase_peak_memory(tmp_path):
    rows, _, review = run_review(tmp_path, sample(share=0.9), None,
                                 Mock(side_effect=[[replace(sample(), peak_rss_mb=4000)], [sample()]]))
    assert review["passed"] and rows[0].peak_rss_mb == 4000


def test_private_termination_record_keeps_output_outside_search(tmp_path, monkeypatch):
    archive = tmp_path / "archive"

    def simulate(*args, workdir, **kwargs):
        assert not workdir.is_relative_to(archive)
        (workdir / "out").mkdir(parents=True)
        (workdir / "out/solution.json").write_text("{}")
        return sandbox.RunResult("timeout", "diagnostic", 10.1, 31, -9, "", None)

    monkeypatch.setattr(evaluate, "run_algorithm", simulate)
    problem = Problem("demo", tmp_path, "min", 10, [Instance("toy", tmp_path / "unused")])
    with evaluate.private_evaluation(archive):
        result, = evaluate.evaluate_problem(tmp_path, problem, checker=tmp_path / "unused")
    assert result.status == result.message == "timeout"
    case = archive / "case-0000"
    assert (case / "work/out/solution.json").exists()
    assert json.loads((case / "termination.json").read_text()) == {
        "limit_s": 10, "wall_s": 10.1, "termination": "timeout", "returncode": -9,
        "output_present": True, "log_tail": {"file": "work/log.txt", "last_bytes": 4000}}
    assert evaluate._private_root.get() is None


def test_private_checker_failure_does_not_forward_diagnostic_text(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    run = sandbox.RunResult("ok", "", 1, 31, 0, "", str(tmp_path / "unused"))
    verdict = sandbox.CheckResult("checker_error", False, ["diagnostic detail"], None, "diagnostic detail")
    monkeypatch.setattr(evaluate, "run_algorithm", Mock(return_value=run))
    monkeypatch.setattr(evaluate, "run_checker", Mock(return_value=verdict))
    problem = Problem("demo", tmp_path, "min", 10, [Instance("toy", tmp_path / "unused")])
    with evaluate.private_evaluation(archive):
        result, = evaluate.evaluate_problem(tmp_path, problem, checker=tmp_path / "unused")
    assert result.status == result.message == "checker_error" and not result.violations
    assert "diagnostic detail" not in json.dumps(result.to_dict())
    record = json.loads((archive / "case-0000/checker.json").read_text())
    assert record["status"] == "checker_error" and record["wall_s"] >= 0


def test_nested_leases_and_exclusive_comparisons_do_not_fan_out(tmp_path, monkeypatch):
    problem = Problem("demo", tmp_path, "min", 10, [Instance(str(i), tmp_path) for i in range(3)])
    owner = threading.get_ident()
    pool = sandbox.RoundCapacity(2)
    token = sandbox.round_memory.set(pool)

    def simulate(*args, **kwargs):
        assert threading.get_ident() == owner and sandbox.inside_lease()
        return sample()

    monkeypatch.setattr(evaluate, "evaluate_instance", simulate)
    try:
        with sandbox.memory_lease(), sandbox.memory_lease(pool):
            assert pool.acquire(blocking=False)
            pool.release()
            assert len(evaluate.evaluate_problem(tmp_path, problem, jobs=2, checker=tmp_path)) == 3
            with pytest.raises(RuntimeError):
                with sandbox.exclusive_evaluations():
                    pytest.fail("upgrade accepted")
        with sandbox.exclusive_evaluations():
            assert not pool.acquire(blocking=False)
            assert len(evaluate.evaluate_problem(tmp_path, problem, jobs=2, checker=tmp_path)) == 3
        assert not sandbox.inside_lease()
        assert pool.acquire(False) and pool.acquire(False)
        pool.release()
        pool.release()
    finally:
        sandbox.round_memory.reset(token)


def test_general_prompts_reserve_cleanup_and_measure_structural_modes():
    for term in ("0.80 * time_limit", "0.88 * time_limit", "reap", "os.replace", "load, density"):
        assert term in prompts.SOLVER_GUARD
    assert "80%" in prompts.load_formulation_notes()
    text = prompts.build_generator_synthesis_prompt("new", "description", "schema")
    assert "DEVELOPMENT_REGIMES" in text and "classify_development(data)" in text
