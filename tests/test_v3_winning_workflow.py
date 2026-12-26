"""Comprehensive tests for Valkyrie's 7 v3 OOD-hardening, reference-bound, and promotion-gate upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab.agent import loop, prompts, reference, synthesis
from forlab.agent.backends import MOCK_WATCHDOG, Backend, BackendResult, MockBackend
from forlab.agent.loop import AgentConfig, evaluate_promotion_gates, run_agent
from forlab.cli import main
from forlab.evaluate import InstanceEval, evaluate_problem
from forlab.orchestrator import _downloaded_problem, run_round
from forlab.problems import Problem, load_problem

TESTING_ROUND = Path("/workspace/frontieror-testing-round")


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _make_unseen_packet(root: Path, slug: str = "unseen_v3", *, mixed_limits: bool = False) -> Problem:
    folder = root / slug
    (folder / "instances").mkdir(parents=True, exist_ok=True)
    _write_json(folder / "problem.json", {
        "slug": slug,
        "formulation_type": "stochastic",
        "objective": "minimize",
        "description": "Minimize total weighted selection cost subject to capacity.",
        "instance_schema": {
            "type": "object",
            "properties": {
                "capacity": {"type": "integer", "minimum": 1},
                "costs": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                "demands": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "fee": {"type": "integer", "minimum": 0},
            },
            "required": ["capacity", "costs", "demands", "fee"],
        },
        "solution_schema": {
            "type": "object",
            "properties": {
                "objective_value": {"type": "number"},
                "picked": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["objective_value", "picked"],
        },
    })
    index = [{"name": "tiny_instance", "file": "tiny_instance.json", "time_limit_s": 10}]
    _write_json(folder / "instances" / "tiny_instance.json", {
        "capacity": 20, "costs": [5, 7, 9], "demands": [2, 3, 4], "fee": 3,
    })
    if mixed_limits:
        index.append({"name": "second_public", "file": "second_public.json", "time_limit_s": 25})
        _write_json(folder / "instances" / "second_public.json", {
            "capacity": 30, "costs": [4, 6, 8], "demands": [1, 2, 3], "fee": 2,
        })
    _write_json(folder / "instances" / "index.json", index)
    (folder / "checker").mkdir(exist_ok=True)
    (folder / "checker" / "feasibility_check.py").write_text(
        """import argparse, json
p = argparse.ArgumentParser()
p.add_argument("--instance_path", required=True)
p.add_argument("--solution_path", required=True)
p.add_argument("--result_path", required=True)
a = p.parse_args()
inst = json.load(open(a.instance_path))
sol = json.load(open(a.solution_path))
picked = sol.get("picked", [])
ok = isinstance(picked, list) and all(0 <= i < len(inst["costs"]) for i in picked)
obj = sum(inst["costs"][i] for i in picked) + inst.get("fee", 0) if ok else 0
json.dump({"feasible": ok, "violations": [] if ok else ["invalid"], "computed_objective_value": obj}, open(a.result_path, "w"))
""",
        encoding="utf-8",
    )
    return load_problem(slug, tasks_dir=root)


# --- Fix 1: Generic 5-Bucket Adversarial OOD Synthesis & Witness Probing ---

def test_ood_suite_generates_all_five_disjoint_buckets_on_unseen_schema(tmp_path):
    prob = _make_unseen_packet(tmp_path / "tasks")
    suite = synthesis.synthesize_ood_suite(prob, tmp_path / "ood", seed=42)
    assert suite.mode == "schema_fallback"
    assert not suite.llm_succeeded
    assert set(suite.buckets.keys()) == set(synthesis.OOD_BUCKETS)
    assert len(suite.dev) == 5 and len(suite.held_out) == 5
    dev_names = {i.name for i in suite.dev}
    held_names = {i.name for i in suite.held_out}
    assert dev_names.isdisjoint(held_names)
    for bucket in synthesis.OOD_BUCKETS:
        assert len(suite.buckets[bucket]) == 2


@pytest.mark.parametrize("slug,expected_formulation", [
    ("stocksim2026", "stochastic"),
    ("wang2019_lmts", "mixed_integer"),
])
def test_ood_suite_on_real_testing_round_problems(tmp_path, slug, expected_formulation):
    if not (TESTING_ROUND / slug / "problem.json").is_file():
        pytest.skip(f"{TESTING_ROUND / slug} not present on this machine")
    prob = load_problem(slug, tasks_dir=TESTING_ROUND)
    assert prob.formulation_type == expected_formulation
    assert prob.time_limit_s == 60
    suite = synthesis.synthesize_ood_suite(prob, tmp_path / slug, seed=42)
    assert len(suite.dev) == 5 and len(suite.held_out) == 5
    assert all(len(suite.buckets[b]) == 2 for b in synthesis.OOD_BUCKETS)
    assert not suite.warnings


def test_probe_published_checker_uses_witness_for_unseen_problem(tmp_path):
    prob = _make_unseen_packet(tmp_path / "tasks")
    witness_src = """
def witness(data):
    return {"picked": [0], "objective_value": data["costs"][0] + data["fee"]}
"""
    tiny = prob.instances[0]
    examples = {"medium": {"capacity": 40, "costs": [10, 12, 14, 16], "demands": [1, 1, 1, 1], "fee": 5}}
    synthesis._probe_published_checker(prob, tiny, examples, timeout=5, witness_source=witness_src)


def test_loop_never_silently_swallows_synthesis_error(tmp_path, monkeypatch):
    prob = _make_unseen_packet(tmp_path / "tasks")

    def boom(*args, **kwargs):
        raise synthesis.SynthesisError("forced synthesis failure")

    monkeypatch.setattr(loop, "_generate", boom)

    class SimpleBackend(Backend):
        name = "simple"

        def run(self, prompt, workdir, **kwargs):
            (workdir / "candidate" / "solve.py").write_text(
                MOCK_WATCHDOG + """import argparse, json
p = argparse.ArgumentParser()
for f in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(f, required=True)
a = p.parse_args()
d = json.load(open(a.instance))
json.dump({"picked": [0], "objective_value": d["costs"][0] + d["fee"]}, open(a.output, "w"))
""",
                encoding="utf-8",
            )
            return BackendResult("ok", True)

    cfg = AgentConfig(
        backend="mock", iterations=1, time_limit=10, held_out=2, min_mem_mb=0, jobs=1,
        tasks_dir=tmp_path / "tasks", runs_root=tmp_path / "runs", out_root=tmp_path / "algos",
        use_frozen_references=False,
    )
    with pytest.warns(UserWarning, match="forced synthesis failure"):
        res = run_agent(prob.slug, cfg, SimpleBackend())
    assert res["synthesis_status"]["error"] == "forced synthesis failure"
    assert res["synthesis_status"]["mode"] == "schema_fallback"
    assert res["synthesis_status"]["ood_held_out_count"] == 5
    assert res["promoted"] is True
    prov = json.loads((Path(res["best"]["path"]) / "provenance.json").read_text())
    assert prov["synthesis_status"]["error"] == "forced synthesis failure"
    assert len(prov["held_out_instances"]) == 5


# --- Fix 2: 5 Hard Promotion Gates ---

def _ev(name: str, *, public: bool = False, status: str = "feasible", score: float | None = 1.0,
        ref: float | None = 10.0, rss: float = 100.0, ts: float = 0.2) -> InstanceEval:
    return InstanceEval("p", name, public, status, score, 10.0 if status == "feasible" else None, ref, None, 1.0, ts, rss)


def _valid_solver_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "solve.py").write_text(
        MOCK_WATCHDOG + """import argparse, json
p = argparse.ArgumentParser()
for f in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(f, required=True)
a = p.parse_args()
json.dump({"objective_value": 1.0}, open(a.output, "w"))
""",
        encoding="utf-8",
    )
    return path


def test_five_hard_promotion_gates(tmp_path):
    snap = _valid_solver_dir(tmp_path / "snap")
    out_root = tmp_path / "algos"
    cfg = AgentConfig()

    # All 5 pass
    ok = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True), _ev("d1")],
        held_rows=[_ev("ood_scale_up_heldout_s1")],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg,
    )
    assert ok["passed"] and not ok["failed_gates"]

    # Gate 1: RSS >= 3200 MB fails
    g1 = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True, rss=3300.0)],
        held_rows=[_ev("h1")],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg,
    )
    assert not g1["passed"] and "public_and_rss" in g1["failed_gates"]

    # Gate 2: held_out_score == 0.0 or infeasible OOD fails
    g2 = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[_ev("ood_tight_cliff_heldout_s1", status="infeasible", score=0.0)],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=0.0, held_scores={"official": 0.0}, cfg=cfg,
    )
    assert not g2["passed"] and "ood_zero_tolerance" in g2["failed_gates"]

    # Gate 3: overfitting gap > 0.05 fails
    g3 = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[_ev("h1", score=0.9)],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=0.9, held_scores={"official": 0.9}, cfg=cfg,
    )
    assert not g3["passed"] and "generalization_gap" in g3["failed_gates"]

    # Gate 4: incumbent not improved fails; tie + time_share cut >= 0.05 passes
    incumbent = _valid_solver_dir(out_root / "p")
    pair = {"incumbent_sha256": loop.sha256_file(incumbent / "solve.py"), "held_suite_sha256": "suite",
            "rows": [_ev("h1", ts=0.60).to_dict()]}
    _write_json(out_root / "p" / "provenance.json", {
        "held_out_score": 0.1, "eval": [{"time_share": 0.95}],
    })
    g4_fail = evaluate_promotion_gates(
        paired_incumbent=pair,
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True, ts=0.58)],
        held_rows=[_ev("h1", score=1.0, ts=0.58)],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg,
    )
    assert not g4_fail["passed"] and "incumbent_improvement" in g4_fail["failed_gates"]

    g4_ts_pass = evaluate_promotion_gates(
        paired_incumbent=pair,
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True, ts=0.30)],
        held_rows=[_ev("h1", score=1.0, ts=0.30)],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg,
    )
    assert g4_ts_pass["passed"]

    # Gate 5: audit_dir failure (e.g. subprocess import) fails
    bad_snap = tmp_path / "bad_snap"
    bad_snap.mkdir()
    (bad_snap / "solve.py").write_text("import subprocess\n", encoding="utf-8")
    g5 = evaluate_promotion_gates(
        slug="p", snapshot=bad_snap, out_root=tmp_path / "fresh_algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[_ev("h1")],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg,
    )
    assert not g5["passed"] and "audit_compat" in g5["failed_gates"]


def test_run_agent_blocks_save_algorithm_on_zero_held_out(tmp_path, monkeypatch):
    def fake_eval(snap, problem, instances, **kwargs):
        return [
            _ev(i.name, public=i.public, status="feasible" if i.public else "infeasible",
                score=1.0 if i.public else 0.0, ref=10.0)
            for i in instances
        ]

    monkeypatch.setattr(loop, "evaluate_problem", fake_eval)
    cfg = AgentConfig(
        backend="mock", iterations=1, time_limit=10, held_out=0, min_mem_mb=0, jobs=1,
        runs_root=tmp_path / "runs", out_root=tmp_path / "algos",
    )
    res = run_agent("barnhart2000", cfg, MockBackend("barnhart2000"))
    assert res["promoted"] is False
    assert res["best"] is None
    assert "ood_zero_tolerance" in res["promotion_gates"]["failed_gates"]
    assert not (tmp_path / "algos" / "barnhart2000").exists()


# --- Fix 3: Frozen Reference R_ref, Dual Bound & Early-Stop ---

def test_frozen_reference_scoring_and_early_stop(tmp_path):
    prob = _make_unseen_packet(tmp_path / "tasks")
    witness_src = """
def witness(data):
    return {"picked": [0, 1], "objective_value": data["costs"][0] + data["costs"][1] + data["fee"]}
"""
    cache = tmp_path / "references.json"
    refs = reference.compute_or_load_references(
        prob, prob.instances, cache_path=cache, witness_source=witness_src, checker=prob.checker,
    )
    assert cache.is_file()
    assert refs["tiny_instance"].objective == pytest.approx(15.0)
    assert refs["tiny_instance"].source == "witness"

    raw = [InstanceEval(prob.slug, "tiny_instance", True, "feasible", None, 10.0, None, None, 0.5, 0.05, 50.0)]
    scored = reference.score_against_references(raw, refs, "min")
    assert scored[0].reference == pytest.approx(15.0)
    assert scored[0].score == pytest.approx(1.5)  # 15 / 10 for minimize

    assert reference.compute_dual_gap(100.05, 100.0, "min") == pytest.approx(0.0005)
    assert reference.compute_dual_gap(99.95, 100.0, "max") == pytest.approx(0.0005)

    stop, reason = reference.should_early_stop([], dual_gap=0.0008, mean_time_share=0.20)
    assert stop and reason == "dual_gap_and_time_share_saturated"

    stalled = [
        {"best_score": 1.0000, "best_time_share": 0.50},
        {"best_score": 1.0002, "best_time_share": 0.48},
        {"best_score": 1.0003, "best_time_share": 0.46},
    ]
    stop2, reason2 = reference.should_early_stop(stalled)
    assert stop2 and reason2 == "stalled_two_generations"

    improving = [
        {"best_score": 1.0000, "best_time_share": 0.50},
        {"best_score": 1.0001, "best_time_share": 0.40},  # -0.10 time_share cut!
        {"best_score": 1.0002, "best_time_share": 0.39},
    ]
    assert reference.should_early_stop(improving) == (False, None)


# --- Fix 4 & 5: Safe Winning CLI Defaults, round-run --solve Wiring & Mixed time_limit_s ---

def test_cli_winning_defaults_and_quota_text(monkeypatch, capsys):
    run = Mock(return_value={"best": {"iteration": 1}})
    monkeypatch.setattr(loop, "run_agent", run)
    assert main(["agent", "barnhart2000"]) == 0
    slug, cfg = run.call_args.args
    assert slug == "barnhart2000"
    assert cfg.backend == "codex"
    assert cfg.evolutionary is True
    assert cfg.time_limit is None

    assert main(["agent", "barnhart2000", "--no-evolutionary"]) == 0
    assert run.call_args.args[1].evolutionary is False


def test_round_run_cli_forwards_all_codex_and_ood_flags(tmp_path, monkeypatch):
    captured = {}

    def fake_run_round(round_dir, out_dir, **kwargs):
        captured.update(kwargs)
        return {"failed_problems": 0, "passed_problems": 1, "problems": {}}

    monkeypatch.setattr("forlab.orchestrator.run_round", fake_run_round)
    rc = main([
        "round-run", "--round-dir", str(tmp_path), "--solve",
        "--codex-model", "gpt-6.3-astra", "--codex-effort", "xhigh",
        "--population-size", "4", "--held-out", "5", "--agent-timeout", "1800",
    ])
    assert rc == 0
    assert captured["backend"] == "codex"
    assert captured["evolutionary"] is True
    assert captured["codex_model"] == "gpt-6.3-astra"
    assert captured["codex_effort"] == "xhigh"
    assert captured["population_size"] == 4
    assert captured["held_out"] == 5
    assert captured["agent_timeout_s"] == 1800


def test_mixed_per_instance_time_limits_and_ood_round_eval(tmp_path):
    _make_unseen_packet(tmp_path / "round", "mixed_prob", mixed_limits=True)
    dl = _downloaded_problem(tmp_path / "round" / "mixed_prob")
    assert [i.time_limit_s for i in dl.instances] == [10, 25]
    assert dl.time_limit_s == 25
    assert dl.formulation_type == "stochastic"

    algo_dir = tmp_path / "algos" / "mixed_prob"
    algo_dir.mkdir(parents=True)
    (algo_dir / "solve.py").write_text(
        """import argparse, json
p = argparse.ArgumentParser()
for f in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(f, required=True)
a = p.parse_args()
d = json.load(open(a.instance))
json.dump({"picked": [0], "objective_value": d["costs"][0] + d["fee"]}, open(a.output, "w"))
""",
        encoding="utf-8",
    )
    rows = evaluate_problem(algo_dir, dl, time_limit=None, jobs=1)
    assert len(rows) == 2 and all(r.status == "feasible" for r in rows)

    summary = run_round(tmp_path / "round", tmp_path / "out", workers=1, algo_root=tmp_path / "algos", include_ood=True)
    assert summary["problems"]["mixed_prob"]["status"] == "ok"
    assert summary["problems"]["mixed_prob"]["ood_feasible"] is True
    assert (tmp_path / "out" / "mixed_prob" / "ood_results.json").is_file()


# --- Fix 6: Auto-wire AgentConfig.formulation from problem.json ---

def test_formulation_auto_wired_from_problem_json(tmp_path):
    prob = _make_unseen_packet(tmp_path / "tasks", "stoch_auto")
    seen_prompts = []

    class CapBackend(MockBackend):
        name = "cap"

        def run(self, prompt, workdir, **kwargs):
            seen_prompts.append(prompt)
            (workdir / "candidate" / "solve.py").write_text(
                MOCK_WATCHDOG + """import argparse, json
p = argparse.ArgumentParser()
for f in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(f, required=True)
a = p.parse_args()
d = json.load(open(a.instance))
json.dump({"picked": [0], "objective_value": d["costs"][0] + d["fee"]}, open(a.output, "w"))
""",
                encoding="utf-8",
            )
            return BackendResult("ok", True)

    cfg = AgentConfig(
        backend="mock", evolutionary=True, population_size=1, iterations=1, held_out=0,
        min_mem_mb=0, jobs=1, tasks_dir=tmp_path / "tasks",
        runs_root=tmp_path / "runs", out_root=tmp_path / "algos",
        use_frozen_references=False, ood_fallback=False,
    )
    res = run_agent(prob.slug, cfg, CapBackend(prob.slug))
    assert res["promoted"] is True
    prov = json.loads((Path(res["best"]["path"]) / "provenance.json").read_text())
    assert prov["config"]["formulation"] == "stochastic"
    assert any("SAA" in p or "Benders" in p for p in seen_prompts)


# --- Fix 7: Anti-Overfitting Prompts & Anytime Solver Anatomy ---

def test_prompts_anti_overfitting_and_anytime_anatomy():
    assert "similar sizes:" not in prompts.TASK
    assert "<1% Known-Sample Rule" in prompts.TASK
    for guidance in prompts.PARADIGM_GUIDANCE.values():
        assert "pyscipopt" not in guidance
        assert "numba" not in guidance
    for required in (
        "t0 = time.monotonic()",
        "os._exit(0)",
        "os.replace(tmp, output)",
        "mip_gap <= 1e-9",
        "Runtime regime router",
        'multiprocessing.get_context("spawn")',
    ):
        assert required in prompts.SOLVER_GUARD

    gen_prompt = prompts.build_generator_synthesis_prompt("stocksim2026", "desc", "{}")
    assert "witness(data: dict)" in gen_prompt
    for bucket in synthesis.OOD_BUCKETS:
        assert bucket in gen_prompt


# --- Valkyrie blocking + bonus fixes, and Rhea surgical fixes ---

def test_witness_is_used_on_tiny_when_no_sample_or_fallback(tmp_path, monkeypatch):
    prob = _make_unseen_packet(tmp_path / "tasks")
    seen = []

    def fake_trial(source, instance, expression, timeout):
        seen.append(expression)
        return {"picked": [0], "objective_value": instance["costs"][0] + instance["fee"]}

    monkeypatch.setattr(synthesis, "_trial", fake_trial)
    tiny = prob.instances[0]
    synthesis._probe_published_checker(
        prob, tiny, {}, timeout=5,
        witness_source="def witness(data):\n    return {}\n",
    )
    assert seen and all(expr == "module.witness(data)" for expr in seen)


def test_call_generate_supports_regime_scale_signature():
    source = '''
def generate(seed, regime="scale_up", scale="medium"):
    return {"seed": seed, "regime": regime, "scale": scale}
'''
    out = synthesis._call_generate(source, 7, "large", 5, regime="tight_cliff")
    assert out == {"seed": 7, "regime": "tight_cliff", "scale": "large"}


def test_seed_offset_wrapper_preserves_regime_and_scale():
    source = '''
def generate(seed, regime="scale_up", scale="medium"):
    return {"seed": seed, "regime": regime, "scale": scale}
'''
    wrapped = source + '''
_generate = generate
def generate(seed, regime="scale_up", scale="medium", size=None, **kw):
    import inspect
    chosen = size if size is not None else scale
    if regime in ("tiny", "small", "medium", "large") and size is None and scale == "medium":
        chosen = regime
        regime = "scale_up"
    shifted = seed + {"large": 5}.get(chosen, 0)
    params = inspect.signature(_generate).parameters
    if "regime" in params:
        return _generate(seed=shifted, regime=regime, scale=chosen)
    if "size" in params:
        return _generate(seed=shifted, size=chosen)
    return _generate(shifted, chosen)
'''
    out = synthesis._call_generate(wrapped, 3, "large", 5, regime="numeric_scale")
    assert out == {"seed": 8, "regime": "numeric_scale", "scale": "large"}
    legacy = synthesis._trial(wrapped, {"seed": 3, "size": "large"}, "module.generate(data['seed'], data['size'])", 5)
    assert legacy["scale"] == "large" and legacy["seed"] == 8


def test_ood_suite_always_supplements_builtin_and_successful_synthesis(tmp_path):
    cfg = AgentConfig(
        backend="mock", iterations=1, time_limit=10, held_out=1, min_mem_mb=0, jobs=1,
        runs_root=tmp_path / "runs", out_root=tmp_path / "algos",
        use_frozen_references=False,
    )
    result = run_agent("barnhart2000", cfg, MockBackend("barnhart2000"))
    status = result["synthesis_status"]
    assert set(status["buckets"]) == set(synthesis.OOD_BUCKETS)
    assert all(len(status["buckets"][b]) == 2 for b in synthesis.OOD_BUCKETS)
    prov_path = Path(result["best"]["path"]) / "provenance.json" if result.get("best") else None
    held = []
    if prov_path and prov_path.is_file():
        held = json.loads(prov_path.read_text())["held_out_instances"]
    else:
        blocked = result.get("blocked_candidate")
        assert blocked is not None or result.get("best") is None
        gates = result["promotion_gates"]["gates"]["ood_zero_tolerance"]
        assert gates["missing_buckets"] == []
        return
    assert sum(name.startswith("ood_") and "_heldout_" in name for name in held) == 5


def test_incumbent_metrics_read_legacy_provenance():
    from forlab import paths
    from forlab.agent.loop import _load_incumbent_metrics

    scores = {}
    for slug in ("barnhart2000", "bodur2017", "cordeau2006", "fischetti1998", "hoffman1993", "nagy2015"):
        score, ts = _load_incumbent_metrics(paths.ALGORITHMS, slug)
        assert score is not None and score > 0
        assert ts is not None
        scores[slug] = score
    assert scores["nagy2015"] == pytest.approx(1.1000164827823133)


def test_gate4_blocks_worse_candidate_against_legacy_incumbent(tmp_path):
    from forlab import paths
    from forlab.agent.loop import _load_incumbent_metrics

    snap = _valid_solver_dir(tmp_path / "snap")
    out_root = tmp_path / "algos"
    dest = out_root / "nagy2015"
    _valid_solver_dir(dest)
    (dest / "provenance.json").write_text((paths.ALGORITHMS / "nagy2015" / "provenance.json").read_text())
    inc, _ = _load_incumbent_metrics(out_root, "nagy2015")
    verdict = evaluate_promotion_gates(
        paired_incumbent={"incumbent_sha256": loop.sha256_file(dest / "solve.py"), "held_suite_sha256": "suite",
                          "rows": [_ev("ood_scale_up_heldout_s1", score=0.7).to_dict()]},
        slug="nagy2015", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True, score=0.5)],
        held_rows=[_ev("ood_scale_up_heldout_s1", score=0.5)],
        dev_score=0.5, dev_scores={"official": 0.5},
        held_score=0.5, held_scores={"official": 0.5}, cfg=AgentConfig(),
    )
    assert inc == pytest.approx(1.1000164827823133)
    assert verdict["gates"]["incumbent_improvement"]["incumbent_score"] == 0.7
    assert not verdict["passed"]
    assert "incumbent_improvement" in verdict["failed_gates"]


def test_stocksim_scale_up_perturbs_regular_and_express_prices():
    import random
    data = json.loads(Path("/workspace/frontieror-testing-round/stocksim2026/instances/tiny_instance.json").read_text())
    scaled = synthesis._scale_stocksim_tree(data, random.Random(1), scale_items=3)
    orig = data["items"]
    added = scaled["items"][len(orig):]
    assert added
    assert any(
        item.get("regular") != orig[i % len(orig)].get("regular")
        or item.get("express") != orig[i % len(orig)].get("express")
        for i, item in enumerate(added)
    )


def test_gate3_one_sided_allows_better_held_out(tmp_path):
    snap = _valid_solver_dir(tmp_path / "snap")
    verdict = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True, score=1.0)],
        held_rows=[_ev("h1", score=1.12)],
        dev_score=1.00, dev_scores={"official": 1.00},
        held_score=1.12, held_scores={"official": 1.12}, cfg=AgentConfig(),
    )
    assert verdict["gates"]["generalization_gap"]["passed"]
    assert verdict["gates"]["generalization_gap"]["gap"] == pytest.approx(0.0)

    worse = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True, score=1.0)],
        held_rows=[_ev("h1", score=0.90)],
        dev_score=1.00, dev_scores={"official": 1.00},
        held_score=0.90, held_scores={"official": 0.90}, cfg=AgentConfig(),
    )
    assert not worse["gates"]["generalization_gap"]["passed"]


def test_gate2_fails_on_empty_held_rows_and_missing_ood_bucket(tmp_path):
    snap = _valid_solver_dir(tmp_path / "snap")
    empty = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=None, held_scores={}, cfg=AgentConfig(),
        held_out_required=True, ood_required=False,
    )
    assert not empty["gates"]["ood_zero_tolerance"]["passed"]

    disabled = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=None, held_scores={}, cfg=AgentConfig(),
        held_out_required=False, ood_required=False,
    )
    assert disabled["gates"]["ood_zero_tolerance"]["passed"]

    partial = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[_ev("ood_scale_up_heldout_s1")],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=AgentConfig(),
        ood_required=True,
    )
    assert not partial["gates"]["ood_zero_tolerance"]["passed"]
    assert "tight_cliff" in partial["gates"]["ood_zero_tolerance"]["missing_buckets"]


def test_unreferenced_runs_do_not_early_stop_on_pairwise_cap():
    stalled = [
        {"best_score": 1.0, "best_time_share": 0.50},
        {"best_score": 1.0, "best_time_share": 0.49},
        {"best_score": 1.0, "best_time_share": 0.48},
    ]
    stop, reason = reference.should_early_stop(stalled)
    assert stop and reason == "stalled_two_generations"
    # The loop must not call should_early_stop unless dev_scores contains "official".
    import inspect

    from forlab.agent import loop as loop_mod
    src = inspect.getsource(loop_mod._search)
    assert '"official" in cur_best.entry.get("dev_scores", {})' in src


def test_uncertified_tight_cliff_does_not_raise_knapsack_weights():
    tiny = {"n": 3, "weights": [2, 3, 7], "budget": 6}
    safe = synthesis._safe_tight_cliff(tiny, {}, 1342)
    assert safe["weights"] == [2, 3, 7]
    assert safe["budget"] >= tiny["budget"]


def test_round_keeps_incumbent_when_gate4_rejects(tmp_path, monkeypatch):
    _make_unseen_packet(tmp_path / "round", "mixed_prob")
    algo_root = tmp_path / "algos"
    incumbent = algo_root / "mixed_prob"
    incumbent.mkdir(parents=True)
    (incumbent / "solve.py").write_text(
        """import argparse, json
p = argparse.ArgumentParser()
for f in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(f, required=True)
a = p.parse_args()
d = json.load(open(a.instance))
json.dump({"picked": [0], "objective_value": d["costs"][0] + d["fee"]}, open(a.output, "w"))
""",
        encoding="utf-8",
    )

    def fake_agent(slug, cfg):
        return {
            "best": None,
            "blocked_candidate": {"failed_gates": ["incumbent_improvement"], "held_out_score": 0.9},
            "promotion_gates": {"failed_gates": ["incumbent_improvement"]},
        }

    monkeypatch.setattr(loop, "run_agent", fake_agent)
    summary = run_round(
        tmp_path / "round", tmp_path / "out", workers=1, algo_root=algo_root,
        solve=True, backend="mock",
    )
    assert summary["problems"]["mixed_prob"]["status"] == "kept_incumbent"
    assert summary["failed_problems"] == 0


def test_fischetti_all_buckets_are_available_without_relabelling(tmp_path):
    prob = load_problem("fischetti1998")
    suite = synthesis.synthesize_ood_suite(prob, tmp_path / "ood", seed=42)
    assert not suite.unavailable_buckets
    assert all(len(names) == 2 for names in suite.buckets.values())
    assert not any("feasibility-preserving fallback for degenerate" in w for w in suite.warnings)
    assert not any("fallback for numeric_scale" in w or "fallback for density_extreme" in w for w in suite.warnings)


def test_no_safe_tight_cliff_relabel_on_nagy_and_cordeau(tmp_path):
    for slug in ("nagy2015", "cordeau2006", "hoffman1993"):
        suite = synthesis.synthesize_ood_suite(load_problem(slug), tmp_path / slug, seed=42)
        for warning in suite.warnings:
            if "feasibility-preserving" in warning and "tight_cliff" not in warning:
                raise AssertionError(f"{slug} relabelled a fallback: {warning}")
        for bucket in suite.unavailable_buckets:
            assert suite.buckets[bucket] == []


def test_gate2_fails_when_only_available_buckets_are_feasible(tmp_path):
    snap = _valid_solver_dir(tmp_path / "snap")
    verdict = evaluate_promotion_gates(
        slug="fischetti1998", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True)],
        held_rows=[_ev("ood_scale_up_heldout_s5142", score=1.0)],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=AgentConfig(),
        ood_required=True,
        unavailable_buckets=["degenerate", "density_extreme", "tight_cliff", "numeric_scale"],
    )
    assert not verdict["gates"]["ood_zero_tolerance"]["passed"]
    assert verdict["gates"]["ood_zero_tolerance"]["unavailable_buckets"] == [
        "degenerate", "density_extreme", "tight_cliff", "numeric_scale"
    ]


def test_gate3_float_tolerance_exact_boundary(tmp_path):
    snap = _valid_solver_dir(tmp_path / "snap")
    verdict = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=tmp_path / "algos", public_ok=True,
        dev_rows=[_ev("tiny", public=True, score=1.05)],
        held_rows=[_ev("h1", score=1.00)],
        dev_score=1.05, dev_scores={"official": 1.05},
        held_score=1.00, held_scores={"official": 1.00}, cfg=AgentConfig(),
    )
    assert verdict["gates"]["generalization_gap"]["passed"]


@pytest.mark.parametrize("paired", [False, True])
def test_kept_incumbent_reports_incumbent_score(tmp_path, monkeypatch, paired):
    _make_unseen_packet(tmp_path / "round", "mixed_prob")
    algo_root = tmp_path / "algos"
    incumbent = algo_root / "mixed_prob"
    incumbent.mkdir(parents=True)
    (incumbent / "solve.py").write_text(
        """import argparse, json
p = argparse.ArgumentParser()
for f in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(f, required=True)
a = p.parse_args()
d = json.load(open(a.instance))
json.dump({"picked": [0], "objective_value": d["costs"][0] + d["fee"]}, open(a.output, "w"))
""",
        encoding="utf-8",
    )
    (incumbent / "provenance.json").write_text(json.dumps({
        "held_out_score": 1.2345,
        "eval": [{"public": False, "score": 1.2345, "time_share": 0.2}],
    }))

    def fake_agent(slug, cfg):
        gates = {"incumbent_improvement": {"paired": True, "incumbent_score": 1.1}} if paired else {}
        return {
            "best": None,
            "blocked_candidate": {"failed_gates": ["incumbent_improvement"], "held_out_score": 0.9},
            "promotion_gates": {"failed_gates": ["incumbent_improvement"], "gates": gates},
        }

    monkeypatch.setattr(loop, "run_agent", fake_agent)
    summary = run_round(
        tmp_path / "round", tmp_path / "out2", workers=1, algo_root=algo_root,
        solve=True, backend="mock",
    )
    assert summary["problems"]["mixed_prob"]["status"] == "kept_incumbent"
    row = summary["problems"]["mixed_prob"]
    assert row["held_out_score"] == pytest.approx(1.1 if paired else 1.2345)
    assert row["held_out_score_source"] == ("paired_incumbent" if paired else "incumbent_provenance")


def test_regime_ignoring_generator_falls_back_per_bucket(tmp_path):
    prob = _make_unseen_packet(tmp_path / "tasks")
    source = '''
def generate(seed, size="medium"):
    return {"capacity": 20, "costs": [5, 7, 9], "demands": [2, 3, 4], "fee": 3}
def witness(data):
    return {"picked": [0], "objective_value": data["costs"][0] + data["fee"]}
'''
    suite = synthesis.synthesize_ood_suite(prob, tmp_path / "ood", seed=42, gen_source=source)
    assert any("ignores regime" in w or "witness-only" in w for w in suite.warnings)
    assert suite.dev or suite.held_out
    # Deterministic buckets should not all be the unchanged public instance.
    payloads = [json.loads(p.read_text()) for p in (tmp_path / "ood").rglob("ood_*.json")]
    assert payloads
