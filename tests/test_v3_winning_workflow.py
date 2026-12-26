"""Comprehensive tests for Valkyrie's 7 v3 OOD-hardening, reference-bound, and promotion-gate upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab.agent import loop, prompts, reference, synthesis
from forlab.agent.backends import Backend, BackendResult, MockBackend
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
            return BackendResult("ok", True)

    cfg = AgentConfig(
        backend="mock", iterations=1, time_limit=10, held_out=2, min_mem_mb=0, jobs=1,
        tasks_dir=tmp_path / "tasks", runs_root=tmp_path / "runs", out_root=tmp_path / "algos",
        use_frozen_references=False,
    )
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
        """import argparse, json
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
    _write_json(out_root / "p" / "provenance.json", {
        "held_out_score": 1.0, "eval": [{"time_share": 0.60}],
    })
    g4_fail = evaluate_promotion_gates(
        slug="p", snapshot=snap, out_root=out_root, public_ok=True,
        dev_rows=[_ev("tiny", public=True, ts=0.58)],
        held_rows=[_ev("h1", score=1.0, ts=0.58)],
        dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg,
    )
    assert not g4_fail["passed"] and "incumbent_improvement" in g4_fail["failed_gates"]

    g4_ts_pass = evaluate_promotion_gates(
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

    class CapBackend(Backend):
        name = "cap"

        def run(self, prompt, workdir, **kwargs):
            seen_prompts.append(prompt)
            (workdir / "candidate" / "solve.py").write_text(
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
            return BackendResult("ok", True)

    cfg = AgentConfig(
        backend="mock", evolutionary=True, population_size=1, iterations=1, held_out=0,
        min_mem_mb=0, jobs=1, tasks_dir=tmp_path / "tasks",
        runs_root=tmp_path / "runs", out_root=tmp_path / "algos",
        use_frozen_references=False, ood_fallback=False,
    )
    res = run_agent(prob.slug, cfg, CapBackend())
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
