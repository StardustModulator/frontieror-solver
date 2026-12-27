"""Offline regression tests for incumbent evolution, paired comparisons and robustness checks."""

import json
import math
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from forlab import paths
from forlab.agent import loop, reference, synthesis
from forlab.agent.backends import MOCK_WATCHDOG, STUB, Backend, BackendResult
from forlab.agent.loop import AgentConfig, evaluate_promotion_gates, run_agent
from forlab.audit import audit_watchdog
from forlab.cli import main
from forlab.evaluate import InstanceEval, evaluate_problem
from forlab.problems import load_problem

SLUG = "barnhart2000"
ROUND = Path("/workspace/frontieror-testing-round")
SLUGS = [*paths.TESTING_SLUGS, "stocksim2026", "wang2019_lmts"]
SOLVER = MOCK_WATCHDOG + STUB


def _row(name, *, status="feasible", score=1.0, share=0.2, ref=10.0, source=None, obj=10.0):
    return InstanceEval(SLUG, name, name == "tiny_instance", status, score, obj, ref, source, 1.0, share, 50.0)


def _solver(folder, source=SOLVER):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "solve.py").write_text(source)
    return folder


class Editor(Backend):
    name = "offline"

    def __init__(self):
        self.calls = []

    def run(self, prompt, workdir, **kwargs):
        assert not list(workdir.rglob("provenance.json"))
        candidate = workdir / "candidate" / "solve.py"
        seed = workdir / "seed" / "solve.py"
        self.calls.append((prompt, candidate.read_text() if candidate.exists() else None,
                           seed.read_text() if seed.exists() else None))
        candidate.write_text(SOLVER + f"# edit {len(self.calls)}\n")
        return BackendResult("ok", True)


@pytest.fixture
def case(tmp_path, monkeypatch):
    cfg = AgentConfig(iterations=1, held_out=0, time_limit=10, min_mem_mb=0, tasks_dir=tmp_path / "tasks",
                      out_root=tmp_path / "out", runs_root=tmp_path / "runs", ood_fallback=False,
                      use_frozen_references=False)
    root = cfg.tasks_dir / SLUG
    (root / "instance").mkdir(parents=True)
    (root / "feasibility_check.py").write_text("# simulated local checker")
    for i, name in enumerate(["tiny_instance", "hidden_one", "hidden_two", "hidden_three"]):
        (root / "instance" / f"{name}.json").write_text(json.dumps({"value": i}))
    incumbent = _solver(cfg.out_root / SLUG, "# incumbent\n" + SOLVER)
    (incumbent / "provenance.json").write_text('{"held_out_score": 0.01, "private": "secret"}')
    problem = load_problem(SLUG, tasks_dir=cfg.tasks_dir)
    _, held = synthesis.split_dev_held_out(problem.instances, seed=cfg.split_seed)

    def evaluate(folder, problem, instances, **kwargs):
        return [_row(i.name, share=0.60 if folder == incumbent else 0.58 if i in held else 0.001)
                for i in instances]

    evaluations = Mock(side_effect=evaluate)
    monkeypatch.setattr(loop, "evaluate_problem", evaluations)
    return cfg, incumbent, held, evaluations


@pytest.mark.parametrize("evolutionary", [False, True])
def test_only_one_generation_one_member_starts_from_incumbent(case, evolutionary):
    cfg, incumbent, held, _ = case
    source = (incumbent / "solve.py").read_text()
    backend = Editor()
    result = run_agent(SLUG, replace(cfg, iterations=2, evolutionary=evolutionary), backend)
    history = json.loads((Path(result["workdir"]) / "history.json").read_text())
    size = cfg.population_size if evolutionary else 1
    assert len(history) == len(backend.calls) == 2 * size
    for entry, (prompt, candidate, seed) in zip(history, backend.calls, strict=True):
        synthesis.assert_no_leakage(prompt, [i.name for i in held])
        assert "secret" not in prompt
        if entry["iteration"] == 1:
            assert seed == candidate == source and source in prompt
            assert "Do not rewrite from scratch" in prompt and "reduce time share" in prompt
            assert entry["warm_started"] and entry["seed_from"] == str(incumbent)
        elif entry["generation"] == 1:
            assert seed is candidate is None and source not in prompt
            assert "Do not rewrite from scratch" not in prompt and "seed/solve.py" not in prompt
            assert entry["fresh_start"] and not entry["parent_ids"] and not entry["input_sha256"]
        else:
            assert source not in prompt and "# edit" in candidate
            assert not entry["warm_started"]


@pytest.mark.parametrize("explicit,warm", [(False, False), (True, False), (True, True)])
def test_explicit_seed_wins_and_no_warm_start_still_compares(case, tmp_path, explicit, warm):
    cfg, _, _, _ = case
    seed = _solver(tmp_path / "manual", "# explicit seed\n") if explicit else None
    backend = Editor()
    result = run_agent(SLUG, replace(cfg, warm_start=warm, seed_from=str(seed) if seed else None), backend)
    (prompt, candidate, copied), = backend.calls
    assert candidate == copied == ("# explicit seed\n" if explicit else None)
    assert ("# explicit seed" in prompt) is explicit
    assert "# incumbent" not in prompt
    assert result["promotion_gates"]["gates"]["incumbent_improvement"]["paired"]


@pytest.mark.parametrize("oversize", [True, False])
def test_large_seed_referenced_by_path_and_leaking_seed_withheld(case, oversize):
    cfg, incumbent, held, _ = case
    source = "# marker " + ("z" * 61000 if oversize else held[0].name)
    (incumbent / "solve.py").write_text(source)
    backend = Editor()
    if not oversize:
        with pytest.warns(UserWarning, match="Private identifier in seed"):
            run_agent(SLUG, cfg, backend)
        (prompt, candidate, seed), = backend.calls
        assert "# marker" not in prompt and seed is candidate is None
        return
    run_agent(SLUG, cfg, backend)
    (prompt, candidate, seed), = backend.calls
    assert seed == candidate == source
    assert "# marker" not in prompt and "Copy `seed/solve.py` into `candidate/solve.py`" in prompt


def test_paired_cache_and_gate_use_only_exact_holdout(case):
    cfg, incumbent, held, evaluations = case

    def compare(config):
        result = run_agent(SLUG, config, Editor())
        assert not result["promoted"]
        assert result["promotion_gates"]["failed_gates"] == ["incumbent_improvement"]
        return result["promotion_gates"]["gates"]["incumbent_improvement"]

    detail = compare(cfg)
    assert detail["paired"] and not detail["first_incumbent"]
    assert detail["incumbent_score"] == detail["candidate_score"] == 1.0
    assert detail["incumbent_time_share"] == 0.60 and detail["candidate_time_share"] == 0.58
    assert detail["time_share_reduction"] == 0.02
    assert detail["incumbent_sha256"] == loop.sha256_file(incumbent / "solve.py")
    assert detail["held_suite_sha256"] == loop.held_suite_sha256(list(reversed(held)), cfg.split_seed)
    assert [r["instance"] for r in detail["paired_rows"]] == [i.name for i in held]
    _, winner, paired = evaluations.call_args_list
    assert winner.args[2] == paired.args[2] == held and winner.kwargs == paired.kwargs
    assert paired.args[0] == incumbent and paired.kwargs["time_limit"] == 10
    assert compare(cfg) == detail
    assert evaluations.call_count == 5  # two dev, two candidate holdouts, only one incumbent evaluation
    cache, = (cfg.runs_root / "paired-cache" / SLUG).glob("*.json")
    assert not (cfg.out_root / "paired-cache").exists()
    cache.write_text(json.dumps({**json.loads(cache.read_text()), "incumbent_sha256": "stale"}))
    assert compare(cfg) == detail and evaluations.call_count == 8
    held[0].path.write_text('{"value":999}')
    assert compare(cfg)["held_suite_sha256"] != detail["held_suite_sha256"]
    assert evaluations.call_count == 11
    compare(replace(cfg, time_limit=11))
    assert evaluations.call_count == 14
    (incumbent / "solve.py").write_text("# changed")
    changed_sha = loop.sha256_file(incumbent / "solve.py")
    # The rewritten incumbent lost its daemon watchdog, so the equal-scoring watchdog candidate is a
    # Gate 4 watchdog upgrade; the paired comparison must still be keyed on the new incumbent bytes.
    changed = run_agent(SLUG, cfg, Editor())
    gate = changed["promotion_gates"]["gates"]["incumbent_improvement"]
    assert changed["promoted"] and gate["watchdog_upgrade"]
    assert gate["incumbent_sha256"] != detail["incumbent_sha256"]
    assert gate["incumbent_sha256"] == changed_sha  # promotion then replaces the installed solver
    assert evaluations.call_count == 17
    assert loop.held_suite_sha256(held, 42) != loop.held_suite_sha256(held, 43)


def test_real_local_checker_and_reference_change_invalidate_paired_scores(case, tmp_path, monkeypatch):
    cfg, incumbent, held, _ = case
    monkeypatch.setattr(loop, "evaluate_problem", evaluate_problem)
    monkeypatch.setattr(paths, "RUNS", tmp_path / "sandbox")
    _solver(incumbent, SOLVER.replace('"objective_value": 0', '"objective_value": 10'))
    checker = cfg.tasks_dir / SLUG / "feasibility_check.py"
    cfg.reference_override = tmp_path / "refs.json"

    def compare(reference_value, base_cost):
        checker.write_text(f"""import json, sys
value = json.load(open(sys.argv[sys.argv.index("--solution_path") + 1]))["objective_value"]
json.dump({{"feasible": True, "computed_objective_value": {base_cost} - value}},
          open(sys.argv[sys.argv.index("--result_path") + 1], "w"))
""")
        cfg.reference_override.write_text(json.dumps(
            {i.name: {"objective": reference_value, "source": "highs",
                      "content_sha256": reference.content_sha256(i, checker)} for i in held}
        ))
        result = run_agent(SLUG, cfg, Editor())
        assert not result["promoted"]
        gate = result["promotion_gates"]["gates"]["incumbent_improvement"]
        assert gate["paired"]
        return gate["incumbent_score"], gate["candidate_score"]

    assert compare(10, 20) == (1.0, 0.5)
    assert compare(5, 20) == (0.5, 0.25)
    assert compare(5, 30) == pytest.approx((0.25, 1 / 6))
    assert len(list((cfg.runs_root / "paired-cache" / SLUG).glob("*.json"))) == 3


@pytest.mark.parametrize("failure", ["exception", "missing", "wrong_name", "wrong_ref", "checker_error"])
def test_paired_evaluation_fails_closed(case, failure):
    cfg, incumbent, _, evaluations = case
    original = evaluations.side_effect

    def unavailable(folder, problem, instances, **kwargs):
        rows = original(folder, problem, instances, **kwargs)
        if folder != incumbent:
            return rows
        if failure == "exception":
            raise RuntimeError("cannot evaluate")
        if failure == "missing":
            return rows[:-1]
        if failure == "wrong_name":
            rows[0].instance = "another"
        elif failure == "wrong_ref":
            rows[0].reference = 10000.0
        else:
            rows[0].status = "checker_error"
        return rows

    evaluations.side_effect = unavailable
    if failure == "exception":
        with pytest.warns(UserWarning, match="cannot evaluate"):
            result = run_agent(SLUG, cfg, Editor())
    else:
        result = run_agent(SLUG, cfg, Editor())
    assert not result["promoted"]
    gate = result["promotion_gates"]["gates"]["incumbent_improvement"]
    assert not gate["passed"] and gate["reason"] == "paired_incumbent_unavailable"
    assert not list(cfg.runs_root.rglob("paired-cache/**/*.json"))


def test_override_and_witness_diagnostics_in_paired_provenance(case, tmp_path, monkeypatch):
    cfg, incumbent, held, evaluations = case
    override = tmp_path / "strong.json"
    digest = reference.content_sha256(held[0], cfg.tasks_dir / SLUG / "feasibility_check.py")
    override.write_text(json.dumps({held[0].name: {"objective": 10, "dual_bound": 9, "source": "long_budget",
                                                  "content_sha256": digest},
                                    "unrelated": {"objective": 111, "source": "highs"}}))
    (incumbent / "provenance.json").write_text('{"held_out_score": 2.0}')
    cfg.use_frozen_references = True
    cfg.reference_override = override

    def refs(problem, instances, **kwargs):
        assert held[0] not in instances
        return {i.name: reference.ReferenceEntry(i.name, 100.0, source="witness",
                                                 content_sha256=reference.content_sha256(i, problem.checker))
                for i in instances}

    def evaluate(folder, problem, instances, **kwargs):
        return [_row(i.name, ref=None, score=None, obj=20 if folder == incumbent else 10) for i in instances]

    monkeypatch.setattr(reference, "compute_or_load_references", refs)
    evaluations.side_effect = evaluate
    # The different reference strengths deliberately give dev a higher score.
    cfg.max_generalization_gap = 0.5
    result = run_agent(SLUG, cfg, Editor())
    assert result["promoted"]
    prov = json.loads((incumbent / "provenance.json").read_text())
    gate = prov["promotion_gates"]["gates"]["incumbent_improvement"]
    assert gate["candidate_score"] == 1.5 and gate["incumbent_score"] == 1.25
    assert prov["held_suite_sha256"] == gate["held_suite_sha256"]
    assert prov["warm_started"] and prov["seed_from"] == str(incumbent)
    assert list(prov["reference_overrides"]) == [held[0].name]
    assert prov["reference_overrides"][held[0].name]["dual_bound"] == 9
    for rows in (prov["eval"], prov["paired_incumbent_rows"]):
        strong = next(r for r in rows if r["instance"] == held[0].name)
        assert strong["reference_status"] == "frozen_long_budget" and strong["reference"] == 10
    diagnostics = prov["reference_diagnostics"]
    assert diagnostics["weak_reference"] and diagnostics["capped_rows"] == 2
    assert "WARNING: weak witness reference" in result["best"]["summary"] == prov["eval_summary"]
    assert held[0].name not in (Path(result["workdir"]) / "history.json").read_text()


def test_reference_diagnostics_scope_and_override_priority():
    rows = [_row("a", score=2.0, source="frozen_witness_v2"), _row("b", source="frozen_witness"),
            _row("c", score=1.2, source="optimal"), _row("d", ref=None, score=None)]
    diag = reference.reference_diagnostics(rows)
    assert diag["weak_reference"] and "1/2" in diag["reasons"][0]
    assert diag["scored_rows"] == 3 and diag["capped_fraction"] == pytest.approx(1 / 3)
    assert diag["witness_instances"] == ["a", "b"] and diag["capped_instances"] == ["a"]
    assert diag["reference_sources"] == {"frozen_witness_v2": 1, "frozen_witness": 1, "optimal": 1}
    assert reference.reference_diagnostics([_row("zero", ref=0, source="frozen_witness")])["weak_reference"]
    assert not reference.reference_diagnostics([_row("published", score=2.0)])["weak_reference"]
    trivial = reference.reference_diagnostics([_row("stock", score=1.2, source="frozen_witness")])
    assert trivial["weak_reference"] and any("witness yardstick" in reason for reason in trivial["reasons"])
    assert not reference.reference_diagnostics([])["weak_reference"]
    refs = {r.instance: reference.ReferenceEntry(r.instance, 5, source="highs") for r in rows}
    scored = reference.score_against_references(rows, refs, "min")
    assert scored[0].reference_status == "frozen_highs" and scored[0].score == 0.5
    assert scored[2] == rows[2]


@pytest.mark.parametrize("slug", SLUGS)
def test_all_ood_buckets_have_distinct_structurally_valid_splits(tmp_path, slug):
    problem = load_problem(slug, tasks_dir=None if slug in paths.TESTING_SLUGS else ROUND)
    tiny = json.loads(problem.instance("tiny_instance").path.read_text())
    schema = synthesis._schema(json.loads(problem.text("instance_schema.json")), tiny)
    suite = synthesis.synthesize_ood_suite(problem, tmp_path / slug, seed=42)
    assert not suite.unavailable_buckets and not suite.warnings
    assert len(suite.dev) == len(suite.held_out) == len(synthesis.OOD_BUCKETS) == 5
    seen = set()
    for bucket, dev, held in zip(synthesis.OOD_BUCKETS, suite.dev, suite.held_out, strict=True):
        assert dev.name.startswith(f"ood_{bucket}_dev_") and held.name.startswith(f"ood_{bucket}_heldout_")
        for inst in (dev, held):
            data = json.loads(inst.path.read_text())
            synthesis._validate(data, schema)
            synthesis._validate_relations(tiny, data)
            assert data != tiny
            # Changing just a seed or descriptive field cannot create a new instance.
            signature = json.dumps({k: v for k, v in data.items()
                                    if k not in ("seed", "seed_used", "generation_metadata", "description", "notes")})
            assert signature not in seen
            seen.add(signature)
            if slug == "fischetti1998":
                n = data["n"]
                times = [[0] * n for _ in range(n)]
                for i in range(n):
                    for j in range(i + 1, n):
                        times[i][j] = times[j][i] = data["travel_times"][f"({i+1},{j+1})"]
                assert all(t >= 0 for t in data["prizes"].values())
                assert data["t0"] == math.ceil(data["alpha"] * data["nu_TSP_approx"])
                for i, row in enumerate(times):
                    for k, via in enumerate(times):
                        assert all(t <= row[k] + other for t, other in zip(row, via, strict=True)), (i, k)
                if bucket == "degenerate":
                    assert len(set(data["prizes"].values())) == 2
                if bucket == "tight_cliff":
                    assert data["t0"] > tiny["t0"]
                    assert any(times[0][i] + times[i][j] + times[j][0] == data["t0"]
                               for i in range(1, n) for j in range(i + 1, n))
            elif slug == "hoffman1993":
                dim = data["dimensions"]
                count = sum(map(len, data["constraint_matrix_A"]["columns"]))
                assert count == dim["num_nonzeroes"]
                assert dim["density_percent"] == round(100 * count / (dim["num_rows"] * dim["num_cols"]), 2)
                if bucket == "density_extreme":
                    assert dim["density_percent"] > 60
            elif slug == "bodur2017":
                for f, costs in zip(data["facilities"], data["transportation_costs"], strict=True):
                    assert costs == pytest.approx([math.hypot(c["location_x"] - f["location_x"],
                                                               c["location_y"] - f["location_y"])
                                                   for c in data["customers"]])
                info = data["feasibility_info"]
                peak = max(sum(s["demands"]) for s in data["scenarios"])
                assert info["max_scenario_total_demand"] == pytest.approx(peak)
                assert info["capacity_slack"] == pytest.approx(info["total_capacity"] - peak)
            elif slug == "nagy2015":
                assert data["distance_matrix"] != tiny["distance_matrix"]
                for i, row in enumerate(data["distance_matrix"]):
                    assert row[i] == 0 and all(row[j] == data["distance_matrix"][j][i] for j in range(len(row)))
            elif slug == "cordeau2006":
                assert data["nodes"] != tiny["nodes"]
                assert all(n["earliest_time"] <= n["latest_time"] for n in data["nodes"])
            elif slug == "barnhart2000":
                assert all(c["revenue"] == c["artificial_arc_cost"] for c in data["commodities"]["commodity_list"])
            elif slug == "stocksim2026":
                assert len(data["demand"]) == 2 * (2 ** data["days"] - 1)
                assert all(len(row) == len(data["items"]) and min(row) >= 0 for row in data["demand"])
            else:
                assert all(0 <= a["time"] <= data["last_departure"] and min(a["counts"]) >= 0
                           for a in data["arrivals"])


def _gates(tmp_path, *, source=SOLVER, cfg=None, dev=None, held=None, **kwargs):
    return evaluate_promotion_gates(
        slug=SLUG, snapshot=_solver(tmp_path / "candidate", source), out_root=tmp_path / "out", public_ok=True,
        dev_rows=dev or [], held_rows=held or [_row("h")], dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=cfg or AgentConfig(), **kwargs,
    )["gates"]


def test_first_incumbent_requires_absence_of_solver_and_no_provenance_fallback(tmp_path):
    root = tmp_path / "out" / SLUG
    root.mkdir(parents=True)
    (root / "provenance.json").write_text('{"held_out_score": 2.0}')
    gate = _gates(tmp_path)["incumbent_improvement"]
    assert gate["first_incumbent"] and gate["passed"]
    _solver(root)
    gate = _gates(tmp_path)["incumbent_improvement"]
    assert not gate["first_incumbent"] and not gate["passed"]
    assert gate["reason"] == "paired_incumbent_unavailable"


@pytest.mark.parametrize("delta,cut,passed", [(0.0001, 0, True), (-0.0001, 0.05, True), (-0.001, 0.1, False)])
def test_paired_threshold_boundaries(tmp_path, delta, cut, passed):
    root = _solver(tmp_path / "out" / SLUG)
    pair = {"incumbent_sha256": loop.sha256_file(root / "solve.py"), "held_suite_sha256": "same",
            "rows": [_row("h", score=1 - delta, share=0.2 + cut).to_dict()]}
    gate = _gates(tmp_path, paired_incumbent=pair, held_suite_sha256="same")["incumbent_improvement"]
    assert gate["paired"] and gate["passed"] is passed
    wrong = _gates(tmp_path, paired_incumbent=pair, held_suite_sha256="other")["incumbent_improvement"]
    assert not wrong["passed"] and wrong["reason"] == "paired_incumbent_unavailable"


def test_unavailable_waiver_does_not_mask_missing_or_infeasible_dev_bucket(tmp_path):
    held = [_row(f"ood_{b}_heldout_s1") for b in synthesis.OOD_BUCKETS[1:]]
    kwargs = dict(held=held, ood_required=True, unavailable_buckets=["degenerate"])
    gate = _gates(tmp_path, **kwargs)["ood_zero_tolerance"]
    assert not gate["passed"] and not gate["waived_buckets"]
    waived = _gates(tmp_path, **kwargs, allow_unavailable_ood=True)["ood_zero_tolerance"]
    assert waived["passed"] and waived["waived_buckets"] == ["degenerate"]
    cfg = AgentConfig(allow_unavailable_ood=True)
    dev = [_row("ood_density_extreme_dev_s1242", status="timeout"), _row("regular_dev", status="infeasible")]
    gate = _gates(tmp_path, **kwargs, cfg=cfg, dev=dev)["ood_zero_tolerance"]
    assert not gate["passed"] and not gate["all_feasible"]
    assert gate["dev_ood_failures"] == [dev[0].instance]
    assert not gate["ood_buckets"]["density_extreme"]
    assert gate["waived_buckets"] == ["degenerate"]
    dev[0].status = "feasible"
    # A failed ordinary development case (infeasible, missing solution, crash) also blocks promotion.
    blocked = _gates(tmp_path, **kwargs, cfg=cfg, dev=dev)["ood_zero_tolerance"]
    assert not blocked["passed"] and blocked["dev_failures"] == ["regular_dev"]
    dev[1].status = "feasible"
    assert _gates(tmp_path, **kwargs, cfg=cfg, dev=dev)["ood_zero_tolerance"]["passed"]
    held.remove(next(r for r in held if "density_extreme" in r.instance))
    gate = _gates(tmp_path, **kwargs, cfg=cfg, dev=dev)["ood_zero_tolerance"]
    assert not gate["passed"] and gate["missing_buckets"] == ["density_extreme"]


@pytest.mark.parametrize("source", [
    MOCK_WATCHDOG,
    """import threading as th, os as _os
def main():
    def stop():
        _os._exit(0)
    t = th.Thread(target=stop)
    t.daemon = True
    t.start()
""",
    """from threading import Thread as T
from os import _exit as quit_now
def end():
    quit_now(0)
T(None, end, daemon=True).start()
""",
    "import threading\nfrom os import _exit\nthreading.Thread(target=lambda: _exit(0), daemon=True).start()",
])
def test_watchdog_detects_aliases_and_thread_forms(source):
    result = audit_watchdog(source)
    assert result["passed"] and result["line"] > 0


@pytest.mark.parametrize("body", [
    "os._exit(0)",
    "threading.Thread(target=stop, daemon=True)",
    "threading.Thread(target=stop).start()",
    "threading.Thread(target=lambda: None, daemon=True).start()\nos._exit(0)",
    "multiprocessing.Process(target=stop, daemon=True).start()",
    "def worker(): threading.Thread(target=stop, daemon=True).start()\n"
    "multiprocessing.Process(target=worker, daemon=True).start()",
    "t = threading.Thread(target=stop)\nt.start()\nt.daemon = True",
    "t = threading.Thread(target=stop, daemon=True)\nt = multiprocessing.Process(target=stop)\nt.start()",
    "def job():\n    def inner(): os._exit(0)\nthreading.Thread(target=job, daemon=True).start()",
    "def job():\n    t = threading.Thread(target=stop, daemon=True)\ndef unrelated():\n    t.start()",
    "# threading.Thread(target=stop, daemon=True).start()",
    "bad syntax!",
])
def test_watchdog_rejects_unrelated_exit_or_daemon(body):
    source = "import os, threading, multiprocessing\ndef stop(): os._exit(0)\n" + body
    assert not audit_watchdog(source)["passed"]


@pytest.mark.parametrize("slug", SLUGS)
def test_real_solver_watchdogs_read_only(slug):
    # Every installed solver, including the Wave 3 promotions, carries a daemon os._exit watchdog.
    report = audit_watchdog((paths.ALGORITHMS / slug / "solve.py").read_bytes())
    assert report["passed"], report


def test_gate_five_and_zip_watchdog_modes(tmp_path, capsys):
    audit = _gates(tmp_path, source=STUB)["audit_compat"]
    assert audit["audit_passed"] and not audit["passed"] and audit["watchdog"]["required"]
    waived = _gates(tmp_path, source=STUB, cfg=AgentConfig(require_watchdog=False))["audit_compat"]
    assert waived["passed"] and not waived["watchdog"]["passed"]
    archive = tmp_path / "solvers.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("good/solve.py", SOLVER)
        z.writestr("bad/solve.py", STUB)
    args = ["audit-zip", str(archive), "--expected", "good", "bad"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] and not report["problems"]
    warning, = report["watchdog_warnings"]
    assert warning["file"] == "bad/solve.py" and "os._exit" in warning["error"]
    assert main([*args, "--require-watchdog"]) == 1
    strict = json.loads(capsys.readouterr().out)
    assert not strict["passed"] and strict["problems"] == strict["watchdog_warnings"] == [warning]


def test_agent_and_round_cli_flags(monkeypatch, tmp_path):
    run = Mock(return_value={"best": {"iteration": 1}})
    monkeypatch.setattr(loop, "run_agent", run)
    assert main(["agent", SLUG]) == 0
    defaults = run.call_args.args[1]
    assert defaults.warm_start and defaults.require_watchdog and not defaults.allow_unavailable_ood
    options = ["--no-warm-start", "--no-require-watchdog", "--allow-unavailable-ood",
               "--reference-override", "refs.json", "--seed-from", "manual"]
    assert main(["agent", SLUG, *options]) == 0
    round_run = Mock(return_value={"failed_problems": 0})
    monkeypatch.setattr("forlab.orchestrator.run_round", round_run)
    assert main(["round-run", "--round-dir", str(tmp_path), "--solve", *options]) == 0
    for cfg in (run.call_args.args[1], round_run.call_args.kwargs["agent_config"]):
        assert not cfg.warm_start and not cfg.require_watchdog and cfg.allow_unavailable_ood
        assert cfg.reference_override == Path("refs.json") and cfg.seed_from == "manual"


@pytest.mark.parametrize(
    "incumbent,candidate,delta,public_ok,upgrade",
    [
        (STUB, SOLVER, 5e-6, True, True),  # bodur2017 Wave 3: tiny paired lift, adds the watchdog
        (STUB, SOLVER, -1e-5, True, True),  # tolerance boundary
        (STUB, SOLVER, -2e-5, True, False),  # trails the incumbent by more than 1e-5
        (SOLVER, SOLVER, 5e-6, True, False),  # incumbent already has a watchdog
        (STUB, STUB, 5e-6, True, False),  # candidate has no verified watchdog
        (STUB, SOLVER, 5e-6, False, False),  # another gate (public feasibility) fails
    ],
)
def test_gate_four_watchdog_upgrade(tmp_path, incumbent, candidate, delta, public_ok, upgrade):
    root = _solver(tmp_path / "out" / SLUG, incumbent)
    pair = {"incumbent_sha256": loop.sha256_file(root / "solve.py"), "held_suite_sha256": "same",
            "rows": [_row("h", score=1 - delta, share=0.2).to_dict()]}
    verdict = evaluate_promotion_gates(
        slug=SLUG, snapshot=_solver(tmp_path / "candidate", candidate), out_root=tmp_path / "out",
        public_ok=public_ok, dev_rows=[], held_rows=[_row("h")], dev_score=1.0, dev_scores={"official": 1.0},
        held_score=1.0, held_scores={"official": 1.0}, cfg=AgentConfig(),
        paired_incumbent=pair, held_suite_sha256="same",
    )
    gate = verdict["gates"]["incumbent_improvement"]
    assert gate["paired"]
    assert gate["passed"] is upgrade
    assert bool(gate.get("watchdog_upgrade")) is upgrade
    assert verdict["passed"] is upgrade


@pytest.mark.parametrize("change", ["instance", "checker", "helper", "unbound"])
def test_content_identity_rejects_stale_cache_and_override(case, tmp_path, change):
    cfg, _, held, _ = case
    problem = load_problem(SLUG, tasks_dir=cfg.tasks_dir)
    inst = held[0]
    cache = tmp_path / "cache.json"
    original = reference.compute_or_load_references(problem, [replace(inst, reference=12)], cache_path=cache)
    digest = reference.content_sha256(inst, problem.checker)
    assert original[inst.name].content_sha256 == digest
    assert reference.matching_overrides(reference.load_references(cache), [inst], problem.checker) == original
    if change == "instance":
        inst.path.write_text('{"value":42}')
    elif change == "checker":
        problem.checker.write_text("# different")
    elif change == "helper":
        (problem.checker.parent / "helper.py").write_text("# local module")
    else:
        cache.write_text(json.dumps({inst.name: {"objective": 12}}))
    cfg.reference_override = cache
    with pytest.warns(UserWarning, match="1 stale or unbound"):
        result = run_agent(SLUG, cfg, Editor())
    assert result["reference_diagnostics"]["stale_override_count"] == 1
    assert not reference.compute_or_load_references(problem, [inst], cache_path=cache, baseline_dir=tmp_path)
    assert reference.load_references(cache) == {}


@pytest.mark.parametrize("direction,values", [("min", [5., 4., 3., 2.]), ("max", [-1., 0., 1., 2.])])
def test_raw_selection_rebases_elites_and_early_stop(case, monkeypatch, direction, values):
    cfg, _, _, evaluations = case
    problem = load_problem(SLUG, tasks_dir=cfg.tasks_dir)
    problem.direction = direction
    monkeypatch.setattr(loop, "load_problem", lambda *a, **k: problem)

    def evaluate(folder, problem, instances, **kwargs):
        index = int(folder.name.split("-")[1]) - 1 if folder.name.startswith("iter-") else 0
        return [_row(i.name, score=2., obj=values[index], share=0.4) for i in instances]

    evaluations.side_effect = evaluate
    result = run_agent(SLUG, replace(cfg, iterations=4, population_size=1, evolutionary=True,
                                    paradigms=("matheuristic",)), Editor())
    history = json.loads((Path(result["workdir"]) / "history.json").read_text())
    assert len(history) == 4 and all(h["dev_score"] == 2 for h in history)
    assert history[-1]["parent_ids"][0] == "iter-3"
    assert history[0]["raw_dev_score"] < history[3]["raw_dev_score"] == 1
    assert result["best"]["iteration"] == 4
    gate = result["promotion_gates"]["gates"]["incumbent_improvement"]
    assert gate["decision_uses_raw"] and gate["raw_objective_delta"] > 0


@pytest.mark.parametrize("other,expected", [(None, False), (1.0, False), (1.1, False), (0.9, True)])
def test_timeout_cannot_authorize_score_speed_or_watchdog_promotion(tmp_path, other, expected):
    root = _solver(tmp_path / "out" / SLUG, STUB)
    candidate = [_row("a")]
    incumbent = [_row("a", status="timeout", score=0, share=1, obj=None)]
    if other is not None:
        candidate.append(_row("b"))
        incumbent.append(_row("b", score=other))
    pair = {"incumbent_sha256": loop.sha256_file(root / "solve.py"), "held_suite_sha256": "same",
            "direction": "min", "rows": [r.to_dict() for r in incumbent]}
    gate = _gates(tmp_path, held=candidate, paired_incumbent=pair)["incumbent_improvement"]
    assert gate["passed"] is expected and gate["excluded_incumbent_timeouts"] == 1
    assert gate["timeout_score_contribution"] == 1 / len(candidate)
    assert gate["decision_time_share_reduction"] == 0


def test_timeout_not_reused_from_cache(case):
    cfg, incumbent, held, evaluations = case
    original = evaluations.side_effect

    def timed_out(folder, problem, instances, **kwargs):
        if folder == incumbent:
            return [_row(i.name, status="timeout", score=0, share=1, obj=None) for i in instances]
        return original(folder, problem, instances, **kwargs)

    evaluations.side_effect = timed_out
    for _ in range(2):
        result = run_agent(SLUG, cfg, Editor())
        assert not result["promoted"]
        review = result["promotion_gates"]["gates"]["confirmation"]
        assert not review["passed"] and review["timeouts"] == 3 * len(held)
    # Each run incurs dev + two initial passes and four uncached measurements per flagged row.
    assert evaluations.call_count == 2 * (3 + 4 * len(held))


def test_failed_row_cannot_grant_a_speed_win(tmp_path):
    root = _solver(tmp_path / "out" / SLUG)
    held = [_row("a", share=0.6), _row("b", share=0.6, ref=None, score=None)]
    crash = _row("b", share=1, ref=None, score=0, status="crash", obj=None)
    pair = {"incumbent_sha256": loop.sha256_file(root / "solve.py"), "held_suite_sha256": "same",
            "direction": "min", "rows": [held[0].to_dict(), crash.to_dict()]}
    gate = _gates(tmp_path, held=held, paired_incumbent=pair)["incumbent_improvement"]
    assert gate["time_share_reduction"] == 0.2 and gate["decision_time_share_reduction"] == 0
    assert not gate["passed"] and gate["jointly_feasible_count"] == 1


def test_paired_cache_binds_solver_and_checker_modules(case):
    cfg, incumbent, _, evaluations = case
    for path in [None, incumbent / "helper.py", cfg.tasks_dir / SLUG / "checker_module.py"]:
        if path:
            path.write_text("# new helper")
        assert not run_agent(SLUG, cfg, Editor())["promoted"]
    assert evaluations.call_count == 9


def test_unreferenced_search_ignores_apparent_stall(case, monkeypatch):
    cfg, _, _, evaluations = case
    spy = Mock(side_effect=AssertionError("no absolute score"))
    monkeypatch.setattr(reference, "should_early_stop", spy)
    evaluations.side_effect = lambda folder, problem, instances, **kw: [
        _row(i.name, ref=None, score=None) for i in instances]
    result = run_agent(SLUG, replace(cfg, iterations=4), Editor())
    assert result["iterations_run"] == 4
    spy.assert_not_called()


def test_workflow_lineage_and_prompt_cap(case):
    cfg, incumbent, _, _ = case
    seed_sha = loop.sha256_file(incumbent / "solve.py")
    backend = Editor()
    backend.name, backend.model, backend.effort = "codex", "gpt-6.3-astra", "xhigh"
    cfg = replace(cfg, iterations=2, quick_limit=100, time_limit=60, enforce_promotion_gates=False)
    result = run_agent(SLUG, cfg, backend)
    prov = json.loads((incumbent / "provenance.json").read_text())
    assert "human_edits" not in prov and prov["config"]["model"] == prov["model"] == backend.model
    assert prov["config"]["effort"] == backend.effort
    lineage = prov["lineage"]
    assert lineage["seed_sha256"] == seed_sha and not lineage["seed_matches_winner"]
    steps = lineage["steps"]
    assert steps["iter-1"]["input_sha256"] == {"seed": seed_sha}
    assert steps["iter-2"]["input_sha256"] == {"iter-1": steps["iter-1"]["solve_py_sha256"]}
    assert steps[lineage["winner"]]["solve_py_sha256"] == prov["solve_py_sha256"]
    assert (Path(result["workdir"]) / "QUICK_LIMIT").read_text() == "15"
    for prompt, *_ in backend.calls:
        assert "at most 15 s" in prompt and "full time limit" not in prompt
        assert "notes/supervision.md" in prompt and "killable spawned child" in prompt


def test_unchanged_input_is_visible_in_lineage(case):
    cfg, incumbent, _, _ = case
    backend = Editor()
    backend.run = Mock(return_value=BackendResult("ok", True))
    run_agent(SLUG, replace(cfg, enforce_promotion_gates=False), backend)
    lineage = json.loads((incumbent / "provenance.json").read_text())["lineage"]
    assert lineage["seed_matches_winner"]
    assert lineage["steps"]["iter-1"]["identical_solve_py_inputs"] == ["seed"]


@pytest.mark.parametrize("limit,cap", [(60, 15), (7, 7)])
def test_quicktest_shares_budget_with_checker(tmp_path, monkeypatch, limit, cap):
    from forlab.agent import quicktest

    (tmp_path / "SLUG").write_text(SLUG)
    monkeypatch.setattr(quicktest, "__file__", str(tmp_path / "quicktest.py"))
    monkeypatch.setattr(quicktest.sys, "argv", ["quicktest.py", "sample.json", str(limit)])
    calls = []

    def run(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        if "--output" in cmd:
            assert kwargs["env"]["SANDBOX_TIMEOUT_S"] == cmd[-1] == str(cap)
            Path(cmd[cmd.index("--output") + 1]).write_text("{}")
        else:
            Path(cmd[-1]).write_text('{"feasible": true}')
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(quicktest.subprocess, "run", run)
    assert quicktest.main() == 0
    assert calls[0] == cap and 0 < calls[1] <= cap


def test_unmatched_development_suites_rejected():
    with pytest.raises(ValueError, match="matched rows"):
        loop._rescore({"first": [_row("a")], "second": [_row("b")]}, "min")


def test_reserve_ordinary_generator_outputs_for_ood(case, monkeypatch, tmp_path):
    cfg, _, _, _ = case
    problem = load_problem(SLUG, tasks_dir=cfg.tasks_dir)
    sample = {"value": 7}
    monkeypatch.setattr(synthesis, "_deterministic_ood_variant", lambda *args: sample)
    monkeypatch.setattr(synthesis, "_certify_ood_instance", lambda *args, **kwargs: True)
    monkeypatch.setattr(synthesis, "_safe_tight_cliff", lambda *args: sample)
    control = synthesis.synthesize_ood_suite(problem, tmp_path / "control")
    assert control.held_out
    reserved = synthesis.synthesize_ood_suite(problem, tmp_path / "reserved",
                                              reserved_digests={synthesis._digest(sample)})
    assert not reserved.dev and not reserved.held_out
