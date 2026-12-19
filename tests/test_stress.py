import json

import pytest

from forlab import paths
from forlab.stress import main, markdown_report, stress


def row(problem, instance, runtime, score=1.0, public=False, status="feasible"):
    return {"problem": problem, "instance": instance, "public": public, "status": status, "score": score,
            "runtime_s": runtime}


def tiny(problem, runtime=1, score=1.0, **kw):
    return row(problem, "tiny", runtime, score, public=True, **kw)


def report(*rows, limit=60):
    return {"meta": {"time_limit_s": limit}, "results": list(rows)}


def outcomes(result, slug):
    return {i.instance: (i.status, i.score) for i in result.problems[slug].instances}


def test_private_timeout_loses_only_its_own_score():
    r = stress(report(tiny("p"), row("p", "a", 55, 1.2), row("p", "b", 10, 0.8)), 1.1)
    assert outcomes(r, "p") == {"tiny": ("feasible", 1.0), "a": ("timeout", 0.0), "b": ("feasible", 0.8)}
    assert r.problems["p"].before == pytest.approx(1.0)
    assert r.problems["p"].after == pytest.approx(0.4)
    assert r.problems["p"].loss == pytest.approx(0.6)


def test_public_timeout_zeroes_fast_private_instances_of_that_problem_only():
    # The public row comes last: the cascade must not depend on file order.
    r = stress(report(row("p", "a", 1, 1.5), tiny("p", 55), tiny("q"), row("q", "a", 1)), 1.1)
    assert outcomes(r, "p") == {"a": ("skipped", 0.0), "tiny": ("timeout", 0.0)}
    assert r.problems["p"].failed_public == "tiny"
    assert r.problems["q"].after == 1.0
    assert r.problems["q"].failed_public is None


def test_public_scores_do_not_count_and_problems_weigh_the_same():
    r = stress(report(tiny("p", score=2.0), row("p", "a", 1, 1.0), row("p", "b", 1, 1.0), row("p", "c", 1, 1.0),
                      tiny("q", score=2.0), row("q", "a", 1, 0.5)), 1.0)
    assert r.before == r.after == pytest.approx(0.75)


@pytest.mark.parametrize("runtime,status", [(29.999, "feasible"), (30.0, "timeout"), (30.001, "timeout")])
def test_reaching_the_limit_is_a_timeout(runtime, status):
    r = stress(report(tiny("p"), row("p", "a", runtime)), 2.0)
    assert outcomes(r, "p")["a"][0] == status


def test_limit_comes_from_the_report():
    assert stress(report(tiny("p"), row("p", "a", 55), limit=300), 1.1).after == 1.0


def test_existing_failures_keep_their_status_and_are_not_new_losses():
    r = stress(report(tiny("p"), row("p", "a", 50, 0.0, status="crash"), row("p", "b", 1)), 2.0)
    assert outcomes(r, "p")["a"] == ("crash", 0.0)
    assert r.problems["p"].loss == 0.0


def test_before_score_also_applies_the_public_rule():
    # `forlab bench --no-skip` records private scores that the site would not have awarded.
    r = stress(report(tiny("p", score=0.0, status="infeasible"), row("p", "a", 1)), 1.1)
    assert (r.before, r.after) == (0.0, 0.0)


@pytest.mark.parametrize("rows,missing", [
    ([row("p", "a", 1)], "p: needs at least one public"),
    ([tiny("p")], "p: needs at least one private"),
    # A complete problem must not cover for an incomplete one.
    ([tiny("p"), row("p", "a", 1), row("q", "a", 1)], "q: needs at least one public"),
    ([tiny("p"), row("p", "a", 1), tiny("q")], "q: needs at least one private"),
])
def test_every_problem_needs_a_public_and_a_private_row(rows, missing):
    with pytest.raises(ValueError, match=missing):
        stress(report(*rows), 1.1)


@pytest.mark.parametrize("status", ["feasible", "timeout"])
@pytest.mark.parametrize("public", [True, False])
def test_rejects_null_scores(status, public):
    with pytest.raises(ValueError, match="p/x: score is missing or null"):
        stress(report(tiny("p"), row("p", "a", 1), row("p", "x", 1, None, public=public, status=status)), 1.1)


@pytest.mark.parametrize("factor", [0.9, 0, -1, float("nan"), float("inf"), 10**400, True, False, "2", None])
def test_rejects_factors_that_are_not_a_slowdown(factor):
    with pytest.raises(ValueError, match="factor"):
        stress(report(tiny("p"), row("p", "a", 1)), factor)


@pytest.mark.parametrize("runtime,factor", [(1e300, 1e300), (10**300, 10**300)])
@pytest.mark.parametrize("status,score", [("feasible", 1.0), ("timeout", 0.0)])
def test_rejects_projected_runtimes_that_overflow(runtime, factor, status, score):
    with pytest.raises(ValueError, match="p/a: projected runtime is not finite"):
        stress(report(tiny("p"), row("p", "a", runtime, score, status=status)), factor)


@pytest.mark.parametrize("payload,message", [
    ([], "bench` JSON report"), ({}, "bench` JSON report"), ({"results": [row("p", "a", 1)]}, "bench` JSON report"),
    (report(), "no results"), (report(tiny("p"), row("p", "a", 1), limit=0), "time_limit_s"),
    (report("x"), "must be an object"), (report({"problem": "p"}), "needs a problem"),
    (report(row("p", "a", -1)), "runtime_s"), (report(row("p", "a", float("nan"))), "runtime_s"),
    (report(row("p", "a", "1")), "runtime_s"), (report(row("p", "a", True)), "runtime_s"),
    (report(row("p", "a", 1, float("nan"))), "score must be between"),
    (report(row("p", "a", 1, 2.1)), "score must be between"),
    (report(row("p", "a", 1, public="no")), "public must be"),
    (report({k: v for k, v in row("p", "a", 1).items() if k != "score"}), "score is missing"),
    (report(row("p", "a", 1, 1.0, status="timeout")), "must have score 0"),
    (report(row("p", "a", 1), row("p", "a", 2)), "duplicate"),
])
def test_rejects_malformed_reports(payload, message):
    with pytest.raises(ValueError, match=message):
        stress(payload, 1.1)


def test_earliest_timeout_is_the_slowest_feasible_run():
    r = stress(report(tiny("p", 10), row("p", "a", 40), row("p", "b", 20), row("p", "dead", 60, 0.0, status="timeout"),
                      tiny("q", 48), row("q", "a", 5)), 1.0)
    first = r.problems["p"].earliest_timeout
    assert (first.factor, first.instance) == (1.5, "a")  # not "dead", which failed already
    first = r.problems["q"].earliest_timeout
    assert (first.factor, first.instance) == (1.25, "tiny")  # public runs count: their timeout costs the most


def test_earliest_timeout_is_where_the_projection_starts_to_fail():
    rep = report(tiny("p"), row("p", "a", 40), row("p", "b", 20))
    factor = stress(rep, 1.0).problems["p"].earliest_timeout.factor
    assert stress(rep, factor - 1e-9).problems["p"].newly("timeout") == 0
    assert outcomes(stress(rep, factor), "p")["a"] == ("timeout", 0.0)


def test_no_earliest_timeout_without_a_feasible_positive_runtime():
    r = stress(report(tiny("p", 0), row("p", "a", 0), row("p", "b", 30, 0.0, status="crash")), 1.1)
    assert r.problems["p"].earliest_timeout is None
    assert "| p | - | - |" in markdown_report(r).splitlines()


def test_cli_on_the_committed_agent_report(capsys):
    path = paths.ROOT / "results" / "agent.json"
    before = path.read_bytes()
    assert main([str(path), "--factor", "1.1"]) == 0
    out = capsys.readouterr().out
    assert "| cordeau2006 | 1.0129 | 0.2000 | 0.8129 | 4 | 0 | - |" in out
    assert "| barnhart2000 | 0.9996 | 0.0000 | 0.9996 | 5 | 0 | - |" in out
    assert "| hoffman1993 | 1.0156 | 0.6000 | 0.4156 | 2 | 0 | - |" in out
    assert "| **overall** | 1.0206 | 0.4668 | 0.5538 | 16 | 0 | |" in out
    section = out.split("## Earliest timeout")[1].split("\n## ")[0]
    assert "| hoffman1993 | 1.0577 | large_instance_1 |" in section
    assert "| fischetti1998 | 1.8937 | large_instance_5 |" in section
    assert path.read_bytes() == before


def test_cli_names_the_cascade(tmp_path, capsys):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report(tiny("p", 55), row("p", "a", 1, 1.5))))
    assert main([str(path), "--factor", "1.1"]) == 0
    out = capsys.readouterr().out
    assert "| p | 1.5000 | 0.0000 | 1.5000 | 1 | 1 | tiny |" in out
    assert "| p | a | 1.0 | 1.1 | skipped: public instance tiny failed | 1.5000 |" in out


@pytest.mark.parametrize("text", [None, "{", "[]"])
def test_cli_reports_bad_input_without_a_traceback(tmp_path, capsys, text):
    path = tmp_path / "r.json"
    if text is not None:
        path.write_text(text)
    assert main([str(path)]) == 2
    assert capsys.readouterr().err.startswith("stress failed: ")
