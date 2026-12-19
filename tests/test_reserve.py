"""--reserve-seconds: the solver hears a smaller budget; the watchdog and the scoring denominator do not change."""

import json
from dataclasses import replace

import pytest

from forlab import evaluate, problems, stress
from forlab.cli import main
from forlab.paths import TASKS
from forlab.problems import load_problem
from forlab.sandbox import run_algorithm

SLUG = "barnhart2000"
RUN_JSON_KEYS = {
    "problem",
    "instance",
    "public",
    "status",
    "score",
    "objective",
    "reference",
    "reference_status",
    "runtime_s",
    "time_share",
    "peak_rss_mb",
    "message",
    "violations",
}


@pytest.fixture
def clock_algo(make_algo, tmp_path):
    """A feasible solver that appends the two clocks it was given to a file, then optionally sleeps."""
    log = tmp_path / "clocks.jsonl"

    def _make(sleep: float = 0):
        algo = make_algo(
            f"""
with open({str(log)!r}, "a") as f:
    f.write(json.dumps([a.time_limit, os.environ["SANDBOX_TIMEOUT_S"]]) + "\\n")
time.sleep({sleep})
cs = json.load(open(a.instance))["commodities"]["commodity_list"]
json.dump({{"objective_value": sum(c["artificial_arc_cost"] * c["demand"] for c in cs),
           "commodities": [{{"commodity_id": c["commodity_id"], "rejected": True, "path_arcs": []}} for c in cs]}},
          open(a.output, "w"))
""",
            name=SLUG,
        )
        return algo, log

    return _make


def clocks(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def run_args(algo, *extra):
    return ["run", SLUG, "--algo", str(algo), "--instance", "tiny_instance", *extra]


@pytest.mark.parametrize(
    "extra, expected", [([], "20"), (["--reserve-seconds", "0"], "20"), (["--reserve-seconds", "5"], "15")]
)
def test_run_gives_the_solver_both_clocks_minus_the_reserve(clock_algo, tmp_path, capsys, extra, expected):
    algo, log = clock_algo()
    out = tmp_path / "r.json"
    assert main(run_args(algo, "--time-limit", "20", "--json", str(out), *extra)) == 0
    assert clocks(log) == [[expected, expected]]
    assert f"watchdog 20 s, solver {expected} s" in capsys.readouterr().out
    assert set(json.loads(out.read_text())[0]) == RUN_JSON_KEYS


def test_reserve_applies_to_the_problem_default_limit(clock_algo):
    algo, log = clock_algo()
    assert main(run_args(algo, "--reserve-seconds", "7")) == 0
    assert clocks(log) == [["53", "53"]]


def test_time_share_is_measured_against_the_outer_limit(clock_algo):
    algo, log = clock_algo(sleep=2.5)  # longer than the solver's 2 s budget, shorter than the 6 s watchdog
    p = load_problem(SLUG)
    [r] = evaluate.evaluate_problem(algo, p, [p.instance("tiny_instance")], time_limit=6, reserve_seconds=4)
    assert clocks(log) == [["2", "2"]]
    assert r.status == "feasible" and r.runtime_s > 2
    assert r.time_share == pytest.approx(r.runtime_s / 6, abs=0.001)


def test_watchdog_still_kills_at_the_outer_limit(clock_algo, tmp_path):
    algo, log = clock_algo(sleep=30)
    r = run_algorithm(
        algo,
        SLUG,
        TASKS / SLUG / "instance" / "tiny_instance.json",
        time_limit=3,
        workdir=tmp_path / "w",
        reserve_seconds=2,
    )
    assert clocks(log) == [["1", "1"]]
    assert r.status == "timeout" and r.wall_s >= 3 and "(3 s)" in r.message


@pytest.mark.parametrize(
    "reserve, limit",
    [("-1", ["--time-limit", "10"]), ("10", ["--time-limit", "10"]), ("11", ["--time-limit", "10"]), ("60", [])],
)
@pytest.mark.parametrize("cmd", ["run", "bench"])
def test_invalid_reserve_is_rejected_before_launch(clock_algo, tmp_path, capsys, cmd, reserve, limit):
    algo, log = clock_algo()
    out = tmp_path / "bench"
    args = run_args(algo) if cmd == "run" else ["bench", SLUG, "--algo-root", str(tmp_path), "--out", str(out)]
    assert main([*args, *limit, "--reserve-seconds", reserve]) == 2
    assert "reserve" in capsys.readouterr().err
    assert not log.exists() and not out.with_suffix(".json").exists()


def test_non_integer_reserve_is_a_usage_error(clock_algo):
    algo, log = clock_algo()
    with pytest.raises(SystemExit) as e:
        main(run_args(algo, "--reserve-seconds", "1.5"))
    assert e.value.code == 2 and not log.exists()


@pytest.fixture
def mixed_limits(monkeypatch):
    """barnhart2000 keeps 60 s, cordeau2006 gets 5 s (every real task is 60 s today)."""

    def load(slug):
        p = load_problem(slug)
        return replace(p, time_limit_s=5) if slug == "cordeau2006" else p

    monkeypatch.setattr(problems, "load_problem", load)
    monkeypatch.setattr(evaluate, "load_problem", load)


def test_mixed_limits_reject_everything_before_the_first_launch(clock_algo, mixed_limits, tmp_path, capsys):
    _, log = clock_algo()
    slugs = [SLUG, "cordeau2006"]  # the reserve is fine for the first problem only
    assert (
        main(
            [
                "bench",
                *slugs,
                "--algo-root",
                str(tmp_path),
                "--out",
                str(tmp_path / "b"),
                "--instance",
                "tiny_instance",
                "--reserve-seconds",
                "5",
            ]
        )
        == 2
    )
    assert "cordeau2006" in capsys.readouterr().err
    with pytest.raises(ValueError, match="reserve"):
        evaluate.bench(tmp_path, slugs, instance_filter=["tiny_instance"], reserve_seconds=5)
    assert not log.exists()


def test_mixed_limits_report_each_budget(clock_algo, mixed_limits, tmp_path):
    _, log = clock_algo()  # cordeau2006 has no solver here: start_error, which is enough for the metadata
    prefix = tmp_path / "b"
    assert (
        main(
            [
                "bench",
                SLUG,
                "cordeau2006",
                "--algo-root",
                str(tmp_path),
                "--out",
                str(prefix),
                "--instance",
                "tiny_instance",
                "--reserve-seconds",
                "2",
            ]
        )
        == 0
    )
    assert clocks(log) == [["58", "58"]]
    assert json.loads(prefix.with_suffix(".json").read_text())["meta"]["budgets_s"] == {
        SLUG: {"watchdog": 60, "solver": 58},
        "cordeau2006": {"watchdog": 5, "solver": 3},
    }


def test_bench_reports_both_budgets_and_stress_uses_the_outer_one(clock_algo, tmp_path, capsys):
    _, log = clock_algo()
    prefix = tmp_path / "bench"
    assert (
        main(
            [
                "bench",
                SLUG,
                "--algo-root",
                str(tmp_path),
                "--out",
                str(prefix),
                "--time-limit",
                "20",
                "--instance",
                "tiny_instance",
                "large_instance_2",
                "--reserve-seconds",
                "5",
            ]
        )
        == 0
    )
    assert clocks(log) == [["15", "15"]] * 2
    assert "watchdog 20 s, solver 15 s" in capsys.readouterr().out
    report = json.loads(prefix.with_suffix(".json").read_text())
    assert report["meta"]["time_limit_s"] == 20
    assert report["meta"]["reserve_seconds"] == 5
    assert report["meta"]["budgets_s"] == {SLUG: {"watchdog": 20, "solver": 15}}
    assert "reserve_seconds: 5" in prefix.with_suffix(".md").read_text()
    assert stress.stress(report, 1.0).time_limit_s == 20
