"""A successful checker process is not a positive feasibility verdict."""

import pytest

from forlab.sandbox import run_checker


def check(tmp_path, verdict, exit_code=0):
    checker = tmp_path / "checker.py"
    checker.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "args = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
        "payload = Path(args['--instance_path']).read_text()\n"
        "if payload:\n"
        "    Path(args['--result_path']).write_text(payload)\n"
        f"raise SystemExit({exit_code})\n"
    )
    instance = tmp_path / "instance.json"
    instance.write_text(verdict)
    solution = tmp_path / "solution.json"
    solution.write_text('{"objective_value": 7}')
    return run_checker(checker, instance, solution, result_path=tmp_path / "result.json")


@pytest.mark.parametrize(
    "verdict",
    [
        '{"feasible":"false","violations":[]}',
        '{"feasible":1,"violations":[]}',
        '{"feasible":false,"feasible":true,"violations":[]}',
        '{"feasible":true,"violations":["early departure"]}',
        '{"feasible":true,"violations":[],"violated_constraints":[11]}',
        '{"feasible":true,"violations":[],"violation_magnitudes":[1]}',
        '{"feasible":true,"violations":null}',
        '{"feasible":true,"violations":[],"computed_objective_value":1e999}',
        '{"violations":[]}',
        "[]",
    ],
)
def test_invalid_verdict_is_not_scored(tmp_path, verdict):
    result = check(tmp_path, verdict)
    assert result.status == "checker_error"
    assert not result.feasible and result.objective is None


def test_zero_exit_with_negative_verdict_keeps_diagnostics(tmp_path):
    result = check(tmp_path, '{"feasible":false,"violations":["early departure"]}')
    assert not result.feasible and result.status == "infeasible"
    assert result.violations == ["early departure"]


def test_positive_verdict_uses_computed_objective(tmp_path):
    result = check(tmp_path, '{"feasible":true,"violations":[],"computed_objective_value":6.99}')
    assert result.feasible and result.objective == 6.99


def test_nonzero_exit_invalidates_positive_verdict(tmp_path):
    result = check(tmp_path, '{"feasible":true,"violations":[]}', exit_code=1)
    assert result.status == "checker_error" and not result.feasible


def test_silent_checker_cannot_reuse_an_old_positive(tmp_path):
    saved = tmp_path / "result.json"
    previous = '{"feasible":true,"violations":[]}'
    saved.write_text(previous)
    result = check(tmp_path, "")
    assert result.status == "checker_error" and not result.feasible
    assert saved.read_text() == previous
