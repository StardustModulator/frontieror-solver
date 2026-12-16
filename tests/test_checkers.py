"""Every benchmark reference solution must be judged feasible by its own checker, with the reference objective."""

import pytest

from forlab.paths import TESTING_SLUGS
from forlab.problems import load_problem
from forlab.sandbox import run_checker

CASES = [(s, i.name) for s in TESTING_SLUGS for i in load_problem(s).instances]


@pytest.mark.parametrize("slug,name", CASES)
def test_reference_solution_feasible(slug, name):
    p = load_problem(slug)
    inst = p.instance(name)
    sol = p.root / "gurobi_solution" / (name.replace("instance", "solution") + ".json")
    r = run_checker(p.checker, inst.path, sol)
    assert r.feasible, r.violations
    assert r.objective == pytest.approx(inst.reference)


def test_directions():
    assert load_problem("fischetti1998").direction == "max"
    for s in ["cordeau2006", "barnhart2000", "hoffman1993", "bodur2017", "nagy2015"]:
        assert load_problem(s).direction == "min"
