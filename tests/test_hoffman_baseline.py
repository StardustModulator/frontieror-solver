"""Regression for the hoffman1993 reference solver: LP reduced-cost core search with exact fixing."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("highspy")
pytest.importorskip("scipy")

from forlab.generators import make  # noqa: E402

SOLVE = Path(__file__).resolve().parents[1] / "baselines" / "hoffman1993" / "solve.py"


@pytest.fixture(scope="module")
def hp():
    spec = importlib.util.spec_from_file_location("hoffman1993_baseline", SOLVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trap(ban_first_block=False):
    """12 rows. Columns 0-11: singletons (cost 10); 12-15: disjoint triples (cost 3); 16-17: overlapping decoys."""
    cols = [[i] for i in range(12)] + [[3 * b, 3 * b + 1, 3 * b + 2] for b in range(4)] + [[2, 3, 4], [5, 6, 7]]
    d = {"dimensions": {"num_rows": 12, "num_cols": len(cols)}, "constraint_matrix_A": {"columns": cols},
         "cost_vector": [10] * 12 + [3] * 4 + [9, 9], "has_base_constraints": ban_first_block}
    if ban_first_block:  # x_12 = 0, so rows 0-2 need the singletons: optimum 30 + 9 = 39
        row = [0] * len(cols)
        row[12] = 1
        d["base_constraints"] = {"num_constraints": 1, "D_matrix": {"rows": [row]},
                                 "lower_bounds_d1": [0], "upper_bounds_d2": [0]}
    return d


@pytest.mark.parametrize("ban,optimum", [(False, 12.0), (True, 39.0)])
def test_core_search_escapes_expensive_incumbent_and_proves_optimum(hp, tmp_path, ban, optimum):
    inst = hp.Inst(trap(ban))
    best = hp.Best(inst, str(tmp_path / "sol.json"))
    assert best.offer(range(12)) and best.obj == 120.0  # what index-order greedy returns
    rc, lb = hp.lagrangian(inst, 5.0)
    assert lb <= optimum + 1e-6  # a valid lower bound
    if not ban:
        assert lb == pytest.approx(12.0, abs=1e-4)  # the LP is integral here
    assert hp.core_search(inst, best, hp.time.time() + 20, rc, lb) is True
    assert best.obj == optimum
    assert inst.feasible(best.sel)
    assert hp.live_mask(inst, rc, lb, best)[best.sel].all()


def test_bitset_construction_covers_every_row_once(hp, tmp_path):
    inst = hp.Inst(trap())
    best = hp.Best(inst, str(tmp_path / "cover.json"))
    hp.seed_cover(inst, best, inst.c, hp.time.time() + 1, restarts=1)
    assert best.obj == 12 and inst.feasible(best.sel)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_core_search_matches_full_mip_on_generated_instances(hp, tmp_path, seed):
    inst = hp.Inst(make("hoffman1993", seed, "tiny"))
    cols, rows = np.nonzero(inst.len > 0)[0], np.arange(inst.m)
    d_lo, d_hi = (inst.d1, inst.d2) if inst.D is not None else (None, None)
    full, full_obj, opt = hp.solve_spp(inst, cols, rows, 20.0, d_lo=d_lo, d_hi=d_hi)
    assert opt and full is not None
    best = hp.Best(inst, str(tmp_path / "sol.json"))
    start = hp.greedy_order(inst, range(inst.n))
    if start:
        best.offer(start)
    rc, lb = hp.lagrangian(inst, 5.0)
    assert lb <= full_obj + 1e-6
    assert hp.core_search(inst, best, hp.time.time() + 20, rc, lb) is True
    assert best.obj == pytest.approx(full_obj)
