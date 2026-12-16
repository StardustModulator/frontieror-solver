import pytest

from forlab.scoring import instance_score


@pytest.mark.parametrize("obj,ref,d,expected", [
    # both positive
    (100, 100, "min", 1.0), (200, 100, "min", 0.5), (80, 100, "min", 1.25), (40, 100, "min", 2.0),  # capped
    (100, 100, "max", 1.0), (50, 100, "max", 0.5), (150, 100, "max", 1.5), (500, 100, "max", 2.0),
    # both negative
    (-100, -100, "min", 1.0), (-50, -100, "min", 0.5), (-150, -100, "min", 1.5), (-500, -100, "min", 2.0),
    (-200, -100, "max", 0.5), (-80, -100, "max", 1.25), (-10, -100, "max", 2.0),
    # opposite sides of zero
    (-5, 10, "min", 2.0), (5, -10, "min", 0.0), (5, -10, "max", 2.0), (-5, 10, "max", 0.0),
    # reference zero
    (0, 0, "min", 1.0), (0, 0, "max", 1.0), (3, 0, "min", 0.0), (-3, 0, "min", 2.0), (3, 0, "max", 2.0),
    (-3, 0, "max", 0.0),
    # objective zero, reference non-zero
    (0, 10, "min", 2.0), (0, 10, "max", 0.0), (0, -10, "min", 0.0), (0, -10, "max", 2.0),
])
def test_instance_score(obj, ref, d, expected):
    assert instance_score(obj, ref, d) == pytest.approx(expected)


def test_direction_words():
    assert instance_score(200, 100, "minimize") == pytest.approx(0.5)
    assert instance_score(200, 100, "maximize") == pytest.approx(2.0)


def test_missing_objective_scores_zero():
    assert instance_score(None, 10, "min") == 0.0
    assert instance_score(float("nan"), 10, "min") == 0.0
