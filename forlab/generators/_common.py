"""Helpers shared by the generic generators."""

from __future__ import annotations

import math
import random

SCALE = {"tiny": 0.1, "small": 0.3, "medium": 0.6, "large": 1.0}


def n_for(size: str, large: int, minimum: int = 4) -> int:
    return max(minimum, int(round(large * SCALE[size])))


def points(rng: random.Random, n: int, box: int = 100) -> list[list[int]]:
    return [[rng.randint(0, box), rng.randint(0, box)] for _ in range(n)]


def dist_matrix(pts: list[list[int]]) -> list[list[int]]:
    return [[int(round(math.hypot(a[0] - b[0], a[1] - b[1]))) for b in pts] for a in pts]
