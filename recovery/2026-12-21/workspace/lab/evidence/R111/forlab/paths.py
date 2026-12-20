"""Repository locations."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("FORLAB_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data" / "benchmark"
TASKS = DATA / "tasks"
METADATA = DATA / "metadata"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
BASELINES = ROOT / "baselines"
ALGORITHMS = ROOT / "algorithms"
GENERATED = ROOT / "data" / "generated"
FETCHED = ROOT / "data" / "fetched" / "tasks"  # gitignored; `forlab fetch` writes here

TESTING_SLUGS = ["cordeau2006", "fischetti1998", "barnhart2000", "hoffman1993", "bodur2017", "nagy2015"]
