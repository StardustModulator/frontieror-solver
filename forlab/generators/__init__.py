"""Seeded instance generators.

Every module here exports `generate(seed: int, size: str = "medium") -> dict` returning one instance as a
JSON-serialisable dict. Modules named after a testing-stage slug write the exact benchmark instance schema (so the real
checker and the algorithms run on them unchanged); generic modules (KIND_GENERIC) write a simple documented schema
for practising on problem classes likely in Stage 1/Stage 2, and also export `evaluate(instance, solution) ->
(feasible, objective, violations)` plus `baseline(instance) -> solution` so they can be tested without a checker.

`forlab gen <kind> --n 3 --seed 1` writes data/generated/<kind>/<kind>_s<seed>_<size>.json (gitignored).
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from forlab import paths

SIZES = ("tiny", "small", "medium", "large")

KIND_TESTING = ["cordeau2006", "fischetti1998", "barnhart2000", "hoffman1993", "bodur2017", "nagy2015"]
KIND_GENERIC = ["cvrp", "vrptw", "knapsack", "binpacking", "assignment", "pmedian", "setcover", "jobshop",
                "maxcut", "netdesign"]
KINDS = KIND_TESTING + KIND_GENERIC


def module(kind: str):
    if kind not in KINDS:
        raise KeyError(f"unknown generator {kind!r}; have {KINDS}")
    name = kind if kind in KIND_TESTING else f"generic_{kind}"
    return importlib.import_module(f"forlab.generators.{name}")


def make(kind: str, seed: int, size: str = "medium") -> dict:
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}")
    return module(kind).generate(seed, size)


def generate(kind: str, n: int = 3, seed: int = 1, out_dir: Path | None = None, size: str = "medium") -> list[Path]:
    out_dir = Path(out_dir) if out_dir else paths.GENERATED / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for k in range(n):
        s = seed + k
        inst = make(kind, s, size)
        p = out_dir / f"{kind}_s{s}_{size}.json"
        p.write_text(json.dumps(inst))
        written.append(p)
    return written
