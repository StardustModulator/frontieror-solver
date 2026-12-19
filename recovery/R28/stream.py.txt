# stream.py
"""Deep-snapshot each streamed row before delegating to the trusted gate."""

import copy
import runpy
from pathlib import Path

_GATE_RANK = runpy.run_path(str(Path(__file__).parent / ".." / "R26" / "guard.py"))["rank"]


def rank(records, load_problem, scorer):
    snapshots = {group: map(copy.deepcopy, rows) for group, rows in records.items()}
    return _GATE_RANK(snapshots, load_problem, scorer)
