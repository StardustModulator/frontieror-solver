import runpy
from pathlib import Path

PEER = Path(__file__).resolve().parent / ".." / "R21" / "rank.py"


def rank(records, load_problem, scorer):
    snapshot = {group: list(rows) for group, rows in records.items()}
    for group, rows in snapshot.items():
        seen = set()
        for row in rows:
            iid = row["instance"]
            if not isinstance(iid, str):
                raise ValueError(f"non-string id {iid!r} in group {group!r}")
            if iid in seen:
                raise ValueError(f"duplicate id {iid!r} in group {group!r}")
            seen.add(iid)
    return runpy.run_path(str(PEER))["rank"](snapshot, load_problem, scorer)
