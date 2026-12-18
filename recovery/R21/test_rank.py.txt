"""Driver: python3 -IB test_rank.py ROOT PKG GUARDPY SMALL PREFIX GEN TARGET."""

import copy
import importlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS


def load_rank():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        return importlib.import_module("rank").rank
    except ModuleNotFoundError as exc:
        if exc.name != "rank":
            raise
        return None


def accepted(verdict):
    return verdict.get("source_status") == "MATCH" and verdict.get("eval_status") == "PASS"


def rejects(rank, records, load_problem, scorer):
    try:
        rank(records, load_problem, scorer)
    except ValueError:
        return True
    return False


def toy_checks(rank):
    local = {
        "a": NS(reference=10.0, reference_status="optimal"),
        "b": NS(reference=10.0, reference_status="incumbent"),
    }
    prob = NS(direction="min", instance=local.__getitem__)

    def ratio(objective, reference, direction):
        return reference / objective

    def row(inst, obj, score, status="optimal"):
        return {
            "instance": inst,
            "objective": obj,
            "reference": 10.0,
            "reference_status": status,
            "score": score,
        }

    near, low = row("a", 10.0000049, 10 / 10.0000049), row("b", 40.0, 0.25, "incumbent")
    out = rank({"toy": [near, low]}, lambda _: prob, ratio)
    assert out["priorities"] == [], out
    assert out["counts"]["cutoff"] == out["counts"]["incumbent"] == 1, out
    for bad in ({**near, "score": 0.5}, {**near, "objective": True}, {**low, "score": 0.3}):
        assert rejects(rank, {"toy": [bad]}, lambda _: prob, ratio), bad


def main(argv):
    root, pkg, guardpy, small, prefix, gen, target = argv
    rank = load_rank()
    sys.path.insert(0, root)
    paths, problems, scoring = (
        importlib.import_module(pkg + s) for s in (".paths", ".problems", ".scoring")
    )
    guard, args = runpy.run_path(guardpy), (small, prefix, gen)
    assert len(paths.TESTING_SLUGS) == 6
    records, loaded = {}, {}
    for name in paths.TESTING_SLUGS:
        item = guard["load"](paths.ALGORITHMS, name)
        assert accepted(guard["card"](*item, args)), name
        rows = item[2]["eval"]
        assert sum(r["score"] is None for r in rows) == 2 and len(rows) == 8, name
        loaded[name], records[name] = item, rows
    name, blob, meta = loaded[target]
    forged = copy.deepcopy(meta)
    victim = next(r for r in forged["eval"] if r["instance"] == prefix + "5")
    victim["objective"] = victim["reference"]
    verdict = guard["card"](name, blob, forged, args)
    if rank is None:
        assert not accepted(verdict), "RED baseline: card accepts stale score; add rank.py"
    assert accepted(verdict), verdict
    tools = (problems.load_problem, scoring.instance_score)
    assert rejects(rank, {**records, target: forged["eval"]}, *tools)
    toy_checks(rank)
    result = rank(records, *tools)
    order = [(p["name"], p["instance"]) for p in result["priorities"]]
    assert order == [(target, prefix + "5"), (target, prefix + "3")], order
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
