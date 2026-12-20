import importlib
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_rank():
    guard = HERE / "guard.py"
    path = guard if guard.exists() else HERE / ".." / "R21" / "rank.py"
    return runpy.run_path(str(path))["rank"]


def gens(recs):
    return {k: (dict(r) for r in v) for k, v in recs.items()}


def main(root, package, input_py, c1, c2, c3, expected_json):
    sys.path.insert(0, root)
    mods = [importlib.import_module(f"{package}.{m}") for m in ("paths", "problems", "scoring")]
    paths, problems, scoring = mods
    records = {}
    for name in paths.TESTING_SLUGS:
        g = runpy.run_path(input_py)
        item = g["load"](paths.ALGORITHMS, name)
        verdict = g["card"](*item, (c1, c2, c3))
        assert verdict["source_status"] == "MATCH", name
        assert verdict["eval_status"] == "PASS", name
        records[name] = list(item[2]["eval"])
    calls = [0]

    def scorer(*args, **kwargs):
        calls[0] += 1
        return scoring.instance_score(*args, **kwargs)

    ids = [{r["instance"] for r in v} for v in records.values()]
    assert any(a & b for i, a in enumerate(ids) for b in ids[i + 1 :]), "no shared ids"
    rank = load_rank()
    out = rank(gens(records), problems.load_problem, scorer)
    exp = json.loads(Path(expected_json).read_text())
    for key in ("counts", "priorities"):
        assert out[key] == exp[key], key
    assert len(records) == exp["accepted_problems"]
    assert calls[0] == exp["recomputed"]
    print(f"clean: groups={len(records)} calls={calls[0]}")

    last = list(records)[-1]
    base = records[last][0]
    s = base["score"] if base["score"] is not None else 1.0
    caught = 0
    for a, b in [(None, None), (s, s), (None, s), (s, None)]:
        rows = [{**base, "score": a}, *records[last][1:], {**base, "score": b}]
        calls[0] = 0
        try:
            rank(gens({**records, last: rows}), problems.load_problem, scorer)
        except ValueError as e:
            msg = str(e)
            assert "duplicate" in msg and last in msg and base["instance"] in msg
        else:
            raise AssertionError(f"accepted duplicate {a!r}/{b!r}")
        assert calls[0] == 0
        caught += 1
    print(f"mutations rejected: {caught}")


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit("usage: test_guard.py ROOT PACKAGE INPUTPY C1 C2 C3 EXPECTEDJSON")
    main(*sys.argv[1:])
