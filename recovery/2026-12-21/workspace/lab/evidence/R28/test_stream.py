# test_stream.py
"""Usage: python test_stream.py ADAPTER ROOT PACKAGE VALIDATOR C1 C2 C3 EXPECTED_JSON"""

import copy
import importlib
import json
import runpy
import sys

ORDERS = (("normal", list), ("reversed", reversed))


def fresh(rows):
    for row in rows:
        yield copy.deepcopy(row)


def shared(rows):
    box = {}
    for row in rows:
        box.clear()
        box.update(copy.deepcopy(row))
        yield box


def spy(fn, log):
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        log.append((args, kwargs, result))
        return result

    return wrapper


def run(rank, data, stream, order, load_problem, scorer):
    return rank({g: stream(order(rows)) for g, rows in data.items()}, load_problem, scorer)


def check_modes(rank, data, problems, scoring, expected):
    for stream in (fresh, shared):
        for label, order in ORDERS:
            want = [
                (r["objective"], r["score"])
                for rows in data.values()
                for r in order(rows)
                if r["score"] is not None
            ]
            calls = []
            scorer = spy(scoring.instance_score, calls)
            out = run(rank, copy.deepcopy(data), stream, order, problems.load_problem, scorer)
            assert len(data) == expected["accepted_problems"]
            assert len(calls) == expected["recomputed"]
            assert json.loads(json.dumps(out["counts"])) == expected["counts"]
            assert json.loads(json.dumps(out["priorities"])) == expected["priorities"]
            assert [(args[0], result) for args, _, result in calls] == want
            pairs = [(p["instance"], p["objective"]) for p in out["priorities"]]
            print(stream.__name__, label, len(data), len(calls), out["counts"], pairs)


def check_rows(rank):
    vals, grid, box, expected, received = [], [[0], []], {}, [], {}

    def produce():
        for n in range(3):
            vals[:] = [n, n + 1]
            grid[0][0] = n
            grid[1][:] = [vals[:], [n]]
            box.clear()
            box.update(instance=f"syn-{n}", vals=vals, grid=grid, score=n or None)
            expected.append(copy.deepcopy(box))
            yield box

    def downstream(records, *args, **kwargs):
        received.update({g: list(rows) for g, rows in records.items()})
        return received

    original = runpy.run_path
    runpy.run_path = lambda *args, **kwargs: {"rank": downstream}
    try:
        rank({"synthetic": produce()}, None, None)
    finally:
        runpy.run_path = original
    assert received == {"synthetic": expected}, received
    print("rows equal", len(expected))


def check_duplicates(rank, data):
    last = list(data)[-1]
    row = next(r for r in data[last] if r["score"] is not None)
    passed = 0
    for score in (row["score"], None):
        case = copy.deepcopy(data)
        case[last].append({**row, "score": score})
        for stream in (fresh, shared):
            for label, order in ORDERS:
                calls = []
                load = spy(lambda *a, **k: None, calls)
                scorer = spy(lambda *a, **k: None, calls)
                try:
                    run(rank, copy.deepcopy(case), stream, order, load, scorer)
                except ValueError as exc:
                    msg = str(exc)
                    assert "duplicate" in msg.lower() and str(row["instance"]) in msg, msg
                else:
                    raise AssertionError(f"no ValueError: {stream.__name__} {label} {score}")
                assert calls == [], calls
                passed += 1
    print("duplicate cases passed:", passed)


def main(argv):
    if len(argv) != 8:
        raise SystemExit(__doc__)
    adapter_path, root, package, validator_path, c1, c2, c3, expected_path = argv
    rank = runpy.run_path(adapter_path)["rank"]
    sys.path.insert(0, root)
    paths, problems, scoring = (
        importlib.import_module(f"{package}.{name}") for name in ("paths", "problems", "scoring")
    )
    validator = runpy.run_path(validator_path)
    with open(expected_path, encoding="utf-8") as fh:
        expected = json.load(fh)
    data = {}
    for group in paths.TESTING_SLUGS:
        item = validator["load"](paths.ALGORITHMS, group)
        card = validator["card"](*item, (c1, c2, c3))
        assert card["source_status"] == "MATCH", (group, card)
        assert card["eval_status"] == "PASS", (group, card)
        data[group] = copy.deepcopy(list(item[2]["eval"]))
    check_modes(rank, data, problems, scoring, expected)
    check_rows(rank)
    check_duplicates(rank, data)


if __name__ == "__main__":
    main(sys.argv[1:])
