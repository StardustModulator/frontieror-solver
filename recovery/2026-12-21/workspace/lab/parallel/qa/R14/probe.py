"""Failing-first regression probe: a "feasible" row that lists a hard capacity breach.

Usage:
    python3 -I probe.py MODULE_PATH ROOT SMALL PREFIX GENERATED LABEL [LABEL ...]

Each label is judged independently. One JSON line is printed per label.
Exit codes:
    0  every contradiction gave MATCH FAIL null
    1  at least one contradiction did not give MATCH FAIL null
    2  usage error, import error, or a broken control (label could not be judged)
"""

import copy
import importlib.util
import json
import math
import sys

BREACH = ["hard capacity exceeded"]
REJECTED = ("MATCH", "FAIL", None)


class ControlError(Exception):
    """A precondition or control did not hold, so the label cannot be judged."""


def probe_label(module, root, label, context):
    """A row marked feasible but listing a hard breach must not release a mean."""
    blob, data = unpack_loaded(module.load(root, label), label)
    pristine = copy.deepcopy(data)

    clean = run_card(module, label, blob, data, context)
    source_status, eval_status, mean = outcome(clean)
    if (source_status, eval_status) != ("MATCH", "PASS") or not is_numeric_string(mean):
        raise ControlError(
            f"clean control is not MATCH PASS numeric: {describe(clean)}"
        )
    if data != pristine:
        raise ControlError("card mutated its read-only input")

    index = first_scored_row(pristine)
    row = pristine["eval"][index]
    if row.get("status") != "feasible" or row.get("violations") != []:
        raise ControlError(f"row {index} is not feasible with empty violations")

    contradiction = copy.deepcopy(pristine)
    contradiction["eval"][index]["violations"] = list(BREACH)
    contradiction_verdict, observed = judge(module, label, blob, contradiction, context)

    negative = copy.deepcopy(contradiction)
    negative["eval"][index]["status"] = "infeasible"
    negative_verdict, _ = judge(module, label, blob, negative, context)

    replay = run_card(module, label, blob, data, context)
    replay_ok = replay == clean and data == pristine

    return {
        "label": label,
        "row": index,
        "contradiction": contradiction_verdict,
        "observed": observed,
        "negative_control": "ok" if negative_verdict == "rejected" else "broken",
        "replay": "ok" if replay_ok else "broken",
    }


def main(argv):
    if len(argv) < 6:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    module_path, root, small, prefix, generated, *labels = argv
    sys.dont_write_bytecode = True
    try:
        module = import_reviewed(module_path)
    except Exception as exc:  # any import failure means nothing can be judged
        print(json.dumps({"error": f"import: {type(exc).__name__}: {exc}"}))
        return 2

    context = (small, prefix, generated)
    released = False
    broken = False
    for label in labels:
        try:
            report = probe_label(module, root, label, context)
        except Exception as exc:  # broken control: report and continue
            broken = True
            print(json.dumps({"label": label, "error": f"{type(exc).__name__}: {exc}"}))
            continue
        print(json.dumps(report))
        if report["negative_control"] != "ok" or report["replay"] != "ok":
            broken = True
        if report["contradiction"] != "rejected":
            released = True

    if broken:
        print("broken control: at least one label could not be judged", file=sys.stderr)
        return 2
    return 1 if released else 0


def import_reviewed(path):
    if not path.endswith(".py"):
        raise ControlError("MODULE_PATH must be a plain .py file")
    spec = importlib.util.spec_from_file_location("reviewed_adapter", path)
    if spec is None or spec.loader is None:
        raise ControlError("cannot build an import spec for MODULE_PATH")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("load", "card"):
        if not callable(getattr(module, name, None)):
            raise ControlError(f"module does not define callable {name}")
    return module


def unpack_loaded(loaded, label):
    if not (isinstance(loaded, tuple) and len(loaded) == 3):
        raise ControlError("load did not return a 3-tuple")
    got_label, blob, data = loaded
    if got_label != label:
        raise ControlError("load returned a different label")
    if not isinstance(blob, bytes) or not isinstance(data, dict):
        raise ControlError("load did not return (label, bytes, dict)")
    return blob, data


def run_card(module, label, blob, data, context):
    card = module.card(label, blob, data, context)
    if not isinstance(card, dict):
        raise ControlError("card did not return a dict")
    return card


def judge(module, label, blob, data, context):
    try:
        card = run_card(module, label, blob, data, context)
    except Exception as exc:  # an exception is not a MATCH FAIL null verdict
        return "error", type(exc).__name__
    verdict = "rejected" if outcome(card) == REJECTED else "not_rejected"
    return verdict, describe(card)


def outcome(card):
    return (
        card.get("source_status"),
        card.get("eval_status"),
        card.get("candidate_mean"),
    )


def describe(card):
    return " ".join("null" if part is None else str(part) for part in outcome(card))


def first_scored_row(data):
    rows = data.get("eval")
    if not isinstance(rows, list):
        raise ControlError("data has no eval list")
    for index, row in enumerate(rows):
        if isinstance(row, dict) and is_number(row.get("score")):
            return index
    raise ControlError("no eval row has a numeric score")


def is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def is_numeric_string(value):
    if not isinstance(value, str):
        return False
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
