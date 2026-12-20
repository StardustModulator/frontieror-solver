import copy
import hashlib
import json
import math
import os
import re
import stat
import statistics
import sys

MAX_BYTES = 1 << 20
SIMPLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
GEN = re.compile(r"[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)?")
SUMMARY = re.compile(
    r"(?:synthetic )?8/8 feasible, mean score ([+-]?\d+\.\d{4}) over 6 scored instances, mean time share (\d+(?:\.\d+)?)"
)
EXPECT = {
    "swap_eval": "FAIL",
    "duplicate_instance": "FAIL",
    "delete_row": "FAIL",
    "absent_eval": "UNEVALUATED",
}


class Bad(Exception):
    """Fail-closed rejection carrying a fixed reason code, never raw input."""


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise Bad("duplicate_key")
        obj[key] = value
    return obj


def _constant(_):
    raise Bad("nonfinite_json")


def parse(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)


def _kind(path):
    try:
        return os.lstat(path)
    except OSError:
        raise Bad("missing_path") from None


def _read(path):
    st = _kind(path)
    if not stat.S_ISREG(st.st_mode):
        raise Bad("not_regular_file")
    if st.st_size > MAX_BYTES:
        raise Bad("oversized_file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise Bad("oversized_file")
    return data


def load(root, name):
    folder = os.path.join(root, name)
    if not stat.S_ISDIR(_kind(folder).st_mode):
        raise Bad("not_plain_folder")
    data = _read(os.path.join(folder, "solve.py"))
    prov = parse(_read(os.path.join(folder, "provenance.json")).decode("utf-8"))
    return name, data, prov


def _num(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_source(name, data, prov):
    if not isinstance(prov, dict):
        raise Bad("provenance_not_object")
    digest = hashlib.sha256(data).hexdigest()
    if prov.get("solve_py_sha256") != digest:
        raise Bad("sha256_mismatch")
    if prov.get("files") != {"solve.py": digest}:
        raise Bad("files_mismatch")
    sel = prov.get("selected_from")
    if not isinstance(sel, str) or not (
        sel == "algorithms/" + name or sel.endswith("/algorithms/" + name)
    ):
        raise Bad("selected_from_mismatch")


def check_eval(name, prov, cfg):
    rows = prov.get("eval")
    if rows is None or rows == []:
        return "UNEVALUATED", None
    if not isinstance(rows, list) or len(rows) != 8:
        raise Bad("eval_row_count")
    it = prov.get("iteration")
    if type(it) is not int or it < 1:
        raise Bad("bad_iteration")
    tiny, large, gen = cfg
    scored = {tiny} | {f"{large}{i}" for i in range(1, 6)}
    nulls = {f"{gen}{1000 * it + k}" for k in (0, 1)}
    if len(scored | nulls) != 8:
        raise Bad("ambiguous_instance_names")
    seen, scores = set(), []
    for r in rows:
        inst = r.get("instance") if isinstance(r, dict) else None
        if not isinstance(inst, str):
            raise Bad("bad_row")
        if inst in seen:
            raise Bad("duplicate_instance")
        seen.add(inst)
        if r.get("problem") != name:
            raise Bad("problem_mismatch")
        if r.get("status") != "feasible":
            raise Bad("not_feasible")
        if inst in scored:
            if not (_num(r.get("score")) and _num(r.get("reference"))):
                raise Bad("bad_score")
            scores.append(r["score"])
        elif inst in nulls:
            if r.get("score", 0) is not None or r.get("reference", 0) is not None:
                raise Bad("generated_not_null")
        else:
            raise Bad("unexpected_instance")
    mean = f"{statistics.mean(scores):.4f}"
    summary = prov.get("eval_summary")
    m = SUMMARY.fullmatch(summary) if isinstance(summary, str) else None
    if m is None or m[1] != mean:
        raise Bad("summary_mismatch")
    return "PASS", mean


def card(name, data, prov, cfg):
    out = {"source_status": "FAIL", "eval_status": "NOT_CHECKED"}
    out |= {"candidate_mean": None, "reason": "source_error"}
    try:
        check_source(name, data, prov)
        out |= {"source_status": "MATCH", "eval_status": "FAIL", "reason": "eval_error"}
        status, mean = check_eval(name, prov, cfg)
        out |= {"eval_status": status, "reason": status.lower()}
        if status == "PASS":
            out |= {"candidate_mean": mean, "reason": "ok"}
    except Bad as exc:
        out["reason"] = str(exc)
    except Exception:
        pass
    return out


def record(root, name, cfg):
    try:
        rec = load(root, name)
    except Bad as exc:
        return None, card(name, b"", None, cfg) | {"reason": str(exc)}
    except Exception:
        return None, card(name, b"", None, cfg) | {"reason": "read_error"}
    return rec, card(*rec, cfg)


def controls(a, b, cfg):
    name, data, prov = a
    swap, dup, drop, absent = (copy.deepcopy(prov) for _ in range(4))
    swap["eval"] = copy.deepcopy(b[2]["eval"])
    dup["eval"][1] = dict(dup["eval"][0])
    del drop["eval"][-1]
    del absent["eval"]
    out = []
    for label, p in zip(EXPECT, (swap, dup, drop, absent)):
        res = card(name, data, p, cfg)
        ok = res["source_status"] == "MATCH" and res["candidate_mean"] is None
        ok = ok and res["eval_status"] == EXPECT[label]
        verdict = "PASS" if ok else "FAIL"
        out.append({"control": label, "reason": res["reason"], "verdict": verdict})
    return out


def main(argv):
    args = argv[1:]
    names = args[4:]
    if not (
        len(args) == 10
        and all(SIMPLE.fullmatch(x) for x in args[1:3])
        and GEN.fullmatch(args[3]) is not None
        and all(SIMPLE.fullmatch(x) for x in args[4:])
        and len(set(names)) == 6
        and stat.S_ISDIR(os.lstat(args[0]).st_mode if os.path.lexists(args[0]) else 0)
    ):
        print(json.dumps({"error": "usage: ROOT tiny large_prefix gen_prefix N1..N6"}))
        return 2
    root, cfg = args[0], tuple(args[1:4])
    good_recs, rows = [], []
    for slot, name in enumerate(names, 1):
        rec, res = record(root, name, cfg)
        rows.append({"slot": slot} | res)
        if res["candidate_mean"] is not None:
            good_recs.append(rec)
    try:
        ctl = controls(*good_recs[:2], cfg)
    except Exception:
        ctl = [{"control": "setup", "reason": "need_two_passing", "verdict": "FAIL"}]
    counts = {
        "candidates": len(rows),
        "source_match": sum(r["source_status"] == "MATCH" for r in rows),
        "eval_pass": sum(r["eval_status"] == "PASS" for r in rows),
        "unevaluated": sum(r["eval_status"] == "UNEVALUATED" for r in rows),
        "controls_passed": sum(c["verdict"] == "PASS" for c in ctl),
    }
    ok = counts["eval_pass"] == 6 and counts["controls_passed"] == len(ctl) == 4
    report = {"candidates": rows, "controls": ctl, "counts": counts, "ok": ok}
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
