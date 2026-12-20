import hashlib
import importlib.util
import pathlib
import statistics
import unittest

HERE = pathlib.Path(__file__).resolve().parent
CFG = ("tiny", "L", "g")


def _load():
    path = HERE / "card.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("card_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


card = _load()


def naive(name, data, prov, cfg):
    """Red fallback only when card.py is absent: naive source-only acceptance."""
    ok = prov.get("solve_py_sha256") == hashlib.sha256(data).hexdigest()
    return {"eval_status": "PASS" if ok else "FAIL", "candidate_mean": ok or None}


def row(name, inst, score, ref):
    keys = ("problem", "instance", "status", "score", "reference")
    return dict(zip(keys, (name, inst, "feasible", score, ref)))


def make(name="alpha", it=3, scores=(1, 2, 3, 2, 2, 2)):
    data = b"opaque bytes, never executed\n"
    h = hashlib.sha256(data).hexdigest()
    insts = ["tiny"] + [f"L{i}" for i in range(1, 6)]
    rows = [row(name, n, s, 1.0) for n, s in zip(insts, scores)]
    rows += [row(name, f"g{1000 * it + k}", None, None) for k in (0, 1)]
    mean = f"{statistics.mean(scores):.4f}"
    prov = {
        "solve_py_sha256": h,
        "files": {"solve.py": h},
        "selected_from": f"runs/demo/algorithms/{name}",
        "iteration": it,
        "eval": rows,
        "eval_summary": f"synthetic 8/8 feasible, mean score {mean} over 6 "
        "scored instances, mean time share 0.125",
    }
    return name, data, prov


class RedFirst(unittest.TestCase):
    def test_swapped_eval_table_rejected(self):
        name, data, prov = make("alpha")
        prov["eval"] = make("beta")[2]["eval"]
        out = (card.card if card else naive)(name, data, prov, CFG)
        self.assertEqual(out["eval_status"], "FAIL")
        self.assertIsNone(out["candidate_mean"])


@unittest.skipIf(card is None, "card.py absent; only the red test runs")
class Card(unittest.TestCase):
    def check(self, rec, status, reason):
        out = card.card(*rec, CFG)
        self.assertEqual((out["eval_status"], out["reason"]), (status, reason))
        self.assertIsNone(out["candidate_mean"])

    def test_valid_passes(self):
        out = card.card(*make(), CFG)
        self.assertEqual((out["source_status"], out["eval_status"]), ("MATCH", "PASS"))
        self.assertEqual(out["candidate_mean"], "2.0000")

    def test_source_mismatch(self):
        name, _, prov = make()
        self.check((name, b"tampered", prov), "NOT_CHECKED", "sha256_mismatch")
        rec = make()
        rec[2]["files"]["extra.py"] = rec[2]["solve_py_sha256"]
        self.check(rec, "NOT_CHECKED", "files_mismatch")
        rec = make()
        rec[2]["selected_from"] = "runs/algorithms/other"
        self.check(rec, "NOT_CHECKED", "selected_from_mismatch")

    def test_wrong_summary(self):
        rec = make()
        rec[2]["eval_summary"] = rec[2]["eval_summary"].replace("2.0000", "2.5000")
        self.check(rec, "FAIL", "summary_mismatch")

    def test_nonfinite_and_duplicate_keys(self):
        for text in ('{"x": NaN}', '{"x": -Infinity}', '{"a": 1, "a": 2}'):
            with self.assertRaises(card.Bad):
                card.parse(text)
        for bad in (float("inf"), float("nan"), True, "2"):
            rec = make()
            rec[2]["eval"][0]["score"] = bad
            self.check(rec, "FAIL", "bad_score")

    def test_unevaluated(self):
        for value in ("absent", None, []):
            rec = make()
            if value == "absent":
                del rec[2]["eval"]
            else:
                rec[2]["eval"] = value
            self.check(rec, "UNEVALUATED", "unevaluated")

    def test_row_shape(self):
        rec = make()
        rec[2]["eval"][1] = dict(rec[2]["eval"][0])
        self.check(rec, "FAIL", "duplicate_instance")
        rec = make()
        del rec[2]["eval"][-1]
        self.check(rec, "FAIL", "eval_row_count")
        rec = make()
        rec[2]["iteration"] = 4
        self.check(rec, "FAIL", "unexpected_instance")
        rec = make()
        del rec[2]["eval"][-1]["score"]
        self.check(rec, "FAIL", "generated_not_null")

    def test_controls(self):
        results = card.controls(make("alpha"), make("beta"), CFG)
        self.assertEqual([r["verdict"] for r in results], ["PASS"] * 4)


if __name__ == "__main__":
    unittest.main()
