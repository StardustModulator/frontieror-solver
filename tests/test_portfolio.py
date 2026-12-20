"""Standard library only: python3 -m unittest discover -s tests -p test_portfolio.py"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from forlab.portfolio import holdout, main, select


def row(instance, score=1.0, runtime=1, public=False, reference=10, status="feasible", problem="p"):
    return {
        "problem": problem,
        "instance": instance,
        "public": public,
        "status": status,
        "score": score,
        "runtime_s": runtime,
        "reference": reference,
    }


def rows(*scores, runtime=1, public_runtime=1, problem="p"):
    return [
        row("tiny", runtime=public_runtime, public=True, problem=problem),
        *(row(f"i{n}", s, runtime, problem=problem) for n, s in enumerate(scores)),
    ]


def report(*results, limit=60, jobs=1):
    return {"meta": {"time_limit_s": limit, "jobs": jobs}, "results": list(results)}


class Portfolio(unittest.TestCase):
    def check(self, first, second, choice, decided_by):
        p = select(report(*first), report(*second), 1.1)["problems"]["p"]
        self.assertEqual((p["choice"], p["decided_by"]), (choice, decided_by))
        return p

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return main([str(a) for a in argv]), out.getvalue(), err.getvalue()

    def test_switches_per_problem_and_weights_problems_equally(self):
        first = report(*rows(1.0, 1.0, 1.0), *rows(0.5, problem="q"))
        second = report(*rows(1.5, problem="q"), *rows(0.25, 0.25, 0.25)[::-1])  # other problem and row order
        r = select(first, second, 1.1)
        self.assertEqual({s: p["choice"] for s, p in r["problems"].items()}, {"p": "first", "q": "second"})
        self.assertEqual(
            r["aggregate"],
            {side: {"nominal": x, "projected": x} for side, x in (("first", 0.75), ("second", 0.875), ("mixed", 1.25))},
        )

    def test_never_mixes_instances_of_one_problem(self):
        r = select(report(*rows(2.0, 0.0)), report(*rows(0.5, 1.0)), 1.1)
        self.assertEqual(r["aggregate"]["mixed"], {"nominal": 1.0, "projected": 1.0})  # not (2 + 1) / 2

    def test_private_timeout_costs_only_that_instance(self):
        p = self.check([*rows(1.5), row("slow", 1.5, 55)], [*rows(1.0), row("slow")], "second", "projected")
        self.assertEqual(p["first"], {"nominal": 1.5, "projected": 0.75})

    def test_public_failure_zeroes_the_problem(self):
        p = self.check(rows(2.0, public_runtime=55), rows(0.5), "second", "projected")
        self.assertEqual(p["first"], {"nominal": 2.0, "projected": 0.0})
        p = self.check([row("tiny", 0, public=True, status="crash"), row("i0", 2.0)], rows(0.5), "second", "projected")
        self.assertEqual(p["first"], {"nominal": 0.0, "projected": 0.0})

    def test_ties_go_to_nominal_then_to_the_first_input(self):
        low, high = rows(1.0, runtime=55), rows(1.2, runtime=55)  # both project to 0
        self.check(low, high, "second", "nominal")
        self.check(high, low, "first", "nominal")
        uneven = rows(0.1, 0.2, 0.3)  # plain float addition depends on the order of these
        self.check(uneven, uneven[::-1], "first", "input order")
        self.check(uneven[::-1], uneven, "first", "input order")

    def test_rejects_reports_that_do_not_pair(self):
        good = rows(1.0)
        for other, message in (
            (report(*good, limit=30), "time limit"),
            (report(*rows(1.0, 1.0)), "only in one report: p/i1"),
            (report(*good, *rows(1.0, problem="q")), "only in one report: q/i0, q/tiny"),
            (report(good[0], row("i0", reference=11)), "p/i0: references differ"),
            (report(*good, row("i0")), "duplicate"),
        ):
            for pair in ((report(*good), other), (other, report(*good))):
                with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                    select(*pair, 1.1)
        with self.assertRaisesRegex(ValueError, "p/x: public flags differ"):
            select(*(report(*good, row("x", public=p)) for p in (True, False)), 1.1)
        for bad in (None, float("nan"), float("inf"), "10", True, 10**400):  # rejected even when both agree
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "p/i0: reference must be"):
                select(*[report(good[0], row("i0", reference=bad))] * 2, 1.1)

    def test_cli_on_the_committed_reports(self):
        results = Path(__file__).parents[1] / "results"
        code, out, err = self.cli(results / "baselines.json", results / "agent.json", "--factor", "1.1")
        r = json.loads(out)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(r["label"], "proxy, in-sample.*not measured")
        self.assertIn("3 vs 1", r["warnings"][0])
        self.assertEqual(select(report(*rows(1.0)), report(*rows(1.0)), 1.1)["warnings"], [])  # same job count
        self.assertEqual(f"{r['aggregate']['second']['projected']:.4f}", "0.4668")  # as in test_stress.py
        self.assertEqual(r["problems"]["hoffman1993"]["choice"], "second")

    def test_holdout_hides_the_withheld_case_from_the_choice(self):
        # only i0 makes the first report win; runtime 55 projects private runs to 0, leaving the nominal tie break
        for runtime, decided_by, scores, totals in (
            (1, "projected", [0.0, 0.5], {"holdout": 0.25, "full_data": 1.25, "first": 1.25, "second": 0.5}),
            (55, "nominal", [0.0, 0.0], dict.fromkeys(("holdout", "full_data", "first", "second"), 0.0)),
        ):
            with self.subTest(decided_by):
                r = holdout(report(*rows(2.0, 0.5, runtime=runtime)), report(*rows(0.0, 1.0, runtime=runtime)), 1.1)
                p = r["problems"]["p"]
                self.assertEqual([f["id"] for f in p["folds"]], ["p/i0", "p/i1"])  # never the public case
                self.assertEqual([f["choice"] for f in p["folds"]], ["second", "first"])
                self.assertEqual([f["decided_by"] for f in p["folds"]], [decided_by] * 2)
                self.assertEqual([f["held_out_score"] for f in p["folds"]], scores)
                self.assertEqual([f["flipped"] for f in p["folds"]], [True, False])
                self.assertEqual((p["full_data_choice"], p["flips"], r["flips"]), ("first", 1, 1))
                self.assertEqual((p["scores"], r["aggregate"]), (totals, totals))

    def test_holdout_choice_ignores_any_change_to_the_withheld_case(self):
        other = report(*rows(1.0, 1.0))
        for score, runtime in ((0.0, 1), (2.0, 1), (2.0, 55)):
            first = report(row("tiny", public=True), row("i0", score, runtime), row("i1", 0.5))
            fold = holdout(first, other, 1.1)["problems"]["p"]["folds"][0]
            self.assertEqual((fold["id"], fold["choice"], fold["held_out_score"]), ("p/i0", "second", 1.0))

    def test_holdout_weights_problems_equally_whatever_the_input_order(self):
        first = [*rows(0.1, 0.2, 0.3), *rows(1.0, 1.0, problem="q")]
        second = [*rows(0.3, 0.1, 0.2), *rows(0.5, 0.5, problem="q")]
        r = holdout(report(*first), report(*second), 1.1)
        self.assertEqual(r["aggregate"]["holdout"], (r["problems"]["p"]["scores"]["holdout"] + 1.0) / 2)
        shuffled = holdout(report(*first[::-1]), report(*second[3:], *second[:3]), 1.1)
        self.assertEqual(json.dumps(r), json.dumps(shuffled))

    def test_holdout_keeps_the_public_gate_in_every_fold(self):
        gated, ok = rows(2.0, 2.0, public_runtime=55), rows(0.5, 0.5)
        p = holdout(report(*gated), report(*ok), 1.1)["problems"]["p"]
        self.assertEqual([(f["choice"], f["held_out_score"]) for f in p["folds"]], [("second", 0.5)] * 2)
        self.assertEqual(p["scores"], {"holdout": 0.5, "full_data": 0.5, "first": 0.0, "second": 0.5})

    def test_holdout_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "q: holdout needs at least two private instances"):
            holdout(*[report(*rows(1.0, 1.0), *rows(1.0, problem="q"))] * 2, 1.1)
        with self.assertRaisesRegex(ValueError, "only in one report: p/i2"):
            holdout(report(*rows(1.0, 1.0)), report(*rows(1.0, 1.0, 1.0)), 1.1)

    def test_holdout_cli_on_the_committed_reports(self):
        paths = [Path(__file__).parents[1] / "results" / n for n in ("baselines.json", "agent.json")]
        code, out, err = self.cli(*paths, "--factor", "1.1", "--holdout")
        self.assertEqual((code, err), (0, ""))
        r, full = json.loads(out), json.loads(self.cli(*paths, "--factor", "1.1")[1])
        self.assertEqual([len(p["folds"]) for p in r["problems"].values()], [5] * 6)
        self.assertEqual(
            {s: p["full_data_choice"] for s, p in r["problems"].items()},
            {s: p["choice"] for s, p in full["problems"].items()},
        )
        for ours, theirs in (("full_data", "mixed"), ("first", "first"), ("second", "second")):
            self.assertAlmostEqual(r["aggregate"][ours], full["aggregate"][theirs]["projected"])
        self.assertEqual(
            {k: f"{v:.4f}" for k, v in r["aggregate"].items()},
            {"holdout": "0.4668", "full_data": "0.4668", "first": "0.3668", "second": "0.4668"},
        )
        self.assertEqual(
            [f["id"] for p in r["problems"].values() for f in p["folds"] if f["flipped"]],
            ["barnhart2000/large_instance_1", "nagy2015/large_instance_4"],
        )
        self.assertIn("3 vs 1", r["warnings"][0])
        self.assertRegex(r["caveat"], "proxy.*not fresh benchmark")

    def test_cli_bad_input_exits_2_with_one_stderr_line(self):
        with tempfile.TemporaryDirectory() as d:
            good, other, broken = (Path(d, n) for n in ("good", "other", "broken"))
            good.write_text(json.dumps(report(*rows(1.0))))
            other.write_text(json.dumps(report(*rows(1.0, problem="q"))))
            broken.write_text("{")
            for argv in ((good, other), (good, broken), (good, Path(d, "gone")), (good, good, "--factor", "0.5")):
                code, out, err = self.cli(*argv)
                self.assertEqual((code, out, err.count("\n")), (2, "", 1))
                self.assertTrue(err.startswith("portfolio failed: "))
