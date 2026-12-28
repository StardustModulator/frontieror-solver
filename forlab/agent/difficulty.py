"""Development-only calibration, frozen raw comparators and matched escalation."""

from __future__ import annotations

import ast
import json
import math
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

from forlab import generators
from forlab.agent import reference, synthesis
from forlab.generators import perishable
from forlab.problems import Instance
from forlab.sandbox import run_checker
from forlab.scoring import normalize_direction

INITIAL_LEVELS = 3


def _certify(problem, checker, tiny, data, source, schema):
    """Check structure and a feasible witness before admitting a large practice case."""
    synthesis._validate(data, schema)
    synthesis._validate_relations(json.loads(tiny.path.read_text()), data)
    if perishable.supports(data):
        solution = perishable.witness(data)
    elif source:
        solution = synthesis._trial(source, data, "module.witness(data)", 10)
    elif problem.checker.is_file():
        synthesis._probe_published_checker(problem, tiny, {"large": data}, 10)
        return
    else:
        raise ValueError("No witness for this practice case")
    with tempfile.TemporaryDirectory(prefix="practice-certify-") as tmp:
        instance, answer = Path(tmp) / "sample.json", Path(tmp) / "answer.json"
        instance.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
        answer.write_text(json.dumps(solution, allow_nan=False))
        verdict = run_checker(checker, instance, answer, timeout=10)
        if not verdict.feasible or verdict.objective is None or not math.isfinite(verdict.objective):
            raise ValueError("Unverified witness")


def expand_large(problem, checker, work, reserved, source, witness, events, large_examples, *, stress=True):
    """Three native draws and one large draw per stress family. At most two attempts per slot."""
    tiny = synthesis._tiny(problem)
    example = json.loads(tiny.path.read_text())
    schema = synthesis._schema(json.loads(problem.text("instance_schema.json") or "{}"), example)
    floor = min((synthesis._growth(example, json.loads(i.path.read_text()), schema)
                 for i in large_examples), default=5)
    folder = work / "practice"
    folder.mkdir(exist_ok=True)
    roles = [None] * 3
    if stress:
        roles.extend(synthesis.OOD_BUCKETS)
    for index, role in enumerate(roles):
        family = f"stress/{role}" if role else "native"
        for attempt in range(2):
            seed = 83_700_000 + index * 10 + attempt
            try:
                if problem.slug in generators.KINDS:
                    base = generators.make(problem.slug, seed, "large")
                elif source:
                    base = synthesis._call_generate(source, seed, "large", 10)
                elif perishable.supports(example):
                    base = perishable.generate(seed, 2)
                else:
                    raise ValueError("Missing large generator")
                data = base
                # Use a fresh large draw for every intervention. At fixed tree
                # depth, doubling the item axis avoids exponential scenario growth.
                if role == "scale_up":
                    if perishable.supports(base) and 2 * len(base["items"]) * len(base["demand"]) > 50_000:
                        raise ValueError("Would exceed the practice tree budget")
                    data = synthesis._deterministic_ood_variant(base, schema, role, seed, scale_factor=2)
                    # Compare with this exact draw, not just the much smaller public example.
                    if not 1 < synthesis._growth(base, data, schema) <= 2:
                        raise ValueError("No bounded structural growth over the native draw")
                elif role:
                    if role == "tight_cliff" and perishable.supports(base):
                        data, _ = perishable.storage_pair(base)
                    else:
                        data = synthesis._deterministic_ood_variant(base, schema, role, seed)
                    if synthesis._digest(data) == synthesis._digest(base):
                        raise ValueError("Ineffective intervention")
                digest = synthesis._digest(data)
                if digest in reserved or digest == synthesis._digest(example):
                    raise ValueError("Duplicate development input")
                if synthesis._growth(example, data, schema) < max(1.01, floor):
                    raise ValueError("Smaller than the original large scale")
                _certify(problem, checker, tiny, data, witness, schema)
            except synthesis._SYNTHESIS_ERRORS as exc:
                events.append({"rejected_large": family, "error_type": type(exc).__name__})
                continue
            path = folder / f"practice_large_{index}.json"
            with path.open("x") as stream:
                json.dump(data, stream, sort_keys=True, allow_nan=False)
            reserved.add(digest)
            yield Instance(path.stem, path), family
            break
        else:
            events.append({"unavailable_large": family})


def _complete_objectives(rows, cohort):
    """Only a candidate that passes the public gate and every practice case can establish spread."""
    if any(r.status != "feasible" for r in rows):
        return None
    practice = [r for r in rows if not r.public]
    values = {r.instance: r.objective for r in practice if r.objective is not None and math.isfinite(r.objective)}
    if not cohort or sorted(values) != cohort or len(practice) != len(cohort):
        return None
    return values


def objective_spread(archive, *, cases=None, challenges=()) -> dict:
    """Count complete, paired feasible vectors. Time, scores and missing rows cannot create spread."""
    cohort = sorted(cases) if cases is not None else None
    vectors = []
    for rows in archive:
        if cohort is None:
            cohort = sorted(r.instance for r in rows if not r.public)
        if values := _complete_objectives(rows, cohort):
            vectors.append(tuple(values[name] for name in cohort))
    distinct = len(set(vectors))
    report = {"feasible_vectors": len(vectors), "distinct_vectors": distinct,
              "separating_rows": sum(len(set(column)) > 1 for column in zip(*vectors, strict=True)),
              "saturated": len(vectors) >= 2 and distinct == 1}
    if challenges and cohort:
        indices = [cohort.index(name) for name in challenges]
        hard = [tuple(v[i] for i in indices) for v in vectors]
        report["challenge_vectors"] = len(set(hard))
        report["challenge_saturated"] = len(vectors) >= 2 and report["challenge_vectors"] == 1
        # For either objective direction, a pair with a strict win each way
        # is a candidate for complementary methods. Timing noise can also do this.
        report["crossing_pairs"] = sum(
            any(x < y for x, y in zip(a, b, strict=True)) and any(x > y for x, y in zip(a, b, strict=True))
            for a, b in combinations(hard, 2))
        report["challenge_ranges"] = {
            name: [min(col), max(col)] for name, col in zip(challenges, zip(*hard, strict=True), strict=True)
        } if hard else {}
    return report


def calibration_plan(problem, checker, work, reserved, source, events, *, large_examples=()):
    """Keep the first three controls and include independent demand processes when supported."""
    example = json.loads(synthesis._tiny(problem).path.read_text())
    shifts = perishable.SHIFT_REGIMES if perishable.supports(example) else ()
    offers = proposals(problem, checker, work, reserved, source, events,
                       large_examples=large_examples, example=example)
    return INITIAL_LEVELS + len(shifts), offers


def _capacity_field(nodes, example):
    """Inspect the optional control without importing the synthesized module."""
    for node in nodes:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "DEVELOPMENT_CAPACITY_FIELD"
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            key = node.value.value
            if type(example.get(key)) in (int, float):
                return key
    return None


def _matched_capacity(loose, tight, key):
    """Verify the intervention, independently of any declared regime or seed."""
    a, b = loose.get(key), tight.get(key)
    return (type(a) in (int, float) and type(b) in (int, float) and 0 <= b < a
            and synthesis._digest({**tight, key: a}) == synthesis._digest(loose))


def proposals(problem, checker: Path, work: Path, reserved: set, source: str | None, events: list,
              *, large_examples=(), example=None):
    """Generate in a separate practice namespace. A disjoint split never changes these recipes."""
    if example is None:
        example = json.loads(synthesis._tiny(problem).path.read_text())
    tree = perishable.supports(example)
    nodes = ast.parse(source).body if source and not tree else ()
    if not tree and not any(isinstance(n, ast.FunctionDef) and n.name == "generate_difficult" for n in nodes):
        events.append({"unavailable": "no structural escalation hook"})
        return
    capacity = _capacity_field(nodes, example)
    loose = None
    schema = synthesis._schema(json.loads(problem.text("instance_schema.json") or "{}"), example)
    floor = 5
    if not tree:
        for case in large_examples:
            growth = synthesis._growth(example, json.loads(case.path.read_text()), schema)
            floor = max(floor, growth)
    folder = work / "practice"
    folder.mkdir(exist_ok=True)
    levels = len(perishable.LEVELS) if tree else 5
    recipes = [(f"practice_challenge_{i + 1}", 74_193_000 + i, i) for i in range(levels)]
    if tree:
        recipes[INITIAL_LEVELS:INITIAL_LEVELS] = [
            (f"practice_shift_{i + 1}", 74_194_000 + i, regime)
            for i, regime in enumerate(perishable.SHIFT_REGIMES)]
    for name, seed, level in recipes:
        try:
            if tree and isinstance(level, str):
                data = perishable.generate_shift(seed, level)
            elif tree:
                data = perishable.generate(seed, level)
            else:
                if capacity and level == 1:
                    seed = recipes[0][1]
                data = synthesis._trial(source, {"seed": seed, "level": level},
                                        "module.generate_difficult(data['seed'], data['level'])", 10)
            synthesis._validate(data, schema)
            synthesis._validate_relations(example, data)
            if not tree and synthesis._growth(example, data, schema) < floor:
                raise ValueError("Challenge below the established large scale")
            digest = synthesis._digest(data)
            if digest in reserved or digest == synthesis._digest(example):
                raise ValueError("Duplicate challenge")
            witness = perishable.witness(data) if tree else synthesis._trial(source, data, "module.witness(data)", 10)
            payload = json.dumps(data, sort_keys=True, allow_nan=False)
            with tempfile.TemporaryDirectory(prefix="practice-certify-") as tmp:
                instance, answer = Path(tmp) / "sample.json", Path(tmp) / "answer.json"
                instance.write_text(payload)
                answer.write_text(json.dumps(witness, allow_nan=False))
                verdict = run_checker(checker, instance, answer, timeout=10)
                if not verdict.feasible or verdict.objective is None or not math.isfinite(verdict.objective):
                    raise ValueError("Unverified witness")
        except synthesis._SYNTHESIS_ERRORS as exc:
            events.append({"rejected_level": level, "error_type": type(exc).__name__})
            continue
        reserved.add(digest)
        path = folder / f"{name}.json"
        with path.open("x") as stream:
            stream.write(payload)
        if capacity and level == 0:
            loose = data
        elif capacity and level == 1 and loose is not None:
            # Keep unrelated but valid cases as ordinary practice, without claiming a control.
            events.append({"capacity_pair": [recipes[0][0], name],
                           "matched": _matched_capacity(loose, data, capacity)})
        yield Instance(name, path)


@dataclass
class Panel:
    """Own practice-only evidence. Official metrics and the frozen final evaluation remain separate."""

    checker: Path
    direction: str
    output: Path
    offers: Iterator[Instance]
    measure: Callable | None
    events: list = field(default_factory=list)
    anchors: dict = field(default_factory=dict)
    identities: dict = field(default_factory=dict)
    challenges: list = field(default_factory=list)
    exhausted: bool = False
    first_feasible: str | None = None
    families: dict[str, str] = field(default_factory=dict)
    incumbent_digest: str | None = None
    incumbent_helpers: dict[str, str] = field(default_factory=dict)

    def _identity(self, case):
        return reference.content_sha256(case, self.checker), reference.checker_helpers_sha256(self.checker)

    def verify(self, cases):
        for case in cases:
            if self.identities[case.name] != self._identity(case):
                raise ValueError("Development bytes or checker changed after calibration")

    def bind(self, cases):
        for case in cases:
            if case.public or case.name in self.identities:
                raise ValueError("Expected unique nonpublic practice cases")
            self.identities[case.name] = self._identity(case)
            self.families.setdefault(case.name, "standard")
        if not self.measure or not cases:
            return
        rows = self.measure(cases)
        self.verify(cases)
        if sorted(r.instance for r in rows) != sorted(c.name for c in cases):
            raise ValueError("Unmatched incumbent observations")
        for row in rows:
            if row.status == "feasible" and row.objective is not None and math.isfinite(row.objective):
                digest, helpers = self.identities[row.instance]
                self.anchors[row.instance] = reference.ReferenceEntry(
                    row.instance, row.objective, source="incumbent", runtime_s=row.runtime_s,
                    content_sha256=digest, checker_helpers_sha256=helpers)
            self.events.append({"case": row.instance, "status": row.status, "share": row.time_share})

    def add(self, cases):
        case = next(self.offers, None)
        if case is None:
            self.exhausted = True
            return False
        self.families.setdefault(case.name, "shift" if case.name.startswith("practice_shift_") else "structural")
        self.bind([case])
        self.challenges.append(case.name)
        cases.append(case)
        return True

    def anchor_first(self, key, rows):
        """On a new problem freeze a single feasible baseline before comparing subsequent islands."""
        if self.measure or (self.first_feasible and key != self.first_feasible):
            return
        if not _complete_objectives(rows, sorted(self.identities)):
            return
        self.first_feasible = key
        for row in rows:
            if row.public:
                continue
            digest, helpers = self.identities[row.instance]
            self.anchors.setdefault(row.instance, reference.ReferenceEntry(
                row.instance, row.objective, source="first_feasible", runtime_s=row.runtime_s,
                content_sha256=digest, checker_helpers_sha256=helpers))
        self.save()

    def prepare(self, cases, *, initial=INITIAL_LEVELS):
        self.bind(cases)
        # Keep representative originals and leave harder levels for a flat archive.
        for _ in range(initial):
            if not self.add(cases):
                break
        shares = [e["share"] for e in self.events if e.get("case") in self.challenges]
        if shares and max(shares) < 0.20:
            self.add(cases)
        self.save()

    def save(self):
        report = {"events": self.events, "challenges": self.challenges, "exhausted": self.exhausted,
                  "first_feasible": self.first_feasible, "families": self.families,
                  "references": {k: asdict(v) for k, v in self.anchors.items()}}
        self.output.write_text(json.dumps(report, indent=2, allow_nan=False))

    def escalate(self, cases, candidates, evaluate):
        """A flat archive needs another measured column for every snapshot before ranking."""
        def inspect():
            report = objective_spread((c.dev for c in candidates.values()),
                                      cases=self.identities, challenges=self.challenges)
            self.events.append({"archive_size": len(candidates), **report})
            return report

        report = inspect()
        while (report["saturated"] or report.get("challenge_saturated")) and self.add(cases):
            for key, candidate in candidates.items():
                fresh, = evaluate(candidate.snapshot, cases[-1:])
                if fresh.instance != cases[-1].name or fresh.public:
                    raise ValueError("Unmatched challenge replay")
                candidate.dev.append(fresh)
                if key == self.first_feasible:
                    self.anchor_first(key, candidate.dev)
            report = inspect()
        self.save()
        return report

    def comparison(self, rows):
        """Symmetric signed improvement on matching feasible rows. Keep failures out of speed comparisons."""
        sign = 1 if normalize_direction(self.direction) == "min" else -1
        gains = {}
        for row in rows:
            target = self.anchors.get(row.instance)
            if (target and not row.public and row.status == "feasible" and row.objective is not None
                    and math.isfinite(row.objective)):
                scale = max(abs(target.objective), abs(row.objective)) or 1
                gains[row.instance] = sign * (target.objective / scale - row.objective / scale)
        return {"lift": gains, "matched": len(gains), "targets": len(self.anchors),
                "wins": sum(v > 0 for v in gains.values()), "ties": sum(v == 0 for v in gains.values()),
                "losses": sum(v < 0 for v in gains.values())}

    def family_means(self, values):
        groups = {}
        for name in self.identities:
            groups.setdefault(self.families[name], []).append(values[name])
        return {group: math.fsum(items) / len(items) for group, items in groups.items()}

    def selection(self, rows, utilities):
        """Rank complete vectors before failures and guard even a single matched regression.

        Within each tier use the mean of family means on the fixed raw-objective
        scale. A worse loss further reduces utility within the regression tier.
        Unmatched incumbent failures never create a win.
        """
        means = self.family_means(utilities)
        balanced = math.fsum(means.values()) / len(means)
        gains = self.comparison(rows)["lift"]
        worst = max(0.0, -min(gains.values(), default=0.0))
        complete = bool(_complete_objectives(rows, sorted(self.identities)))
        tier = (1 if worst > 0 else 2) if complete else 0
        return {"family_means": means, "worst_loss": worst, "tier": tier,
                "utility": (tier + balanced / (1 + worst)) / 3}

    def complement(self, candidates, seed_digest):
        """Choose the greatest family-balanced gain if the better plan can be retained on each row."""
        def sources(candidate):
            return candidate.entry["solve_py_sha256"], candidate.entry.get("helper_sha256", {})

        if not self.anchors or self.anchors.keys() != self.identities.keys():
            return None
        if self.measure:
            if not seed_digest or self.incumbent_digest != seed_digest:
                return None
            base, identity = "seed", (seed_digest, self.incumbent_helpers)
        else:
            base = self.first_feasible
            if base not in candidates:
                return None
            identity = sources(candidates[base])
        best = None
        for key, candidate in candidates.items():
            if sources(candidate) == identity:
                continue
            if not _complete_objectives(candidate.dev, sorted(self.identities)):
                continue
            gains = self.comparison(candidate.dev)["lift"]
            if not any(v > 0 for v in gains.values()):
                continue
            means = self.family_means({k: max(0.0, v) for k, v in gains.items()})
            opportunity = math.fsum(means.values()) / len(means)
            rank = (opportunity, candidate.entry["key"])
            if best is None or rank > best[0]:
                best = rank, key
        if best:
            return base, best[1], best[0][0]
        return None

    def feedback(self, rows=(), bounds=None, *, archive=()):
        """Only structured numeric evidence enters a prompt. A primal target is never a certificate."""
        measured = {r.instance: r for r in rows if not r.public}
        gains = self.comparison(rows)["lift"]
        sign = 1 if normalize_direction(self.direction) == "min" else -1
        cohort = sorted(self.identities)
        completed = [v for batch in archive if (v := _complete_objectives(batch, cohort))]
        if not self.anchors and not completed:
            return ""
        lines = ["Practice objectives on identical bytes. Positive lift improves the frozen target. "
                 "A feasible target gives no proof of optimality."]
        lines.append("Each development family has equal weight. Complete all rows and protect every "
                     "original case. A regression on any matched row lowers the selection tier.")
        for event in self.events:
            if event.get("capacity_pair") and event.get("matched"):
                loose, tight = event["capacity_pair"]
                lines.append(f"{loose} and {tight} differ only in a declared capacity (loose then tight). "
                             "Check that loosening it preserves feasibility and costs before interpreting "
                             "a worse loose objective as a search problem.")
        if completed:
            lines.append("Row bests may come from different feasible solvers. Diagnose where methods "
                         "trade wins before combining them. They do not establish a global bound.")
        for name in cohort:
            target = self.anchors.get(name)
            best = min((v[name] for v in completed), key=lambda value: sign * value, default=None)
            if target is None:
                # An incumbent timeout removes the baseline, not the evidence from complete peers.
                if best is not None:
                    lines.append(f"{name} no_frozen_target archive_best={best} family={self.families[name]}")
                continue
            row = measured.get(name)
            line = f"{name} {target.source}={target.objective} wall={target.runtime_s:.3g}s"
            if name in gains:
                line += f" candidate={row.objective} lift={gains[name]:+.4%}"
            if best is not None:
                line += f" archive_best={best}"
            ref = (bounds or {}).get(name)
            if (ref and ref.dual_bound is not None and ref.content_sha256 == target.content_sha256
                    and ref.checker_helpers_sha256 == target.checker_helpers_sha256
                    and sign * (target.objective - ref.dual_bound) >= 0):
                primal = row.objective if row and row.status == "feasible" else target.objective
                if primal is not None and sign * (primal - ref.dual_bound) >= 0:
                    gap = reference.compute_dual_gap(primal, ref.dual_bound, self.direction)
                    if gap is not None:
                        line += f" bound={ref.dual_bound} gap={gap:.3%}"
            lines.append(f"{line} family={self.families[name]}")
        return "\n".join(lines)
