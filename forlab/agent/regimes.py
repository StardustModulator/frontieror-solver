"""Development-only marginal coverage of generator controls, bounded by the widest axis."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from forlab import generators
from forlab.agent import synthesis
from forlab.problems import Instance


@dataclass(frozen=True)
class _Variant:
    size: str
    controls: dict
    data: dict
    digest: bytes


def declared_regimes(source: str) -> tuple[str, ...]:
    """Read a bounded literal declaration without importing generated Python."""
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", "") == "DEVELOPMENT_REGIMES"
                and isinstance(node.value, (ast.Tuple, ast.List))):
            labels = [getattr(child, "value", None) for child in node.value.elts]
            if len(labels) <= 8 and all(isinstance(x, str) and re.fullmatch("[a-z][a-z0-9_]{0,39}", x)
                                        for x in labels):
                unique = tuple(dict.fromkeys(labels))
                return unique if len(unique) >= 2 else ()
    return ()


def expand(seed, axes, existing, produce, describe, reserved, *, attempts=2):
    """Cover each declared value at large scale. Count observations, never requested labels."""
    seen = {key: set() for key in axes}
    sizes = set()
    chosen = []
    tested = set()
    generated = set()
    rejected = 0

    def observe(size, data, requested=None):
        features = describe(data) if size == "large" else {}
        if not isinstance(features, dict):
            raise ValueError("Invalid development classification")
        observed = {}
        for key, levels in axes.items():
            if key not in features:
                continue
            value = features[key]
            # A malformed secondary axis must never give credit to a primary one.
            if not any(type(value) is type(level) and value == level for level in levels):
                raise ValueError("Unknown development level")
            observed[key] = value
        if requested and any(observed.get(k) != v for k, v in requested.items()):
            raise ValueError("Generator did not realize requested controls")
        for key, value in observed.items():
            seen[key].add(value)
        sizes.add(size)

    def missing():
        return {key: [v for v in levels if v not in seen[key]] for key, levels in axes.items()}

    def controls(index, trial):
        # Preassign one slot per gap on the widest axis, even if a level is
        # unreachable. Rotate the other axes on retry to escape forbidden pairs.
        request = {}
        for key, levels in axes.items():
            if key == anchor and initial[key]:
                request[key] = initial[key][index]
                continue
            start = index % len(levels)
            ordered = list(levels[start:]) + list(levels[:start])
            choices = sorted(ordered, key=lambda value: value in seen[key])
            request[key] = choices[trial % len(choices)]
        return request

    def propose(size, request, ordinal, trial):
        nonlocal rejected
        # Dedicated namespace well outside the base split. No private seed is an input.
        material = f"practice-v1/{seed}/{size}/{ordinal}/{trial}".encode()
        derived = 100_000_000 + int.from_bytes(hashlib.sha256(material).digest()[:4], "big") % 900_000_000
        if size == "large":
            tested.add(tuple(request.items()))
        try:
            data = produce(derived, size, request.copy())
            digest = synthesis._digest(data)
            if digest in reserved or digest in generated or not isinstance(data, dict):
                raise ValueError("Duplicate or invalid development variant")
            observe(size, data, request)
        except synthesis._SYNTHESIS_ERRORS:
            rejected += 1
            return None
        generated.add(digest)
        return _Variant(size, request, data, digest)

    for size, data in existing:
        try:
            reserved.add(synthesis._digest(data))
            observe(size, data)
        except synthesis._SYNTHESIS_ERRORS:
            # A missing or broken classifier must not imply regime coverage.
            sizes.add(size)
            rejected += 1
    initial = missing()
    anchor = max(initial, key=lambda key: len(initial[key]), default=None)
    width = len(initial[anchor]) if anchor is not None else 0
    need_medium = int("medium" not in sizes)
    large_slots = max(width, int("large" not in sizes))
    requests = ["medium"] * need_medium + ["large"] * large_slots
    spare = 0
    for ordinal, size in enumerate(requests):
        for trial in range(attempts):
            request = controls(ordinal - need_medium, trial) if size == "large" else {}
            proposal = propose(size, request, ordinal, trial)
            if proposal:
                chosen.append(proposal)
                if size == "large":
                    spare += attempts - trial - 1
                break

    # Retry one missing control against a known feasible combination. A full suite
    # may swap a case only when another case retains its displaced level.
    for key, gaps in missing().items():
        for value in gaps:
            full = sum(case.size == "large" for case in chosen) == large_slots
            for index, case in enumerate(chosen):
                if not spare:
                    break
                if case.size != "large":
                    continue
                base = case.controls
                alternative = {**base, key: value}
                if tuple(alternative.items()) in tested:
                    continue
                copies = sum(other.controls.get(key) == base[key] for other in chosen)
                if full and base[key] in initial[key] and copies == 1:
                    continue
                spare -= 1
                proposal = propose("large", alternative, len(requests), spare)
                if proposal:
                    if full:
                        chosen[index] = proposal
                    else:
                        chosen.append(proposal)
                    break

    reserved.update(case.digest for case in chosen)
    additions = [(case.size, case.data) for case in chosen]
    gaps = missing()
    report = {"axes": axes, "missing_large": {k: v for k, v in gaps.items() if v},
              "missing_sizes": sorted({"medium", "large"} - sizes), "added": len(additions),
              "rejected": rejected, "declared": bool(axes)}
    return additions, report


def augment(problem, practice, workdir: Path, generated, reserved, source, witness):
    """Only preselected development seeds and validated public generator controls enter planning."""
    if not practice or not any(case.size == "large" for case in practice):
        return {"skipped": "no large development plan"}
    sizes = {case.name: case.size for case in practice}
    existing = [(sizes[i.name], json.loads(i.path.read_text())) for i in generated if i.name in sizes]
    if problem.slug in generators.KINDS:
        module = generators.module(problem.slug)
        axes = getattr(module, "DEV_AXES", {})
        describe = getattr(module, "dev_features", lambda data: data)

        def produce(seed, size, controls):
            return module.generate(seed, size, development=controls) if controls else module.generate(seed, size)
    elif source:
        labels = declared_regimes(source)
        if not labels:
            return {"declared": False, "skipped": "generator declares no structural controls"}
        axes = {"regime": labels}
        tiny = synthesis._tiny(problem)
        example = json.loads(tiny.path.read_text())
        schema = synthesis._schema(json.loads(problem.text("instance_schema.json") or "{}"), example)
        medium = max((synthesis._growth(example, data, schema) for size, data in existing if size == "medium"),
                     default=0)
        # Preserve the scale actually reached by the validated development generator.
        # A smaller variant may cross the medium threshold while omitting the expensive regime.
        large_floor = min((synthesis._growth(example, data, schema) for size, data in existing if size == "large"),
                          default=5)

        def produce(seed, size, controls):
            nonlocal medium
            data = synthesis._call_generate(source, seed, size, 10, regime=controls.get("regime", "scale_up"))
            synthesis._validate(data, schema)
            synthesis._validate_relations(example, data)
            growth = synthesis._growth(example, data, schema)
            if not 5 <= growth <= 50 or (size == "large" and (growth <= medium or growth < large_floor)):
                raise ValueError("Invalid structural growth")
            synthesis._probe_published_checker(problem, tiny, {size: data}, 10, witness_source=witness)
            if size == "medium":
                medium = growth
            return data

        def describe(data):
            label = synthesis._trial(source, data, "module.classify_development(data)", 10)
            return {"regime": label}
    else:
        return {"declared": False, "skipped": "generation unavailable"}
    additions, report = expand(practice[0].seed, axes, existing, produce, describe, reserved)
    for index, (size, data) in enumerate(additions):
        if problem.slug == "nagy2015":
            synthesis.certify_nagy(problem, data)
        name = f"practice_variant_{index}_{size}"
        path = workdir / "practice" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        with path.open("x") as stream:
            json.dump(data, stream, sort_keys=True, allow_nan=False)
        generated.append(Instance(name, path))
    return report
