"""Public-packet synthesis and separation of tuning data from final comparisons.

Generated modules are standalone. Only the public example is sent to the backend.
Use the same sandbox-like harness as solver trials to test code before publishing it.
"""

from __future__ import annotations

import inspect
import json
import math
import random
import re
import tempfile
import warnings
from pathlib import Path

from forlab import generators
from forlab.agent.backends import Backend
from forlab.problems import Instance, Problem
from forlab.sandbox import SOLUTION_MAX_BYTES, run_algorithm, run_checker


def split_dev_held_out(instances: list[Instance] | list[str], held_out_fraction: float = 0.35,
                       min_held_out: int = 1, seed: int = 42) -> tuple[list, list]:
    """Partition by name, independently of input order. Reserve even a lone private case by default."""
    if not 0 <= held_out_fraction <= 1 or min_held_out < 0:
        raise ValueError("expected a fraction in [0, 1] and a nonnegative minimum")
    by_name = {}
    for inst in instances:
        name = inst if isinstance(inst, str) else inst.name
        if name in by_name:
            raise ValueError("duplicate instance names could leak between dev and held-out sets")
        by_name[name] = inst
    private = [inst for name, inst in sorted(by_name.items())
               if name != "tiny_instance" and not getattr(inst, "is_public", False)]
    random.Random(seed).shuffle(private)
    count = max(min_held_out, math.ceil(len(private) * held_out_fraction))
    return private[count:], private[:count]


def assert_no_leakage(feedback_text: str, held_out_names: list[str]) -> None:
    """Reject a held-out name anywhere in a feedback message, including filenames and logs."""
    for name in held_out_names:
        if name and name in feedback_text:
            raise ValueError(f"held-out instance in feedback: {name}")


def _tiny(problem: Problem) -> Instance:
    for inst in problem.instances:
        if inst.name == "tiny_instance":
            return inst
    for inst in problem.instances:
        if inst.public:
            return inst
    raise ValueError(f"{problem.slug}: synthesis needs a public example")


def _sample(problem: Problem) -> Path | None:
    for name in ("sample_solution.json", "tiny_solution.json", "solution/tiny_solution.json",
                 "gurobi_solution/tiny_solution.json"):
        if (path := problem.root / name).is_file():
            return path
    return None


def _schema(raw, example=None) -> dict:
    """Translate FrontierOR's annotated examples to the common structural subset of JSON Schema."""
    if isinstance(raw, list):
        return {"type": "array", "items": _schema(raw[0]) if raw else {}}
    if isinstance(raw, dict):
        if ("properties" in raw or "required" in raw or "$schema" in raw or "$ref" in raw
                or raw.get("type") in ("object", "array", "string", "integer", "number", "boolean", "null")):
            return raw
        properties = {}
        required = []
        for key, field in raw.items():
            # Unlike formal schemas, annotations can describe an inactive section
            # or conditionally present record fields (e.g. depot vs customer).
            value = example.get(key) if isinstance(example, dict) else None
            spec = _schema(field, value)
            if isinstance(example, dict) and key in example and value is None:
                spec = {**spec, "type": [spec.get("type", "object"), "null"]}
            properties[key] = spec
            if not isinstance(field, str) or not re.search(r"\b(optional|present only)\b", field, re.I):
                required.append(key)
        return {"type": "object", "properties": properties, "required": required}
    if not isinstance(raw, str):
        return _schema(type(raw).__name__)
    tag = raw.strip().lower().lstrip("<").split(",")[0].split(">")[0].strip()
    if tag.startswith(("list[", "array[")):
        spec = {"type": "array", "items": _schema(tag.partition("[")[2][:-1])}
        if length := re.search(r"\blength\s+(\w+(?:\+1)?)", raw):
            spec["length"] = length[1]
        if shape := re.search(r"\bshape\s+((?:\[[\w+]+\])+)", raw):
            axis = spec
            for name in re.findall(r"\[([\w+]+)\]", shape[1]):
                axis["length"] = name
                axis = axis.get("items", {})
        return spec
    names = {"int": "integer", "float": "number", "str": "string", "bool": "boolean",
             "list": "array", "dict": "object"}
    kind = names.get(tag, tag)
    return {"type": kind} if kind in names.values() else {}


def _validate(value, schema, path="$", context=None):
    """Structural checks shared with the dependency-free generated programs."""
    if schema is False:
        raise ValueError(f"{path}: unexpected field or value")
    if schema is True or not schema:
        return
    kind = schema.get("type")
    types = {"integer": (int,), "number": (int, float), "boolean": (bool,), "string": (str,),
             "object": (dict,), "array": (list,), "null": (type(None),)}
    kinds = kind if isinstance(kind, list) else [kind]
    if kind and not any(type(value) in types.get(k, ()) for k in kinds):
        raise ValueError(f"{path}: expected {kind}")
    if ("enum" in schema and value not in schema["enum"]) or ("const" in schema and value != schema["const"]):
        raise ValueError(f"{path}: value outside allowed choices")
    if isinstance(value, dict):
        context = {**(context or {}), **value}
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{path}: missing {key}")
        properties = schema.get("properties", {})
        for key, item in value.items():
            child = properties.get(key, schema.get("additionalProperties", True))
            _validate(item, child, f"{path}.{key}", context)
    elif isinstance(value, list):
        name = schema.get("length", "")
        length = int(name) if name.isdigit() else (context or {}).get(name.removesuffix("+1"))
        if type(length) is int and name.endswith("+1"):
            length += 1
        if (not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf)
                or (type(length) is int and len(value) != length)):
            raise ValueError(f"{path}: invalid length")
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            raise ValueError(f"{path}: expected unique items")
        for i, item in enumerate(value):
            _validate(item, schema.get("items", {}), f"{path}[{i}]", context)
    elif type(value) in (int, float):
        if (not math.isfinite(value) or not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)
                or not schema.get("exclusiveMinimum", -math.inf) < value < schema.get("exclusiveMaximum", math.inf)):
            raise ValueError(f"{path}: invalid number")
    elif isinstance(value, str):
        if (not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", math.inf)
                or not re.search(schema.get("pattern", ""), value)):
            raise ValueError(f"{path}: invalid string")


def _example(schema, context):
    """A format probe, not a claim about the feasibility of these decisions."""
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        return {k: _example(schema.get("properties", {}).get(k, {}), context) for k in schema.get("required", [])}
    if kind == "array":
        name = schema.get("length", "")
        n = int(name) if name.isdigit() else context.get(name.removesuffix("+1"), schema.get("minItems", 0))
        n += int(name.endswith("+1"))
        item = schema.get("items", {})
        values = [_example(item, context) for _ in range(n)]
        if schema.get("uniqueItems") and values and type(values[0]) is int:
            return [values[0] + i for i in range(n)]
        return values
    if kind == "string":
        return "x" * schema.get("minLength", 0)
    if kind == "boolean":
        return False
    if kind == "null":
        return None
    return min(schema.get("minimum", schema.get("exclusiveMinimum", -1) + 1), schema.get("maximum", math.inf))


def _backend_source(backend: Backend, problem: Problem, tiny: Instance, filename: str, instructions: str) -> str:
    """Give a fresh backend session only the public packet, never a directory of private runs."""
    with tempfile.TemporaryDirectory(prefix="forlab-public-") as temp:
        work = Path(temp)
        files = {name: problem.text(name) for name in ("problem_description.txt", "instance_schema.json",
                                                       "solution_schema.json")}
        files["tiny_instance.json"] = tiny.path.read_text()
        if problem.checker.is_file():
            files["feasibility_check.py"] = problem.checker.read_text()
        for name, content in files.items():
            (work / name).write_text(content)
        prompt = (f"Write {filename} for {problem.slug} using the public files {', '.join(files)}. "
                  f"Use only Python's standard library. No I/O, main block or imports of local files. "
                  f"{instructions}\n{files['problem_description.txt'][:8000]}")
        result = backend.run(prompt, work)
        if not result.ok:
            raise ValueError("backend failed")
        if (work / filename).is_file():
            return (work / filename).read_text()
        block = re.search(r"```(?:python|py)?\s*\n(.*?)```", result.text, re.S)
        return block[1] if block else result.text


def _trial(source: str, payload: dict, expression: str, timeout: int):
    """Import and exercise synthesized functions in a bounded child with a fresh environment."""
    with tempfile.TemporaryDirectory(prefix="forlab-trial-") as temp:
        root = Path(temp)
        algo = root / "candidate"
        algo.mkdir()
        (algo / "synthesized.py").write_text(source)
        (algo / "solve.py").write_text(
            "import json, sys, synthesized as module\n"
            "from pathlib import Path\n"
            "data = json.loads(Path(sys.argv[sys.argv.index('--instance')+1]).read_text())\n"
            f"result = {expression}\n"
            "Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps(result, allow_nan=False))\n"
        )
        path = root / "input.json"
        path.write_text(json.dumps(payload))
        run = run_algorithm(algo, "synthesis", path, time_limit=timeout, workdir=root / "run")
        if run.status != "ok":
            raise ValueError(f"synthesis trial failed: {run.status} {run.message}")
        return json.loads(Path(run.solution_path).read_text())


def _count(key):
    return bool(re.fullmatch(r"[nmktpNMKTP]|size|count|(?:num|n|number_of)_.+|.+_count|(?:num|n)[A-Z].*", key))


def _fixed_axis(spec, length):
    return spec.get("length", "").isdigit() or spec.get("maxItems", math.inf) < 5 * length


def _scale_limit(data, schema):
    """Find a common multiplier so a bounded count and its arrays stay aligned."""
    limit = 20
    for key, value in data.items():
        spec = schema.get("properties", {}).get(key, {})
        if isinstance(value, dict):
            limit = min(limit, _scale_limit(value, spec))
        elif type(value) is int and value > 0 and _count(key) and spec.get("maximum", 0) >= 5 * value:
            limit = min(limit, int(spec["maximum"] // value))
        elif isinstance(value, list) and value and "maxItems" in spec:
            capacity = spec["maxItems"] // len(value)
            if capacity >= 5:
                limit = min(limit, capacity)
    return limit


def _scale(tiny, schema, seed, size, large_factor):
    """Tile related vectors and both matrix axes with the same seeded index mapping."""
    factor = {"medium": 5, "large": large_factor}[size]
    orders = {}

    def order(n):
        if n not in orders:
            rng = random.Random(seed)
            indices = list(range(n))
            for _ in range(1, factor):
                indices.extend(rng.sample(range(n), n))
            orders[n] = indices
        return orders[n]

    def expand(value, spec, key, inside_record=False):
        if isinstance(value, dict):
            props = spec.get("properties", {})
            return {k: expand(v, props.get(k, {}), k, inside_record) for k, v in value.items()}
        if isinstance(value, list) and value:
            item = spec.get("items", {})
            if (inside_record and "length" not in spec) or _fixed_axis(spec, len(value)):
                return value
            length = spec.get("length", "")
            if length.endswith("+1"):  # keep the depot at index zero
                indices = [0, *(i + 1 for i in order(len(value) - 1))]
            else:
                indices = order(len(value))
            if (spec.get("uniqueItems") or key.endswith("ids") or key == "nodes") and all(
                    type(v) is int for v in value):
                return list(range(min(value), min(value) + len(indices)))
            rows = []
            for i, j in enumerate(indices):
                row = value[j]
                if isinstance(row, (list, dict)):
                    row = expand(row, item, key, isinstance(row, dict))
                if isinstance(row, dict):
                    for field, v in row.items():
                        if (field == "id" or field.endswith("_id")) and type(v) is int and v - j in (0, 1):
                            row[field] = i + (v - j)
                rows.append(row)
            return rows
        if type(value) in (int, float) and not inside_record:
            if key == "seed":
                return seed
            if "const" in spec or "enum" in spec or spec.get("maximum", math.inf) < 5 * value:
                return value
            if _count(key) or key in ("capacity", "budget", "total_capacity", "horizon"):
                return min(value * factor, spec.get("maximum", math.inf))
        if key == "scale" and size in spec.get("enum", [size]):
            return size
        return value

    return expand(tiny, schema, "")


def _growth(tiny: dict, generated: dict, schema: dict) -> float:
    """Check count/vector coherence and measure growth in problem dimensions, not serialized bytes."""
    ratios = []

    def visit(original, new, spec):
        counts = {}
        for k, v in original.items():
            if _count(k) and type(v) is int and v > 0:
                counts.setdefault(v, set()).add(new[k])
        for key, value in original.items():
            other = new.get(key)
            field = spec.get("properties", {}).get(key, {})
            if isinstance(value, dict) and isinstance(other, dict):
                visit(value, other, field)
            elif isinstance(value, list) and value and isinstance(other, list):
                if _fixed_axis(field, len(value)):
                    continue
                if len(value) in counts and len(other) not in counts[len(value)]:
                    raise ValueError(f"{key}: length disagrees with scaled count")
                ratios.append(len(other) / len(value))
                if (isinstance(value[0], list) and not _fixed_axis(field.get("items", {}), len(value))
                        and all(len(row) == len(value) for row in value)):
                    if any(len(row) != len(other) for row in other):
                        raise ValueError(f"{key}: expected a square matrix")
            elif key in new and type(value) is int and value > 0 and _count(key):
                ratios.append(other / value)

    visit(tiny, generated, schema)
    return max(ratios, default=0)


_GENERATOR_CLI = """
if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", choices=["medium", "large"], default="medium")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(generate(args.seed, args.size), allow_nan=False)
    if args.output:
        args.output.write_text(text)
    else:
        print(text)
"""


def _probe_published_checker(problem: Problem, tiny: Instance, examples: dict, timeout: int) -> None:
    """A checker rejects bad *solutions*. A clean rejection exercises its instance reader.

    Require actual acceptance of a supplied tiny witness. Without a matching stress
    witness we can only detect checker errors, not certify feasibility.
    """
    if not problem.checker.is_file():
        return
    sample = _sample(problem)
    with tempfile.TemporaryDirectory(prefix="forlab-probe-") as temp:
        probe = Path(temp) / "probe.json"
        if not sample:
            schema = _schema(json.loads(problem.text("solution_schema.json") or "{}"))
            solution = _example(schema, json.loads(tiny.path.read_text()))
            solution.setdefault("objective_value", 0)
            probe.write_text(json.dumps(solution))
        for size, instance in {"tiny": json.loads(tiny.path.read_text()), **examples}.items():
            path = Path(temp) / f"{size}.json"
            path.write_text(json.dumps(instance))
            result = run_checker(problem.checker, path, sample or probe, timeout=timeout)
            if result.status not in ("feasible", "infeasible") or (sample and size == "tiny" and not result.feasible):
                raise ValueError(f"{size}: published checker rejected probe: {result.message} {result.violations[:2]}")


def synthesize_generator(problem: Problem, out_dir: Path, backend: Backend | None = None, *,
                         seed: int = 42, timeout: int = 10) -> Path:
    """Return a built-in generator or write gen_instances.py and two validated stress examples.

    The module exports generate(seed, size="medium") like forlab.generators.make.
    Judges can reject out-of-domain probes even when their JSON structure is correct.
    """
    if problem.slug in generators.KINDS:
        return Path(generators.module(problem.slug).__file__)
    tiny = _tiny(problem)
    data = json.loads(tiny.path.read_text())
    schema = _schema(json.loads(problem.text("instance_schema.json") or "{}"), data)
    _validate(data, schema)
    filename = "gen_instances.py"

    def test(source):
        examples = {}
        previous = 0
        for size in ("medium", "large"):
            item = _trial(source, {"seed": seed, "size": size}, "module.generate(**data)", timeout)
            _validate(item, schema)
            growth = _growth(data, item, schema)
            if not 5 <= growth <= 50 or growth <= previous:
                raise ValueError(f"{size}: expected increasing 5x–50x stress sizes, got {growth}x")
            examples[size] = item
            previous = growth
        _probe_published_checker(problem, tiny, examples, timeout)
        return examples

    examples = None
    if backend:
        try:
            source = _backend_source(backend, problem, tiny, filename, (
                "Implement generate(seed: int, size: str = 'medium') -> dict. Preserve schema, ID relationships, "
                "feasibility and matrix dimensions. Generate deterministic medium (5x) and large (20x) instances "
                "relative to tiny_instance.json. Embed any data needed."))
            examples = test(source)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            warnings.warn(f"Using offline generator after backend failure: {exc}", stacklevel=2)
    if examples is None:
        # Matrices grow quadratically. Keep each trial within the harness's output limit.
        budget = math.isqrt(SOLUTION_MAX_BYTES // len(json.dumps(data)))
        large = min(_scale_limit(data, schema), max(6, budget))
        source = ("import math, random, re\n\n" + inspect.getsource(_count) + "\n"
                  + inspect.getsource(_fixed_axis) + "\n" + inspect.getsource(_scale)
                  + f"\nTINY = {data!r}\nSCHEMA = {schema!r}\n\n"
                  + f'def generate(seed, size="medium"):\n    return _scale(TINY, SCHEMA, seed, size, {large})\n')
        examples = test(source)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for size, item in examples.items():
        (out_dir / f"{problem.slug}_s{seed}_{size}.json").write_text(json.dumps(item, allow_nan=False))
    path = out_dir / filename
    path.write_text(source + "\n" + _GENERATOR_CLI)
    return path


def _check(instance, solution, schema, decisions):
    """Return a FrontierOR verdict. With no decision model only the format is checked."""
    try:
        if not isinstance(instance, dict) or not isinstance(solution, dict):
            raise ValueError("expected JSON objects")
        objective = solution.get("objective_value")
        _validate(objective, {"type": "number"}, "objective_value")
        _validate(solution, schema, context=instance)
        if decisions is None:
            return {"feasible": True, "violations": [], "schema_only": True}
        computed, violations = decisions(instance, solution)
        if not isinstance(violations, list):
            raise TypeError("expected a list of violations")
        if not violations:
            _validate(computed, {"type": "number"}, "computed_objective_value")
            if not math.isclose(computed, objective, abs_tol=1e-6):
                violations.append("objective_value disagrees with decisions")
        return {"feasible": not violations, "violations": violations, "computed_objective_value": computed}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        return {"feasible": False, "violations": [str(exc)], "validation_error": True}


_CHECKER_CLI = """
if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--instance_path", required=True, type=Path)
    parser.add_argument("--solution_path", required=True, type=Path)
    parser.add_argument("--result_path", required=True, type=Path)
    args = parser.parse_args()
    try:
        verdict = check(json.loads(args.instance_path.read_text()), json.loads(args.solution_path.read_text()))
    except (OSError, ValueError) as exc:
        verdict = {"feasible": False, "violations": [str(exc)]}
    args.result_path.write_text(json.dumps(verdict, allow_nan=False))
"""


def synthesize_self_checker(problem: Problem, out_dir: Path, backend: Backend | None = None, *,
                            timeout: int = 10) -> Path:
    """Use the published checker if available, otherwise build and test a standalone local checker.

    The offline checker validates only the solution schema and finite objective. It
    cannot certify constraints hidden by the organizer.
    """
    if problem.checker.is_file():
        return problem.checker
    tiny = _tiny(problem)
    data = json.loads(tiny.path.read_text())
    formal = problem.text("solution_json_schema.json")
    schema = _schema(json.loads(formal or problem.text("solution_schema.json") or "{}"))
    sample = _sample(problem)
    probe = json.loads(sample.read_text()) if sample else _example(schema, data)
    if not sample:
        probe.setdefault("objective_value", 0)
    filename = "self_checker.py"

    def tested_source(model=None):
        schema_only = model is None
        if schema_only:
            model = "# Schema-only local check. Domain constraints are unverified.\ncheck_decisions = None\n"
        source = (model + "\nimport json, math, re\n\n" + inspect.getsource(_validate) + "\n" + inspect.getsource(_check)
                  + f"\nSCHEMA = {schema!r}\n\ndef check(instance, solution):\n"
                  "    return _check(instance, solution, SCHEMA, check_decisions)\n" + _CHECKER_CLI)
        cases = [probe, {**probe, "objective_value": False}]
        verdict, invalid = _trial(source, {"tiny": data, "cases": cases},
                                  "[module.check(data['tiny'], s) for s in data['cases']]", timeout)
        # A fabricated format probe can violate domain constraints. A real sample must pass.
        if invalid["feasible"] or verdict.get("validation_error") or ((sample or schema_only) and not verdict["feasible"]):
            raise ValueError(f"self-checker failed tiny tests: {verdict} {invalid}")
        return source

    source = None
    if backend:
        try:
            model = _backend_source(backend, problem, tiny, filename, (
                "Implement check_decisions(instance: dict, solution: dict) -> tuple[float, list[str]]. "
                "Recompute the objective from decisions and return it with a list of all constraint violations "
                "(empty if feasible). A wrapper handles schema, objective comparison and CLI."))
            source = tested_source(model)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            warnings.warn(f"Using schema-only checker after backend failure: {exc}", stacklevel=2)
    if source is None:
        source = tested_source()
    path = Path(out_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path
