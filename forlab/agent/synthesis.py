"""Public-packet synthesis and separation of tuning data from final comparisons.

Generated modules are standalone. Only the public example is sent to the backend.
Use the same sandbox-like harness as solver trials to test code before publishing it.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import random
import re
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import wraps
from itertools import batched
from pathlib import Path

from forlab import generators, paths
from forlab.agent.backends import Backend
from forlab.agent.prompts import CAPACITY_CONTROL
from forlab.generators import inventory_tree, nagy2015, perishable
from forlab.problems import Instance, Problem
from forlab.sandbox import SOLUTION_MAX_BYTES, memory_lease, run_algorithm, run_checker

_SYNTHESIS_ERRORS = (OSError, ValueError, LookupError, TypeError, ArithmeticError, RuntimeError,
                     AttributeError, subprocess.TimeoutExpired)


class SynthesisError(ValueError):
    """No validated artifact is available. Callers may continue on existing cases."""


class _ProbeTimeout(SynthesisError):
    """Retry a timed-out probe at a smaller scale before giving up."""


OOD_BUCKETS = (
    "degenerate",
    "scale_up",
    "density_extreme",
    "tight_cliff",
    "numeric_scale",
)


@dataclass
class OodSuite:
    dev: list[Instance] = dc_field(default_factory=list)
    held_out: list[Instance] = dc_field(default_factory=list)
    buckets: dict[str, list[str]] = dc_field(default_factory=dict)
    mode: str = "schema_fallback"  # llm_witness | builtin | schema_fallback
    llm_succeeded: bool = False
    warnings: list[str] = dc_field(default_factory=list)
    generator_path: Path | None = None
    witness_source: str | None = None
    unavailable_buckets: list[str] = dc_field(default_factory=list)


def _guard_synthesis(func):
    """Give callers one failure type while leaving the engine's stop signals alone."""
    @wraps(func)
    def guarded(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except _SYNTHESIS_ERRORS as exc:
            raise SynthesisError(f"{func.__name__}: {exc}") from exc

    return guarded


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
            raise ValueError("held-out instance in feedback")


def _tiny(problem: Problem) -> Instance:
    for inst in problem.instances:
        if inst.name == "tiny_instance":
            return inst
    for inst in problem.instances:
        if inst.public:
            return inst
    raise ValueError(f"{problem.slug}: synthesis needs a public example")


PUBLIC_SAMPLE_PATHS = ("sample_solution.json", "tiny_solution.json", "solution/tiny_solution.json")


def _sample(problem: Problem) -> Path | None:
    for name in PUBLIC_SAMPLE_PATHS:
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
        name = str(schema.get("length", ""))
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


@memory_lease()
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
        if run.status == "timeout":
            raise _ProbeTimeout("synthesis trial timed out")
        if run.status != "ok":
            raise ValueError(f"synthesis trial failed: {run.status} {run.message}")
        return json.loads(Path(run.solution_path).read_text())


def _count(key):
    return bool(re.fullmatch(r"[nmktpNMKTP]|size|count|(?:num|n|number_of)_.+|.+_count|(?:num|n)[A-Z].*", key))


def _fixed_axis(spec, length):
    return str(spec.get("length", "")).isdigit() or spec.get("maxItems", math.inf) < 5 * length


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
            if value and all(k.isdigit() for k in value):
                start = 0 if "0" in value else 1
                if value.keys() == {str(i + start) for i in range(len(value))}:
                    return {str(i + start): expand(value[str(j + start)], {}, key, True)
                            for i, j in enumerate(order(len(value)))}
            props = spec.get("properties", {})
            return {k: expand(v, props.get(k, {}), k, inside_record) for k, v in value.items()}
        if isinstance(value, list) and value:
            item = spec.get("items", {})
            if (inside_record and "length" not in spec) or _fixed_axis(spec, len(value)):
                return value
            length = str(spec.get("length", ""))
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


def _scale_tour(tiny, seed, factor):
    """Keep the depot unique. Attach copies to their prototype by short positive edges."""
    rng = random.Random(seed)
    depot, count = tiny["depot"], tiny["n"]
    n = count * factor
    others = [i for i in range(1, count + 1) if i != depot]
    mapping = list(range(1, count + 1)) + rng.choices(others, k=n - count)
    offsets = [0] * count + [rng.randint(1, 4) for _ in range(n - count)]
    original_keys = {str(i) for i in range(1, count + 1)}

    def remap(value, city=None):
        if isinstance(value, dict):
            if value.keys() == original_keys:
                return {str(i): remap(value[str(j)], i) for i, j in enumerate(mapping, 1)}
            record = {key: remap(v) for key, v in value.items()}
            for key in ("id", "node_id", "city_id"):
                if city and record.get(key) == mapping[city - 1]:
                    record[key] = city
            return record
        if isinstance(value, list) and len(value) == count:
            if value == list(range(1, count + 1)):
                return list(range(1, n + 1))
            return [remap(value[j - 1], i) for i, j in enumerate(mapping, 1)]
        return value

    data = {k: remap(v) for k, v in tiny.items() if k != "travel_times"}
    data.update(n=n, seed_used=seed)
    matrix = [[0] * n for _ in range(n)]
    travel = data["travel_times"] = {}
    for i, a in enumerate(mapping):
        for j in range(i + 1, n):
            b = mapping[j]
            cost = 0 if a == b else tiny["travel_times"][f"({min(a, b)},{max(a, b)})"]
            cost += offsets[i] + offsets[j]
            travel[f"({i + 1},{j + 1})"] = matrix[i][j] = matrix[j][i] = cost
    if "alpha" in data:
        current, length = depot - 1, 0
        remaining = set(range(n)) - {current}
        while remaining:
            nxt = min(remaining, key=lambda j: (matrix[current][j], j))
            length += matrix[current][nxt]
            current = nxt
            remaining.remove(nxt)
        data["nu_TSP_approx"] = math.floor(0.95 * (length + matrix[current][depot - 1]) + 0.5)
        data["t0"] = math.ceil(data["alpha"] * data["nu_TSP_approx"])
    return data


def _scale_partition(tiny, seed, factor, *, dense=False):
    """Plant an exact partition, then sample unrelated columns across all rows."""
    rng = random.Random(seed)
    dims = tiny["dimensions"]
    m, n = dims["num_rows"] * factor, dims["num_cols"] * factor
    old = tiny["constraint_matrix_A"]["columns"]
    groups = min(n, max(2, round(dims["num_rows"] * len(old) / sum(map(len, old)))))
    perm = rng.sample(range(m), m)
    columns = [sorted(perm[i::groups]) for i in range(groups)]
    seen = set(map(tuple, columns))
    for _ in range(10 * n):
        if len(columns) == n:
            break
        width = rng.randint(3 * m // 4, m - 2) if dense else min(m - 1, max(2, len(rng.choice(old)) * factor))
        col = sorted(rng.sample(range(m), width))
        if tuple(col) not in seen:
            columns.append(col)
            seen.add(tuple(col))
    if len(columns) < n:
        raise ValueError("too few distinct partition columns")
    rng.shuffle(columns)
    nnz = sum(map(len, columns))
    return {
        **tiny, "dimensions": dict(dims, num_rows=m, num_cols=n, num_nonzeroes=nnz,
                                    density_percent=round(100 * nnz / (m * n), 2)),
        "constraint_matrix_A": dict(tiny["constraint_matrix_A"], columns=columns),
        "cost_vector": rng.choices(tiny["cost_vector"], k=n),
        "generation_metadata": {"seed": seed, "attempt_seed": seed * 1000, "successful_attempt": 0},
    }


def _scale_darp(tiny, seed, factor):
    """Each copy has its own fleet. Contract distances so its original schedule still works."""
    rng = random.Random(seed)
    old, nodes = tiny["num_users"], tiny["nodes"]
    n = old * factor
    start = nodes[0]
    pickups, drops = [], []
    for _ in range(factor):
        scale = rng.uniform(0.65, 0.95)
        for j in rng.sample(range(1, old + 1), old):
            i = len(pickups) + 1
            for src, dst, node_id, pair in ((nodes[j], pickups, i, n + i), (nodes[old + j], drops, n + i, i)):
                dst.append(dict(src, node_id=node_id, paired_node=pair, user_id=i,
                                x=start["x"] + scale * (src["x"] - start["x"]),
                                y=start["y"] + scale * (src["y"] - start["y"])))
    return dict(tiny, seed_used=seed, num_users=n, num_nodes=2 * n + 2, num_vehicles=tiny["num_vehicles"] * factor,
                nodes=[start, *pickups, *drops, dict(nodes[-1], node_id=2 * n + 1)])


def _scale_flow(tiny, seed, factor):
    """Start with a directed spanning cycle so every OD pair has a route."""
    rng = random.Random(seed)
    network, commodities = tiny["network"], tiny["commodities"]
    nodes = list(range(network["num_nodes"] * factor))
    cycle = rng.sample(nodes, len(nodes))
    edges = set(zip(cycle, cycle[1:] + cycle[:1], strict=True))
    target = network["num_arcs"] * factor
    if target > len(nodes) * (len(nodes) - 1):
        raise ValueError("more arcs than distinct directed pairs")
    while len(edges) < target:
        edges.add(tuple(rng.sample(nodes, 2)))
    pool = commodities["commodity_list"]
    demand = max(c["demand"] for c in pool)
    arcs = []
    for i, (a, b) in enumerate(sorted(edges)):
        template = rng.choice(network["arcs"])
        arcs.append(dict(template, from_node=a, to_node=b, arc_id=i, capacity=max(demand, template["capacity"])))
    orders = []
    for i in range(len(pool) * factor):
        a, b = rng.sample(nodes, 2)
        orders.append(dict(rng.choice(pool), origin=a, destination=b, commodity_id=i))
    return dict(tiny, seed=seed, scale="large" if factor > 5 else "medium",
                network=dict(network, num_nodes=len(nodes), nodes=nodes, num_arcs=len(arcs), arcs=arcs),
                commodities=dict(commodities, num_commodities=len(orders), commodity_list=orders))


def _scale_scenarios(tiny, seed, factor):
    """Scale the uncertainty dimension only. The checker loops over scenarios × facilities × customers."""
    rng = random.Random(seed)
    capacity = sum(f["capacity"] for f in tiny["facilities"])
    pool = tiny["scenarios"]
    n = len(pool) * factor
    scenarios = []
    for i in range(n):
        demands = [rng.choice(pool)["demands"][j] for j in range(tiny["num_customers"])]
        if sum(demands) > capacity:
            demands = rng.choice(pool)["demands"]
        scenarios.append(dict(id=i, probability=1 / n, demands=demands))
    peak = max(sum(row["demands"]) for row in scenarios)
    return dict(tiny, seed_used=seed, num_scenarios=n, scenarios=scenarios,
                description=f"Stochastic facility location with {n} demand scenarios.",
                feasibility_info=dict(total_capacity=capacity, max_scenario_total_demand=peak,
                                      capacity_slack=capacity - peak, relatively_complete_recourse_satisfied=peak <= capacity))


def _scale_deliveries(tiny, seed, factor):
    rng = random.Random(seed)
    n = tiny["num_customers"] * factor
    depot = tiny["depot"]
    points = [(depot["x"], depot["y"])]
    points.extend(rng.sample([(x, y) for x in range(101) for y in range(101) if (x, y) != points[0]], n))
    loads = [rng.choice(tiny["customers"])["delivery_demand"] for _ in range(n)]
    customers = [dict(id=i, x=x, y=y, delivery_demand=loads[i - 1], pickup_demand=loads[i - 2])
                 for i, (x, y) in enumerate(points[1:], 1)]
    return dict(tiny, seed_used=seed, num_customers=n, customers=customers,
                description=f"Divisible deliveries and pickups for {n} customers.",
                distance_matrix=[[round(math.dist(a, b)) for b in points] for a in points])


# Match public structures, never a slug or reference solution. The independent
# baseline is run only for probing and is never embedded in the generated module.
_PROFILES = (
    ({"n", "prizes", "travel_times", "depot", "t0"}, _scale_tour, "fischetti1998", 20),
    ({"dimensions", "constraint_matrix_A", "cost_vector"}, _scale_partition, "hoffman1993", 20),
    ({"num_users", "nodes", "maximum_ride_time", "num_vehicles"}, _scale_darp, "cordeau2006", 8),
    ({"network", "commodities"}, _scale_flow, "barnhart2000", 20),
    ({"facilities", "scenarios", "transportation_costs"}, _scale_scenarios, "bodur2017", 8),
    ({"num_customers", "depot", "distance_matrix", "customers", "vehicle_capacity"},
     _scale_deliveries, "nagy2015", 20),
)


def _profile(data):
    for keys, scale, solver, limit in _PROFILES:
        if not keys.issubset(data):
            continue
        if scale is _scale_tour and not isinstance(data["travel_times"], dict):
            continue
        if scale is _scale_flow and not isinstance(data["commodities"], dict):
            continue
        if scale is _scale_deliveries and not all("pickup_demand" in c and "delivery_demand" in c
                                                 for c in data["customers"]):
            continue
        return scale, solver, limit
    return None, None, 20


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
                if value and len(value) in counts and all(k.isdigit() for k in value):
                    start = 0 if "0" in value else 1
                    if (len(other) not in counts[len(value)]
                            or other.keys() != {str(i + start) for i in range(len(other))}):
                        raise ValueError(f"{key}: keys disagree with scaled count")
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
            elif key in new and key != "num_nonzeroes" and type(value) is int and value > 0 and _count(key):
                ratios.append(other / value)

    visit(tiny, generated, schema)
    return max(ratios, default=0)


def _validate_relations(tiny, data):
    """Check cross-field constraints that annotated JSON schemas cannot express."""
    scale, _, _ = _profile(tiny)
    if scale is _scale_tour:
        n, times = data["n"], data["travel_times"]
        if (len(data["prizes"]) != n or set(data["prizes"]) != {str(i) for i in range(1, n + 1)}
                or data["prizes"].get(str(data["depot"])) != 0 or len(times) != n * (n - 1) // 2
                or any(times.get(f"({i},{j})", 0) <= 0 for i in range(1, n) for j in range(i + 1, n + 1))):
            raise ValueError("missing city or invalid pairwise travel time")
    elif scale is _scale_partition:
        dims = data["dimensions"]
        cols = data["constraint_matrix_A"]["columns"]
        m, n = dims["num_rows"], dims["num_cols"]
        if (n != len(cols) or len(data["cost_vector"]) != n
                or any(not c or sorted(set(c)) != c for c in cols)
                or len(set(map(tuple, cols))) != n
                or {r for col in cols for r in col} != set(range(m))
                or ("num_nonzeroes" in dims and dims["num_nonzeroes"] != sum(map(len, cols)))):
            raise ValueError("invalid partition columns, coverage or nonzero count")
    elif scale is _scale_darp:
        n, nodes = data["num_users"], data["nodes"]
        if (data["num_nodes"] != len(nodes) or len(nodes) != 2 * n + 2
                or any(v["node_id"] != i for i, v in enumerate(nodes))
                or nodes[0]["node_type"] != "origin_depot" or nodes[-1]["node_type"] != "destination_depot"):
            raise ValueError("invalid depot or request count")
        for i in range(1, n + 1):
            a, b = nodes[i], nodes[i + n]
            if (a["node_type"] != "pickup" or b["node_type"] != "dropoff"
                    or a["user_id"] != i or b["user_id"] != i or a["paired_node"] != i + n or b["paired_node"] != i
                    or a["request_type"] != b["request_type"]
                    or a["load"] != -b["load"] or not 0 < a["load"] <= data["vehicle_capacity"]):
                raise ValueError(f"broken pickup/dropoff pair {i}")
    elif scale is _scale_flow:
        graph, orders = data["network"], data["commodities"]
        nodes, arcs, items = graph["nodes"], graph["arcs"], orders["commodity_list"]
        if (len(nodes) != graph["num_nodes"] or len(set(nodes)) != len(nodes) or len(arcs) != graph["num_arcs"]
                or len({a["arc_id"] for a in arcs}) != len(arcs) or len(items) != orders["num_commodities"]
                or len({c["commodity_id"] for c in items}) != len(items)):
            raise ValueError("invalid network dimensions or duplicate identifiers")
        # A reject-all solution passes the checker even for a disconnected graph.
        import networkx as nx

        network = nx.DiGraph()
        network.add_nodes_from(nodes)
        network.add_edges_from((a["from_node"], a["to_node"]) for a in arcs if a["capacity"] > 0)
        if not nodes or len(network) != len(nodes) or not nx.is_strongly_connected(network):
            raise ValueError("disconnected directed network")
        if any(c["origin"] not in network or c["destination"] not in network
               or c["origin"] == c["destination"] or c["demand"] <= 0 for c in items):
            raise ValueError("invalid commodity endpoints")
        if items and min(a["capacity"] for a in arcs) < max(c["demand"] for c in items):
            for demand in {c["demand"] for c in items}:
                usable = nx.DiGraph()
                usable.add_nodes_from(nodes)
                usable.add_edges_from((a["from_node"], a["to_node"]) for a in arcs if a["capacity"] >= demand)
                if any(not nx.has_path(usable, c["origin"], c["destination"]) for c in items if c["demand"] == demand):
                    raise ValueError("no capacity-feasible path for commodity")
    elif scale is _scale_scenarios:
        scenarios = data["scenarios"]
        capacity = sum(f["capacity"] for f in data["facilities"])
        if (not math.isclose(sum(s["probability"] for s in scenarios), 1)
                or any(s["probability"] < 0 or min(s["demands"]) < 0 or sum(s["demands"]) > capacity + 1e-6
                       for s in scenarios)):
            raise ValueError("invalid probabilities or insufficient facility capacity")
        for key in ("facilities", "customers", "scenarios"):
            if len(data[key]) != data["num_" + key] or any(r["id"] != i for i, r in enumerate(data[key])):
                raise ValueError(f"invalid {key} identifiers")
    elif scale is _scale_deliveries:
        n, customers = data["num_customers"], data["customers"]
        if (len(customers) != n or data["depot"]["id"] != 0
                or any(c["id"] != i or not 0 <= c[k] <= data["vehicle_capacity"]
                       for i, c in enumerate(customers, 1) for k in ("pickup_demand", "delivery_demand"))):
            raise ValueError("invalid customer or demand exceeds vehicle capacity")
        points = [(v["x"], v["y"]) for v in [data["depot"], *customers]]
        if any(row != [round(math.dist(a, b)) for b in points]
               for a, row in zip(points, data["distance_matrix"], strict=True)):
            raise ValueError("distance matrix disagrees with customer locations")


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


@memory_lease()
def _probe_published_checker(problem: Problem, tiny: Instance, examples: dict, timeout: int,
                             witness_source: str | None = None) -> None:
    """Only a positive verdict on a matching witness certifies an instance."""
    if not problem.checker.is_file():
        return
    data = json.loads(tiny.path.read_text())
    _, solver, _ = _profile(data)
    sample = _sample(problem)
    with tempfile.TemporaryDirectory(prefix="forlab-probe-") as temp:
        root = Path(temp)
        for size, instance in {"tiny": data, **examples}.items():
            if size != "tiny":
                _validate_relations(data, instance)
            path = root / f"{size}.json"
            path.write_text(json.dumps(instance, allow_nan=False))
            if sample and size == "tiny":
                witness = sample
            elif witness_source:
                solution = _trial(witness_source, instance, "module.witness(data)", timeout)
                witness = root / f"{size}-witness.json"
                witness.write_text(json.dumps(solution, allow_nan=False))
            elif solver and (folder := paths.ROOT / "fallbacks" / solver).is_dir():
                run = run_algorithm(folder, problem.slug, path, time_limit=timeout, workdir=root / f"{size}-run")
                if run.status == "timeout":
                    raise _ProbeTimeout(f"{size}: witness solver timed out")
                if run.status != "ok":
                    raise ValueError(f"{size}: could not construct a feasible witness: {run.status}")
                witness = Path(run.solution_path)
            elif sample:
                witness = sample
            else:
                schema = _schema(json.loads(problem.text("solution_schema.json") or "{}"))
                solution = _example(schema, instance)
                solution.setdefault("objective_value", 0)
                witness = root / "probe.json"
                witness.write_text(json.dumps(solution))
            try:
                result = run_checker(problem.checker, path, witness, timeout=timeout)
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                raise _ProbeTimeout(f"{size}: published checker timed out") from exc
            if result.status != "feasible" or not result.feasible:
                if "timed out" in result.message.lower() or result.status == "timeout":
                    raise _ProbeTimeout(f"{size}: published checker timed out")
                raise ValueError(f"{size}: published checker rejected probe: {result.message} {result.violations[:2]}")


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).digest()


def _call_generate(source: str, seed: int, scale: str, timeout: int, regime: str = "scale_up"):
    """Invoke module.generate supporting both (seed, regime, scale) and legacy (seed, size)."""
    expr = (
        "(lambda fn, p: ("
        "fn(seed=p['seed'], regime=p['regime'], scale=p['scale']) "
        "if 'regime' in __import__('inspect').signature(fn).parameters "
        "else fn(seed=p['seed'], size=p['scale'])"
        "))(module.generate, data)"
    )
    return _trial(source, {"seed": seed, "regime": regime, "scale": scale}, expr, timeout)


def _offline_source(data, schema, scale, large):
    if scale:
        helpers = inspect.getsource(scale)
        call = f'{scale.__name__}(TINY, seed, {{"medium": 5, "large": {large}}}[size])'
    else:
        helpers = "\n".join(map(inspect.getsource, (_count, _fixed_axis, _scale)))
        helpers += f"\nSCHEMA = {schema!r}\n"
        call = f"_scale(TINY, SCHEMA, seed, size, {large})"
    return (f"import math, random, re\n\n{helpers}\nTINY = {data!r}\n\n"
            f'def generate(seed, size="medium"):\n    return {call}\n')


@_guard_synthesis
def synthesize_generator(problem: Problem, out_dir: Path, backend: Backend | None = None, *,
                         seed: int = 42, timeout: int = 10) -> Path:
    """Publish a standalone generator and two distinct, checked stress examples."""
    if problem.slug in generators.KINDS:
        return Path(generators.module(problem.slug).__file__)
    tiny = _tiny(problem)
    data = json.loads(tiny.path.read_text())
    schema = _schema(json.loads(problem.text("instance_schema.json") or "{}"), data)
    _validate(data, schema)
    scale, _, limit = _profile(data)
    out_dir = Path(out_dir)
    filename = "gen_instances.py"
    targets = {size: out_dir / f"{problem.slug}_s{seed}_{size}.json" for size in ("medium", "large")}
    reserved = {_digest(data)}
    for existing in out_dir.glob(f"{problem.slug}_s*_*.json"):
        if existing not in targets.values():
            reserved.add(_digest(json.loads(existing.read_text())))

    def test(source, *, from_backend=False):
        seen = reserved.copy()
        examples = {}
        previous = 0
        offsets = {}
        for size in targets:
            for attempt in range(3):
                trial_seed = seed + attempt * 1_000_003
                item = _call_generate(source, trial_seed, size, timeout)
                digest = _digest(item)
                if digest not in seen:
                    seen.add(digest)
                    if attempt:
                        offsets[size] = trial_seed - seed
                    break
            else:
                raise ValueError(f"{size}: duplicate instance after three seeds")
            _validate(item, schema)
            if not problem.checker.is_file():
                _validate_relations(data, item)
            growth = _growth(data, item, schema)
            if not 5 <= growth <= 50 or growth <= previous:
                raise ValueError(f"{size}: expected increasing 5x–50x stress sizes, got {growth}x")
            if from_backend:
                other = _call_generate(source, trial_seed + 1, size, timeout)
                if _digest(other) in seen:
                    raise ValueError(f"{size}: backend generated duplicate instances across seeds")
            examples[size] = item
            previous = growth
        if offsets:
            # Reproduce the checked files exactly when called later with the original seed.
            # Keep both the legacy (seed, size) signature and the v3 (seed, regime, scale) signature.
            source += (
                "\n_generate = generate\n"
                "def generate(seed, regime=\"scale_up\", scale=\"medium\", size=None, **kw):\n"
                "    import inspect\n"
                "    chosen = size if size is not None else scale\n"
                "    if regime in (\"tiny\", \"small\", \"medium\", \"large\") and size is None and scale == \"medium\":\n"
                "        chosen = regime\n"
                "        regime = \"scale_up\"\n"
                f"    shifted = seed + {offsets!r}.get(chosen, 0)\n"
                "    params = inspect.signature(_generate).parameters\n"
                "    if \"regime\" in params:\n"
                "        return _generate(seed=shifted, regime=regime, scale=chosen)\n"
                "    if \"size\" in params:\n"
                "        return _generate(seed=shifted, size=chosen)\n"
                "    return _generate(shifted, chosen)\n"
            )
        if from_backend and re.search(r"(?m)^def witness\(", source):
            _probe_published_checker(problem, tiny, examples, timeout, witness_source=source)
        else:
            _probe_published_checker(problem, tiny, examples, timeout)
        return source, examples

    examples = None
    if backend:
        try:
            instructions = (
                "Implement BOTH generate(seed: int, regime: str = 'scale_up', scale: str = 'medium', "
                "*, size: str | None = None) -> dict AND witness(data: dict) -> dict returning a certified "
                "feasible solution for any generated instance. Support all 5 adversarial OOD regimes: "
                "degenerate, scale_up, density_extreme, tight_cliff, numeric_scale. Preserve schema, ID "
                "relationships, feasibility and matrix dimensions. Generate distinct deterministic medium (5x) "
                f"and large ({limit}x) instances relative to tiny_instance.json. Embed any data needed. "
                "Declare DEVELOPMENT_REGIMES as a literal tuple of 2 to 8 short lowercase identifiers for "
                "contrasting structural modes supported by generate(regime=...) at large scale. Implement "
                "classify_development(data) returning the mode measured from actual instance fields. Vary "
                "load, density, clustering, correlations or asymmetry as applicable. Never add label fields. "
                "Also implement generate_difficult(seed, level) for levels 0..4. Starting at large scale, "
                "increase structural work across horizon, branching, resource coupling or scarcity, combining "
                "at least two regimes. Bound exponential growth, preserve the schema and support witness(data). "
                f"{CAPACITY_CONTROL}")
            source = _backend_source(backend, problem, tiny, filename, instructions)
            source, examples = test(source, from_backend=True)
        except _SYNTHESIS_ERRORS as exc:
            warnings.warn(f"Using offline generator after backend failure: {exc}", stacklevel=2)
    if examples is None:
        budget = math.isqrt(SOLUTION_MAX_BYTES // len(json.dumps(data)))
        large = min(limit, _scale_limit(data, schema), max(6, budget))
        try:
            source, examples = test(_offline_source(data, schema, scale, large))
        except (_ProbeTimeout, TimeoutError, subprocess.TimeoutExpired) as exc:
            warnings.warn(f"Retrying synthesis with bounded scale after timeout: {exc}", stacklevel=2)
            source, examples = test(_offline_source(data, schema, scale, 6))

    out_dir.mkdir(parents=True, exist_ok=True)
    for size, item in examples.items():
        targets[size].write_text(json.dumps(item, allow_nan=False))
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
            return {"feasible": False, "schema_only": True,
                    "violations": ["Schema only: feasibility and objective are unverified"]}
        computed, violations = decisions(instance, solution)
        if not isinstance(violations, list):
            raise TypeError("expected a list of violations")
        if not violations:
            _validate(computed, {"type": "number"}, "computed_objective_value")
            if not math.isclose(computed, objective, abs_tol=1e-6):
                violations.append("objective_value disagrees with decisions")
        return {"feasible": not violations, "violations": violations, "computed_objective_value": computed}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        return {"feasible": False, "violations": [str(exc)], "validation_error": True,
                "schema_only": decisions is None}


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
        verdict = {"feasible": False, "violations": [str(exc)], "schema_only": check_decisions is None}
    args.result_path.write_text(json.dumps(verdict, allow_nan=False))
"""


@_guard_synthesis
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
        if not schema_only:
            # A type error stops in _validate. Force a second negative control
            # through check_decisions, including for bounded numeric schemas.
            objective = probe.get("objective_value")
            _validate(objective, {"type": "number"})
            spec = schema.get("properties", {}).get("objective_value", {})
            candidates = [objective + 1_000_000, objective - 1_000_000, objective + 1, objective - 1, 0,
                          spec.get("maximum"), spec.get("minimum"), *spec.get("enum", [])]
            for value in candidates:
                if type(value) not in (int, float) or math.isclose(objective, value, abs_tol=1e-6):
                    continue
                mismatch = {**probe, "objective_value": value}
                try:
                    _validate(mismatch, schema, context=data)
                except ValueError:
                    continue
                cases.append(mismatch)
                break
            else:
                raise ValueError("no schema-valid numeric objective mismatch for tiny tests")
        verdict, invalid, *negatives = _trial(source, {"tiny": data, "cases": cases},
                                              "[module.check(data['tiny'], s) for s in data['cases']]", timeout)
        # A fabricated format probe can violate domain constraints. A real sample must pass.
        if invalid["feasible"] or verdict.get("validation_error"):
            raise ValueError(f"self-checker failed tiny tests: {verdict} {invalid}")
        if schema_only:
            if verdict["feasible"] or not verdict.get("schema_only"):
                raise ValueError("schema-only checker certified feasibility")
        else:
            negative = negatives[0]
            if ((sample and not verdict["feasible"]) or negative["feasible"] or negative.get("validation_error")
                    or negative.get("schema_only")
                    or negative.get("computed_objective_value") == mismatch["objective_value"]):
                raise ValueError(f"self-checker failed numeric objective mismatch test: {verdict} {negative}")
        return source

    source = None
    if backend:
        try:
            model = _backend_source(backend, problem, tiny, filename, (
                "Implement check_decisions(instance: dict, solution: dict) -> tuple[float, list[str]]. "
                "Recompute the objective from decisions and return it with a list of all constraint violations "
                "(empty if feasible). A wrapper handles schema, objective comparison and CLI."))
            source = tested_source(model)
        except _SYNTHESIS_ERRORS as exc:
            warnings.warn(f"Using schema-only checker after backend failure: {exc}", stacklevel=2)
    if source is None:
        source = tested_source()
    path = Path(out_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


_COST_KEYS = ("cost", "price", "fee", "rebate", "weight", "penalty", "lost", "expire", "hold", "profit", "reward",
              "value", "revenue", "prize")
_CAP_KEYS = ("capacity", "budget", "limit", "quota", "cold_capacity", "regular_capacity", "express_capacity")
_DEMAND_KEYS = ("demand", "demands", "counts", "arrivals", "load", "loads", "requirement")
_PROTECTED_KEYS = ("id", "seed", "days", "horizon", "lead", "pack", "fleet_size", "last_departure", "stops", "supplier",
                   "route", "vehicle", "time", "duration", "ride_times", "threshold", "minimum", "min_packs", "express_days")


def _clamp_schema(val, spec: dict):
    is_int = spec.get("type") == "integer" or type(val) is int
    if is_int:
        val = int(round(val))
    else:
        val = float(val)
    if "minimum" in spec and val < spec["minimum"]:
        val = int(math.ceil(spec["minimum"])) if is_int else float(spec["minimum"])
    if "exclusiveMinimum" in spec and val <= spec["exclusiveMinimum"]:
        val = int(math.floor(spec["exclusiveMinimum"]) + 1) if is_int else float(spec["exclusiveMinimum"]) + 1e-6
    if "maximum" in spec and val > spec["maximum"]:
        val = int(math.floor(spec["maximum"])) if is_int else float(spec["maximum"])
    return val


def _is_cost_key(key: str) -> bool:
    low = key.lower()
    if low in ("regular", "express"):
        return True
    return any(tok in low for tok in _COST_KEYS) and not any(tok == low or low.endswith("_id") for tok in _PROTECTED_KEYS)


def _is_cap_key(key: str) -> bool:
    low = key.lower()
    return any(tok in low for tok in _CAP_KEYS)


def _is_demand_key(key: str) -> bool:
    low = key.lower()
    return any(tok in low for tok in _DEMAND_KEYS)


def _walk_transform(value, spec: dict, key: str, fn):
    """Schema-aware recursive transform over JSON dicts/lists/scalars."""
    if isinstance(value, dict):
        props = spec.get("properties", {}) if isinstance(spec, dict) else {}
        return {k: _walk_transform(v, props.get(k, {}), k, fn) for k, v in value.items()}
    if isinstance(value, list):
        item_spec = spec.get("items", {}) if isinstance(spec, dict) else {}
        return [_walk_transform(v, item_spec, key, fn) for v in value]
    if type(value) in (int, float) and not isinstance(value, bool):
        return fn(value, spec if isinstance(spec, dict) else {}, key)
    return value


def _scale_stocksim_tree(data: dict, rng: random.Random, scale_items: int) -> dict:
    """True structural scale-up for branching-tree inventory schemas (e.g., stocksim2026)."""
    out = copy.deepcopy(data)
    items = out.get("items", [])
    if not items:
        return out
    orig_n = len(items)
    new_items = []
    for idx in range(orig_n * scale_items):
        base = copy.deepcopy(items[idx % orig_n])
        if idx >= orig_n:
            for k in ("regular", "express", "regular_price", "express_price", "lost", "expire", "hold", "volume"):
                if k in base and type(base[k]) is int and base[k] > 0:
                    base[k] = max(1, int(round(base[k] * rng.uniform(0.8, 1.3))))
            if "initial" in base and isinstance(base["initial"], list):
                base["initial"] = [max(0, int(round(x * rng.uniform(0.7, 1.3)))) for x in base["initial"]]
        new_items.append(base)
    out["items"] = new_items
    if isinstance(out.get("demand"), list):
        new_demand = []
        for row in out["demand"]:
            if isinstance(row, list) and len(row) == orig_n:
                expanded = []
                for idx in range(orig_n * scale_items):
                    base_d = row[idx % orig_n]
                    if idx < orig_n:
                        expanded.append(base_d)
                    else:
                        expanded.append(max(0, int(round(base_d * rng.uniform(0.6, 1.4)))))
                new_demand.append(expanded)
            else:
                new_demand.append(row)
        out["demand"] = new_demand
    for cap_key in ("cold_capacity",):
        if cap_key in out and type(out[cap_key]) is int:
            out[cap_key] = int(round(out[cap_key] * scale_items * rng.uniform(1.02, 1.12)))
    for arr_key in ("regular_capacity", "express_capacity"):
        if isinstance(out.get(arr_key), list):
            out[arr_key] = [int(round(v * scale_items * rng.uniform(1.02, 1.12))) for v in out[arr_key]]
    return out


def _scale_lmts_routes(data: dict, rng: random.Random, factor: int) -> dict:
    """True structural scale-up for fixed-route timetable schemas (e.g., wang2019_lmts)."""
    out = copy.deepcopy(data)
    if type(out.get("fleet_size")) is int:
        out["fleet_size"] = max(1, out["fleet_size"] * factor)
    if type(out.get("last_departure")) is int:
        out["last_departure"] = max(out["last_departure"], out["last_departure"] * min(factor, 3))
    arrivals = out.get("arrivals", [])
    if isinstance(arrivals, list) and arrivals:
        nstops = len(arrivals[0].get("counts", []))
        max_t = max(int(a["time"]) for a in arrivals)
        horizon = max(1, out.get("last_departure", max_t + 5) - 2)
        new_arrivals = copy.deepcopy(arrivals)
        for rep in range(1, factor):
            for a in arrivals:
                t_new = min(horizon, int(a["time"]) + rep * max(1, horizon // (factor + 1)))
                counts = [max(0, int(c) + rng.randint(0, 1)) if c > 0 else (1 if rng.random() < 0.25 else 0)
                          for c in a["counts"]]
                if sum(counts) == 0 and nstops > 0:
                    counts[rng.randrange(nstops)] = 1
                new_arrivals.append({"time": t_new, "counts": counts})
        new_arrivals.sort(key=lambda row: row["time"])
        out["arrivals"] = new_arrivals
    return out



def _tour_ood(data: dict, bucket: str, seed: int) -> dict:
    """Use metrics by construction. Recompute the nearest-neighbour bound and budget after changing times."""
    prizes, times = data["prizes"], data["travel_times"]
    depot = str(data["depot"])
    step = 1 + seed % 7
    if bucket == "tight_cliff":
        # Make a high-prize triangle just affordable without invalidating any existing route.
        edges = [(t, *key[1:-1].split(",")) for key, t in times.items()]
        home = {j if i == depot else i: t for t, i, j in edges if depot in (i, j)}
        trips = sorted((home[i] + t + home[j], i, j) for t, i, j in edges
                       if depot not in (i, j) and home[i] + t + home[j] > data["t0"])
        if trips:
            budget, i, j = trips[seed % min(3, len(trips))]
            prizes[i], prizes[j] = 100 - step, 100
            data["t0"] = budget
            if data.get("nu_TSP_approx"):
                data["alpha"] = (budget - 0.5) / data["nu_TSP_approx"]
        return data
    if bucket == "degenerate":
        data["prizes"] = {i: 0 if i == depot else step for i in prizes}
        data["travel_times"] = dict.fromkeys(times, step)
    elif bucket == "density_extreme":
        # A dense cluster of cheap arcs plus a few expensive outliers.
        others = sorted(set(prizes) - {depot})
        cluster = {depot, *random.Random(seed).sample(others, 4 * len(others) // 5)}
        for key in times:
            i, j = key[1:-1].split(",")
            times[key] = 1 if i in cluster and j in cluster else 30 + step
    else:
        factor = 1000 * step
        data["travel_times"] = {k: t * factor for k, t in times.items()}
        data["prizes"] = {k: p * factor for k, p in prizes.items()}
        if "notes" in data:
            data["notes"].update(prize_range=f"[{factor}, {100 * factor}] for non-depot nodes, 0 for depot",
                                 travel_time_initial_range=f"[{factor}, {100 * factor}] before triangularization")
    return _scale_tour(data, seed, 1)


def _spatial_ood(data: dict, profile, bucket: str, seed: int) -> dict:
    """Perturb geometry jointly with its derived costs. Preserve paired loads and scenario feasibility."""
    rng = random.Random(seed)
    if profile is _scale_darp:
        # Contracting either axis preserves every feasible time window and ride schedule (allow waiting).
        sx, sy = {
            "degenerate": (0, rng.uniform(0.5, 1)),
            "density_extreme": (0.01, rng.uniform(0.02, 0.08)),
            "numeric_scale": (0.001, rng.uniform(0.0001, 0.001)),
            "tight_cliff": (rng.uniform(0.98, 1), 1),
        }[bucket]
        origin = data["nodes"][0]
        for node in data["nodes"]:
            for key, factor in (("x", sx), ("y", sy)):
                node[key] = origin[key] + factor * (node[key] - origin[key])
        return data

    step = 1 + seed % 7
    if profile is _scale_deliveries:
        depot, customers = data["depot"], data["customers"]
        if bucket == "density_extreme":
            grid = [(x, y) for x in range(8) for y in range(8) if (x, y) != (depot["x"], depot["y"])]
            for c, (x, y) in zip(customers, rng.sample(grid, len(customers)), strict=True):
                c.update(x=x, y=y)
            data["clustered"] = True
        elif bucket == "degenerate":
            for i, c in enumerate(customers, 1):
                c.update(x=depot["x"] + i * step, y=depot["y"])
        elif bucket == "numeric_scale":
            for point in [depot, *customers]:
                for key in ("x", "y"):
                    point[key] *= 1000 * step
        else:
            # Distance is objective-only here, so move the depot without tightening capacity.
            depot["x"] += step
        points = [(p["x"], p["y"]) for p in [depot, *customers]]
        data["distance_matrix"] = [[round(math.dist(a, b)) for b in points] for a in points]
        return data

    facilities, customers = data["facilities"], data["customers"]
    for point in facilities + customers:
        if bucket == "degenerate":
            point.update(location_x=float(step), location_y=0.0 if "capacity" in point else 1.0)
            if "opening_cost" in point:
                point["opening_cost"] = float(step)
        elif bucket == "density_extreme":
            # Concentrate most locations near the same hub, leaving a few distant outliers.
            if rng.random() < 0.85:
                point["location_x"] = step + rng.random()
                point["location_y"] = step + rng.random()
        else:
            factor = 1000 * step if bucket == "numeric_scale" else 1 + 0.01 * step
            point["location_x"] *= factor
            point["location_y"] *= factor
            if bucket == "numeric_scale" and "opening_cost" in point:
                point["opening_cost"] *= factor
    data["transportation_costs"] = [
        [math.hypot(f["location_x"] - c["location_x"], f["location_y"] - c["location_y"]) for c in customers]
        for f in facilities
    ]
    return data


def _safe_tight_cliff(tiny_data: dict, schema: dict, seed: int) -> dict:
    """Feasibility-preserving tight-cliff stand-in when no witness/checker certification is available.

    Only perturb objectives or relax constraints so existing feasible decisions remain possible.
    """
    profile, _, _ = _profile(tiny_data)
    if profile is _scale_tour:
        return _tour_ood(copy.deepcopy(tiny_data), "tight_cliff", seed)
    if profile in (_scale_darp, _scale_deliveries, _scale_scenarios):
        return _spatial_ood(copy.deepcopy(tiny_data), profile, "tight_cliff", seed)
    step = 1 + (abs(seed) % 3)
    bumped = False

    def cost_fn(val, spec, key):
        nonlocal bumped
        # Weights can be feasibility constraints (knapsack), so never change them here.
        objective_weight = key.lower() in ("wait_weight", "ride_weight")
        constraint_weight = "weight" in key.lower() and not objective_weight
        if (_is_cost_key(key) or objective_weight) and not constraint_weight and val > 0:
            bumped = True
            is_int = spec.get("type") == "integer" or type(val) is int
            factor = 1.0 + 0.01 * step
            return _clamp_schema(val + step if is_int else val * factor, spec)
        return val

    variant = _walk_transform(copy.deepcopy(tiny_data), schema, "", cost_fn)
    if not bumped or _digest(variant) == _digest(tiny_data):
        # No objective coefficient to perturb. Relaxing a capacity/budget keeps every
        # previously feasible solution feasible and makes the instance seed-distinct.
        bump = 1 + (abs(seed) % 17)
        relaxed = False

        def relax_fn(val, spec, key):
            nonlocal relaxed
            if not relaxed and _is_cap_key(key) and type(val) in (int, float) and not isinstance(val, bool):
                relaxed = True
                is_int = spec.get("type") == "integer" or type(val) is int
                return _clamp_schema(val + bump if is_int else val + float(bump), spec)
            return val

        variant = _walk_transform(copy.deepcopy(tiny_data), schema, "", relax_fn)
    return variant


@memory_lease()
def _checker_accepts(problem: Problem, instance: dict, solution, timeout: int) -> bool:
    if not problem.checker.is_file():
        return False
    with tempfile.TemporaryDirectory(prefix="forlab-ood-cert-") as tmp:
        root = Path(tmp)
        inst_path = root / "instance.json"
        sol_path = root / "solution.json"
        inst_path.write_text(json.dumps(instance, allow_nan=False), encoding="utf-8")
        if isinstance(solution, (str, Path)):
            sol_path.write_text(Path(solution).read_text(encoding="utf-8"), encoding="utf-8")
        else:
            sol_path.write_text(json.dumps(solution, allow_nan=False), encoding="utf-8")
        try:
            verdict = run_checker(problem.checker, inst_path, sol_path, timeout=timeout)
        except (TimeoutError, subprocess.TimeoutExpired, OSError, ValueError):
            return False
        return bool(verdict.status == "feasible" and verdict.feasible)


def _certify_ood_instance(
    problem: Problem,
    instance: dict,
    *,
    witness_source: str | None,
    timeout: int,
) -> bool | None:
    """Return True if certified feasible, False if certified infeasible, None if uncertified."""
    if witness_source and problem.checker.is_file():
        try:
            solution = _trial(witness_source, instance, "module.witness(data)", timeout)
        except _SYNTHESIS_ERRORS:
            return False
        return _checker_accepts(problem, instance, solution, timeout)
    sample = _sample(problem)
    if sample is not None and problem.checker.is_file():
        return _checker_accepts(problem, instance, sample, timeout)
    return None


def _deterministic_ood_variant(tiny_data: dict, schema: dict, bucket: str, seed: int, *,
                               scale_factor: int | None = None) -> dict:
    """Schema-aware deterministic OOD adversarial variant across all 5 Valkyrie buckets."""
    rng = random.Random(seed)
    data = copy.deepcopy(tiny_data)
    scale_fn, _, limit = _profile(data)
    if bucket != "scale_up":
        if scale_fn is _scale_tour:
            return _tour_ood(data, bucket, seed)
        if scale_fn in (_scale_darp, _scale_deliveries, _scale_scenarios):
            return _spatial_ood(data, scale_fn, bucket, seed)
        if scale_fn is _scale_flow and bucket == "tight_cliff":
            return _safe_tight_cliff(data, schema, seed)

    if bucket == "degenerate":
        # Equal-cost symmetry and zero optional fees while preserving structural feasibility.
        sym_val = 1 + (abs(seed) % 5)
        def deg_fn(val, spec, key):
            low = key.lower()
            if low in ("fee", "express_fee", "rebate"):
                return _clamp_schema(0, spec)
            if _is_cost_key(key) and val > 0:
                const = sym_val if type(val) is int else float(sym_val)
                return _clamp_schema(const, spec)
            return val
        return _walk_transform(data, schema, "", deg_fn)

    if bucket == "numeric_scale":
        # Alternate 1e4x (large integer/float) and 1e-3x (for floats, or 100x for integer-only schemas).
        mult = 10000.0 if (seed % 2 == 0) else 1e-3
        def num_fn(val, spec, key):
            if _is_cost_key(key) and val != 0:
                is_int = spec.get("type") == "integer" or type(val) is int
                eff = 10000 if (is_int and mult >= 1.0) else (100 if is_int else mult)
                return _clamp_schema(val * eff, spec)
            return val
        return _walk_transform(data, schema, "", num_fn)

    if bucket == "density_extreme":
        if scale_fn is _scale_partition:
            return _scale_partition(data, seed, 1, dense=True)
        if scale_fn is _scale_flow:
            n = data["network"]["num_nodes"]
            data["network"]["num_arcs"] = math.ceil(0.75 * n * (n - 1))
            return _scale_flow(data, seed, 1)
        # Even seeds: sparse (<5% active demand/weights where non-critical); odd seeds: dense (>60% active).
        sparse = (seed % 2 == 0)
        def dens_fn(val, spec, key):
            if key == "weights" and "budget" in data:
                # The all-ones dense case can already be reserved by the degenerate bucket.
                # Vary the excess on retries while keeping every sparse item over budget.
                budget = data["budget"]
                weight = budget + rng.randint(1, max(1, int(budget))) if sparse else 1
                return _clamp_schema(weight, spec)
            if _is_demand_key(key):
                if sparse:
                    return _clamp_schema(val if rng.random() < 0.05 else 0, spec)
                if val == 0 and rng.random() < 0.7:
                    return _clamp_schema(1, spec)
                return _clamp_schema(max(val, 1) * (1 + (rng.random() < 0.3)), spec)
            return val
        variant = _walk_transform(data, schema, "", dens_fn)
        # Ensure at least one nonzero demand/arrival count so instances are not vacuously empty
        if isinstance(variant.get("arrivals"), list) and variant["arrivals"]:
            if all(sum(a.get("counts", [])) == 0 for a in variant["arrivals"]):
                if variant["arrivals"][0].get("counts"):
                    variant["arrivals"][0]["counts"][0] = 1
        return variant

    if bucket == "tight_cliff":
        # Tighten slack conservatively (1.01x-1.05x) by reducing capacity or nudging demand upward.
        # Callers that cannot certify feasibility must use _safe_tight_cliff instead.
        tight_factor = rng.uniform(0.92, 0.98)
        step = 1 + (abs(seed) % 2)
        def tight_fn(val, spec, key):
            if _is_cap_key(key) and val > 1:
                is_int = spec.get("type") == "integer" or type(val) is int
                if is_int:
                    reduced = min(val - 1, int(math.floor(val * tight_factor)))
                    return _clamp_schema(max(1, reduced), spec)
                return _clamp_schema(max(1e-6, val * tight_factor), spec)
            return val
        variant = _walk_transform(data, schema, "", tight_fn)
        # Also nudge one demand/cost field by seed-dependent delta so dev and held-out stay distinct.
        bumped = False
        def nudge_fn(val, spec, key):
            nonlocal bumped
            if not bumped and (_is_demand_key(key) or _is_cost_key(key)) and val > 0:
                bumped = True
                is_int = spec.get("type") == "integer" or type(val) is int
                return _clamp_schema(val + step if is_int else val * (1.0 + 0.02 * step), spec)
            return val
        return _walk_transform(variant, schema, "", nudge_fn)

    # bucket == "scale_up": true structural scale-up (never raw identical tiling)
    # A development draw may already be large. Preserve the original multipliers
    # and scale labels for callers starting from public examples.
    expansion = scale_factor if scale_factor is not None else 3 + (seed % 3)
    if {"days", "items", "demand", "cold_capacity"}.issubset(data.keys()):
        return _scale_stocksim_tree(data, rng, scale_items=expansion)
    if {"fleet_size", "capacity", "arrivals", "routes"}.issubset(data.keys()):
        return _scale_lmts_routes(data, rng, factor=expansion)
    factor = scale_factor if scale_factor is not None else min(max(5, limit), 8)
    if scale_fn is not None:
        return scale_fn(data, seed, factor)
    scaled = _scale(data, schema, seed, "large" if scale_factor is not None else "medium", factor)
    # Perturb cost/demand entries slightly so scaled copies are structurally distinct, not raw tiles.
    def jitter_fn(val, spec, key):
        if (_is_cost_key(key) or _is_demand_key(key)) and val > 0:
            jittered = val * rng.uniform(0.85, 1.25)
            if scale_factor is not None and type(val) is int:
                jittered = round(jittered)
            return _clamp_schema(jittered, spec)
        return val
    return _walk_transform(scaled, schema, "", jitter_fn)



def _generator_accepts_regime(source: str) -> bool:
    """True only when generate() declares a regime parameter."""
    try:
        tree = __import__("ast").parse(source)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, __import__("ast").FunctionDef) and node.name == "generate":
            names = [a.arg for a in node.args.args + node.args.kwonlyargs]
            return "regime" in names
    return False


def certify_nagy(problem: Problem, data: dict, timeout: int = 30, *, check_duration: bool = False) -> None:
    """Validate the published schema, all rounded distances and an explicit feasible route set."""
    example = json.loads(_tiny(problem).path.read_bytes())
    _validate(data, _schema(json.loads(problem.text("instance_schema.json")), example))
    _validate_relations(example, data)
    # Only stress draws enforce duration. The published checker ignores the original CMT10 fields.
    if check_duration and "max_route_time" in data:
        longest = 2 * (max(data["distance_matrix"][0]) + data["service_time"])
        if longest > data["max_route_time"]:
            raise ValueError("Singleton exceeds route duration")
    if not _checker_accepts(problem, data, nagy2015.witness(data), timeout):
        raise ValueError("Published checker did not certify the generated Nagy instance")


@dataclass(frozen=True)
class _NagyDraw:
    bucket: str
    n: int
    capacity: int
    demand_set: str
    clustered: bool = False
    duration: bool = False

    def generate(self, seed: int) -> dict:
        return nagy2015.generate(seed, "tiny" if self.n == 10 else "large", development={
            "num_customers": self.n, "vehicle_capacity": self.capacity,
            "demand_set": self.demand_set, "clustered": self.clustered, "duration": self.duration,
            "collinear": self.bucket == "degenerate",
            "coordinate_scale": 10 if self.bucket == "numeric_scale" else 1,
        })


def _nagy_ood_suite(problem, dev_root, held_root, seed, reserved, previous, *, expand_development):
    """Keep one pair per replay bucket. Agent runs also exercise the wider practice panel."""
    practice = [
        _NagyDraw("degenerate", 10, 200, "set3"),
        _NagyDraw("scale_up", 995, 300, "set1"),
        _NagyDraw("density_extreme", 400, 160, "set2", clustered=True, duration=True),
        _NagyDraw("tight_cliff", 10, 100, "set2"),
        _NagyDraw("numeric_scale", 10, 200, "set1"),
    ]
    if expand_development:
        practice.extend([
            _NagyDraw("density_extreme", 300, 320, "set1", clustered=True),
            _NagyDraw("tight_cliff", 320, 100, "set1", duration=True),
            _NagyDraw("tight_cliff", 350, 160, "set2"),
            _NagyDraw("numeric_scale", 375, 240, "set1", clustered=True, duration=True),
            _NagyDraw("density_extreme", 450, 200, "set3", clustered=True),
            _NagyDraw("numeric_scale", 500, 200, "set3", duration=True),
            _NagyDraw("scale_up", 960, 160, "set2", clustered=True, duration=True),
            _NagyDraw("scale_up", 1000, 200, "set3"),
        ])
    frozen = [
        _NagyDraw("degenerate", 220, 200, "set3"),
        _NagyDraw("scale_up", 995, 160, "set2", clustered=True),
        _NagyDraw("density_extreme", 420, 300, "set1", clustered=True),
        _NagyDraw("tight_cliff", 320, 120, "set2", duration=True),
        _NagyDraw("numeric_scale", 500, 240, "set1", duration=True),
    ]
    suite = OodSuite(mode="builtin", buckets={b: [] for b in OOD_BUCKETS})
    for split, specs, root, group, seeds in (
        ("heldout", frozen, held_root, suite.held_out, range(90_000_000, 99_000_000)),
        ("dev", practice, dev_root, suite.dev, range(1_000_000, 9_000_000)),
    ):
        rng = random.Random(f"ood/nagy2015/{split}/{seed}")
        # Reserve a disjoint block of retries per slot so a collision never shifts other draws.
        attempts = 16
        draws = rng.sample(seeds, len(specs) * attempts)
        for spec, retries in zip(specs, batched(draws, attempts), strict=True):
            for draw in retries:
                data = spec.generate(draw)
                digest = _digest(data)
                if digest in reserved or digest in previous:
                    continue
                certify_nagy(problem, data, check_duration=True)
                reserved.add(digest)
                name = f"ood_{spec.bucket}_{split}_s{draw}"
                path = root / f"{name}.json"
                path.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
                group.append(Instance(name, path))
                suite.buckets[spec.bucket].append(name)
                break
            else:
                raise ValueError(f"Unable to generate distinct Nagy {split} content within the retry budget")
    return suite


def _inventory_pair(problem, source, schema, tiny, seeds, forbidden, timeout, baseline):
    """Certify both independent draws in memory before publishing either one."""
    if not source or not problem.checker.is_file():
        raise SynthesisError("Inventory scale_up requires a large generator and checker")
    pair = []
    for seed in seeds:
        for attempt in range(4):
            draw = seed + 17 * attempt
            try:
                base = _call_generate(source, draw, "large", timeout, regime="scale_up")
                data = inventory_tree.expand_tree(base, random.Random(f"inventory-v1/{draw}"), baseline)
                _validate(data, schema)
                _validate_relations(tiny, data)
                actual = inventory_tree.shape(data)
                inventory_tree.require_growth(actual, baseline)
                if problem.slug == "stocksim2026":
                    inventory_tree.require_growth(actual)
                digest = _digest(data)
                if digest in forbidden or not _checker_accepts(problem, data, perishable.witness(data), timeout):
                    continue
            except _SYNTHESIS_ERRORS:
                continue
            forbidden.add(digest)
            pair.append((draw, data, digest))
            break
        else:
            raise SynthesisError("Inventory scale_up missing fresh certified growth on both axes")
    return pair


def synthesize_ood_suite(
    problem: Problem,
    out_dir: Path,
    *,
    backend: Backend | None = None,
    seed: int = 42,
    timeout: int = 10,
    dev_dir: Path | None = None,
    held_out_dir: Path | None = None,
    gen_source: str | None = None,
    witness_source: str | None = None,
    reserved_digests: set[bytes] | None = None,
    previous_digests: set[bytes] | None = None,
    expand_development: bool = False,
    inventory_baseline: inventory_tree.Shape | None = None,
) -> OodSuite:
    """Build a 5-bucket adversarial OOD stress suite split into disjoint dev + frozen held-out sets.

    Works on ANY unseen problem (including stocksim2026, wang2019_lmts, and all Stage-1 problems).
    Never silently swallows synthesis errors: records exact mode, llm_succeeded flag, and warnings.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_root = Path(dev_dir) if dev_dir is not None else out_dir / "dev"
    held_root = Path(held_out_dir) if held_out_dir is not None else out_dir / "heldout"
    dev_root.mkdir(parents=True, exist_ok=True)
    held_root.mkdir(parents=True, exist_ok=True)

    tiny = _tiny(problem)
    tiny_data = json.loads(tiny.path.read_text(encoding="utf-8"))
    reserved = {_digest(tiny_data)} | (reserved_digests or set())
    previous = previous_digests or set()
    if problem.slug == "nagy2015":
        reserved.update(_digest(json.loads(i.path.read_bytes())) for i in problem.instances if i.public and i != tiny)
        suite = _nagy_ood_suite(problem, dev_root, held_root, seed, reserved, previous,
                                expand_development=expand_development)
        if reserved_digests is not None:
            reserved_digests.update(reserved)
        return suite

    raw_schema = json.loads(problem.text("instance_schema.json") or "{}")
    schema = _schema(raw_schema, tiny_data)
    suite = OodSuite(buckets={b: [] for b in OOD_BUCKETS})

    def duplicate(digest, split):
        return digest in reserved or (split == "heldout" and digest in previous)

    # Attempt LLM witness-certified generator synthesis when a backend is supplied.
    if gen_source is None:
        gen_source = None
    if witness_source and gen_source is None:
        gen_source = witness_source
    if gen_source is not None and re.search(r"(?m)^def witness\(", gen_source):
        suite.witness_source = gen_source
        suite.llm_succeeded = True
        suite.mode = "llm_witness"
    elif backend is not None and problem.slug not in generators.KINDS and gen_source is None:
        try:
            gen_path = synthesize_generator(problem, out_dir / "llm", backend=backend, seed=seed, timeout=timeout)
            src = gen_path.read_text(encoding="utf-8")
            suite.generator_path = gen_path
            if re.search(r"(?m)^def witness\(", src):
                suite.witness_source = src
                suite.llm_succeeded = True
                suite.mode = "llm_witness"
                gen_source = src
            else:
                suite.warnings.append("LLM generator omitted def witness(data); supplementing with schema-aware OOD suite.")
        except SynthesisError as exc:
            suite.warnings.append(f"LLM generator synthesis failed ({exc}); using deterministic schema-aware OOD fallback.")

    use_llm_generate = bool(gen_source) and _generator_accepts_regime(gen_source)
    if gen_source and not use_llm_generate:
        suite.warnings.append("Synthesized generator ignores regime or is witness-only; using deterministic per-bucket variants.")
    llm_digests_by_bucket: dict[str, set] = {b: set() for b in OOD_BUCKETS}

    def _produce(bucket: str, split: str, idx_seed: int) -> dict | None:
        if use_llm_generate and gen_source is not None:
            try:
                scale = "large" if split == "heldout" else "medium"
                item = _call_generate(gen_source, idx_seed, scale, timeout, regime=bucket)
                _validate(item, schema)
                _validate_relations(tiny_data, item)
                digest = _digest(item)
                if split == "heldout" and digest in previous:
                    return None  # Retry with a fresh seed.
                reused = any(digest in llm_digests_by_bucket[other] for other in OOD_BUCKETS if other != bucket)
                if reused or digest in reserved:
                    suite.warnings.append(
                        f"LLM generate({bucket}/{split}) ignored regime or repeated another bucket; "
                        "falling back to deterministic variant."
                    )
                else:
                    llm_digests_by_bucket[bucket].add(digest)
                    return item
            except _SYNTHESIS_ERRORS as exc:
                suite.warnings.append(f"LLM generate({bucket}/{split}) failed ({exc}); falling back to deterministic variant.")
        try:
            item = _deterministic_ood_variant(tiny_data, schema, bucket, idx_seed)
            _validate(item, schema)
            _validate_relations(tiny_data, item)
            return item
        except _SYNTHESIS_ERRORS as exc:
            suite.warnings.append(f"Deterministic OOD variant failed for {bucket}/{split}: {exc}")
            return None

    # Use separate ranges even when two split seeds differ by exactly the old dev/held offset.
    rng = random.Random(f"ood/{problem.slug}/{seed}")
    held_seed = rng.randrange(90_000_000, 99_000_000)
    dev_seed = rng.randrange(1_000_000, 9_000_000)
    inventory = perishable.supports(tiny_data)
    if problem.slug == "stocksim2026" and not inventory:
        raise SynthesisError("Missing inventory scale_up contract")
    for b_idx, bucket in enumerate(OOD_BUCKETS):
        if inventory and bucket == "scale_up":
            baseline = inventory_baseline
            if baseline is None:
                if problem.slug == "stocksim2026":
                    baseline = inventory_tree.ORDINARY
                elif gen_source:
                    baseline = inventory_tree.shape(_call_generate(gen_source, dev_seed + 991, "large", timeout))
                else:
                    raise SynthesisError("Cannot establish ordinary inventory scale")
            seeds = (held_seed + b_idx * 100, dev_seed + b_idx * 100)
            pair = _inventory_pair(problem, gen_source, schema, tiny_data, seeds, reserved | previous, timeout, baseline)
            for (draw, data, digest), (split, root, group) in zip(
                    pair, (("heldout", held_root, suite.held_out), ("dev", dev_root, suite.dev)), strict=True):
                name = f"ood_{bucket}_{split}_s{draw}"
                dest = root / f"{name}.json"
                with dest.open("x") as stream:
                    json.dump(data, stream, sort_keys=True, allow_nan=False)
                group.append(Instance(name=name, path=dest, is_public=False))
                suite.buckets[bucket].append(name)
                reserved.add(digest)
            continue
        for split, root, group, base_seed in (
            ("heldout", held_root, suite.held_out, held_seed + b_idx * 100),
            ("dev", dev_root, suite.dev, dev_seed + b_idx * 100),
        ):
            chosen = None
            for attempt in range(4):
                draw_seed = base_seed + attempt * 17
                cand = _produce(bucket, split, draw_seed)
                if cand is None:
                    continue
                certified = _certify_ood_instance(
                    problem, cand, witness_source=suite.witness_source, timeout=timeout,
                )
                if certified is False:
                    suite.warnings.append(
                        f"Rejected uncertified/infeasible OOD {bucket}/{split} candidate."
                    )
                    continue
                if certified is None and bucket == "tight_cliff":
                    cand = _safe_tight_cliff(tiny_data, schema, draw_seed)
                    try:
                        _validate(cand, schema)
                        _validate_relations(tiny_data, cand)
                    except _SYNTHESIS_ERRORS as exc:
                        suite.warnings.append(f"Safe tight_cliff failed for {split}: {exc}")
                        continue
                digest = _digest(cand)
                if not duplicate(digest, split):
                    reserved.add(digest)
                    chosen = cand
                    break
            # Only tight_cliff may use the feasibility-preserving tight-cliff fallback.
            if chosen is None and bucket == "tight_cliff":
                draw_seed = base_seed + 91 + b_idx
                safe = _safe_tight_cliff(tiny_data, schema, draw_seed)
                try:
                    _validate(safe, schema)
                    _validate_relations(tiny_data, safe)
                except _SYNTHESIS_ERRORS as exc:
                    suite.warnings.append(f"Safe tight_cliff failed for {split}: {exc}")
                    continue
                if not duplicate(_digest(safe), split):
                    chosen = safe
                    reserved.add(_digest(safe))
                    suite.warnings.append(f"Used feasibility-preserving tight_cliff fallback for {split}.")
            if chosen is None:
                continue
            name = f"ood_{bucket}_{split}_s{draw_seed}"
            dest = root / f"{name}.json"
            dest.write_text(json.dumps(chosen, sort_keys=True, allow_nan=False), encoding="utf-8")
            group.append(Instance(name=name, path=dest, is_public=False))
            suite.buckets[bucket].append(name)

    suite.unavailable_buckets = [bucket for bucket, names in suite.buckets.items() if len(names) != 2]
    if suite.unavailable_buckets:
        suite.warnings.append(
            "OOD buckets structurally unavailable: " + ", ".join(suite.unavailable_buckets)
        )
    if not suite.llm_succeeded:
        suite.mode = "builtin" if problem.slug in generators.KINDS else "schema_fallback"
    if reserved_digests is not None:
        reserved_digests.update(reserved)
    return suite
