"""Public-packet synthesis and separation of tuning data from final comparisons.

Generated modules are standalone. Only the public example is sent to the backend.
Use the same sandbox-like harness as solver trials to test code before publishing it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import re
import subprocess
import tempfile
import warnings
from functools import wraps
from pathlib import Path

from forlab import generators, paths
from forlab.agent.backends import Backend
from forlab.problems import Instance, Problem
from forlab.sandbox import SOLUTION_MAX_BYTES, run_algorithm, run_checker

_SYNTHESIS_ERRORS = (OSError, ValueError, LookupError, TypeError, ArithmeticError, RuntimeError,
                     AttributeError, subprocess.TimeoutExpired)


class SynthesisError(ValueError):
    """No validated artifact is available. Callers may continue on existing cases."""


class _ProbeTimeout(SynthesisError):
    """Retry a timed-out probe at a smaller scale before giving up."""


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
    for name in ("sample_solution.json", "tiny_solution.json", "solution/tiny_solution.json"):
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


def _scale_partition(tiny, seed, factor):
    """Plant an exact partition, then sample unrelated sparse columns across all rows."""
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
        width = min(m - 1, max(2, len(rng.choice(old)) * factor))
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
            elif solver and (folder := paths.ROOT / "fallbacks" / solver).is_dir():
                run = run_algorithm(folder, problem.slug, path, time_limit=timeout, workdir=root / f"{size}-run")
                if run.status == "timeout":
                    raise _ProbeTimeout(f"{size}: witness solver timed out")
                if run.status != "ok":
                    raise ValueError(f"{size}: could not construct a feasible witness: {run.status}")
                witness = Path(run.solution_path)
            elif witness_source:
                solution = _trial(witness_source, instance, "module.witness(data)", timeout)
                witness = root / "probe.json"
                witness.write_text(json.dumps(solution, allow_nan=False))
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
                item = _trial(source, {"seed": trial_seed, "size": size}, "module.generate(**data)", timeout)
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
                other = _trial(source, {"seed": trial_seed + 1, "size": size}, "module.generate(**data)", timeout)
                if _digest(other) in seen:
                    raise ValueError(f"{size}: backend generated duplicate instances across seeds")
            examples[size] = item
            previous = growth
        if offsets:
            # Reproduce the checked files exactly when called later with the original seed.
            source += ('\n_generate = generate\ndef generate(seed, size="medium"):\n'
                       f'    return _generate(seed=seed + {offsets!r}.get(size, 0), size=size)\n')
        if from_backend and re.search(r"(?m)^def witness\(", source):
            _probe_published_checker(problem, tiny, examples, timeout, witness_source=source)
        else:
            _probe_published_checker(problem, tiny, examples, timeout)
        return source, examples

    examples = None
    if backend:
        try:
            instructions = (
                "Implement generate(seed: int, size: str = 'medium') -> dict. Preserve schema, ID relationships, "
                "feasibility and matrix dimensions. Generate distinct deterministic medium (5x) and large "
                f"({limit}x) instances relative to tiny_instance.json. Embed any data needed.")
            if problem.checker.is_file():
                instructions += " Also implement witness(instance: dict) -> dict giving a feasible solution for each input."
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
