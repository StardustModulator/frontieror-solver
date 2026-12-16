import importlib.util
import json
import subprocess
import sys

import pytest

from forlab import paths
from forlab.generators import KIND_GENERIC, KIND_TESTING, make, module
from forlab.problems import load_problem
from forlab.sandbox import run_checker


@pytest.mark.parametrize("kind", KIND_GENERIC)
@pytest.mark.parametrize("size", ["tiny", "small"])
def test_generic_generators(kind, size):
    m = module(kind)
    a, b = make(kind, 5, size), make(kind, 5, size)
    assert a == b, "generators must be deterministic"
    json.dumps(a)
    ok, obj, v = m.evaluate(a, m.baseline(a))
    assert ok, v


def _has(slug):
    return importlib.util.find_spec(f"forlab.generators.{slug}") is not None


@pytest.mark.parametrize("slug", KIND_TESTING)
@pytest.mark.parametrize("size", ["tiny", "small"])
def test_testing_generators_checkable(slug, size, tmp_path):
    if not _has(slug):
        pytest.skip(f"no generator for {slug}")
    fallback = paths.ROOT / "fallbacks" / slug / "solve.py"
    if not fallback.exists():
        pytest.skip(f"no fallback for {slug}")
    inst = make(slug, 11, size)
    assert inst == make(slug, 11, size)
    ip = tmp_path / "instance.json"
    ip.write_text(json.dumps(inst))
    sp = tmp_path / "solution.json"
    subprocess.run([sys.executable, str(fallback), "--problem", slug, "--instance", str(ip), "--output", str(sp),
                    "--time-limit", "10"], check=True, cwd=fallback.parent, timeout=60, capture_output=True)
    r = run_checker(load_problem(slug).checker, ip, sp)
    assert r.feasible, r.violations[:5]


@pytest.mark.parametrize("slug", KIND_TESTING)
def test_generated_schema_keys_match_benchmark(slug):
    if not _has(slug):
        pytest.skip(f"no generator for {slug}")
    ref = json.loads(load_problem(slug).instance("tiny_instance").path.read_text())
    gen = make(slug, 3, "tiny")
    schema = json.loads((load_problem(slug).root / "instance_schema.json").read_text())
    for key in schema:
        if key in ref:
            assert key in gen, f"{slug}: generated instance misses {key}"
