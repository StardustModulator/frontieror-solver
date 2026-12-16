import textwrap
from pathlib import Path

import pytest

ARGS = '''import argparse, json, os, sys, time
p = argparse.ArgumentParser()
for n in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(n, required=True)
a = p.parse_args()
'''


@pytest.fixture
def make_algo(tmp_path):
    def _make(body: str, name: str = "algo") -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "solve.py").write_text(ARGS + textwrap.dedent(body))
        return d
    return _make
