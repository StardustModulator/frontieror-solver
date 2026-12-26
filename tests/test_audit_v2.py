"""Static submission checks and provenance of the exact ZIP produced by blend."""

import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest
from test_blend import write_reports

from forlab import paths
from forlab.agent.loop import save_algorithm
from forlab.audit import audit_dir, audit_solve_ast, audit_zip
from forlab.blend import blend, main

FLAGS = ("--problem", "--instance", "--output", "--time-limit")
CLI = f"""import argparse
parser = argparse.ArgumentParser()
for flag in {FLAGS!r}:
    parser.add_argument(flag)
parser.parse_args()
"""


@pytest.mark.parametrize("module", ["gurobipy", "cplex", "docplex", "xpress", "mosek", "hexaly"])
@pytest.mark.parametrize("statement", ["import math, {module} as solver", "from {module}.model import Model as M"])
def test_commercial_solver_imports(module, statement):
    source = "def solve():\n    " + statement.format(module=module) + "\n" + CLI
    (problem,) = audit_solve_ast(source, "p/solve.py")
    assert (problem["file"], problem["line"]) == ("p/solve.py", 2)
    assert "commercial solver" in problem["error"] and module in problem["error"]


@pytest.mark.parametrize("module", ["socket", "requests", "urllib", "http.client", "httpx", "aiohttp"])
@pytest.mark.parametrize("statement", ["import {module} as net", "from {module} import *"])
def test_network_imports_even_in_a_stub(module, statement):
    (problem,) = audit_solve_ast(statement.format(module=module))
    assert (problem["file"], problem["line"]) == ("solve.py", 1)
    assert "network" in problem["error"] and module in problem["error"]


@pytest.mark.parametrize(
    "statement",
    [
        "from http import HTTPStatus, client as net",
        "from urllib.request import urlopen",
        "import requests.sessions",
    ],
)
def test_network_submodules(statement):
    (problem,) = audit_solve_ast(statement)
    assert "network" in problem["error"]


@pytest.mark.parametrize(
    "source",
    [
        "import highspy, ortools",
        "from ortools.sat.python import cp_model\ndef helper():\n    import highspy as hs",
        "def helper():\n    from highspy import Highs\nimport ortools.constraint_solver",
    ],
)
def test_incompatible_imports_in_either_order_and_nested_scopes(source):
    (problem,) = audit_solve_ast(source + "\n" + CLI)
    assert "highspy" in problem["error"] and "ortools" in problem["error"]
    assert problem["line"] == len(source.splitlines())


def test_names_in_comments_strings_and_unrelated_imports_are_harmless():
    source = """# import socket, highspy, ortools, gurobipy from /workspace/local
message = 'from urllib import request'
import requests_cache, highspy_helpers, ortools, gurobipy_stub
from http import HTTPStatus
from . import socket
"""
    assert not audit_solve_ast(source + CLI)


@pytest.mark.parametrize("flag", FLAGS)
def test_cli_needs_all_four_exact_flag_literals(flag):
    source = CLI.replace(flag, flag + "-extra") + f"# parser.add_argument({flag!r})\n"
    (problem,) = audit_solve_ast(source)
    assert "CLI" in problem["error"] and flag in problem["error"]
    assert all(other not in problem["error"] for other in FLAGS if other != flag)


@pytest.mark.parametrize(
    "source",
    [
        "def solve():\n    pass",
        "import argparse\np = argparse.ArgumentParser()",
        "import sys\nargs = sys.argv[1:]",
        "x = 1\ny = 2\nprint(x + y)",
    ],
)
def test_missing_entire_cli_on_nontrivial_solvers(source):
    (problem,) = audit_solve_ast(source)
    assert all(flag in problem["error"] for flag in FLAGS)


@pytest.mark.parametrize("source", ["import helper", "print(1)", "x = 2", CLI])
def test_stubs_and_a_complete_cli_pass(source):
    assert audit_solve_ast(source) == []


@pytest.mark.parametrize(
    "literal",
    [
        "'/workspace/private/input.json'",
        "b'/workspace/private'",
        "f'/workspace/{slug}/input'",
        r"'\x2fworkspace/' 'private'",
    ],
)
def test_workspace_path_error_omits_literal_contents(literal):
    (problem,) = audit_solve_ast(f"# input\npath = {literal}")
    assert problem["line"] == 2 and "/workspace/" in problem["error"]
    assert "private" not in str(problem)


def test_solve_compile_validation_and_encoding():
    assert audit_solve_ast(b"# coding: latin-1\nx = '\xe9'\n") == []
    for source in ("x = 1\nreturn x", "x = 1\ndef broken(:", b"x = 1\ny = '\xff'"):
        (problem,) = audit_solve_ast(source)
        assert problem["line"] == 2 and "does not compile" in problem["error"]


def test_zip_and_directory_check_each_solve_independently(tmp_path):
    files = {
        "p/solve.py": "import ortools\n" + CLI,
        "q/solve.py": "import highspy\n" + CLI,
        "q/helper.py": "def helper(): pass\n",
        "q/nested/solve.py": "from http import client\n",
        "r/solve.py": "import cplex\npath = '/workspace/out'\n" + CLI.replace("--output", "--out"),
    }
    archive = tmp_path / "submission.zip"
    root = tmp_path / "solvers"
    with zipfile.ZipFile(archive, "w") as z:
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)
            z.writestr(name, data)
    for result in (audit_zip(archive, ["p", "q", "r"]), audit_dir(root)):
        assert not result["passed"]
        assert result["python_files"] == {"p": 1, "q": 3, "r": 1}
        problems = result["problems"]
        assert Counter(p["file"] for p in problems) == {"q/nested/solve.py": 1, "r/solve.py": 3}
        for text in ("http.client", "cplex", "/workspace/", "--output"):
            assert any(text in p["error"] for p in problems)
    assert audit_dir(root / "p")["passed"]
    assert audit_dir(root, ["q"])["problems"][0]["file"] == "q/nested/solve.py"


def _audit_both(tmp_path, files):
    root = tmp_path / "round"
    archive = tmp_path / "submission.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, source in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
            z.writestr(name, source)
    return audit_dir(root), audit_zip(archive)


@pytest.mark.parametrize(
    "statement, blocked",
    [
        ("import subprocess as sp", "subprocess"),
        ("from subprocess import run", "subprocess"),
        ("import os as shell\nshell.system('echo')", "os.system"),
        ("os.popen('echo')", "os.popen"),
        ("from os import popen as open_pipe", "os.popen"),
        ("from os import system as run", "os.system"),
        ("import os as shell\ngetattr(shell, 'system')('echo')", "os.system"),
        ("from os import *\nsystem('echo')", "wildcard import from os"),
        ("__import__('socket')", "__import__"),
        ("__builtins__['__import__']('socket')", "__import__"),
        ("import builtins as b\nb.__import__('socket')", "__import__"),
        ("from importlib import import_module as load", "importlib.import_module"),
        ("import importlib as lib\nlib.import_module('math')", "importlib.import_module"),
        ("from urllib.request import urlopen", "network"),
        ("import gurobipy", "commercial solver"),
        ("path = '/workspace/private'", "/workspace/"),
    ],
)
def test_helper_ast_bans_without_cli_requirement(tmp_path, statement, blocked):
    helper = "p/nested/helper.py"
    files = {"p/solve.py": CLI, helper: "import argparse\ndef parse(): return argparse.ArgumentParser()\n" + statement}
    for report in _audit_both(tmp_path, files):
        assert not report["passed"]
        (problem,) = report["problems"]
        assert problem["file"] == helper and blocked in problem["error"]
    assert any(blocked in p["error"] for p in audit_solve_ast(statement + "\n" + CLI))


def test_cross_file_imports_grouped_per_slug(tmp_path):
    files = {
        "p/solve.py": "import highspy as highs\n" + CLI,
        "q/solve.py": CLI,
        "p/pkg/helper.py": "from ortools.sat.python import cp_model",
        "q/helper.py": "import ortools\nimport argparse\np = argparse.ArgumentParser()\np.parse_args()",
    }
    for report in _audit_both(tmp_path, files):
        assert not report["passed"]
        (problem,) = report["problems"]
        assert problem["file"].startswith("p/") and problem["line"] == 1
        assert "highspy" in problem["error"] and "ortools" in problem["error"]


def test_helper_can_use_argparse_without_solver_flags(tmp_path):
    files = {"p/solve.py": CLI, "p/helper.py": "import argparse\np = argparse.ArgumentParser()\np.parse_args()"}
    for report in _audit_both(tmp_path, files):
        assert report["passed"]


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """The reports select first/p and second/q. Only those folders need records."""
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "helper.py").write_text("value = 1\n")
    for root, slug in (("one", "p"), ("two", "q")):
        (candidate / "solve.py").write_text(f"# {slug}\n" + CLI)
        save_algorithm(slug, candidate, tmp_path / root, {"workflow": "forlab.agent.loop"})
        baseline = tmp_path / "baselines" / slug
        baseline.mkdir(parents=True)
        (baseline / "solve.py").write_text(CLI)
    return tmp_path


def _run(root, first="one", second="two", *, manual=False):
    write_reports(root, (first, second))
    return main(
        [
            str(root / "a.json"),
            str(root / "b.json"),
            "--first-root",
            first,
            "--second-root",
            second,
            "-o",
            str(root / "out.zip"),
            *(["--allow-stage1-manual"] if manual else []),
        ]
    )


def test_selected_roots_verified_independently(roots, capsys):
    assert _run(roots) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["provenance"]["matched_files"] == result["provenance"]["recorded_files"] == {"p": 2, "q": 2}
    assert result["provenance"]["stage1_manual"] == []
    # A missing or null entry must never silently exempt the other problem.
    for mapping in ({"p": roots / "one"}, {"p": roots / "one", "q": None}):
        audit = audit_zip(roots / "out.zip", ["p", "q"], provenance_root=mapping)
        assert not audit["passed"] and audit["problems"][0]["file"] == "q/provenance.json"


def test_unrelated_baselines_ancestor_does_not_exempt_a_generated_solver(roots, monkeypatch, capsys):
    repo = roots / "baselines/checkout"
    monkeypatch.setattr(paths, "ROOT", repo)
    (repo / "one/p").mkdir(parents=True)
    (repo / "one/p/solve.py").write_text(CLI)
    save_algorithm("q", roots / "candidate", repo / "two", {"workflow": "forlab.agent.loop"})
    assert _run(repo, manual=True) == 2
    assert "p/provenance.json" in capsys.readouterr().err
    assert not (repo / "out.zip").exists()


def test_unselected_baselines_need_no_override(roots):
    save_algorithm("p", roots / "candidate", roots / "two", {"workflow": "forlab.agent.loop"})
    write_reports(roots, ("baselines", "two"))
    first, second = [json.loads((roots / name).read_text()) for name in ("a.json", "b.json")]
    for instance in first["results"]:
        if not instance["public"]:
            instance["score"] = 0
    result = blend(first, second, Path("baselines"), Path("two"), 1.1, roots / "out.zip")
    assert result["provenance"]["matched_files"] == {"p": 2, "q": 2}


def test_blend_verifies_the_packed_bytes(roots, monkeypatch, capsys):
    from forlab.blend import _zip

    def substitute(members):
        return _zip(members | {"q/helper.py": b"value = 2\n"})

    monkeypatch.setattr("forlab.blend._zip", substitute)
    assert _run(roots) == 2
    assert "SHA256 differs" in capsys.readouterr().err
    assert not (roots / "out.zip").exists()


@pytest.mark.parametrize(
    "member, replacement, message",
    [
        ("one/p/solve.py", CLI, "SHA256 differs"),
        ("two/q/helper.py", "value = 2", "SHA256 differs"),
        ("two/q/extra.py", "value = 3", "extra"),
        ("one/p/provenance.json", "{}", "workflow"),
    ],
)
def test_blend_rejects_modified_or_unrecorded_files_before_writing(roots, capsys, member, replacement, message):
    (roots / member).write_text(replacement)
    assert _run(roots) == 2
    out, err = capsys.readouterr()
    assert not out and message in err
    assert not (roots / "out.zip").exists()


def test_blend_missing_record_fails_even_for_other_root_names(roots, capsys):
    (roots / "manual/p").mkdir(parents=True)
    (roots / "manual/p/solve.py").write_text(CLI)
    assert _run(roots, first="manual") == 2
    assert "p/provenance.json" in capsys.readouterr().err
    assert not (roots / "out.zip").exists()


@pytest.mark.parametrize("first, second, slug", [("baselines", "two", "p"), ("one", "baselines", "q")])
def test_manual_cli_opt_in_is_explicit_and_reported(roots, capsys, first, second, slug):
    assert _run(roots, first, second) == 2
    assert "--allow-stage1-manual" in capsys.readouterr().err
    assert not (roots / "out.zip").exists()
    assert _run(roots, first, second, manual=True) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["provenance"]["stage1_manual"] == [slug]
    assert result["provenance"]["matched_files"][slug] == 0
    assert any("Stage 1" in warning for warning in result["warnings"])
    with zipfile.ZipFile(roots / "out.zip") as z:
        assert z.read(f"{slug}/solve.py") == CLI.encode()


def test_abbreviated_option_cannot_enable_manual_mode(roots, capsys):
    write_reports(roots, ("baselines", "two"))
    argv = [str(roots / "a.json"), str(roots / "b.json"), "--first-root", "baselines", "--second-root", "two"]
    with pytest.raises(SystemExit) as exc:
        main([*argv, "-o", str(roots / "out.zip"), "--allow"])
    assert exc.value.code == 2 and "unrecognized arguments: --allow" in capsys.readouterr().err
    assert not (roots / "out.zip").exists()


def test_manual_opt_in_does_not_bypass_generated_provenance_or_ast(roots, capsys):
    (roots / "two/q/helper.py").write_text("value = 0")
    (roots / "baselines/p/solve.py").write_text("import socket")
    assert _run(roots, first="baselines", manual=True) == 2
    err = capsys.readouterr().err
    assert "q/helper.py" in err and "SHA256 differs" in err
    assert "p/solve.py" in err and "socket" in err
    assert not (roots / "out.zip").exists()


def test_baseline_root_alias_with_valid_record_still_requires_opt_in(roots):
    (roots / "alias").symlink_to(roots / "baselines")
    save_algorithm("p", roots / "candidate", roots / "baselines/variant", {"workflow": "forlab.agent.loop"})
    write_reports(roots, ("alias/variant", "two"))
    reports = [json.loads((roots / name).read_text()) for name in ("a.json", "b.json")]
    output = roots / "out.zip"
    with pytest.raises(ValueError, match="--allow-stage1-manual"):
        blend(*reports, Path("alias/variant"), Path("two"), 1.1, output)
    assert not output.exists()


DYNAMIC_CLI = """import argparse
parser = argparse.ArgumentParser()
for key in ('problem', 'instance', 'output'):
    parser.add_argument('--' + key, required=True)
parser.add_argument('--time-limit', type=float, required=True)
parser.parse_args()
"""


def test_cli_flags_built_from_literals_are_recognized(tmp_path):
    for report in _audit_both(tmp_path, {"p/solve.py": DYNAMIC_CLI}):
        assert report["passed"], report["problems"]
    fstring = DYNAMIC_CLI.replace("for key in ('problem', 'instance', 'output'):\n    parser.add_argument('--' + key, required=True)",
                                  "for key in ('problem', 'instance', 'output'):\n    parser.add_argument(f'--{key}', required=True)")
    assert fstring != DYNAMIC_CLI
    (tmp_path / "f").mkdir()
    for report in _audit_both(tmp_path / "f", {"p/solve.py": fstring}):
        assert report["passed"], report["problems"]


def test_cli_flags_missing_still_rejected_when_built_dynamically(tmp_path):
    partial = DYNAMIC_CLI.replace("('problem', 'instance', 'output')", "('problem', 'instance')")
    (tmp_path / "m").mkdir()
    for report in _audit_both(tmp_path / "m", {"p/solve.py": partial}):
        assert not report["passed"]
        assert any("missing required CLI flags: --output" in p["error"] for p in report["problems"])
