"""Agent shells must find the interpreter that has the solver packages, even through a login shell."""

import os
import subprocess
import sys
from pathlib import Path

from forlab import paths
from forlab.agent import backends, loop, prompts
from forlab.agent.loop import AgentConfig


def test_solver_env_exposes_active_interpreter():
    env = backends.solver_env({"PATH": "/usr/bin:/bin"})
    venv_bin = str(Path(sys.executable).parent)
    assert env["PATH"].split(os.pathsep)[0] == venv_bin
    assert env["FORLAB_PYTHON"] == sys.executable
    assert Path(env["BASH_ENV"]).is_file()
    if (Path(sys.executable).parent.parent / "pyvenv.cfg").is_file():
        assert env["VIRTUAL_ENV"] == str(Path(sys.executable).parent.parent)


def test_login_shell_keeps_solver_interpreter():
    env = backends.solver_env()
    proc = subprocess.run(["/bin/bash", "-lc", "command -v python3"], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert Path(proc.stdout.strip()).parent == Path(sys.executable).parent


def test_run_cli_passes_solver_env(tmp_path, monkeypatch):
    seen = {}
    real = subprocess.Popen

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    backends._run_cli(["/bin/bash", "-lc", "command -v python3"], tmp_path, 30)
    assert seen["env"]["FORLAB_PYTHON"] == sys.executable
    assert "BASH_ENV" in seen["env"]


def test_prompt_names_solver_interpreter(tmp_path):
    named = prompts.local_python()
    assert Path(named).is_file() and os.access(named, os.X_OK)
    proc = subprocess.run([named, "-c", "import sys; print(sys.prefix)"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert Path(proc.stdout.strip()) == Path(sys.prefix)
    text = prompts.TASK.format(
        slug="x", sizes="", quick_limit=5, seed_note="", time_limit=10, packages=prompts.PACKAGES,
        python=named, direction="min", description="", instance_schema="", solution_schema="")
    scrubbed = text.replace(str(paths.ROOT.resolve()), "[repo]")
    assert named in scrubbed and "[repo]" not in named
    assert f"{named} quicktest.py" in scrubbed


def test_split_seed_defaults_and_cli(monkeypatch):
    assert AgentConfig().split_seed == 42
    from forlab import cli

    captured = {}

    def fake_run(slug, cfg):
        captured["seed"] = cfg.split_seed
        return {"slug": slug}

    monkeypatch.setattr(loop, "run_agent", fake_run)
    cli.main(["agent", "nagy2015", "--backend", "mock", "--split-seed", "7"])
    assert captured["seed"] == 7
    cli.main(["agent", "nagy2015", "--backend", "mock"])
    assert captured["seed"] == 42
