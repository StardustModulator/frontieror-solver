"""Pluggable model backends for the agent loop.

- CodexBackend: Codex exec on stdin with workspace-write sandboxing by default.
- FailoverBackend: try a second provider once if the first call fails.
- ClaudeBackend: the Claude Code CLI in print mode, run inside the problem's work dir. Built-in tools are limited to
  Read/Write/Edit/Glob/Grep plus one Bash pattern (the work dir's quick self-test); acceptEdits lets it write only
  inside its cwd. User settings, hooks, plugins and MCP servers are not loaded (--setting-sources "" and
  --strict-mcp-config), so the run is reproducible and isolated from this machine's other configuration.
- MockBackend: never calls a model. Writes a deterministic solve.py (the problem's fallback if there is one). For
  tests and CI.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

from forlab import paths

CODEX_MODEL = "gpt-6.3-astra"
CODEX_EFFORT = "xhigh"
CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_EFFORT = "medium"

USAGE_LIMIT_PATTERNS = re.compile(
    r"usage limit|rate limit|rate_limit|limit reached|out of (extra )?usage|quota|\b429\b|overloaded_error|"
    r"credit balance is too low|hit your limit",
    re.IGNORECASE,
)


@dataclass
class BackendResult:
    text: str
    ok: bool
    usage_limited: bool = False
    session_id: str | None = None
    cost_usd: float | None = None
    error: str | None = None
    raw: dict = field(default_factory=dict)


class Backend:
    name = "base"
    model = None
    effort = None

    def run(self, prompt: str, workdir: Path, session_id: str | None = None, log_path: Path | None = None) -> BackendResult:
        raise NotImplementedError


def solver_python() -> Path:
    """The interpreter running forlab, i.e. the one with highspy/ortools/scipy installed.

    Not resolved: a venv's ``bin/python`` is a symlink to the base interpreter, whose own directory
    does not contain the venv's site-packages.
    """
    return Path(sys.executable)


def _runtime_dir() -> Path:
    root = Path(tempfile.gettempdir()).resolve()
    if root.is_relative_to(paths.ROOT.resolve()):
        root = Path("/tmp")
    folder = root / f"forlab-runtime-{os.getuid()}"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def _write_if_changed(path: Path, text: str, mode: int) -> None:
    try:
        if path.read_text() == text:
            path.chmod(mode)
            return
    except (OSError, UnicodeDecodeError):
        pass
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.chmod(mode)
    os.replace(tmp, path)


def solver_python_alias() -> Path:
    """Executable outside the repo that runs the solver interpreter (safe to name in scrubbed prompts)."""
    alias = _runtime_dir() / "forlab-python"
    target = shlex.quote(str(solver_python()))
    _write_if_changed(alias, f'#!/bin/sh\nexec {target} "$@"\n', 0o755)
    return alias


def _bash_env_script() -> Path:
    """BASH_ENV file that puts the solver interpreter's directory back in front of PATH.

    Codex runs commands as ``/bin/bash -lc``. A login shell re-reads /etc/profile, which resets PATH and
    drops the virtualenv, so ``python3`` became the system interpreter without highspy/ortools.
    """
    script = _runtime_dir() / "bash_env.sh"
    venv_bin = shlex.quote(str(solver_python().parent))
    text = (
        "# Written by forlab.agent.backends: restore the solver virtualenv after login profiles reset PATH.\n"
        'if [ -n "${FORLAB_PREV_BASH_ENV:-}" ] && [ -r "${FORLAB_PREV_BASH_ENV}" ] '
        '&& [ "${FORLAB_PREV_BASH_ENV}" != "${BASH_ENV:-}" ]; then\n'
        '    . "${FORLAB_PREV_BASH_ENV}"\n'
        "fi\n"
        f"_forlab_bin={venv_bin}\n"
        'case ":${PATH}:" in\n'
        '    *":${_forlab_bin}:"*) ;;\n'
        '    *) PATH="${_forlab_bin}:${PATH}"; export PATH ;;\n'
        "esac\n"
        "unset _forlab_bin\n"
    )
    _write_if_changed(script, text, 0o644)
    return script


def solver_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for agent CLIs so their shells find the interpreter that has the solver packages."""
    env = dict(os.environ if base is None else base)
    python = solver_python()
    venv_bin = str(python.parent)
    parts = [p for p in env.get("PATH", os.defpath).split(os.pathsep) if p and p != venv_bin]
    env["PATH"] = os.pathsep.join([venv_bin, *parts])
    if python.parent.name in ("bin", "Scripts") and (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    env["FORLAB_PYTHON"] = str(python)
    previous = env.get("BASH_ENV")
    script = str(_bash_env_script())
    if previous and previous != script:
        env["FORLAB_PREV_BASH_ENV"] = previous
    env["BASH_ENV"] = script
    return env


def _run_cli(cmd: list[str], workdir: Path, timeout_s: int, prompt: str | None = None) -> subprocess.CompletedProcess:
    """Give the CLI and any solver children a process group of their own."""
    proc = subprocess.Popen(cmd, cwd=workdir, env=solver_env(), start_new_session=True, text=True, errors="replace",
                            stdin=subprocess.PIPE if prompt is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = proc.communicate(input=prompt, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # The group exited between the deadline and the signal.
        finally:
            proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


class CodexBackend(Backend):
    """Only opt out of workspace sandboxing when the caller provides external isolation."""

    name = "codex"

    def __init__(self, model: str = CODEX_MODEL, reasoning_effort: str = CODEX_EFFORT,
                 timeout_s: int = 2400, codex_bin: str | None = None, *, bypass_sandbox: bool = False):
        self.model = model
        self.effort = self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.codex_bin = codex_bin or shutil.which("codex") or "/home/box/.local/bin/codex"
        self.bypass_sandbox = bypass_sandbox

    def command(self, session_id: str | None = None) -> list[str]:
        cmd = [self.codex_bin, "exec", "-m", self.model, "-c",
               f"model_reasoning_effort={json.dumps(self.reasoning_effort)}"]
        cmd += ["--dangerously-bypass-approvals-and-sandbox"] if self.bypass_sandbox else ["-s", "workspace-write"]
        cmd += ["--skip-git-repo-check", "--json"]
        if session_id:
            cmd += ["resume", session_id]
        return [*cmd, "-"]  # Keep potentially large prompts out of argv.

    @staticmethod
    def _reply(out: str, returncode: int) -> tuple[str, str | None, str | None]:
        """Extract the final answer and thread id without feeding tool output back into the loop."""
        thread_id = answer = failure = None
        for line in out.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            match event:
                case {"type": "thread.started", "thread_id": str(tid)}:
                    thread_id = tid
                case {"type": "item.completed", "item": {"type": "agent_message", "text": str(message)}}:
                    answer = message
                case {"type": "turn.failed", "error": {"message": str(message)}}:
                    failure = message
                case {"type": "turn.failed"}:
                    failure = failure or "codex turn failed"
                case {"type": "error", "message": str(message)} if returncode:
                    # Transient errors can be followed by a successful turn.
                    failure = message
        if answer is None and thread_id is None and failure is None:
            answer = out.strip()  # Also accept plain-text CLI wrappers.
        return answer or "", thread_id, failure

    @staticmethod
    def _log(path: Path, out: str | bytes | None, err: str | bytes | None) -> None:
        # TimeoutExpired can carry bytes even with text=True.
        def decode(value: str | bytes | None) -> str:
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""

        Path(path).write_text(decode(out) + ("\n--- stderr ---\n" + decode(err) if err else ""))

    def run(self, prompt: str, workdir: Path, session_id: str | None = None,
            log_path: Path | None = None) -> BackendResult:
        try:
            proc = _run_cli(self.command(session_id), workdir, self.timeout_s, prompt)
        except subprocess.TimeoutExpired as exc:
            if log_path:
                self._log(log_path, exc.stdout, exc.stderr)
            return BackendResult("", False, error=f"codex timed out after {self.timeout_s}s")
        except OSError as exc:
            return BackendResult("", False, error=f"could not start codex: {exc}")

        out, err = proc.stdout, proc.stderr
        if log_path:
            self._log(log_path, out, err)
        text, thread_id, failure = self._reply(out, proc.returncode)
        raw = {"returncode": proc.returncode}
        if not proc.returncode and failure is None:
            return BackendResult(text, True, session_id=thread_id, raw=raw)
        detail = failure or err.strip() or text
        error = f"codex exit code {proc.returncode}" if proc.returncode else "codex turn failed"
        if detail:
            error += f": {detail[-1000:]}"
        limited = any(USAGE_LIMIT_PATTERNS.search(s) for s in (failure or "", err, text))
        return BackendResult(text, False, usage_limited=limited, session_id=thread_id, error=error, raw=raw)


class ClaudeBackend(Backend):
    name = "claude"

    def __init__(self, model: str = CLAUDE_MODEL, effort: str = CLAUDE_EFFORT, timeout_s: int = 2400,
                 max_budget_usd: float | None = None, executable: str = "claude"):
        self.model, self.effort, self.timeout_s = model, effort, timeout_s
        self.max_budget_usd, self.executable = max_budget_usd, executable

    def command(self, prompt: str, session_id: str | None = None) -> list[str]:
        cmd = [self.executable, "-p", prompt, "--model", self.model, "--effort", self.effort,
               "--permission-mode", "acceptEdits", "--output-format", "json",
               "--tools", "Read,Write,Edit,Glob,Grep,Bash",
               "--allowed-tools", "Read", "Write", "Edit", "Glob", "Grep", "Bash(python3:*)",
               "Bash(python:*)", "Bash(ls:*)", "Bash(cat:*)", "Bash(head:*)", "Bash(wc:*)",
               "Bash(timeout:*)", "Bash(mkdir:*)", "Bash(cp:*)", "Bash(/usr/bin/time:*)",
               "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands"]
        if self.max_budget_usd:
            cmd += ["--max-budget-usd", str(self.max_budget_usd)]
        if session_id:
            cmd += ["--resume", session_id]
        return cmd

    def run(self, prompt, workdir, session_id=None, log_path=None) -> BackendResult:
        if shutil.which(self.executable) is None:
            return BackendResult("", False, error=f"{self.executable} not found on PATH")
        try:
            proc = _run_cli(self.command(prompt, session_id), workdir, self.timeout_s)
        except subprocess.TimeoutExpired:
            return BackendResult("", False, error=f"agent call timed out after {self.timeout_s}s")
        except OSError as exc:
            return BackendResult("", False, error=f"could not start claude: {exc}")
        out, err = proc.stdout, proc.stderr
        if log_path:
            Path(log_path).write_text(out + ("\n--- stderr ---\n" + err if err else ""))
        data: dict = {}
        try:
            data = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        except (json.JSONDecodeError, IndexError):
            data = {}
        text = str(data.get("result", "")) if data else out
        is_error = bool(data.get("is_error")) or proc.returncode != 0
        blob = " ".join([text if is_error else "", err, "" if data else out])
        usage = is_error and bool(USAGE_LIMIT_PATTERNS.search(blob))
        return BackendResult(text=text, ok=not is_error, usage_limited=usage, session_id=data.get("session_id"),
                             cost_usd=data.get("total_cost_usd"), raw={k: v for k, v in data.items() if k != "result"},
                             error=(blob.strip()[-1000:] or f"exit code {proc.returncode}") if is_error else None)


class FailoverBackend(Backend):
    """Try the primary once per new session. Keep a resumed session with the provider that created it."""

    name = "failover"

    def __init__(self, primary: Backend, fallback: Backend):
        self.primary, self.fallback = primary, fallback
        self.model, self.effort = primary.model, primary.effort
        self._fallback_sessions: set[str] = set()

    def run(self, prompt: str, workdir: Path, session_id: str | None = None,
            log_path: Path | None = None) -> BackendResult:
        def call(backend: Backend, sid: str | None, log: Path | None) -> BackendResult:
            self.model, self.effort = backend.model, backend.effort
            self.active_name = backend.name
            try:
                return backend.run(prompt, workdir, session_id=sid, log_path=log)
            except subprocess.TimeoutExpired as exc:
                return BackendResult("", False, error=f"{backend.name} timed out after {exc.timeout}s")
            except subprocess.CalledProcessError as exc:
                return BackendResult("", False, error=f"{backend.name} exit code {exc.returncode}")
            except OSError as exc:
                return BackendResult("", False, error=f"could not run {backend.name}: {exc}")

        if session_id and session_id in self._fallback_sessions:
            result = call(self.fallback, session_id, log_path)
        else:
            first = call(self.primary, session_id, log_path)
            if first.ok:
                return first
            # Session IDs are provider-specific. Preserve both attempts' logs.
            fallback_log = Path(log_path).with_suffix(".fallback.log") if log_path else None
            second = call(self.fallback, None, fallback_log)
            primary_error = first.error or f"{self.primary.name} failed"
            result = replace(second, raw={**second.raw, "primary_error": primary_error},
                             error=None if second.ok else f"{primary_error} / {second.error or 'fallback failed'}")
        if result.session_id:
            self._fallback_sessions.add(result.session_id)
        return result


class MockBackend(Backend):
    """Supply a deterministic fallback in CI.

    Single-session runs start with the fallback even when a seed was staged.
    Independent islands preserve seeds and parents and initialize empty workspaces.
    MOCK_USAGE_LIMIT simulates a usage limit.
    """

    name = "mock"
    model = "mock"
    effort = "none"

    def __init__(self, slug: str, *, initialize_session: bool = False):
        self.slug = slug
        self.initialize_session = initialize_session
        self.calls = 0

    def run(self, prompt, workdir, session_id=None, log_path=None) -> BackendResult:
        self.calls += 1
        if "MOCK_USAGE_LIMIT" in prompt:
            return BackendResult("You've hit your usage limit", False, usage_limited=True, error="usage limit")
        target = Path(workdir) / "candidate" / "solve.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or (self.initialize_session and session_id is None):
            src = paths.ROOT / "fallbacks" / self.slug / "solve.py"
            target.write_text(MOCK_WATCHDOG + (src.read_text() if src.exists() else STUB))
        if log_path:
            Path(log_path).write_text(f"mock call {self.calls}\n")
        return BackendResult(f"mock reply {self.calls}", True, session_id="mock-session", cost_usd=0.0)


MOCK_WATCHDOG = '''import os, sys, threading, time
def _watchdog():
    limit = float(sys.argv[sys.argv.index("--time-limit") + 1])
    time.sleep(max(0.1, limit - 0.5))
    os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()
'''


STUB = '''import argparse, json
p = argparse.ArgumentParser()
for n in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(n, required=True)
a = p.parse_args()
json.dump({"objective_value": 0}, open(a.output, "w"))
'''


def make_backend(kind: str | None = None, slug: str = "", model: str | None = None, effort: str | None = None,
                 timeout_s: int = 2400, max_budget_usd: float | None = None, *, name: str | None = None,
                 codex_bin: str | None = None, reasoning_effort: str | None = None, claude_bin: str = "claude",
                 bypass_sandbox: bool = False,
                 claude_model: str = CLAUDE_MODEL, claude_effort: str = CLAUDE_EFFORT) -> Backend:
    """Keep the loop's positional arguments and legacy name= keyword. Model and effort configure the primary."""
    kind = kind or name
    if kind == "mock":
        return MockBackend(slug)
    if kind == "claude":
        return ClaudeBackend(model or claude_model, effort or claude_effort, timeout_s, max_budget_usd, claude_bin)
    if kind in ("codex", "failover", "auto"):
        # The existing AgentConfig passes Claude defaults even when the caller only selects a different backend.
        if model == CLAUDE_MODEL:
            model = None
            if effort == CLAUDE_EFFORT:
                effort = None
        primary = CodexBackend(model or CODEX_MODEL, reasoning_effort or effort or CODEX_EFFORT, timeout_s, codex_bin,
                               bypass_sandbox=bypass_sandbox)
        if kind == "codex":
            return primary
        fallback = ClaudeBackend(claude_model, claude_effort, timeout_s, max_budget_usd, claude_bin)
        return FailoverBackend(primary, fallback)
    raise ValueError(f"unknown backend {kind}")
