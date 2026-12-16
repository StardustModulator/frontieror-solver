"""Pluggable model backends for the agent loop.

- ClaudeBackend: the Claude Code CLI in print mode, run inside the problem's work dir. Built-in tools are limited to
  Read/Write/Edit/Glob/Grep plus one Bash pattern (the work dir's quick self-test); acceptEdits lets it write only
  inside its cwd. User settings, hooks, plugins and MCP servers are not loaded (--setting-sources "" and
  --strict-mcp-config), so the run is reproducible and isolated from this machine's other configuration.
- MockBackend: never calls a model. Writes a deterministic solve.py (the problem's fallback if there is one). For
  tests and CI.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from forlab import paths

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


class ClaudeBackend(Backend):
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", timeout_s: int = 2400,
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
            proc = subprocess.run(self.command(prompt, session_id), cwd=workdir, capture_output=True, text=True,
                                  timeout=self.timeout_s, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return BackendResult("", False, error=f"agent call timed out after {self.timeout_s}s")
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


class MockBackend(Backend):
    """Deterministic stand-in for CI: iteration 1 writes the problem's fallback (or a stub), later ones change
    nothing. It also simulates a usage limit when the prompt contains MOCK_USAGE_LIMIT."""

    name = "mock"
    model = "mock"
    effort = "none"

    def __init__(self, slug: str):
        self.slug = slug
        self.calls = 0

    def run(self, prompt, workdir, session_id=None, log_path=None) -> BackendResult:
        self.calls += 1
        if "MOCK_USAGE_LIMIT" in prompt:
            return BackendResult("You've hit your usage limit", False, usage_limited=True, error="usage limit")
        target = Path(workdir) / "candidate" / "solve.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.calls == 1:
            src = paths.ROOT / "fallbacks" / self.slug / "solve.py"
            if src.exists():
                shutil.copyfile(src, target)
            else:
                target.write_text(STUB)
        if log_path:
            Path(log_path).write_text(f"mock call {self.calls}\n")
        return BackendResult(f"mock reply {self.calls}", True, session_id="mock-session", cost_usd=0.0)


STUB = '''import argparse, json
p = argparse.ArgumentParser()
for n in ("--problem", "--instance", "--output", "--time-limit"):
    p.add_argument(n, required=True)
a = p.parse_args()
json.dump({"objective_value": 0}, open(a.output, "w"))
'''


def make_backend(name: str, slug: str, model: str, effort: str, timeout_s: int, max_budget_usd: float | None) -> Backend:
    if name == "mock":
        return MockBackend(slug)
    if name == "claude":
        return ClaudeBackend(model=model, effort=effort, timeout_s=timeout_s, max_budget_usd=max_budget_usd)
    raise ValueError(f"unknown backend {name}")
