import json

from forlab.agent.backends import ClaudeBackend, MockBackend
from forlab.agent.loop import AgentConfig, run_agent


def _cfg(tmp_path, **kw):
    return AgentConfig(backend="mock", iterations=2, time_limit=10, eval_instances=["tiny_instance"], held_out=0,
                       out_root=tmp_path / "algorithms", runs_root=tmp_path / "runs", min_mem_mb=0, jobs=1, **kw)


def test_mock_loop_saves_with_provenance(tmp_path):
    res = run_agent("barnhart2000", _cfg(tmp_path))
    assert res["best"] is not None and res["iterations_run"] == 2
    algo = tmp_path / "algorithms" / "barnhart2000"
    prov = json.loads((algo / "provenance.json").read_text())
    for k in ("backend", "model", "effort", "iteration", "prompt_sha256", "timestamp", "eval", "solve_py_sha256"):
        assert k in prov
    import hashlib
    assert prov["solve_py_sha256"] == hashlib.sha256((algo / "solve.py").read_bytes()).hexdigest()
    hist = json.loads((tmp_path / "runs" / "barnhart2000").glob("*/history.json").__next__().read_text())
    assert len(hist) == 2 and hist[0]["eval"]
    # The prompt holds what the site publishes but not the private formulation or the Gurobi model.
    work = next((tmp_path / "runs" / "barnhart2000").glob("*"))
    assert (work / "problem" / "feasibility_check.py").exists()
    assert not (work / "problem" / "gurobi_code.py").exists()
    assert not (work / "problem" / "mathematical_formulation.md").exists()


def test_usage_limit_stops_immediately(tmp_path):
    class Limited(MockBackend):
        def run(self, prompt, workdir, session_id=None, log_path=None):
            return super().run("MOCK_USAGE_LIMIT", workdir, session_id, log_path)

    b = Limited("barnhart2000")
    res = run_agent("barnhart2000", _cfg(tmp_path), backend=b)
    assert res["stopped"] == "usage_limit" and b.calls == 1 and res["best"] is None


def test_low_memory_guard(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.min_mem_mb = 10**9
    assert run_agent("barnhart2000", cfg)["stopped"] == "low_memory"


def test_claude_command_flags():
    cmd = ClaudeBackend(model="claude-opus-5-5", effort="medium").command("hi")
    s = " ".join(cmd)
    assert cmd[:3] == ["claude", "-p", "hi"]
    for flag in ("--model claude-opus-5-5", "--effort medium", "--permission-mode acceptEdits", "--output-format json"):
        assert flag in s


def test_claude_backend_usage_detection(tmp_path, monkeypatch):
    fake = tmp_path / "claude"
    fake.write_text('#!/bin/sh\necho \'{"is_error": true, "result": "Claude AI usage limit reached", "session_id": "x"}\'\nexit 1\n')
    fake.chmod(0o755)
    r = ClaudeBackend(executable=str(fake)).run("p", tmp_path)
    assert r.usage_limited and not r.ok
