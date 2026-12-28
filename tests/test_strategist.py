"""The peer controller never starts real sessions or waves in these tests."""

import json
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def controller(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    from strategist import orchestrate_specialist as ctl

    monkeypatch.setattr(ctl, "ROOT", tmp_path)
    monkeypatch.setattr(ctl, "WAVE_WORK", tmp_path / "reserved")
    monkeypatch.setattr(ctl, "HERE", tmp_path / "strategist")
    (ctl.HERE / "handoffs").mkdir(parents=True)
    (ctl.HERE / "BOARD.md").write_text(ctl.NORTH_STAR + "\n")
    (ctl.HERE / "GOAL.md").write_text(ctl.NORTH_STAR + "\n\nWin the entire FrontierOR Challenge\n")
    (ctl.HERE / "handoffs" / "harness.md").write_text(ctl.NORTH_STAR + "\n")
    (ctl.HERE / "DIALOGUE.md").write_text("## Turn 1 · A · harness\n")
    ctl.session_path("A").write_text(str(uuid4()))
    monkeypatch.setattr(ctl.subprocess, "run", Mock(side_effect=AssertionError("unexpected worker")))
    monkeypatch.setattr(ctl.subprocess, "check_output", Mock(return_value=ctl.BRANCH))
    return ctl


def test_exact_north_star_and_recipe(controller, monkeypatch):
    ctl = controller
    monkeypatch.setattr(ctl, "ROOT", ROOT)
    monkeypatch.setattr(ctl, "HERE", ROOT / "strategist")
    monkeypatch.setattr(ctl, "WAVE_WORK", Path("/tmp/forlab-work-stocksim2026-x900qers"))
    for name in ("BOARD.md", "RECURSIVE_LOOP.md", *(f"handoffs/{role}.md" for role in ctl.ROLES)):
        assert (ctl.HERE / name).read_text().startswith(ctl.NORTH_STAR + "\n")
    for role in ctl.ROLES:
        for peer in ("A", "B"):
            assert ctl.prompt(peer, role, 3).startswith(ctl.NORTH_STAR + "\n")
    assert ctl.agent_command("nagy2015") in (ctl.HERE / "BOARD.md").read_text()


def test_locked_command_and_dry_run(controller, capsys):
    ctl = controller
    ctl.main(["harness"])
    output = capsys.readouterr().out
    assert "codex exec -m gpt-6.3-astra" in output and 'model_reasoning_effort="xhigh"' in output
    assert "strategist/BOARD.md" in output and "strategist/handoffs/harness.md" in output
    assert not ctl.session_path("B").exists()
    assert not list((ctl.HERE / "handoffs").glob("*.json"))
    args = ctl.command(ctl.session("A"))
    assert args[:3] == ["codex", "exec", "resume"]
    assert "-s" not in args and args[-2:] == [ctl.session("A"), "-"]
    assert 'approval_policy="never"' in args and 'sandbox_mode="workspace-write"' in args
    assert args[-4:-2] == ["-c", f"sandbox_workspace_write.writable_roots={json.dumps([str(ctl.ROOT)])}"]
    assert f"Work only in {ctl.ROOT}" in output
    assert args[args.index("-m")+1] == "gpt-6.3-astra" and 'model_reasoning_effort="xhigh"' in args


@pytest.mark.parametrize("args", [["--model", "other"], ["--effort", "high"], ["--la"], ["--prepare-agent", "--launch"]])
def test_refuse_unlocked_or_ambiguous_arguments(controller, args):
    with pytest.raises(SystemExit) as exc:
        controller.main(["nagy2015", *args])
    assert exc.value.code == 2


def test_agent_command_is_print_only(controller, capsys):
    controller.main(["nagy2015", "--prepare-agent"])
    command = capsys.readouterr().out
    assert "nohup uv run forlab agent nagy2015" in command and "/proc/2284870" in command
    assert "--backend codex --codex-model gpt-6.3-astra --codex-effort xhigh" in command
    assert "pid=$!" in command and '>"$log" 2>&1 </dev/null &' in command
    assert "submit" not in command and "upload" not in command
    with pytest.raises(ValueError):
        controller.agent_command("../invalid")


@pytest.mark.parametrize("error", [None, PermissionError()])
def test_live_wave_refuses_launch(controller, monkeypatch, error):
    probe = Mock(side_effect=error)
    monkeypatch.setattr(controller.os, "kill", probe)
    with pytest.raises(SystemExit):
        controller.main(["harness", "--launch"])
    probe.assert_called_once_with(2284870, 0)
    controller.subprocess.run.assert_not_called()


def test_shared_workspace_protects_invisible_pid(controller, monkeypatch):
    monkeypatch.setattr(controller.os, "kill", Mock(side_effect=ProcessLookupError))
    controller.WAVE_WORK.mkdir()
    with pytest.raises(SystemExit):
        controller.main(["harness", "--launch"])
    controller.subprocess.run.assert_not_called()


def events(ctl, sid, *, complete=True):
    reply = {key: ["checked"] for key in ctl.FIELDS}
    log = [{"type": "thread.started", "thread_id": sid},
           {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(reply)}}]
    if complete:
        log.append({"type": "turn.completed"})
    return Mock(returncode=0, stdout="\n".join(map(json.dumps, log)))


def test_alternation_and_resume(controller, monkeypatch):
    from strategist import duo_loop

    ctl = controller
    sid = str(uuid4())
    monkeypatch.setattr(ctl.os, "kill", Mock(side_effect=ProcessLookupError))
    calls = Mock(side_effect=[events(ctl, sid), events(ctl, ctl.session("A")), events(ctl, sid)])
    monkeypatch.setattr(ctl.subprocess, "run", calls)
    duo_loop.main(["harness", "--turns", "3", "--launch"])
    assert ctl.session("B") == sid
    assert len(list((ctl.HERE / "handoffs").glob("*.json"))) == 3
    assert ctl.next_turn((ctl.HERE / "DIALOGUE.md").read_text()) == (5, "A")
    first, second, third = calls.call_args_list
    assert first.args[0] == ctl.command()
    assert second.args[0] == ctl.command(ctl.session("A"))
    assert third.args[0] == ctl.command(sid)
    assert all(c.kwargs["input"].startswith(ctl.NORTH_STAR) for c in calls.call_args_list)


@pytest.mark.parametrize("mode", ["copy_a", "incomplete", "failed", "malformed"])
def test_bad_events_never_create_a_session(controller, monkeypatch, mode):
    ctl = controller
    event = events(ctl, ctl.session("A") if mode == "copy_a" else str(uuid4()), complete=mode != "incomplete")
    if mode == "failed":
        event.returncode = 1
    if mode == "malformed":
        event.stdout = event.stdout.replace("findings", "unexpected")
    monkeypatch.setattr(ctl.subprocess, "run", Mock(return_value=event))
    monkeypatch.setattr(ctl.os, "kill", Mock())
    with pytest.raises(SystemExit):
        ctl.main(["harness", "--launch", "--override-wave-guard"])
    assert not ctl.session_path("B").exists()
    assert ctl.next_turn((ctl.HERE / "DIALOGUE.md").read_text()) == (2, "B")


def test_both_peers_may_implement(controller, monkeypatch):
    ctl = controller
    monkeypatch.setattr(ctl, "ROOT", ROOT)
    monkeypatch.setattr(ctl, "HERE", ROOT / "strategist")
    for role in ctl.ROLES:
        for peer in ("A", "B"):
            text = ctl.prompt(peer, role, 13)
            assert "Review only. Do not edit files." not in text
            assert "implement justified improvements yourself" in text
        brief = (ROOT / "strategist" / "handoffs" / f"{role}.md").read_text()
        assert "Review only." not in brief
