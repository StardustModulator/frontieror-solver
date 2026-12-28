"""Only the inert interface and synthetic components of the external study."""

import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from forlab.agent import synthesis
from forlab.generators import perishable

SCRIPT = Path("/workspace/wave4-stress/stocksim-timing/paired_timing.py")


@pytest.fixture
def study():
    spec = importlib.util.spec_from_file_location("paired", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_listing_only(study, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Listing attempted to open an input or launch work")

    monkeypatch.setattr(study, "execute", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    for argv in ([], ["--list"]):
        study.main(argv)
        rows = json.loads(capsys.readouterr().out)
        assert len(rows) == 24 and [r["slot"] for r in rows] == list(range(1, 25))
        assert [r["side"] for r in rows] == ["incumbent", "candidate"] * 12
        assert "".join(r["role"] for r in rows[::2]) == "LWDXDXLWXDWL"
        assert set(Counter((r["role"], r["side"]) for r in rows).values()) == {3}
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (a["pair_id"], a["role"]) == (b["pair_id"], b["role"])
            assert (a["days"], a["items"]) == {"L": (6, 40), "W": (6, 80), "D": (8, 40), "X": (8, 80)}[a["role"]]


def test_manifest_refuses_extra_files_before_execution(study, tmp_path):
    (tmp_path / "seed").mkdir()
    (tmp_path / "seed/extra.py").write_text("# inert")
    with pytest.raises(ValueError, match="file set"):
        study.verify_packages(tmp_path)


def test_study_control_dimensions_and_no_solver_import(study, tmp_path, monkeypatch):
    frozen = tmp_path / "frozen"
    for folder in ("problem", "synthesis"):
        (frozen / folder).mkdir(parents=True)
    (frozen / "problem/instance_schema.json").write_text("{}")
    (frozen / "synthesis/gen_instances.py").write_text("raise AssertionError('fixture must never be imported')")
    monkeypatch.setattr(study, "ARCHIVE", tmp_path / "offline/archive/fixture")
    monkeypatch.setattr(study, "HARNESS", tmp_path)

    def build(seed, days, items):
        data = perishable.generate(seed, 3)
        data.update(days=days, suppliers=[data["suppliers"][0]] * 20)
        data["items"] *= items // 40
        data["demand"] = [row * (items // 40) for row in data["demand"][:2 * (2 ** days - 1)]]
        for key in ("express_capacity", "regular_capacity"):
            data[key] = data[key][:days]
        data["cold_capacity"] *= 2
        return data

    def trial(src, payload, expr, timeout):
        assert "module._build" in expr and "20" in expr and timeout == 10
        return build(**payload)

    monkeypatch.setattr(synthesis, "_call_generate", lambda src, seed, *a, **kw: build(seed, 6, 40))
    monkeypatch.setattr(synthesis, "_trial", trial)
    monkeypatch.setattr(synthesis, "_checker_accepts", lambda *args: True)
    _, panel = study.build_dev_panel(tmp_path, dict(L=1, W=2, D=3, X=4))
    for role, case in panel.items():
        data = json.loads(case.path.read_text())
        assert (data["days"], len(data["items"])) == study.SHAPES[role]


def test_summary_preserves_flagged_failures(study):
    rows = [dict(row, wall_s=1, tree_cpu_s=1.3, input_digest=row["role"], suspect=False, complete=True,
                 status="feasible", flags=[], exited_on_own=True, objective=100) for row in study.plan()]
    rows[0].update(status="timeout", objective=None, wall_s=68, suspect=True, flags=["guard_delay"])
    rows[1].update(objective=70)
    rows[3].update(objective=85)
    result = study.summarize(rows)
    assert result["late_slots"] == [1] and result["failures"] == 1
    assert result["pairs"][0]["lift"] is None and result["pairs"][0]["suspect"]
    assert result["paired_lifts"]["L"]["missing"] == 1
    assert result["pairs"][1]["lift"] == pytest.approx(0.15)
    assert not study.summarize(rows[:3])["complete"]
