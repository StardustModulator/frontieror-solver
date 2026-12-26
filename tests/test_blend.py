import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest
from test_portfolio import report, rows

from forlab import paths
from forlab.agent.loop import save_algorithm
from forlab.audit import audit_zip
from forlab.blend import main

REPO = Path(__file__).parents[1]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A repo with two algorithm roots. The first report wins problem p, the second wins q."""
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    for root in ("one", "two"):
        for slug in ("p", "q"):
            folder = tmp_path / "candidates" / root / slug
            folder.mkdir(parents=True)
            (folder / "solve.py").write_text(f"import helper  # {root}/{slug}\n")
            (folder / "helper.py").write_text("raise RuntimeError('must never run')\n")
            # The previous empty record relied on blend skipping provenance checks.
            save_algorithm(slug, folder, tmp_path / root, {"workflow": "forlab.agent.loop"})
    write_reports(tmp_path)
    return tmp_path


def write_reports(lab, roots=("one", "two"), slug="q"):
    for name, root, p, q, jobs in (("a.json", roots[0], 1.0, 0.5, 3), ("b.json", roots[1], 0.5, 1.0, 1)):
        r = report(*rows(p), *rows(q, problem=slug), jobs=jobs)
        r["meta"]["algo_root"] = root
        (lab / name).write_text(json.dumps(r))


@pytest.fixture
def cli(lab, capsys):
    def run(output="new.zip", first_root="one", second_root="two"):
        argv = [lab / "a.json", lab / "b.json", "--first-root", first_root, "--second-root", second_root]
        code = main([str(a) for a in (*argv, "--factor", "1.1", "-o", lab / output)])
        return code, *capsys.readouterr()

    return run


def fails(result, text, output):
    code, out, err = result
    assert (code, out) == (2, "")
    assert err.startswith("blend failed: ") and text in err
    assert not os.path.lexists(output)


def test_packs_the_chosen_folder_of_each_problem(lab, cli):
    code, out, err = cli()
    assert (code, err) == (0, "")
    r = json.loads(out)
    assert {s: p["choice"] for s, p in r["problems"].items()} == {"p": "first", "q": "second"}
    with zipfile.ZipFile(lab / "new.zip") as z:
        assert z.namelist() == ["p/helper.py", "p/solve.py", "q/helper.py", "q/solve.py"]  # no provenance.json
        assert z.read("p/solve.py") == (lab / "one/p/solve.py").read_bytes()
        assert z.read("q/solve.py") == (lab / "two/q/solve.py").read_bytes()
        assert r["members"] == {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    assert r["sha256"] == hashlib.sha256((lab / "new.zip").read_bytes()).hexdigest()
    assert "3 vs 1" in r["warnings"][0]
    assert "no evidence" in r["evidence"]
    assert "may be submitted" in r["caveat"]


def test_rerun_is_byte_identical_whatever_the_file_times_and_modes(lab, cli):
    first = json.loads(cli("x.zip")[1])
    os.utime(lab / "one/p/solve.py", (1e9, 1e9))
    (lab / "one/p/solve.py").chmod(0o600)
    second = json.loads(cli("y.zip")[1])
    assert (lab / "x.zip").read_bytes() == (lab / "y.zip").read_bytes()
    assert first | {"output": None} == second | {"output": None}


def test_root_must_be_the_one_the_report_names(lab, cli):
    fails(cli(first_root="two", second_root="one"), "first report", lab / "new.zip")
    fails(cli(second_root="one"), "second report", lab / "new.zip")
    for bad in (None, "", 7, ["one"], "../one", "one\0"):
        write_reports(lab, roots=(bad, "two"))
        fails(cli(), "", lab / "new.zip")
    write_reports(lab, roots=(str(lab / "one"), "./two/"))  # other spellings of the same folders
    assert cli()[0] == 0


@pytest.mark.parametrize("slug", ["../q", "/etc", "q/..", "q\n", ".", "Q"])
def test_unsafe_slug_is_rejected_before_any_folder_is_read(lab, cli, monkeypatch, slug):
    write_reports(lab, slug=slug)
    monkeypatch.setattr("forlab.blend.collect", lambda *a: pytest.fail("read a folder"))
    fails(cli(), "unsafe problem slug", lab / "new.zip")


def test_linked_problem_folder_is_rejected(lab, cli):
    (lab / "two/q").rename(lab / "real")
    (lab / "two/q").symlink_to(lab / "real")
    fails(cli(), "symbolic link", lab / "new.zip")


def test_fifo_is_rejected_instead_of_blocking(lab, cli):
    os.mkfifo(lab / "two/q/pipe")
    fails(cli(), "not a regular file", lab / "new.zip")


def test_only_a_broken_helper_that_was_selected_blocks_the_output(lab, cli):
    (lab / "one/q/helper.py").write_text("def broken(:\n")  # not chosen
    assert cli("ok.zip")[0] == 0
    (lab / "two/q/helper.py").write_text("x = 1\ndef broken(:\n")
    fails(cli(), "q/helper.py:2: does not compile", lab / "new.zip")


def test_existing_output_is_never_touched(lab, cli):
    (lab / "new.zip").write_bytes(b"keep")
    (lab / "link.zip").symlink_to(lab / "gone.zip")
    before = sorted(lab.iterdir())
    for name in ("new.zip", "link.zip"):
        code, out, err = cli(name)
        assert (code, out) == (2, "") and "exists" in err
    assert (lab / "new.zip").read_bytes() == b"keep"
    assert sorted(lab.iterdir()) == before


def test_cli_on_the_committed_reports(tmp_path, capsys):
    out = tmp_path / "new.zip"
    argv = ["results/baselines.json", "results/agent.json", "--first-root", "baselines", "--second-root", "algorithms"]
    # These reports select two baselines. Packaging them now requires explicit Stage 1 opt-in.
    argv = [str(REPO / a) if a.endswith(".json") else a for a in argv]
    assert main([*argv, "--allow-stage1-manual", "-o", str(out)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert sorted(r["problems"]) == sorted(paths.TESTING_SLUGS)
    for slug, p in r["problems"].items():
        source = REPO / {"first": "baselines", "second": "algorithms"}[p["choice"]] / slug / "solve.py"
        assert r["members"][f"{slug}/solve.py"] == hashlib.sha256(source.read_bytes()).hexdigest()
    audit = audit_zip(out, paths.TESTING_SLUGS)
    assert audit["passed"] and audit["sha256"] == r["sha256"]
