"""Offline checks of the Main-track client, round pipeline and CLI dispatch."""

import hashlib
import io
import json
import threading
import traceback
import urllib.request
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from uuid import uuid4

import pytest

from forlab import api, paths
from forlab.agent import loop
from forlab.cli import main
from forlab.orchestrator import run_round

BASE = "https://frontieror-challenge.com/api/v1"
ACCOUNT = {"round": {"number": 2, "status": "open"}, "submissions_left_today": 1}


@pytest.fixture(autouse=True)
def http(monkeypatch):
    # No test in this module can fall through to a live portal request.
    opener = Mock(side_effect=AssertionError("unexpected request"))
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    monkeypatch.delenv("FRONTIEROR_API_TOKEN", raising=False)
    monkeypatch.delenv("FRONTIEROR_TOKEN", raising=False)
    return opener


@pytest.fixture
def token(monkeypatch):
    value = uuid4().hex
    monkeypatch.setenv("FRONTIEROR_API_TOKEN", value)
    return value


@pytest.fixture
def archive_path(tmp_path):
    path = tmp_path / "local.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("p/solve.py", "print(1)")
        z.writestr("p/data.bin", b"\x00\xff\r\n")
    return path


def answer(data):
    return io.BytesIO(json.dumps(data).encode())


def requests(http, token):
    result = []
    for call in http.call_args_list:
        req = call.args[0]
        assert req.get_header("Authorization") == f"Bearer {token}"
        assert req.get_header("User-agent").startswith("forlab/")
        assert token not in repr(req) + req.full_url
        assert req.full_url.startswith(BASE + "/")
        result.append((req.get_method(), req.full_url.removeprefix(BASE)))
    return result


def test_me_uses_only_current_environment_token(monkeypatch, http, token):
    client = api.FrontierORClient(timeout=17)
    monkeypatch.setenv("FRONTIEROR_TOKEN", uuid4().hex)
    http.side_effect = [answer(ACCOUNT), answer(ACCOUNT)]
    assert client.me() == ACCOUNT
    assert requests(http, token) == [("GET", "/me")]
    assert http.call_args.kwargs["timeout"] == 17
    assert token not in repr(client)
    http.reset_mock()
    new = uuid4().hex
    monkeypatch.setenv("FRONTIEROR_API_TOKEN", new)
    assert client.me() == ACCOUNT
    assert requests(http, new) == [("GET", "/me")]


@pytest.mark.parametrize("value", [None, "", "  ", "invalid\nheader"])
def test_token_required_before_io(http, monkeypatch, tmp_path, value):
    if value is not None:
        monkeypatch.setenv("FRONTIEROR_API_TOKEN", value)
    for fn in (api.me, api.pull_round, lambda: api.submit(tmp_path / "absent.zip"), api.status):
        with pytest.raises(api.ApiError, match="FRONTIEROR_API_TOKEN"):
            fn()
    http.assert_not_called()


@pytest.mark.parametrize("primary", [None, " "])
def test_starter_token_fallback_and_redaction(http, monkeypatch, primary):
    fallback = uuid4().hex
    monkeypatch.setenv("FRONTIEROR_TOKEN", fallback)
    if primary:
        monkeypatch.setenv("FRONTIEROR_API_TOKEN", primary)
    http.side_effect = [answer(ACCOUNT)]
    assert api.me() == ACCOUNT
    assert requests(http, fallback) == [("GET", "/me")]
    assert fallback not in api.redact(f"failed with {fallback}")


def test_errors_and_cli_never_echo_credentials(http, token, capsys, caplog):
    def refused():
        return HTTPError(BASE + "/me", 401, token, {}, answer({"error": f"Unauthorized Bearer {token}"}))

    http.side_effect = [
        refused(),
        URLError(token),
        RuntimeError(token),
        io.BytesIO(token.encode()),
        answer({"echo": token}),
        refused(),
    ]
    for expected in ("HTTP 401", "reach FrontierOR", "reach FrontierOR", "Invalid JSON", "credential"):
        with pytest.raises(api.ApiError, match=expected) as caught:
            api.me()
        exc = caught.value
        assert token not in str(exc) + repr(exc) + "".join(traceback.format_exception(exc))
    assert main(["api", "me"]) == 2
    out, err = capsys.readouterr()
    assert not out and "Unauthorized" in err
    assert token not in err + caplog.text


def test_malformed_responses_are_reported_by_cli(http, token, tmp_path, capsys):
    http.side_effect = [answer([]), answer({"round": {}}), answer([{"description": "no slug"}])]
    assert main(["api", "me"]) == 2
    assert main(["api", "status", "--round-id", "2"]) == 2
    assert main(["api", "pull-round", "--dest", str(tmp_path)]) == 2
    out, err = capsys.readouterr()
    assert not out and err.count("failed:") == 3
    assert token not in err and "Traceback" not in err


def test_pull_metadata_and_status_use_only_documented_endpoints(http, token):
    problems = [{"slug": "a", "description": "statement"}]
    submission = {"id": "abc", "status": "completed", "score": 1.0}
    http.side_effect = [answer(ACCOUNT), answer(problems), answer(submission), answer(ACCOUNT), answer(ACCOUNT)]
    assert api.pull_round(round_id="2") == {"problems": problems}
    assert api.status("abc") == submission
    assert api.status(round_id=2) == ACCOUNT
    assert api.status() == ACCOUNT
    assert requests(http, token) == [
        ("GET", "/me"),
        ("GET", "/problems?details=1"),
        ("GET", "/submissions/abc"),
        ("GET", "/me"),
        ("GET", "/me"),
    ]


def test_round_mismatch_stops_before_upload_or_download(http, token, tmp_path, archive_path):
    http.side_effect = [answer(ACCOUNT), answer({"round": None})]
    with pytest.raises(api.ApiError, match="round"):
        api.submit(archive_path, round_id=7)
    with pytest.raises(api.ApiError, match="round"):
        api.pull_round(round_id=2, dest=tmp_path / "unused")
    assert requests(http, token) == [("GET", "/me"), ("GET", "/me")]
    assert not (tmp_path / "unused").exists()


def checker_zip(name="models/saved.bin"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("feasibility_check.py", "# a checker")
        archive.writestr(name, b"\x00\xff")
    buffer.seek(0)
    return buffer


def test_pull_round_archived_checker_and_exact_instance_bytes(http, token, tmp_path):
    problem = {"slug": "test", "objective": "maximize", "checker_archive": True, "instance_schema": {"x": 1}}
    instance = {"id": "id-1", "name": "tiny", "time_limit_s": 60}
    raw = b'{ "x" : 2 }\r\n'
    http.side_effect = [answer([problem]), checker_zip(), answer([instance]), io.BytesIO(raw)]
    dest = tmp_path / "round"
    assert api.pull_round(dest=dest) == dest
    assert requests(http, token) == [
        ("GET", "/problems?details=1"),
        ("GET", "/problems/test/checker"),
        ("GET", "/problems/test/instances"),
        ("GET", "/problems/test/instances/id-1"),
    ]
    folder = dest / "test"
    meta = json.loads((folder / "problem.json").read_text())
    assert json.loads(meta["instance_schema"]) == {"x": 1}
    assert (folder / meta["checker"]).read_text() == "# a checker"
    assert (folder / "checker/models/saved.bin").read_bytes() == b"\x00\xff"
    assert (folder / "instances/tiny.json").read_bytes() == raw
    assert json.loads((folder / "instances/index.json").read_text()) == [{**instance, "file": "tiny.json"}]


@pytest.mark.parametrize("unsafe", ["slug", "checker", "instance"])
def test_pull_rejects_unsafe_download_paths_without_publishing_partial_data(http, token, tmp_path, unsafe):
    problem = {"slug": "../escape" if unsafe == "slug" else "abc", "checker_archive": unsafe == "checker"}
    http.side_effect = [
        answer([problem]),
        checker_zip("../escape") if unsafe == "checker" else answer([{"name": "../escape", "id": "x"}]),
    ]
    dest = tmp_path / "round"
    with pytest.raises(api.ApiError):
        api.pull_round(dest=dest)
    assert not list(dest.iterdir()) and not (tmp_path / "escape").exists()


@pytest.mark.parametrize("custom", [False, True])
def test_submit_binary_multipart_contract(http, token, archive_path, custom):
    response = {"id": "abc", "status": "pending", "missing_problems": []}
    http.side_effect = [answer(response)]
    options = {"docker_image": "python-3.14", "requirements": "foo\nbar==2", "acknowledge_missing": True}
    assert api.submit(archive_path, **(options if custom else {})) == response
    query = "?acknowledge_missing=1" if custom else ""
    assert requests(http, token) == [("POST", "/main/submissions" + query)]
    req = http.call_args.args[0]
    header = f"Content-Type: {req.get_header('Content-type')}\r\n\r\n".encode()
    form = BytesParser(policy=policy.default).parsebytes(header + req.data)
    assert form.get_content_type() == "multipart/form-data"
    parts = {p.get_param("name", header="content-disposition"): p for p in form.iter_parts()}
    assert parts["file"].get_filename() == "submission.zip"
    assert parts["file"].get_content_type() == "application/zip"
    expected = {"file": archive_path.read_bytes(), "docker_image": b"python-3.12"}
    if custom:
        expected.update(docker_image=b"python-3.14", requirements=b"foo\nbar==2")
    assert {k: p.get_payload(decode=True) for k, p in parts.items()} == expected


@pytest.mark.parametrize("dry_run", [False, True])
def test_multipart_overhead_counts_toward_upload_limit(http, token, archive_path, dry_run):
    with zipfile.ZipFile(archive_path, "a") as z:
        z.writestr("p/padding", bytes(4 * 1024 * 1024 - 400))
    assert archive_path.stat().st_size < 4 * 1024 * 1024
    with pytest.raises(api.ApiError, match="4 MB"):
        api.submit(archive_path, dry_run=dry_run)
    http.assert_not_called()


def test_submission_error_is_not_retried(http, token, archive_path):
    http.side_effect = HTTPError(BASE + "/main/submissions", 429, token, {}, answer({"error": "Daily quota used."}))
    with pytest.raises(api.ApiError, match="Daily quota") as caught:
        api.submit(archive_path)
    assert caught.value.status == 429 and token not in str(caught.value)
    assert requests(http, token) == [("POST", "/main/submissions")]


@pytest.mark.parametrize("dry_run", [False, True])
def test_failed_audit_blocks_even_round_lookup(http, token, archive_path, dry_run):
    with zipfile.ZipFile(archive_path, "a") as z:
        z.writestr("p/pkg/helper.py", "import subprocess")
    with pytest.raises(ValueError, match="audit failed.*helper.py.*subprocess"):
        api.submit(archive_path, round_id=2, dry_run=dry_run)
    http.assert_not_called()


@pytest.mark.parametrize("member", [None, "p/helper.py", "Bad slug/solve.py", "solve.py"])
def test_submit_rejects_missing_or_invalid_solver_folder(http, token, archive_path, member):
    with zipfile.ZipFile(archive_path, "w") as z:
        if member:
            z.writestr(member, "pass")
    with pytest.raises(ValueError, match="audit failed"):
        api.submit(archive_path)
    http.assert_not_called()


def test_submit_rejects_changed_archive(http, token, archive_path, monkeypatch):
    audit = api.audit_zip

    def changed(path):
        report = audit(path)
        path.write_bytes(b"replacement")
        return report

    monkeypatch.setattr(api, "audit_zip", changed)
    with pytest.raises(ValueError, match="changed after audit"):
        api.submit(archive_path, round_id=2)
    http.assert_not_called()


def test_dry_run_validates_credential_and_endpoint(http, monkeypatch, archive_path):
    with pytest.raises(api.ApiError, match="TOKEN"):
        api.submit(archive_path, dry_run=True)
    monkeypatch.setenv("FRONTIEROR_TOKEN", uuid4().hex)
    monkeypatch.setattr(api, "BASE_URL", "http://example.org/api/v1")
    with pytest.raises(api.ApiError, match="endpoint"):
        api.submit(archive_path, dry_run=True)
    http.assert_not_called()


def test_round_parallel_failure_isolation_and_summary(tmp_path):
    root = tmp_path / "round"
    output = root / "output"
    for name in ("c", "b", "a", ".hidden", "__pycache__", "output"):
        (root / name).mkdir(parents=True)
    (root / "readme.txt").write_text("ignored")
    barrier = threading.Barrier(3, timeout=5)

    def solve(problem, dest):
        assert dest == output / problem.name and dest.is_dir()
        (dest / "started").write_text(problem.name)
        barrier.wait()  # A sequential implementation cannot pass.
        if problem.name == "b":
            raise RuntimeError("solver crashed")
        return {"status": "ok", "score": 0.75} if problem.name == "a" else 0

    result = run_round(root, output, solver_fn=solve)
    assert result == json.loads((output / "round_summary.json").read_text())
    assert result["workers"] == result["num_problems"] == 3
    assert result["passed_problems"] == 2 and result["failed_problems"] == 1
    rows = result["problems"]
    assert list(rows) == ["a", "b", "c"]
    assert rows["a"]["score"] == 0.75 and rows["c"]["score"] == 0
    assert rows["b"]["status"] == "error" and "solver crashed" in rows["b"]["error"]
    assert rows["b"]["score"] is None
    for slug, row in rows.items():
        assert 0 <= row["runtime_s"] <= result["wall_s"]
        assert (output / slug / "started").read_text() == slug


def test_one_worker_continues_after_exit_bad_score_and_failed_status(tmp_path, token):
    root, output = tmp_path / "tasks", tmp_path / "out"
    for name in ("a", "b", "c", "d"):
        (root / name).mkdir(parents=True)

    def solve(folder, dest):
        if folder.name == "a":
            raise SystemExit(token)
        if folder.name == "b":
            return float("nan")
        if folder.name == "c":
            return {"status": "failed", "score": 0.0, "error": f"infeasible {token}"}
        return 1.25

    result = run_round(root, output, workers=1, solver_fn=solve)
    assert result["failed_problems"] == 3
    rows = result["problems"]
    assert "SystemExit" in rows["a"]["error"]
    assert "score" in rows["b"]["error"]
    assert rows["c"]["status"] == "failed" and "infeasible" in rows["c"]["error"]
    assert rows["d"]["score"] == 1.25
    assert token not in repr(result)
    assert json.loads((output / "round_summary.json").read_text()) == result


CHECKER = """import json, sys
with open(sys.argv[sys.argv.index('--result_path') + 1], 'w') as f:
    json.dump({'feasible': True, 'computed_objective_value': 4}, f)
"""


def test_local_benchmark_scored_alongside_broken_problem(tmp_path, make_algo, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    tasks = tmp_path / "tasks"
    folder = tasks / "local"
    (folder / "instance").mkdir(parents=True)
    (folder / "gurobi_solution").mkdir()
    (folder / "instance/tiny_instance.json").write_text('{"objective":"minimize"}')
    (folder / "gurobi_solution/tiny_solution.json").write_text('{"objective_value":3}')
    (folder / "feasibility_check.py").write_text(CHECKER)
    (tasks / "broken").mkdir()
    make_algo('json.dump({"objective_value": 4}, open(a.output, "w"))', name="local")

    rows = run_round(tasks, tmp_path / "out", algo_root=tmp_path, workers=3)["problems"]
    assert rows["local"]["score"] == 0.75 and rows["local"]["status"] == "ok"
    assert rows["broken"]["status"] == "error"


def test_cli_download_then_run_public_problem(tmp_path, http, token, make_algo, monkeypatch, capsys):
    problem = {"slug": "p", "objective": "minimize", "checker": CHECKER, "checker_archive": False}
    public = {"id": "unique-id", "name": "sample", "time_limit_s": 10}
    http.side_effect = [answer(ACCOUNT), answer([problem]), answer([public]), answer({"value": 4})]
    root, output = tmp_path / "tasks", tmp_path / "out"
    assert main(["api", "pull-round", "--dest", str(root), "--round-id", "2"]) == 0
    assert capsys.readouterr().out.strip() == str(root)
    assert requests(http, token)[-1] == ("GET", "/problems/p/instances/unique-id")
    assert (root / "p/checker/feasibility_check.py").read_text() == CHECKER

    monkeypatch.delenv("FRONTIEROR_API_TOKEN")
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    make_algo(
        """
        assert a.time_limit == "10"
        json.dump({"objective_value": json.load(open(a.instance))["value"]}, open(a.output, "w"))
    """,
        name="p",
    )
    assert main(["round-run", "--round-dir", str(root), "--out-dir", str(output), "--algo-root", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == json.loads((output / "round_summary.json").read_text())
    assert summary["problems"]["p"]["status"] == "ok"
    assert summary["problems"]["p"]["score"] is None  # API has no private references.
    (row,) = json.loads((output / "p/results.json").read_text())
    assert row["public"] and row["instance"] == "sample" and row["objective"] == 4


@pytest.mark.parametrize("flag", ["--tasks-dir", "--round-dir"])
def test_cli_agent_accepts_pulled_round(flag, tmp_path, monkeypatch):
    run = Mock(return_value={"best": {"iteration": 1}})
    monkeypatch.setattr(loop, "run_agent", run)
    assert main(["agent", "p", flag, str(tmp_path), "--backend", "mock"]) == 0
    slug, cfg = run.call_args.args
    assert slug == "p" and cfg.tasks_dir == tmp_path and cfg.backend == "mock"


def _pull_examples(http, root, slugs, checker=None):
    problems = [
        {"slug": slug, "objective": "maximize", "checker": checker, "description": "Maximize total weight.",
         "solution_schema": {"objective_value": "<float>", "selected": "<list[int]>"}}
        for slug in slugs
    ]
    replies = [answer(problems)]
    for i, slug in enumerate(slugs):
        replies.append(answer([{"id": slug, "name": "sample", "time_limit_s": 10 + i}]))
        replies.append(answer({"n": 3, "weights": [2, 3, 7], "budget": 6}))
    http.side_effect = replies
    return api.pull_round(dest=root)


def test_cli_round_solve_with_real_agent_loop(tmp_path, http, token, monkeypatch, capsys):
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(loop, "mem_available_mb", lambda: 10_000)
    root = _pull_examples(http, tmp_path / "tasks", ["fresh"], checker=CHECKER)
    assert main(["round-run", "--round-dir", str(root), "--solve", "--backend", "mock", "--iterations", "1"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["passed_problems"] == 1
    winner = Path(summary["out_root"]) / "fresh"
    assert (winner / "solve.py").is_file()
    config = json.loads((winner / "provenance.json").read_text())["config"]
    assert config["tasks_dir"] == str(root) and config["time_limit"] == 10
    (row,) = json.loads((paths.RUNS / "round/fresh/results.json").read_text())
    assert row["public"] and row["status"] == "feasible" and row["objective"] == 4


def test_missing_checker_uses_public_example_and_inline_schema(tmp_path, http, token, monkeypatch, make_algo):
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    root = _pull_examples(http, tmp_path / "tasks", ["p"])
    make_algo('json.dump({"objective_value": 0}, open(a.output, "w"))', name="p")
    output = tmp_path / "out"
    summary = run_round(root, output, algo_root=tmp_path)
    assert summary["problems"]["p"]["status"] == "failed"
    assert (output / "p/self_checker.py").is_file()
    (row,) = json.loads((output / "p/results.json").read_text())
    assert row["public"] and row["status"] == "infeasible" and "selected" in row["message"]


def test_cli_solve_parallel_reuses_agent_checker_and_never_scores_stale_solver(
    tmp_path, http, token, monkeypatch, make_algo, capsys
):
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    root = _pull_examples(http, tmp_path / "tasks", ["a", "b"])
    output, winners = tmp_path / "reports", root / "algorithms"
    winners.mkdir()
    stale = make_algo('json.dump({"objective_value": 0}, open(a.output, "w"))', name="b")
    stale.rename(winners / "b")
    barrier = threading.Barrier(2, timeout=5)

    def solve(slug, cfg):
        assert cfg.tasks_dir == root and cfg.out_root == winners
        assert cfg.backend == "mock" and cfg.iterations == 2 and cfg.evolutionary
        # round-run without --time-limit leaves cfg.time_limit unset so mixed
        # per-instance time_limit_s values are preserved during evaluation.
        assert cfg.time_limit is None
        barrier.wait()
        if slug == "b":
            return {"best": None, "stopped": "usage_limit"}
        workdir = tmp_path / "work"
        workdir.mkdir()
        (workdir / "self_checker.py").write_text(CHECKER)
        algo = make_algo('json.dump({"objective_value": 4}, open(a.output, "w"))', name=slug)
        return {"best": {"path": str(algo.rename(winners / slug))}, "workdir": str(workdir)}

    monkeypatch.setattr(loop, "run_agent", solve)
    assert main([
        "round-run", "--round-dir", str(root), "--out-dir", str(output), "--workers", "2", "--solve",
        "--backend", "mock", "--evolutionary", "--iterations", "2", "--out-root", str(winners),
    ]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["num_problems"] == 2 and summary["passed_problems"] == 1
    assert summary["problems"]["a"]["status"] == "ok"
    assert "usage_limit" in summary["problems"]["b"]["error"]
    assert not (output / "b/results.json").exists()
    (row,) = json.loads((output / "a/results.json").read_text())
    assert row["objective"] == 4 and "self-check" in row["message"]


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("stress", ["--factor", "1.4", "report.json"]),
        ("portfolio", ["a.json", "b.json", "--holdout", "--factor", "1.05"]),
        (
            "blend",
            ["a", "b", "--first-root", "first", "--second-root", "second", "-o", "x.zip", "--allow-stage1-manual"],
        ),
    ],
)
def test_cli_forwards_standalone_flags_and_exit_code(monkeypatch, command, args):
    delegated = Mock(return_value=2)
    monkeypatch.setattr(f"forlab.{command}.main", delegated)
    assert main([command, *args]) == 2
    delegated.assert_called_once_with(args)


def test_cli_api_me_and_status(http, token, capsys):
    pending = {"id": "xyz", "status": "pending"}
    http.side_effect = [answer(ACCOUNT), answer(ACCOUNT), answer(pending), answer(pending)]
    for args, expected in [
        (["me"], ACCOUNT),
        (["status"], ACCOUNT),
        (["status", "--submission-id", "xyz"], pending),
        (["status", "xyz"], pending),
    ]:
        assert main(["api", *args]) == 0
        assert json.loads(capsys.readouterr().out) == expected
    assert requests(http, token) == [
        ("GET", "/me"),
        ("GET", "/me"),
        ("GET", "/submissions/xyz"),
        ("GET", "/submissions/xyz"),
    ]


@pytest.mark.parametrize("archive", [["local.zip"], ["--zip-path", "local.zip"]])
def test_cli_api_submit_arguments(monkeypatch, tmp_path, archive, capsys):
    reqs = tmp_path / "requirements.txt"
    reqs.write_text("pkg1\npkg2\n")
    submit = Mock(return_value={"id": "new"})
    monkeypatch.setattr(api, "submit", submit)
    assert (
        main(
            [
                "api",
                "submit",
                *archive,
                "--round-id",
                "3",
                "--docker-image",
                "python-3.14",
                "--requirements-file",
                str(reqs),
                "--acknowledge-missing",
                "--confirm",
            ]
        )
        == 0
    )
    submit.assert_called_once_with(
        Path("local.zip"),
        round_id="3",
        docker_image="python-3.14",
        requirements=reqs.read_text(),
        acknowledge_missing=True,
        dry_run=False,
    )
    assert json.loads(capsys.readouterr().out) == {"id": "new"}


def test_cli_submit_requires_explicit_confirmation(http, token, archive_path, capsys):
    argv = ["api", "submit", str(archive_path)]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "--confirm" in err and "1/day, 7/week" in err
    with pytest.raises(SystemExit) as usage:
        main([*argv, "--conf"])
    assert usage.value.code == 2
    http.assert_not_called()


def test_cli_submit_dry_run_offline(http, token, archive_path, capsys):
    assert main(["api", "submit", str(archive_path), "--dry-run", "--round-id", "2", "--acknowledge-missing"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] and result["problems"] == ["p"]
    assert result["endpoint"] == BASE + "/main/submissions?acknowledge_missing=1"
    assert result["multipart_bytes"] > result["bytes"] == archive_path.stat().st_size
    assert result["sha256"] == hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert token not in repr(result)
    http.assert_not_called()


def test_cli_round_run_forwards_settings_and_signals_partial_failure(monkeypatch, capsys):
    run = Mock(return_value={"failed_problems": 1})
    monkeypatch.setattr("forlab.orchestrator.run_round", run)
    assert (
        main(
            [
                "round-run",
                "--round-dir",
                "tasks",
                "--out-dir",
                "new",
                "--workers",
                "2",
                "--time-limit",
                "30",
                "--algo-root",
                "algo",
            ]
        )
        == 1
    )
    run.assert_called_once_with(Path("tasks"), Path("new"), workers=2, algo_root=Path("algo"), time_limit=30)
    assert json.loads(capsys.readouterr().out) == run.return_value


def test_cli_bad_arguments_do_not_start_work(tmp_path, capsys, http):
    root = tmp_path / "round"
    root.mkdir()
    assert main(["round-run", "--round-dir", str(root), "--workers", "0"]) == 2
    assert "workers" in capsys.readouterr().err
    for args in (["api"], ["api", "submit"], ["round-run"]):
        with pytest.raises(SystemExit) as usage:
            main(args)
        assert usage.value.code == 2
    http.assert_not_called()
