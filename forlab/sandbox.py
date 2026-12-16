"""Run an algorithm on one instance the way the Main-track sandbox does (without Docker).

    python solve.py --problem <slug> --instance <work>/in/instance.json --output <work>/out/solution.json --time-limit <s>

from inside a read-only copy of the algorithm folder, with empty stdin and the sandbox's environment variables.

Limits (see docs/refs/docs_main_submission-format.md, "Sandbox limits"):
- Time: wall clock. At the limit the whole process group is killed -> status "timeout" -> score 0, even if a
  solution file was already written (exactly like the sandbox).
- Memory: two checks. (1) RLIMIT_AS (address space) set in the child before exec. Address space is not RSS: it
  over-counts reserved-but-untouched memory (thread stacks, allocator arenas), so this is a conservative
  approximation of the sandbox's 4 GB RSS cgroup limit; disable it with mem_mode="rss" if a solver trips it while
  its RSS is small. (2) The RSS of the whole process tree is polled every 50 ms; above the limit the group is killed
  -> status "memory".
- CPU: pinned to 2 cores with taskset/sched_setaffinity when possible; OMP_NUM_THREADS=2 etc.
- Files: RLIMIT_NOFILE 1024, no core dumps. The process/thread limit (256) is not enforced: RLIMIT_NPROC is per
  user and would break other work on a shared box.
- Disk: the algorithm copy and the instance are chmod read-only; the run gets its own tmp dir as HOME/TMPDIR
  (the sandbox uses /tmp, 64 MB; we do not cap its size, but report its size after the run).
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

MEMORY_LIMIT_MB = 4096
SOLUTION_MAX_BYTES = 16 * 1024 * 1024
NOFILE = 1024
POLL_S = 0.05


@dataclass
class RunResult:
    status: str  # ok | timeout | memory | crash | no_solution | too_large | start_error
    message: str
    wall_s: float
    peak_rss_mb: float
    returncode: int | None
    log_tail: str
    solution_path: str | None
    tmp_bytes: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _make_readonly(path: Path) -> None:
    for p in [path, *path.rglob("*")]:
        mode = p.stat().st_mode
        if p.is_dir():
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        else:
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | (stat.S_IXUSR if mode & stat.S_IXUSR else 0))


def _make_writable(path: Path) -> None:
    if not path.exists():
        return
    for p in [path, *path.rglob("*")]:
        try:
            p.chmod(p.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR | (stat.S_IXUSR if p.is_dir() else 0))
        except OSError:
            pass


def rmtree(path: Path) -> None:
    _make_writable(path)
    shutil.rmtree(path, ignore_errors=True)


def _tree_rss_mb(pid: int) -> float:
    if psutil is None:
        return 0.0
    try:
        proc = psutil.Process(pid)
        procs = [proc, *proc.children(recursive=True)]
    except psutil.Error:
        return 0.0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / (1024 * 1024)


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _dir_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def sandbox_env(slug: str, time_limit: int, home: Path, python: str) -> dict[str, str]:
    bindir = str(Path(python).parent)
    env = {
        "SANDBOX_PROBLEM": slug,
        "SANDBOX_TIMEOUT_S": str(time_limit),
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMBA_NUM_THREADS": "2",
        "HOME": str(home),
        "TMPDIR": str(home),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": f"{bindir}:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
    }
    venv = Path(python).parent.parent
    if (venv / "pyvenv.cfg").exists():
        env["VIRTUAL_ENV"] = str(venv)
    return env


def run_algorithm(
    algo_dir: Path,
    slug: str,
    instance_path: Path,
    time_limit: int = 60,
    workdir: Path | None = None,
    python: str | None = None,
    memory_mb: int = MEMORY_LIMIT_MB,
    mem_mode: str = "both",  # both | rss | as | none
    cpus: list[int] | None = None,
    keep: bool = True,
) -> RunResult:
    """Run <algo_dir>/solve.py on one instance. The workdir keeps algorithm/, in/, out/, tmp/, log.txt."""
    python = python or sys.executable
    algo_dir = Path(algo_dir).resolve()
    if not (algo_dir / "solve.py").exists():
        return RunResult("start_error", f"No algorithm for {slug}: {algo_dir}/solve.py missing", 0.0, 0.0, None, "", None)

    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix=f"forlab-{slug}-"))
    if work.exists():
        rmtree(work)
    (work / "in").mkdir(parents=True)
    (work / "out").mkdir()
    (work / "tmp").mkdir()
    alg = work / "algorithm"
    shutil.copytree(algo_dir, alg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "provenance.json"))
    inst = work / "in" / "instance.json"
    shutil.copyfile(instance_path, inst)
    _make_readonly(alg)
    inst.chmod(stat.S_IRUSR | stat.S_IRGRP)
    out = work / "out" / "solution.json"
    log_path = work / "log.txt"

    cmd = [python, "solve.py", "--problem", slug, "--instance", str(inst), "--output", str(out),
           "--time-limit", str(int(time_limit))]
    env = sandbox_env(slug, time_limit, work / "tmp", python)
    as_bytes = memory_mb * 1024 * 1024 if mem_mode in ("both", "as") else None

    def preexec():  # runs in the child between fork and exec
        os.setsid()
        if as_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (NOFILE, NOFILE))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if cpus:
            try:
                os.sched_setaffinity(0, set(cpus))
            except OSError:
                pass

    peak = 0.0
    status, message = "ok", ""
    start = time.monotonic()
    with open(log_path, "wb") as logf:
        try:
            proc = subprocess.Popen(cmd, cwd=alg, env=env, stdin=subprocess.DEVNULL, stdout=logf,
                                    stderr=subprocess.STDOUT, preexec_fn=preexec)
        except OSError as e:
            return RunResult("start_error", f"Could not start the command: {e}", 0.0, 0.0, None, "", None)
        pgid = proc.pid
        deadline = start + time_limit
        check_rss = mem_mode in ("both", "rss") and psutil is not None
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.monotonic()
            if check_rss:
                rss = _tree_rss_mb(proc.pid)
                peak = max(peak, rss)
                if rss > memory_mb:
                    status, message = "memory", f"Process was killed for exceeding the memory limit ({memory_mb} MB)"
                    _kill_group(pgid)
                    proc.wait()
                    break
            if now >= deadline:
                status, message = "timeout", f"Time limit exceeded ({int(time_limit)} s)"
                _kill_group(pgid)
                proc.wait()
                break
            time.sleep(POLL_S)
        # Leftover children (the sandbox tears the whole container down).
        _kill_group(pgid)
    wall = time.monotonic() - start
    rc = proc.returncode
    log_tail = _tail(log_path)

    if status == "ok":
        if rc != 0:
            if rc < 0:
                message = f"Killed by signal {-rc}"
            else:
                message = f"Exited with code {rc}"
            if "MemoryError" in log_tail or "std::bad_alloc" in log_tail or "Cannot allocate memory" in log_tail:
                status, message = "memory", f"Out of memory (limit {memory_mb} MB): {message}"
            else:
                status = "crash"
                last = [ln for ln in log_tail.strip().splitlines() if ln.strip()]
                if last:
                    message += f": {last[-1][:300]}"
        elif not out.exists():
            status, message = "no_solution", "The algorithm wrote no /work/out/solution.json"
        elif out.stat().st_size > SOLUTION_MAX_BYTES:
            status, message = "too_large", "The solution file is too large"
    tmp_bytes = _dir_bytes(work / "tmp")
    result = RunResult(status, message, wall, peak, rc, log_tail, str(out) if out.exists() else None, tmp_bytes)
    if not keep:
        rmtree(work)
        result.solution_path = None
    return result


def _tail(path: Path, nbytes: int = 4000) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-nbytes:].decode("utf-8", "replace")


@dataclass
class CheckResult:
    status: str  # feasible | infeasible | no_objective | checker_error
    feasible: bool
    violations: list[str]
    objective: float | None
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def run_checker(checker: Path, instance_path: Path, solution_path: Path, python: str | None = None,
                timeout: float = 600, result_path: Path | None = None) -> CheckResult:
    """Run the problem's feasibility_check.py like the evaluation does and read its result."""
    python = python or sys.executable
    try:
        solution = json.loads(Path(solution_path).read_text())
    except Exception as e:
        return CheckResult("checker_error", False, [f"solution is not valid JSON: {e}"], None,
                           "Checker exited with code 1")
    obj = solution.get("objective_value") if isinstance(solution, dict) else None
    if isinstance(obj, bool) or not isinstance(obj, (int, float)) or obj != obj or obj in (float("inf"), float("-inf")):
        return CheckResult("no_objective", False, ["objective_value missing or not a finite number"], None,
                           "The solution has no numeric objective_value")
    own_tmp = result_path is None
    rp = Path(result_path) if result_path else Path(tempfile.mkstemp(suffix=".json", prefix="check-")[1])
    try:
        proc = subprocess.run(
            [python, str(Path(checker).name), "--instance_path", str(Path(instance_path).resolve()),
             "--solution_path", str(Path(solution_path).resolve()), "--result_path", str(rp.resolve())],
            cwd=Path(checker).parent, capture_output=True, text=True, timeout=timeout,
            env={**os.environ, "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        try:
            res = json.loads(rp.read_text())
        except Exception:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
            return CheckResult("checker_error", False, tail, None, f"Checker exited with code {proc.returncode}")
    except subprocess.TimeoutExpired:
        return CheckResult("checker_error", False, ["checker timed out"], None, "Checker timed out")
    finally:
        if own_tmp:
            rp.unlink(missing_ok=True)
    feasible = bool(res.get("feasible"))
    violations = [str(v) for v in res.get("violations", [])]
    # The official checker adds computed_objective_value; the benchmark copies don't, but every one of them
    # rejects a reported objective that disagrees with the recomputed one, so the reported value is the score basis.
    computed = res.get("computed_objective_value", obj)
    if not feasible:
        return CheckResult("infeasible", False, violations, float(obj),
                           "Infeasible: " + "; ".join(violations[:5])[:1000])
    return CheckResult("feasible", True, [], float(computed), "")
