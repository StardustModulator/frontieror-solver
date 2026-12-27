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
  -> status "memory". On Linux also check the child's exit high-water mark when it exceeds the
  launcher's RSS at fork. Smaller peaks may be inherited. Neither measure can reconstruct the
  whole tree's simultaneous peak between samples.
- CPU: pinned to 2 cores with taskset/sched_setaffinity when possible; OMP_NUM_THREADS=2 etc.
- Files: RLIMIT_NOFILE 1024, no core dumps. The process/thread limit (256) is not enforced: RLIMIT_NPROC is per
  user and would break other work on a shared box.
- Disk: the algorithm copy and the instance are chmod read-only. The run's HOME/TMPDIR has a 64 MiB
  limit checked at each poll and on exit. Short-lived files between samples can escape detection.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import resource
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import time as _clock
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

MEMORY_LIMIT_MB = 4096
SOLUTION_MAX_BYTES = 16 * 1024 * 1024
TMP_MAX_BYTES = 64 * 1024 * 1024
NOFILE = 1024
POLL_S = 0.05

# Per-round capacity is shared by the agent, probe and evaluation paths. A nested
# checker in a trial already owns its caller's permit, including with a one-slot pool.
round_memory = ContextVar("round_memory", default=None)
_lease_owner = ContextVar("lease_owner", default=None)


class RoundCapacity:
    """A round may reserve all its evaluation slots for an isolated comparison."""

    def __init__(self, slots: int):
        self.slots = slots
        self._pool = threading.BoundedSemaphore(slots)
        self._entry = threading.Lock()

    def acquire(self, blocking=True):
        if not self._entry.acquire(blocking):
            return False
        try:
            return self._pool.acquire(blocking)
        finally:
            self._entry.release()

    def release(self):
        self._pool.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()

    @contextmanager
    def exclusive(self):
        with self._entry:
            held = 0
            try:
                for _ in range(self.slots):
                    self._pool.acquire()
                    held += 1
                yield
            finally:
                for _ in range(held):
                    self._pool.release()


def inside_lease():
    return _lease_owner.get() is not None


@contextmanager
def exclusive_evaluations():
    pool = round_memory.get()
    if inside_lease():
        raise RuntimeError("Cannot upgrade an active evaluation lease")
    if pool is None:
        yield
        return
    with pool.exclusive() if isinstance(pool, RoundCapacity) else pool:
        token = _lease_owner.set(pool)
        try:
            yield
        finally:
            _lease_owner.reset(token)


@contextmanager
def memory_lease(capacity=None):
    pool = round_memory.get() if capacity is None else capacity
    if pool is None or pool is _lease_owner.get():
        yield
        return
    with pool:
        token = _lease_owner.set(pool)
        try:
            yield
        finally:
            _lease_owner.reset(token)


class SolutionWatcher:
    """Record each completed write of out/solution.json with its time since launch.

    Uses inotify (close-after-write, rename-into-place, create). Snapshots are kept in memory
    so the evaluator can check which write was the first legal solution. Observation only:
    it never touches the solver or its files beyond reading them.
    """

    _CLOSE_WRITE, _MOVED_TO, _CREATE = 0x8, 0x80, 0x100
    MAX_SNAPSHOTS = 4000
    MAX_BYTES = 512 << 20

    def __init__(self, outdir: Path):
        self.outdir = Path(outdir)
        self.events: list[tuple[float, bytes]] = []
        self.truncated = False
        self.ok = False
        self._bytes = 0
        self._stop = threading.Event()
        self._thread = None
        try:
            self._libc = ctypes.CDLL("libc.so.6", use_errno=True)
            self._fd = self._libc.inotify_init1(os.O_NONBLOCK)
            if self._fd < 0:
                return
            rc = self._libc.inotify_add_watch(self._fd, str(self.outdir).encode(),
                                              self._CLOSE_WRITE | self._MOVED_TO | self._CREATE)
            self.ok = rc >= 0
        except (OSError, AttributeError):
            self.ok = False

    def start(self):
        if self.ok:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _drain(self):
        while True:
            try:
                buf = os.read(self._fd, 65536)
            except (BlockingIOError, OSError):
                return
            if not buf:
                return
            i = 0
            while i < len(buf):
                _wd, _mask, _cookie, ln = struct.unpack_from("iIII", buf, i)
                name = buf[i + 16:i + 16 + ln].split(b"\0", 1)[0].decode(errors="replace")
                i += 16 + ln
                if name != "solution.json":
                    continue
                t = _clock.monotonic()
                try:
                    data = (self.outdir / "solution.json").read_bytes()
                except OSError:
                    continue
                if len(self.events) >= self.MAX_SNAPSHOTS or self._bytes + len(data) > self.MAX_BYTES:
                    self.truncated = True
                    continue
                self._bytes += len(data)
                self.events.append((t, data))

    def _run(self):
        poll = select.poll()
        poll.register(self._fd, select.POLLIN)
        while not self._stop.is_set():
            poll.poll(5)
            self._drain()
        self._drain()

    def stop(self):
        if self._thread is not None:
            self._stop.wait(0.01)
            self._stop.set()
            self._thread.join(2)
        if self.ok:
            try:
                os.close(self._fd)
            except OSError:
                pass


@dataclass
class RunResult:
    status: str  # ok | timeout | memory | tmp_limit | crash | no_solution | too_large | start_error
    message: str
    wall_s: float
    peak_rss_mb: float
    returncode: int | None
    log_tail: str
    solution_path: str | None
    tmp_bytes: int = 0  # peak sampled size of HOME/TMPDIR
    writes: list = field(default_factory=list)  # [(monotonic time, solution bytes)] of observed writes
    writes_started: float | None = None  # monotonic time just before the solver was launched
    writes_observed: bool = False  # False when inotify was unavailable
    writes_truncated: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("writes", "writes_started", "writes_observed", "writes_truncated"):
            data.pop(key, None)
        return data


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
            if p.is_symlink():
                continue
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
    except psutil.Error:
        return 0.0
    procs = [proc]
    try:
        procs.extend(proc.children(recursive=True))
    except psutil.Error:
        pass  # A vanished descendant must not erase the parent's observation.
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / (1024 * 1024)


def _launcher_rss_mb() -> float:
    """Estimate the pre-exec RSS that Linux can include in a child's wait4 result."""
    if psutil is not None:
        try:
            return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        except psutil.Error:
            pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _poll_memory(proc: subprocess.Popen, monitor: bool, launcher_mb: float) -> tuple[int | None, float]:
    """Reap only this Popen child. Linux wait4 reports KiB even after the last live poll."""
    if not monitor or not sys.platform.startswith("linux") or not hasattr(os, "wait4"):
        return proc.poll(), 0.0
    # This loop exclusively owns the child. Polling first would discard its rusage.
    pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
    if not pid:
        return None, 0.0
    proc.returncode = os.waitstatus_to_exitcode(status)
    peak = usage.ru_maxrss / 1024
    # This is a maximum across exec, not a sum. Never subtract the parent
    # footprint or discount a live post-exec observation.
    return proc.returncode, peak if peak > launcher_mb else 0.0


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _dir_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            info = p.lstat()
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
        except OSError:
            pass
    return total


def solver_budget(time_limit: int, reserve_seconds: int) -> int:
    """The seconds a solver is told it has. Local experiment only: the competition tells it the full limit."""
    if reserve_seconds < 0 or (reserve_seconds and reserve_seconds >= time_limit):
        raise ValueError(f"reserve must be >= 0 and below the {time_limit} s time limit, got {reserve_seconds}")
    return time_limit - reserve_seconds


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


@memory_lease()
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
    reserve_seconds: int = 0,
) -> RunResult:
    """Run <algo_dir>/solve.py on one instance. The workdir keeps algorithm/, in/, out/, tmp/, log.txt.
    reserve_seconds shortens only the limit the solver is told; the kill stays at time_limit."""
    solver_limit = solver_budget(time_limit, reserve_seconds)
    python = python or sys.executable
    algo_dir = Path(algo_dir).resolve()
    if not (algo_dir / "solve.py").exists():
        return RunResult("start_error", f"No algorithm for {slug}: {algo_dir}/solve.py missing", 0.0, 0.0, None, "", None)

    work = Path(workdir).absolute() if workdir else Path(tempfile.mkdtemp(prefix=f"forlab-{slug}-"))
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
           "--time-limit", str(int(solver_limit))]
    env = sandbox_env(slug, solver_limit, work / "tmp", python)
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
    tmp_bytes = 0
    status, message = "ok", ""
    watcher = SolutionWatcher(work / "out").start()
    start = time.monotonic()
    check_rss = mem_mode in ("both", "rss")
    with open(log_path, "wb") as logf:
        launcher_mb = _launcher_rss_mb() if check_rss and sys.platform.startswith("linux") else 0.0
        try:
            proc = subprocess.Popen(cmd, cwd=alg, env=env, stdin=subprocess.DEVNULL, stdout=logf,
                                    stderr=subprocess.STDOUT, preexec_fn=preexec)
        except OSError as e:
            return RunResult("start_error", f"Could not start the command: {e}", 0.0, 0.0, None, "", None)
        pgid = proc.pid
        deadline = start + time_limit
        while True:
            rc, exit_peak = _poll_memory(proc, check_rss, launcher_mb)
            if rc is not None:
                peak = max(peak, exit_peak)
                if exit_peak > memory_mb:
                    status, message = "memory", f"Exit peak exceeded the memory limit ({memory_mb} MB)"
                break
            tmp_bytes = max(tmp_bytes, _dir_bytes(work / "tmp"))
            if tmp_bytes > TMP_MAX_BYTES:
                _kill_group(pgid)
                proc.wait()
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
                status = "timeout"
                _kill_group(pgid)
                proc.wait()
                break
            time.sleep(POLL_S)
        # Leftover children (the sandbox tears the whole container down).
        _kill_group(pgid)
    wall = time.monotonic() - start
    watcher.stop()
    rc = proc.returncode
    log_tail = _tail(log_path)

    # A fast solver can finish between polls, even with a valid solution already written.
    tmp_bytes = max(tmp_bytes, _dir_bytes(work / "tmp"))
    # The first poll after the deadline may already have reaped a successful child.
    # Judge the same wall time we report, against the official (unreserved) limit.
    if status == "timeout" or wall > time_limit:
        status, message = "timeout", f"Time limit exceeded ({int(time_limit)} s)"
    elif tmp_bytes > TMP_MAX_BYTES:
        status, message = "tmp_limit", f"/tmp usage of {tmp_bytes} bytes exceeded the 64 MiB limit"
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
    result = RunResult(status, message, wall, peak, rc, log_tail, str(out) if out.exists() else None, tmp_bytes,
                       writes=list(watcher.events), writes_started=start, writes_observed=watcher.ok,
                       writes_truncated=watcher.truncated)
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


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate checker result field")
    return fields


def _read_verdict(raw: str, objective: float) -> CheckResult:
    res = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(res, dict) or not isinstance(res.get("feasible"), bool):
        raise ValueError("expected a boolean feasibility verdict")
    diagnostics = ("violations", "violated_constraints", "violation_magnitudes")
    if any(not isinstance(res.get(key, []), list) for key in diagnostics):
        raise ValueError("expected lists of violations")
    if not res["feasible"]:
        violations = [str(v) for v in res.get("violations", [])]
        return CheckResult(
            "infeasible", False, violations, objective, "Infeasible: " + "; ".join(violations[:5])[:1000]
        )
    if any(res.get(key) for key in diagnostics):
        raise ValueError("positive verdict conflicts with violations")
    # Benchmark checkers validate the reported objective; official checkers provide a computed one.
    computed = res.get("computed_objective_value", objective)
    if type(computed) not in (int, float) or not math.isfinite(computed):
        raise ValueError("invalid computed objective")
    return CheckResult("feasible", True, [], float(computed), "")


@memory_lease()
def run_checker(checker: Path, instance_path: Path, solution_path: Path, python: str | None = None,
                timeout: float = 600, result_path: Path | None = None) -> CheckResult:
    """Run feasibility_check.py. An explicit result_path must be new, never an old verdict."""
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
    if result_path is None:
        fd, name = tempfile.mkstemp(suffix=".json", prefix="check-")
        os.close(fd)
        rp = Path(name)
    else:
        rp = Path(result_path)
        try:
            rp.touch(mode=0o600, exist_ok=False)
        except OSError as exc:
            return CheckResult("checker_error", False, [str(exc)], None, "Need a fresh checker result path")
    try:
        proc = subprocess.run(
            [python, str(Path(checker).name), "--instance_path", str(Path(instance_path).resolve()),
             "--solution_path", str(Path(solution_path).resolve()), "--result_path", str(rp.resolve())],
            cwd=Path(checker).parent, capture_output=True, text=True, timeout=timeout,
            env={**os.environ, "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if proc.returncode != 0:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
            return CheckResult("checker_error", False, tail, None, f"Checker exited with code {proc.returncode}")
        try:
            return _read_verdict(rp.read_text(), float(obj))
        except (OSError, ValueError, OverflowError, RecursionError) as exc:
            return CheckResult("checker_error", False, [str(exc)], None, "Invalid checker result")
    except subprocess.TimeoutExpired:
        return CheckResult("checker_error", False, ["checker timed out"], None, "Checker timed out")
    finally:
        if own_tmp:
            rp.unlink(missing_ok=True)
