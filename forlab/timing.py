"""Private, append-only measurements. No scoring or retry decisions live here."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

NS = 1_000_000_000
POLICY = {
    "version": "stall-v1", "clock_divergence_ns": NS, "poll_delay_ns": NS,
    "guard_delay_ns": NS, "wide_bracket_ns": NS // 10, "slow_phase_ns": NS,
    "same_thresholds_for_all_sides": True, "retain_originals": True,
    "replace_timeouts": False, "automatic_retries": False, "change_scores": False,
    "suspect_pair_if_either_flagged": True, "first_legal_budget_s": 10,
}
_session = ContextVar("private_timing_session", default=None)
_trial = ContextVar("private_timing_trial", default=None)
_tags = ContextVar("private_timing_tags", default=None)


def write_private(path: Path, data):
    """Publish a complete record exactly once inside a fresh, owner-only directory."""
    payload = json.dumps(data, allow_nan=False, indent=2).encode()
    stage = path.with_suffix(".partial")
    with os.fdopen(os.open(stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(payload)
    if path.exists():
        raise FileExistsError(path)
    os.rename(stage, path)


def clock_sample():
    before = time.monotonic_ns()
    real = time.time_ns()
    try:
        boot = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    except (AttributeError, OSError):
        boot = None
    after = time.monotonic_ns()
    return {"mono_ns": (before + after) // 2, "real_ns": real, "boot_ns": boot, "bracket_ns": after - before}


def stall_flags(data):
    """Neither package identity nor exit status is an input to this test."""
    flags = []
    if any(abs(value or 0) >= POLICY["clock_divergence_ns"] for name in ("real", "boot")
           for value in (data.get(name + "_minus_mono_ns"), data.get("solver_" + name + "_minus_mono_ns"),
                         data.get(name + "_max_step_ns"))):
        flags.append("clock_divergence")
    if data["max_poll_gap_ns"] >= POLICY["poll_delay_ns"]:
        flags.append("poll_delay")
    if (data.get("guard", {}).get("late_by_ns") or 0) >= POLICY["guard_delay_ns"]:
        flags.append("guard_delay")
    if data.get("uncertain") or data.get("tree_cpu_s") is None:
        flags.append("uncertain")
    return flags


def uncovered(start, end, spans):
    """Subtract the union of measured intervals, including nested and overlapping phases."""
    cursor, gap = start, 0
    for span in sorted(spans, key=lambda s: s["start_ns"]):
        left, right = max(start, span["start_ns"]), min(end, span["end_ns"])
        if right > cursor and right > left:
            gap += max(0, left - cursor)
            cursor = right
    return gap + end - cursor


class Session:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        write_private(self.root / "policy.json", POLICY)
        self.lock = threading.Lock()
        self.count = 0
        self.previous = None
        self.locks = []
        self.cases = {}

    def case_id(self, slug, name):
        # Link the same case across calibration, paired and individual repeats without writing identifiers.
        with self.lock:
            return self.cases.setdefault((slug, name), len(self.cases) + 1)

    def new_trial(self, limit, tags, queued, serial):
        with self.lock:
            self.count += 1
            index = self.count
            previous, self.previous = self.previous if serial else None, None
        return Trial(self, index, limit, tags, queued, previous)


class Trial:
    def __init__(self, session, index, limit, tags, queued, previous):
        self.root = session.root / f"trial-{index:02d}"
        self.root.mkdir(mode=0o700)
        self.previous = previous
        self.last = None
        self.last_poll = None
        self.data = {
            **tags, "trial_id": index, "version": "timing.v1", "policy_id": POLICY["version"],
            "limit_ns": int(limit * NS), "samples": {}, "spans": [], "probes": {},
            "poll_count": 0, "max_poll_gap_ns": 0, "terminal_gap_ns": None,
            "between_trials_ns": None, "unattributed_ns": None, "previous_trial_id": None,
            "user_cpu_s": None, "system_cpu_s": None, "tree_cpu_s": None,
            "cpu_scope": "leader_plus_waited_descendants", "cpu_source": "wait4",
            "accounting_complete": False, "exited_on_own": None, "guard": {},
            "checker_status": None, "returncode": None, "wall_s": None,
            "uncertain": False, "real_max_step_ns": None, "boot_max_step_ns": None,
        }
        now = self.sample("dispatch")
        self.span("queue", queued, now)
        write_private(self.root / "started.json", self.data)

    def sample(self, label=None):
        now = clock_sample()
        d = self.data
        if label:
            d["samples"][label] = now
        if now["bracket_ns"] >= POLICY["wide_bracket_ns"] or now["boot_ns"] is None:
            d["uncertain"] = True
        if self.last:
            for name in ("real", "boot"):
                key = name + "_ns"
                for prev, suffix in ((self.last, "_max_step_ns"), (d["samples"]["dispatch"], "_minus_mono_ns")):
                    if now[key] is None or prev[key] is None:
                        d[name + suffix] = None
                        continue
                    delta = (now[key] - prev[key]) - (now["mono_ns"] - prev["mono_ns"])
                    if suffix == "_minus_mono_ns" or abs(delta) >= abs(d[name + suffix] or 0):
                        d[name + suffix] = delta
        self.last = now
        mono = now["mono_ns"]
        if label == "wall_end":
            first = d["samples"]["solver_start"]
            for name in ("real", "boot"):
                key = name + "_ns"
                d["solver_" + name + "_minus_mono_ns"] = (
                    None if first[key] is None or now[key] is None
                    else (now[key] - first[key]) - (mono - first["mono_ns"]))
        if label == "solver_start":
            self.last_poll = mono
            if self.previous:
                index, end, spans = self.previous
                d.update(previous_trial_id=index, between_trials_ns=mono - end,
                         unattributed_ns=uncovered(end, mono, spans + d["spans"] + current_session().locks))
        return mono

    def poll(self, terminal=False):
        now = self.sample("wall_end" if terminal else None)
        gap = now - self.last_poll
        if gap > self.data["max_poll_gap_ns"]:
            self.data.update(max_poll_gap_ns=gap, gap_start_ns=self.last_poll, gap_end_ns=now)
        if terminal:
            self.data["terminal_gap_ns"] = gap
        else:
            self.data["poll_count"] += 1
        self.last_poll = now

    def span(self, name, start, end):
        self.data["spans"].append({"name": name, "start_ns": start, "end_ns": end, "duration_ns": end - start})

    def solver(self, result):
        self.data.update(termination=result.status, wall_s=result.wall_s, returncode=result.returncode,
                         peak_rss_mb=result.peak_rss_mb)
        write_private(self.root / "solver.json", self.data)

    def finish(self, session, serial):
        self.sample("released")
        d = self.data
        d["flags"] = stall_flags(d)
        d["suspect"] = any(f != "uncertain" for f in d["flags"])
        d["slow_phases"] = sorted({s["name"] for s in d["spans"] if s["duration_ns"] >= POLICY["slow_phase_ns"]})
        d["slow_probes"] = [k for k, v in d["probes"].items() if v["max_ns"] >= POLICY["slow_phase_ns"]]
        d["complete"] = ("termination" in d and "status" in d and "uncertain" not in d["flags"]
                         and d.get("first_legal", {}).get("complete", True))
        write_private(self.root / "result.json", d)
        if serial and "wall_end" in d["samples"]:
            with session.lock:
                session.previous = (d["trial_id"], d["samples"]["wall_end"]["mono_ns"], d["spans"])


def current_session():
    return _session.get()


def current():
    return _trial.get()


def tags():
    return _tags.get() or {}


@contextmanager
def private_timing(root):
    session = Session(root)
    token = _session.set(session)
    try:
        yield session
    finally:
        _session.reset(token)
        write_private(session.root / "locks.json", session.locks)


@contextmanager
def label(**fields):
    token = _tags.set({**tags(), **fields})
    try:
        yield
    finally:
        _tags.reset(token)


@contextmanager
def trial(session, limit, metadata, queued, serial):
    if session is None:
        yield None
        return
    obj = session.new_trial(limit, metadata, queued, serial)
    ctx = _session.set(session)
    token = _trial.set(obj)
    try:
        yield obj
    except BaseException:
        obj.data.update(uncertain=True, harness_error=True)
        raise
    finally:
        _trial.reset(token)
        _session.reset(ctx)
        obj.finish(session, serial)


@contextmanager
def phase(name, *, probe=False):
    obj = current()
    session = current_session()
    if obj is None and session is None:
        yield
        return
    start = time.monotonic_ns()
    try:
        yield
    finally:
        end = time.monotonic_ns()
        if obj is None:
            if name.startswith("exclusive_"):
                session.locks.append({"name": name, "start_ns": start, "end_ns": end, "duration_ns": end - start})
        elif probe:
            p = obj.data["probes"].setdefault(name, {"count": 0, "total_ns": 0, "max_ns": 0})
            p["count"] += 1
            p["total_ns"] += end - start
            if end - start >= p["max_ns"]:
                p.update(max_ns=end - start, max_start_ns=start)
        else:
            obj.span(name, start, end)
