"""Pure EST weekday planning for offline rehearsals. No execution or submission hooks."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    """Use a matched development baseline. Charge elapsed worker time even on a failed revision."""

    gain: float | None
    worker_s: float

    def __post_init__(self):
        if not math.isfinite(self.worker_s) or self.worker_s <= 0:
            raise ValueError("Expected positive finite elapsed worker time")
        if self.gain is not None and not math.isfinite(self.gain):
            raise ValueError("Expected a finite utility gain")

    def rate(self) -> float:
        return pooled_rate([self])


def pooled_rate(history: Sequence[Probe]) -> float:
    """Recent nonnegative improvement per occupied hour, including unsuccessful work."""
    recent = history[-2:]
    if not recent:
        return 0.0
    return sum(max(0.0, v.gain or 0.0) for v in recent) * 3600 / sum(v.worker_s for v in recent)


@dataclass(frozen=True)
class Slot:
    start_s: int
    duration_s: int
    problem: str | None
    action: str


def plan_day(weekday: int, problems: Sequence[str], validated: set[str],
             history: Mapping[str, Sequence[Probe]], *, workers: int = 1,
             adaptive: bool = False, retries: int = 2, unresolved_attempts: int = 0,
             observe_batch: Callable[[tuple[Slot, ...]], Mapping[str, Probe]] | None = None) -> list[Slot]:
    """Simulate one weekday from midnight EST. Reserve a final batch for distinct transient retries.

    Monday starts with one baseline per problem. On later days repairs go first.
    Adaptive allocation is experimental and only available at full coverage on Wed/Thu.
    An optional synthetic trace supplies measured outcomes only after a batch finishes.
    """
    if weekday not in range(5) or workers < 1 or retries < 0 or unresolved_attempts < 0 or not problems:
        raise ValueError("Invalid weekday or capacity")
    if len(set(problems)) != len(problems) or not validated.issubset(problems):
        raise ValueError("Expected unique problems and known validated results")
    duration = 1800 if weekday == 4 else 3600
    batches = math.ceil(len(problems) / workers) + math.ceil(retries / workers)
    if batches * duration > (18 if weekday == 4 else 24) * 3600:
        raise ValueError("Planned work exceeds the EST window")
    slots = []
    ordered = sorted(problems, key=lambda p: (p in validated, p))
    adapt = adaptive and not unresolved_attempts and weekday in (2, 3) and len(problems) == len(validated)
    observations = {p: list(history.get(p, ())) for p in ordered}
    allocated = dict.fromkeys(ordered, 0)
    for i, name in enumerate(ordered):
        start = i // workers * duration
        action = ("baseline", "probe", "improve", "improve", "replay")[weekday]
        if weekday and name not in validated:
            action = "repair"
        if adapt:
            if i == 0:
                name = min(ordered, key=lambda p: (len(history.get(p, ())), p))
                action = "explore"
            else:
                # Never run two revisions of the same problem concurrently. Limit daily concentration.
                busy = {s.problem for s in slots if s.start_s == start}
                name = max((p for p in ordered if p not in busy and allocated[p] < 2),
                           key=lambda p: (pooled_rate(observations[p]) / (1 + allocated[p]), -allocated[p]))
        allocated[name] += 1
        slots.append(Slot(start, duration, name, action))
        if observe_batch and ((i + 1) % workers == 0 or i + 1 == len(ordered)):
            batch = tuple(slots[i // workers * workers:])
            outcomes = observe_batch(batch)
            if set(outcomes) != {s.problem for s in batch}:
                raise ValueError("Expected one observation per completed slot")
            for p, probe in outcomes.items():
                if not isinstance(probe, Probe) or probe.worker_s > duration:
                    raise ValueError("Expected a measured probe within the reserved slot")
                observations[p].append(probe)
    stop = slots[-1].start_s + duration
    for i in range(retries):
        slots.append(Slot(stop + i // workers * duration, duration, None, "retry"))
    return slots
