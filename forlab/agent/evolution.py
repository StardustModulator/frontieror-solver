"""Per-problem solver lineage and development-only selection."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from forlab.evaluate import InstanceEval

Paradigm = Literal["exact_mip", "matheuristic", "metaheuristic"]
PARADIGMS: tuple[Paradigm, ...] = get_args(Paradigm)


def internal_budget_s(time_limit: float) -> float:
    """Maximum solver wall time used by both feedback and archive diagnostics."""
    return time_limit - max(3.5, 0.08 * time_limit)


def dev_rank(dev_score: float, public_ok: bool, feasible_rate: float, max_wall_ratio: float, iteration: int) -> tuple:
    """Break dev ties consistently across islands, preferring the earlier snapshot on an exact tie."""
    return dev_score, public_ok, feasible_rate, -max_wall_ratio, -iteration


@dataclass(frozen=True)
class CandidateRecord:
    """One evaluated solver snapshot. Metadata must be JSON serializable."""

    id: str
    generation: int
    paradigm: Paradigm
    solver_path: str | Path
    dev_score: float
    held_out_score: float | None = None
    feasible_rate: float = 0.0
    max_wall_ratio: float = 1.0
    bottleneck_summary: str = ""
    parent_ids: list[str] = field(default_factory=list)
    backend_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    public_ok: bool = True
    iteration: int = 0

    def __post_init__(self) -> None:
        if self.paradigm not in PARADIGMS:
            raise ValueError(f"unknown paradigm {self.paradigm!r}")
        if not self.id or self.generation < 0:
            raise ValueError("a candidate needs an id and a nonnegative generation")
        if not 0 <= self.feasible_rate <= 1 or not math.isfinite(self.max_wall_ratio) or self.max_wall_ratio < 0:
            raise ValueError("expected feasible_rate in [0, 1] and a finite nonnegative max_wall_ratio")
        if not math.isfinite(self.dev_score) or (self.held_out_score is not None and not math.isfinite(self.held_out_score)):
            raise ValueError("scores must be finite")
        object.__setattr__(self, "solver_path", str(self.solver_path))

    def rank(self, use_held_out: bool = False) -> tuple:
        """Rank by dev score. The legacy use_held_out argument has no effect."""
        quality = self.metadata.get("dev_utility", self.metadata.get("raw_dev_score", self.dev_score))
        return dev_rank(quality, self.public_ok, self.feasible_rate, self.max_wall_ratio, self.iteration)


@dataclass
class IslandState:
    paradigm: Paradigm
    candidates: list[CandidateRecord] = field(default_factory=list)

    def elites(self, k: int) -> list[CandidateRecord]:
        return sorted(self.candidates, key=CandidateRecord.rank, reverse=True)[:k]


@dataclass
class EvolutionaryArchive:
    """Retain all generations for provenance, with separate elite pools for each search strategy."""

    islands: dict[Paradigm, IslandState] = field(
        default_factory=lambda: {name: IslandState(name) for name in PARADIGMS}, init=False
    )

    def _records(self) -> Iterable[CandidateRecord]:
        for island in self.islands.values():
            yield from island.candidates

    def add_candidate(self, candidate: CandidateRecord) -> None:
        if any(c.id == candidate.id for c in self._records()):
            raise ValueError(f"duplicate candidate id {candidate.id!r}")
        self.islands[candidate.paradigm].candidates.append(candidate)

    def select_parents(self, paradigm: Paradigm, k: int = 2, *, cross_island: bool = False) -> list[CandidateRecord]:
        """Mutate the local champion (k=1) or cross elites. Import donors for a new or sparse island.

        With cross_island=True, reserve the first slot for a local parent and prefer other islands for the rest.
        """
        if paradigm not in self.islands:
            raise ValueError(f"unknown paradigm {paradigm!r}")
        if k <= 0:
            return []
        local = self.islands[paradigm].elites(k)
        if len(local) == k and not cross_island:
            return local
        donors = [c for name, island in self.islands.items() if name != paradigm for c in island.elites(k)]
        donors.sort(key=CandidateRecord.rank, reverse=True)
        if cross_island:
            return (local[:1] + donors + local[1:])[:k]
        return (local + donors)[:k]

    def best_candidate(self, use_held_out: bool = False) -> CandidateRecord | None:
        """Always select on development results, including for callers passing the legacy flag."""
        return max(self._records(), key=CandidateRecord.rank, default=None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvolutionaryArchive:
        archive = cls()
        for name, state in data["islands"].items():
            if name not in archive.islands or state["paradigm"] != name:
                raise ValueError(f"invalid island {name!r}")
            for record in state["candidates"]:
                if record["paradigm"] != name:
                    raise ValueError(f"candidate {record['id']!r} belongs to a different island")
                archive.add_candidate(CandidateRecord(**record))
        return archive

    @staticmethod
    def summarize_bottlenecks(eval_rows: Iterable[InstanceEval | Mapping[str, Any]],
                              time_limit: float | None = None) -> str:
        return summarize_bottlenecks(eval_rows, time_limit)


def summarize_bottlenecks(eval_rows: Iterable[InstanceEval | Mapping[str, Any]], time_limit: float | None = None) -> str:
    """Compact development feedback from live InstanceEval rows or their persisted dictionaries."""
    rows = [r if isinstance(r, Mapping) else r.to_dict() for r in eval_rows]
    if not rows:
        return "No evaluation results yet."

    def name(row: Mapping[str, Any]) -> str:
        return str(row.get("instance", "?"))

    timeouts = [r for r in rows if r["status"] == "timeout"]
    margins = []
    late = 0
    for r in rows:
        # Failed runs receive a synthetic time_share of 1 even when they failed immediately.
        limit = r.get("time_limit") or r.get("time_limit_s") or time_limit
        if limit and r.get("runtime_s") is not None:
            if r["status"] == "feasible" and r["runtime_s"] > internal_budget_s(limit):
                late += 1
            margin = 1 - r["runtime_s"] / limit
        elif r["status"] == "timeout":
            margin = 0.0
        elif r["status"] == "feasible" and r.get("time_share") is not None:
            margin = 1 - r["time_share"]
        else:
            continue
        margins.append((margin, name(r)))
    timing = f"{len(timeouts)}/{len(rows)} timed out"
    if margins:
        margin, instance = min(margins)
        timing += f", least headroom {margin:.1%} on {instance}"
    if late:
        timing += f", {late} feasible runs past the internal deadline"
    if timeouts or late:
        timing += ". Cap each search call by the remaining internal budget."

    infeasible = [r for r in rows if r["status"] == "infeasible"]
    invalid = [r for r in rows if r["status"] not in ("feasible", "infeasible", "timeout", "memory", "skipped")]
    failures = f"{len(infeasible)} infeasible, {len(invalid)} other errors"
    for r in (infeasible + invalid)[:2]:
        detail = next(iter(r.get("violations") or []), r.get("message", ""))
        failures += f"\n  - {name(r)} ({r['status']}) {str(detail)[:200]}"

    # A reference has score 1 for both directions, including negative and zero objectives.
    feasible = [r for r in rows if r["status"] == "feasible"]
    scored = [r for r in feasible if r.get("score") is not None]
    gap = "No scored feasible instances."
    if scored:
        worst = min(scored, key=lambda r: r["score"])
        gap = f"Worst score shortfall from 1 is {max(0, 1 - worst['score']):.1%} on {name(worst)}"
    comparable = [r for r in feasible if r.get("objective") is not None and r.get("reference") is not None]
    if comparable:
        # Show the difference in objective units separately from the direction-aware score shortfall.
        row = max(comparable, key=lambda r: abs(r["objective"] - r["reference"]))
        difference = abs(row["objective"] - row["reference"])
        gap += (f"\n  - Largest absolute gap {difference:.6g} on {name(row)} "
                f"(objective {row['objective']:.6g} vs reference {row['reference']:.6g})")

    memory = f"{sum(r['status'] == 'memory' for r in rows)} memory failures"
    rss = [(r["peak_rss_mb"], name(r)) for r in rows if r.get("peak_rss_mb") is not None]
    if rss:
        peak, instance = max(rss)
        memory += f", peak RSS {peak:.1f} MB on {instance}"
    return (f"- **Timeout margin** {timing}\n- **Infeasibility** {failures}\n"
            f"- **Objective gap** {gap}\n- **Memory** {memory}")
