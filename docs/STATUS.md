# Status (26 Dec 2026 — v2 Evolutionary Engine)

> **Live Leaderboard Context (26 Dec 2026):** 1,127 Main-track teams; ranks 1–6 tied at **1.0417**. Registration closes **Wed 30 Dec 2026 10:29 AM IST**; Stage 1 opens **4 Jan 2027** (4 rounds × 10 unseen problems).
> **Legacy v1 Disclaimer:** `results/agent.json` and `results/agent.md` (`1.0172` overall, `private_only: false`) are **16 Dec 2026 v1 in-sample** benchmarks retained for historical reference only — they predate v2 frozen dev/held-out separation and private-only scoring.

## v2 Upgrades (PR #21, `feat/v2-stage1-evolutionary-engine`)
- **Strict Anti-Leakage & Single-Shot Held-Out Evaluation:** Candidate selection uses **dev results only**; the single frozen dev winner is evaluated **once** on the held-out split. Official (0–2) and synthetic pairwise (0–1) scales are kept strictly separated.
- **Isolated Agent Execution & Process-Group Cleanup:** Agent workspaces run in temporary directories outside the repo; frozen held-out instances are never copied into `runs/agent/`; `CodexBackend` defaults to `-s workspace-write`; both `CodexBackend` and `ClaudeBackend` use `start_new_session=True` + `os.killpg(..., SIGKILL)` on timeout.
- **Hardened AST Audit, 64 MiB `/tmp` Cap & API Submit Gate:** `audit_dir` / `audit_zip` AST-check every `.py` file per solver folder, detect cross-file `highspy`+`ortools` conflicts, and block `subprocess`/`os.system`/`os.popen`/`__import__`/`importlib.import_module`. Wired into `forlab pack`, `save_algorithm`, and `forlab api submit` (which requires `--confirm` or `--dry-run` and accepts `FRONTIEROR_TOKEN` fallback).
- **Live-Round Orchestration & Unseen-Problem Synthesis:** `forlab agent --tasks-dir / --round-dir` and `forlab round-run --solve` wire pulled rounds end-to-end; `synthesis.py` scales dict-keyed/relational structures cleanly across all 6 unseen benchmark problems with SHA-256 deduplication and fail-closed Stage-2 self-checkers; `starter_plugin/agent/main.py` excludes `gurobi_code.py` and delegates to v2 `forlab.agent`.

## Fresh Baseline Re-Bench (26 Dec 2026 — `baselines/hoffman1993`)
Saved to `results/hoffman1993_baseline_2026-12-26.json` (60 s limit, deterministic `SEED=20240613`, 6/6 feasible):
- **Private-only mean (5 large instances):** **0.8737** (mean runtime 44.95 s, time share 0.7491)
- **All-6 mean (incl. public `tiny_instance`):** **0.8947** (mean runtime 37.49 s)
- **Regression note:** `large_instance_3` scored **0.3683** (objective **562.0** vs Gurobi incumbent `207.0`, compared to `447` on 16 Dec 2026).

---

## Legacy v1 Archive (16 Dec 2026)

## Built
| Item (SPEC §) | State |
|---|---|
| 1. `forlab` package + CLI: `run` (sandbox-like harness), `bench`, `pack`, `fetch`, `gen`, `agent` | done |
| Harness: exact argv/env, empty stdin, read-only algorithm copy + instance, 2 pinned cores, wall-clock kill of the process group (→ timeout, 0), RLIMIT_AS 4 GB + tree-RSS polling (→ memory, 0), real checker, official score, public-instance-failure rule | done |
| 2. Generators: 6 testing problems in their exact benchmark schema (checked by the real checkers via the fallbacks, tiny + small sizes, in pytest) + 10 generic classes (cvrp, vrptw, knapsack, binpacking, assignment/GAP, p-median, set cover, job shop, max-cut, network design) with their own evaluators and baselines | done |
| 3. Baselines `baselines/<slug>/solve.py` for all 6 problems; fallbacks `fallbacks/<slug>/solve.py` for all 6 | done |
| 4. Agent loop `forlab/agent/` (Claude Code CLI backend + mock backend, held-out instances, best-candidate selection, provenance.json, usage-limit stop, MemAvailable ≥ 5000 MB guard) | done; real runs below |
| 5. Starter-kit plugin `starter_plugin/agent/main.py` (`find_algorithm(problem, tools, settings)` on the Claude Code CLI) | done (not run against the live starter: needs a site login) |
| 6. Tests (132, ~20 s) + GitHub Actions (ruff, pytest, smoke bench on tiny instances, pack) | done, CI green |
| 7. Benchmarks `results/baselines.{md,json}`, `results/agent.md` | done |
| 8. Docs: README, docs/RULES.md, STRATEGY.md, SHIVA-STEPS.md, this file | done |

Environment: `.venv` with Python 3.12.16 and exactly the python-3.12 image's versions (numpy 2.5.3, scipy 1.18.1,
pandas 3.0.6, networkx 3.7, ortools 9.15.6755, pulp 4.0.0, highspy 1.15.1, pyomo 6.10.1) + psutil; optional extras
pyscipopt 6.3.0, numba 0.68.1 (`uv sync --extra extras`).

## Baseline benchmark (60 s per instance, all 36 benchmark instances, `results/baselines.md`)
| problem | mean score | feasible | mean runtime s |
|---|---:|---:|---:|
| cordeau2006 (DARP) | 1.0105 | 6/6 | 55.9 |
| fischetti1998 (OP) | 1.0000 | 6/6 | 8.3 |
| barnhart2000 (ODIMCF) | 0.9995 | 6/6 | 55.8 |
| hoffman1993 (SPP) | 0.9105 | 6/6 | 37.0 |
| bodur2017 (SCFLP) | 1.0005 | 6/6 | 52.6 |
| nagy2015 (VRPDDP) | 1.0797 | 6/6 | 55.9 |
| **overall** | **1.0001** | **36/36** | time share 0.738 |

Scores are vs the Gurobi references (1 h runs; many are incumbents, which is why > 1 is possible). Max runtime 57.6 s.

## Agent loop (real Claude backend, claude-opus-5-5 medium)
Every `algorithms/<slug>/solve.py` was written by the `forlab agent` workflow (Claude Code as the designer);
`provenance.json` next to each records model, iteration, prompt hash and the sha256 of solve.py (verified to match).
No human edited any of them.

Workflow change (branch `workflow/agent-selftest`): the designer agent may now run `python3` experiments and gets
generated large-scale `practice/` instances to test on. Before this, most of its Bash experiments were denied, and
first attempts often failed on large instances.

Benchmark of the selected agent-written algorithms, 60 s, all 36 benchmark instances, sequential (`results/agent.md`):

| problem | agent-written | baseline (yardstick) |
|---|---:|---:|
| cordeau2006 (DARP) | 1.0108 | 1.0105 |
| fischetti1998 (OP) | 1.0000 | 1.0000 |
| barnhart2000 (ODIMCF) | 0.9996 | 0.9995 |
| hoffman1993 (SPP) | 1.0130 | 0.9105 |
| bodur2017 (SCFLP) | 1.0006 | 1.0005 |
| nagy2015 (VRPDDP) | 1.0791 | 1.0797 |
| **overall** | **1.0172** (36/36 feasible) | **1.0001** (36/36 feasible) |

Reference points from the testing-stage leaderboard (16 Dec): top teams about 1.0282, best organizer baseline 0.9907.
Our local scores use the benchmark's Gurobi references, which are a proxy for the frozen official references, so they
are not directly comparable to leaderboard scores.

Refinement runs (seeded from the previous best agent output) improved hoffman1993 from 0.9535 to 1.0351 in the loop
evaluation; the others did not improve. Some agent calls were cut off (exit 143) by infrastructure interruptions;
their candidates were still evaluated and the best kept.

## Known gaps / risks
- **Provenance of baselines.** `baselines/` and `fallbacks/` were written by Claude Code sub-agents during this build,
  not through `forlab agent`, so they have no `provenance.json`. They are a yardstick, not submission material. Only
  `algorithms/` (written by the workflow) should be packed for real submissions.
- **hoffman1993 large_3** (sparse SPP): the baseline scored 0.46; the refined agent-written algorithm scores 1.078 there. HiGHS also ignores its time
  limit on the dense large_4 (hangs in the MIP); the baseline survives through a watchdog thread that exits with code 0
  at the safety deadline (the best solution is always on disk). The same HiGHS behaviour can bite agent-written code.
- **highspy + ortools can't be imported in one process** with the pinned versions (duplicate HiGHS symbols). Recorded
  in RULES and in the agent prompt.
- **Objective used for scoring**: the benchmark checkers don't output `computed_objective_value`; we score the reported
  objective, which the checkers accept within a tolerance (0.1 % for barnhart2000). The official score uses the
  recomputed value.
- **Memory limit** is approximated (RLIMIT_AS + RSS polling, no cgroup); process/thread limit 256 and /tmp 64 MB
  are not enforced. No Docker on this box, so `frontieror test --docker` was never run.
- **Public instances**: the site's public instance names for each problem aren't known; we assume `tiny_instance`.
- Several baselines (cordeau2006, nagy2015, barnhart2000, bodur2017) run to ~56 s even when they can't improve: fine
  for score, costs on the time-share tiebreak.
- Not done: a self-written checker step for Stage 2 (no published checkers then), portfolio/evolutionary selection
  across several agent runs, a live test of `starter_plugin` inside the official starter.
- `forlab fetch` was checked with `--dry-run` against the live Hugging Face listing (adulyasak2015); a real download
  was not run in this build. Fetched tasks go to `data/fetched/` (gitignored).
