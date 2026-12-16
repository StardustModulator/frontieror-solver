# FrontierOR Challenge — the rules that matter to us

Sources are the saved copies of the official pages in `docs/refs/` (captured 16 Dec 2026). If a page changes, the
page wins; update this file. Times: EST = UTC−5, IST = UTC+5:30, so **IST = EST + 10 h 30 min**.

## Tracks
| Rule | Source |
|---|---|
| Two tracks, scored separately: **Main** (we submit algorithm code; it runs in their sandbox, open-source deps only) and Self-hosted (we submit solutions; commercial solvers allowed). **The champion and all prizes come from the Main track.** | `docs.md` "Tracks at a glance"; `faq.txt`; `home.txt` (prize pool $21,000: $10,000 / $5,000 / $1,500 / …) |
| The team picks its track when it is created; the owner can change it until registration closes, then it is locked. | `docs.md` "Choosing a track"; `faq.txt` |

## The agentic-workflow rule (most important)
| Rule | Source |
|---|---|
| **"Algorithms must be produced by your team's agentic workflow. You may build and improve the workflow, but not edit its algorithms by hand."** | `terms.txt` §4; `docs.md` intro |
| Stage 2 Main-track finalists submit their algorithm code **and the source code of their agentic framework**. Prize-eligible submissions are audited. | `docs.md` "Stages"; `faq.txt`; `docs_main_submission-format.md` (audit of deps) |

**Our rule:** humans never edit `algorithms/*`. The only writer of `algorithms/<slug>/` is
`forlab.agent.loop.save_algorithm()`, which also writes `provenance.json` (backend, model, effort, iteration, prompt
hash, timestamp, eval results, sha256 of every file). `baselines/` and `fallbacks/` are *reference solvers* that the
lead Claude Code session and its sub-agents wrote while building this lab; they are used for benchmarking, as the
yardstick for the workflow, and (opt-in, `--seed-from`) as a starting point the agent may improve. Before any
submission, make sure every folder in the archive comes from `algorithms/` with a provenance file — never pack
`baselines/` for a real submission without Shiva's explicit decision.

## Sandbox (Main track)
| Rule | Source |
|---|---|
| Run as `python solve.py --problem <slug> --instance /work/in/instance.json --output /work/out/solution.json --time-limit <s>`, cwd `/work/algorithm` (read-only), stdin empty, stdout/stderr not shown. | `docs_main_submission-format.md` "How your algorithm is run" |
| Env: `SANDBOX_PROBLEM`, `SANDBOX_TIMEOUT_S`, `OMP_NUM_THREADS=2`, `HOME=/tmp`, `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`. | same, "Environment variables" |
| 2 vCPU x86-64, **4 GB RAM no swap** (over = killed), time limit 10 s / 60 s / 5 min by problem (testing stage: all 60 s), 1 GB disk for /work, only `/work/out` and `/tmp` (64 MB) writable, no network, 256 processes+threads, 1,024 open files, uid 1000. | same, "Sandbox limits"; `docs_problems.md` "Time limits" |
| **An algorithm still running at its limit scores 0, even if it already wrote a solution.** | `docs_main_scoring.md`; `docs_main_submission-format.md` |
| Solution: one JSON object ≤ 16 MB with numeric `objective_value`; the checker recomputes the objective and rejects a mismatch. | `docs_main_submission-format.md` "The solution file" |

## Libraries / images
| Rule | Source |
|---|---|
| Images `python-3.12` (**default**) and `python-3.14`, Debian bookworm: numpy 2.5.3, scipy 1.18.1, pandas 3.0.6, networkx 3.7, ortools 9.15.6755, pulp 4.0.0, highspy 1.15.1, pyomo 6.10.1 (+deps). | `docs_main_submission-format.md` "Our images"; `docs_main_api.md` (`default_image`: `python-3.12`) |
| Extra open-source PyPI packages: ≤ 50 lines, ≤ 10 KB, names only (no URLs/options), installed once outside the time limit (≤ 10 min). Commercial solvers are refused (gurobipy, cplex, xpress, mosek, hexaly, …). | same, "Extra packages" |
| Our local venv mirrors the python-3.12 image exactly (see `README.md`); pyscipopt 6.3.0 and numba 0.68.1 are installed only as optional "extra packages". | `pyproject.toml`, `uv.lock` |

## Archive
| Rule | Source |
|---|---|
| zip / tar / tar.gz ≤ **4 MB**; one folder per open-round problem named by its slug, each with `solve.py`; **each folder stands alone** (copy shared code); a problem without a folder scores 0; one wrapper folder is OK; links, absolute paths, `..`, > 10,000 entries or > 256 MB unpacked are refused. | `docs_main_submission-format.md` "The archive" |

## Scoring
| Rule | Source |
|---|---|
| Feasible instance score = objective vs frozen reference: min → ref/obj, max → obj/ref when both positive; both negative → obj/ref (min) or ref/obj (max); opposite signs or reference 0 → 2 if better, 0 if worse; equal → 1; **capped at 2**. Infeasible / rejected / timeout / OOM / crash → 0. | `docs_main_scoring.md` "Instance score" (implemented in `forlab/scoring.py`, tested in `tests/test_scoring.py`) |
| Averaged within problem, then across problems; only private instances count. | same |
| **Public instances run first; if the algorithm fails on one, the problem's remaining instances are skipped and score 0.** | same, "What can happen to an instance" |
| Ties: lower time used (algorithm time ÷ limit, 1 without a feasible solution), then earlier submission. | same, "Leaderboard" |
| No logs, objectives or run times are shown for private instances. | same, "What you see" |

## Submissions and calendar
| Rule | Source |
|---|---|
| **1 submission per team per day**, **4 per day in the testing stage**, reset 00:00 EST = **10:30 AM IST**. Every upload that passes the upload checks counts, even if it later fails. Best completed submission per round counts. | `terms.txt` §4; `docs.md` "Daily submissions"; `docs_main_submission-flow.md` |
| Testing stage (6 practice problems, scores don't count) until registration closes. | `faq.txt`; `problems.txt` |
| **Registration + team formation close 27 Dec 2026 23:59 EST = Mon 28 Dec 2026 10:29 AM IST.** Track locks then. | `docs.md`; `faq.txt`; `getting-started.txt` |
| Stage 1: 4 weekly rounds of 15 problems. Round 1 opens **Mon 4 Jan 2027 00:00 EST = 10:30 AM IST**; then 11, 18, 25 Jan (same time). Each round open 7 days; a submission must be accepted before the round closes. Stage 1 ends 31 Jan 2027 23:59 EST = Mon 1 Feb 10:29 AM IST. A skipped round counts 0. | `docs.md` "Stages", "Rounds"; `home.txt` timeline |
| Stage 2 (final): **8–14 Feb 2027**, new problems outside the benchmark; finalists chosen from the Stage 1 ranking; rules published 1 Feb 2027. | `docs.md`; `faq.txt` |
| Checkers are published for the testing stage and Stage 1, not for Stage 2. Formal formulations stay private. | `docs_problems.md` "Checkers", "What stays private" |

## Where the docs and our spec differ, or need care (doc wins)
1. `docs/refs/rules.txt` is a saved "Page not found" page: there is no separate rules page; the rules are in the docs, FAQ and terms.
2. The official checker adds `reported_objective_value` and `computed_objective_value` to its result and the score
   uses the computed one. The benchmark copies in `data/benchmark/tasks/*/feasibility_check.py` don't output them, but
   all six reject a reported objective that disagrees with the recomputed one — within a tolerance (barnhart2000:
   0.1 % relative). So `forlab` scores the *reported* objective; it can differ from the official computed value by at
   most the checker's tolerance. Algorithms must report the exact recomputed value anyway.
3. The starter kit's `AGENTS.md`/`frontieror.toml` say algorithms run with **Python 3.14**, while the docs/API say the
   default image is **python-3.12**. We test on 3.12: submit with the `python-3.12` image (the default).
4. Formulations are private in the competition, so the agent loop gives the agent only what the site publishes
   (description, schemas, checker, public instances) — never `mathematical_formulation.md` or `gurobi_code.py`.
5. Which benchmark instances are the site's public ones is not stated (the site lists 1–2 "test instances" per
   testing problem). `forlab` treats `tiny_instance` as public by default (`--public` to change).
6. Local finding (not in the docs): with the pinned versions, `highspy` and `ortools` cannot be imported in the same
   Python process (duplicate HiGHS symbols → ImportError). scipy's `milp`/`linprog` work alongside ortools. Assume the
   official image behaves the same.
