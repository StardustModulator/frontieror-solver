# FrontierOR Challenge — the rules that matter to us

Checked against the [official overview](https://frontieror-challenge.com/docs),
[timeline](https://frontieror-challenge.com/) and [terms](https://frontieror-challenge.com/terms) on **26 Dec 2026**.
The live pages take precedence over the 16 Dec snapshots in `docs/refs/`, especially for dates and manual edits.
EST is UTC−5 and IST is UTC+5:30, so **IST = EST + 10 h 30 min**.

## Tracks
| Rule | Source |
|---|---|
| **Main** teams submit algorithm code to run in the official sandbox with open-source dependencies only. Self-hosted teams submit solutions and can use commercial solvers. The tracks rank separately. | [Track comparison](https://frontieror-challenge.com/docs) |
| **The champion and all prizes come from Main.** The $21,000 pool pays $10,000 for first place, $5,000 for second and $1,500 each for third through sixth. | [Awards](https://frontieror-challenge.com/) |
| Choose a track when creating the team. The owner can change it until registration closes, when the choice locks. | [Team rules](https://frontieror-challenge.com/docs) |

## Who can edit algorithm code

The [21 Dec 2026 update](https://frontieror-challenge.com/terms) applies to both tracks.

| Stage | Rule |
|---|---|
| Testing | The workflow must generate every algorithm and every revision. No manual edits. |
| Stage 1 | The workflow must generate the algorithm first. **Teams may edit that code by hand and submit the revision for scoring.** |
| Stage 2 | Evaluation is autonomous. No manual edits or other human intervention. Incorporate useful Stage 1 changes into the workflow beforehand. |

**Our practice** is to preserve the original generated files. Only `forlab.agent.loop.save_algorithm()` writes
`algorithms/<slug>/` and its local `provenance.json` (backend, model, effort, iteration, prompt hash, timestamp,
evaluation and SHA256 of each file). Keep Stage 1 edits in a separate copy with a record of the changes.
The original Claude Code development sessions produced `baselines/` and `fallbacks/` as reference solvers for
benchmarks or as opt-in seeds via `--seed-from`.

For a generated ZIP, run `forlab audit-zip` with the exact `--expected` slugs and `--provenance-root algorithms`.
`forlab.blend` checks each selected folder against its own root. Mixing in `baselines/` requires
`--allow-stage1-manual`. Use that exception only for Stage 1 review. Verify the code began in the workflow
and get Shiva's explicit approval before uploading. A matching hash establishes consistency with a local record
and cannot establish authorship or eligibility.

The local audit checks each `solve.py` for blocked commercial and network imports, the `highspy`/`ortools`
conflict and hardcoded `/workspace/` paths. It also looks for all four command-line flags as string literals
in nontrivial solvers. Run the solver on public instances too, since static checks cannot verify runtime behavior.

## Sandbox (Main track)
| Rule | Source |
|---|---|
| Run as `python solve.py --problem <slug> --instance /work/in/instance.json --output /work/out/solution.json --time-limit <s>`, cwd `/work/algorithm` (read-only), stdin empty, stdout/stderr not shown. | `docs_main_submission-format.md` "How your algorithm is run" |
| The environment sets `SANDBOX_PROBLEM`, `SANDBOX_TIMEOUT_S`, `OMP_NUM_THREADS=2`, `HOME=/tmp`, `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`. | same, "Environment variables" |
| Each instance gets 2 x86-64 vCPUs and **4 GB RAM without swap**. Exceeding memory ends the run. Disk space is 1 GB for `/work`. Only `/work/out` and `/tmp` (64 MB) are writable. No network. Limits are 256 processes and threads combined, 1,024 open files, uid 1000. | [Sandbox limits](https://frontieror-challenge.com/docs/main/submission-format) |
| The time limit per instance is 10 s, 60 s or 5 min depending on the problem. All testing problems get 60 s. **An algorithm still running at its limit scores 0, even if it already wrote a solution.** | [Time limits](https://frontieror-challenge.com/docs/problems) and [scoring](https://frontieror-challenge.com/docs/main/scoring) |
| Write one JSON object ≤ 16 MB with numeric `objective_value` and exit with code 0. The checker recomputes the objective and rejects a mismatch. | `docs_main_submission-format.md` "The solution file" |

## Libraries / images
| Rule | Source |
|---|---|
| Both Debian bookworm images, `python-3.12` (**default**) and `python-3.14`, include numpy 2.5.3, scipy 1.18.1, pandas 3.0.6, networkx 3.7, ortools 9.15.6755, pulp 4.0.0, highspy 1.15.1, pyomo 6.10.1 and dependencies. | `docs_main_submission-format.md` "Our images" and `docs_main_api.md` |
| Up to 50 extra open-source PyPI packages in 10 KB. Extras, versions and markers are allowed. No URLs, paths or pip options. Installation runs once outside the time limit (≤ 10 min). Commercial solvers such as gurobipy, cplex, xpress, mosek and hexaly are refused. Prize-eligible submissions are audited. | [Submission format](https://frontieror-challenge.com/docs/main/submission-format) |
| Our local venv pins the solver libraries to the Python 3.12 image versions. pyscipopt 6.3.0 and numba 0.68.1 are optional extra packages. | `README.md`, `pyproject.toml`, `uv.lock` |

## Archive
| Rule | Source |
|---|---|
| Upload a zip, tar or tar.gz ≤ **4 MB**. Use one folder per open-round problem named by its slug, each with `solve.py`. **Each folder stands alone** so copy shared code. Missing problems score 0. One wrapper folder is OK. The portal rejects links, absolute paths, backslashes, `..`, > 10,000 entries or > 256 MB unpacked. | [Archive rules](https://frontieror-challenge.com/docs/main/submission-format) |

## Scoring
| Rule | Source |
|---|---|
| For positive objective and frozen reference, use ref/obj for minimization and obj/ref for maximization. Reverse the ratios when both are negative. With opposite signs or a zero reference, a better result scores 2 and a worse one 0. Equal values score 1. **Scores are capped at 2.** Infeasibility, rejection, timeout, OOM or crash scores 0. | `docs_main_scoring.md` "Instance score" (implemented in `forlab/scoring.py`, tested in `tests/test_scoring.py`) |
| Average within each problem, then across problems. Only private instances count. | same |
| **Public instances run first. If the algorithm fails on one, the problem's remaining instances are skipped and score 0.** | same, "What can happen to an instance" |
| Ranking ties go to lower time used (algorithm time ÷ limit, 1 without a feasible solution). When choosing a team's round-best submission, earlier submission breaks a further tie. | [Scoring](https://frontieror-challenge.com/docs/main/scoring) |
| No logs, objectives or run times are shown for private instances. | same, "What you see" |

## Submissions and calendar

**Registration, team formation and testing close Tue 29 Dec 2026 at 23:59 EST = Wed 30 Dec 2026 at
10:29 AM IST.** The team track locks then. Testing allows 4 submissions per team per day. The
[8 practice problems](https://frontieror-challenge.com/problems) are `cordeau2006`, `stocksim2026`,
`wang2019_lmts`, `fischetti1998`, `barnhart2000`, `hoffman1993`, `bodur2017` and `nagy2015`.
Testing scores do not count and none of these problems will appear in Stage 1.

### Stage 1 Qualification, 4–29 Jan 2027

There are **4 weekly rounds × 10 problems = 40 problems**. Every round includes unseen problems outside the
public FrontierOR collection. The organizers [expect 20–40% overall](https://frontieror-challenge.com/faq).

| Round | Opens Mon 00:00 EST = 10:30 AM IST | Closes Fri 23:59 EST | Same cutoff Sat 10:29 AM IST |
|---|---|---|---|
| 1 | 4 Jan | 8 Jan | 9 Jan |
| 2 | 11 Jan | 15 Jan | 16 Jan |
| 3 | 18 Jan | 22 Jan | 23 Jan |
| 4 | 25 Jan | 29 Jan | 30 Jan |

- **Up to 5 submissions per team per round, 1 per day Monday–Friday EST only.** Daily limits reset at
  00:00 EST (10:30 AM IST). Unused attempts expire. No weekend submissions or revisions to closed rounds.
- The Main portal must receive the upload by the Friday cutoff, including the full 23:59 minute. Evaluation can
  finish later. A [refused upload](https://frontieror-challenge.com/docs/main/submission-flow) costs no attempt.
  An accepted upload counts even if evaluation later fails.
- The best completed submission per round counts. The ranking averages all released problems, with zero for
  skipped rounds. Finalists qualify separately by track on all 40 problems, by score then time used.

### Stage 2 Final, 8–14 Feb 2027

The organizers publish detailed rules on 1 Feb 2027. The workflow runs autonomously on new problems outside the
benchmark with unseen instances. Main finalists submit algorithm code and the source of the agentic framework.
Private final instances determine the final ranking. [Checkers](https://frontieror-challenge.com/docs/problems)
are public in testing and Stage 1 and private in Stage 2. Formal formulations stay private throughout.

## Where the docs and our spec differ, or need care (doc wins)
1. `docs/refs/rules.txt` is a saved "Page not found" page. Use the official docs, FAQ and terms.
2. The official benchmark checker adds `reported_objective_value` and `computed_objective_value` to its result and the score
   uses the computed one. The original six local benchmark copies in `data/benchmark/tasks/*/feasibility_check.py`
   omit these fields and check the reported objective against the recomputed one within a tolerance (0.1% relative
   for `barnhart2000`). So `forlab` scores the *reported* objective. It can differ from the official computed value by at
   most the checker's tolerance. Algorithms must report the exact recomputed value anyway.
3. The starter kit's `AGENTS.md`/`frontieror.toml` say algorithms run with **Python 3.14**, while the docs/API say the
   default image is **python-3.12**. We test on 3.12 and submit with the `python-3.12` image.
4. Formulations are private in the competition, so the agent loop gives the agent only what the site publishes
   (description, schemas, checker, public instances) — never `mathematical_formulation.md` or `gurobi_code.py`.
5. Which benchmark instances are the site's public ones is not stated (the site lists 1–2 "test instances" per
   testing problem). `forlab` treats `tiny_instance` as public by default (`--public` to change).
6. Local tests with the pinned versions show that `highspy` and `ortools` cannot be imported in the same
   Python process (duplicate HiGHS symbols → ImportError). scipy's `milp`/`linprog` work alongside ortools. Assume the
   official image behaves the same.
