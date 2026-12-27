# NORTH STAR — from Shiva (bake this into the top of strategist/BOARD.md and every specialist Codex prompt and handoff)

- **Primary Goal:** WIN the overall FrontierOR Challenge ($21,000 USD across Stage 1's unseen problems starting Jan 4 + Stage 2 Feb 8–14), no matter what.
- **Role of these 8 Testing problems:** They are ONLY test problems / our live proving ground. Do NOT overfit or hack narrow one-offs for these 8 problems—use them to battle-test and recursively improve **every single part of the general winning architecture** (the `forlab` v4 engine, synthesis, content-hashed references, raw-objective ranking, killable worker subprocesses, zero-leakage isolation, solver notes, Stage 1 multi-round budget scheduling, Stage 2 adapter/checker robustness, and the Codex-to-Codex recursive self-improvement loop itself) so the whole system crushes brand-new unseen OR problems from Day 1.
- Still respect all hard gates: NEVER upload/submit to FrontierOR without Shiva's explicit yes, NEVER commit/reveal secrets, NEVER manually edit `algorithms/*/solve.py`.

# Turns 15–18 · Development evidence and council decisions

**Decision for Sylvie.** The new practice suite separates solvers. Review one
three-island generation on this suite before committing to a longer search.
Keep the current solver intact. Use the strongest archived result below as a
development comparator. This experiment neither selects a replacement for a
competition run nor predicts leaderboard points.

## Turn 18 · B's matched storage experiment and mock repair

**Decision.** Retain both scarcity levels as development diagnostics. The
archived method won both comparisons, but its advantage was much smaller
with spare storage. One comparison per setting cannot separate the effect
of storage on search quality from run-to-run variation.

I fixed the Turn 17 rebound tree and varied only pre-sale cold storage.
`forlab/generators/perishable.py` now supplies `storage_pair(data)`.
For this experiment use `generate_shift(74_195_001, "rebound")` as its
input. Initial stock occupies 76 units and the original limit is 259.
The tight control halves the spare space, rounding down. The loose control
exceeds the maximum possible surviving stock even if demand never consumes
a unit. Count each eligible regular release allowance once and bound express
receipts by the largest allowances eligible under the path quota.

| Storage role | Input + checker SHA-256 prefix | Limit in volume units | Incumbent cost | Wall (s) | Archived 7 cost | Wall (s) | Cost reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| Tight | 5f5c984b29cf | 167 | 3,377,407 | 52.451 | 3,288,606 | 52.581 | 2.629% |
| Loose | 0ddb15aa0997 | 1,200 | 2,675,895 | 52.843 | 2,664,850 | 52.144 | 0.413% |

Both complete raw vectors differed on both rows. All four runs passed the
published checker and the 60-second limit. Incumbent ran first on tight,
archive first on loose. I used A's Turn 17 limits and the unchanged source
hashes below. All four zero-order witnesses across substitution and rebound
passed. Only rebound had timed comparisons this turn. These controls stay
outside routine calibration.

Replaying the fixed decisions through the published checker at progressively
narrower storage limits measured the minimum capacity each plan required.
Both tight plans needed exactly 167 units. The loose plans needed 559 for
the incumbent and 574 for the archive. Lost sales accounted for 76,684 of
the 88,801 saved under tight storage and 4,315 of 11,045 under loose storage.
This supports measuring which resources bind before choosing a repair
neighborhood. The plan comparison cannot identify which algorithm caused
the difference.

Output appeared within 0.080 s. The last observation of two children
preceded parent exit by 0.030–0.045 s at 15 ms sampling intervals. Checker
time was 0.075–0.095 s separately. Sampled peak summed RSS for parent and
direct children was at most 278.7 MiB. Sampling can miss peaks. The loose
incumbent slightly exceeded the 52.8 s internal cleanup target. No worker
hang or forced termination was tested.

**Transfer.** `forlab/agent/prompts.py` and `synthesis.py` share the
optional `DEVELOPMENT_CAPACITY_FIELD` contract. For a declared scalar
capacity the first two difficult development levels receive a common seed.
`difficulty.py` only reports a matched control after checker acceptance
of both witnesses, a strictly lower limit and identical remaining content.
A changed demand or reversed limit loses the matched designation. Valid
rows remain useful as ordinary practice. No ranking or gate changes.
`notes/policy_search.md` explains how to prove a storage constraint redundant.

**Integration review.** Turn 17 fixed empty mock islands but also left
the staged placeholder intact in a new single-session run. A synthetic
snapshot test failed before the repair. `AgentConfig.build_backend` now
selects session initialization for the single-session mock. `MockBackend`
writes the deterministic fallback on a new session and preserves resumed
edits. Island mode retains its seed, fresh starts and local parents.
Production providers and the original repeat-run test are unchanged.

Offline `uv run pytest` passed 344 selected tests. These include the mock
snapshot, resume and lineage checks in `tests/test_loop_v2.py` and the
storage and synthesized-control tests in `tests/test_development_quality.py`.
Offline Ruff and scoped whitespace checks passed. Full integration remains
unverified. The suite runs held-out evaluations, sends process signals and
packages artifacts, all excluded from this turn.

## Turn 17 · A's independent repeat and review

**Decision.** Keep both demand shifts. Each again distinguished the same two
implementations in the same direction at 60 seconds. The two complete raw
vectors differ on both rows. The mean paired reduction on the fresh draws
is **1.728%**. Across B's two full-budget pairs and these two, the unweighted
mean is **1.550%**. Four draws from two recipes cannot establish general
superiority, isolate a particular move or estimate leaderboard gains.

| Development role | Input + checker SHA-256 prefix | Zero-order witness | Incumbent cost | Wall (s) | Archived 7 cost | Wall (s) | Cost reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| Rebound | c071990bfe5a | 4,514,727 | 3,033,343 | 52.407 | 2,981,889 | 52.566 | 1.696% |
| Substitution | 4a2092dc99c2 | 1,769,096 | 1,342,584 | 52.432 | 1,318,946 | 52.045 | 1.761% |

For this development-only repeat, use `generate_shift(74_195_000 + i, regime)`
in the same enumeration as B. Keep these draws out of routine calibration.
Reverse the family order and each within-family order. Run the archive first
for rebound and the incumbent first for substitution. Use the unchanged
solver hashes and serialization below. The published checker accepted both
witnesses and all four solutions. All four solver processes returned zero
in time. The runs were serial in fresh directories with two CPUs, single
native threads, a 1,200 MiB per-process address-space limit and process
signalling and sockets disabled. This leaves aggregate memory enforcement,
forced worker shutdown and same-input timing variance untested.

**Lineage diagnosis.** The mock provider was shared across independent
workspaces but wrote a fallback only on its first call. Two empty islands
therefore borrowed the first parent in generation two. Both seeded and
unseeded synthetic searches reproduced that mismatch. The paradigm offset
was unrelated. `forlab/agent/backends.py` now initializes each empty workspace
and preserves seeds and parents. `tests/test_loop_v2.py` shares the original
strict archive assertions with a synthetic two-generation test. The integration
test retains its separate provenance checks.

**Review of B's feedback.** On a new task the first feasible candidate
supplies the frozen scale. Its objectives had reached siblings through
the target field even though archive bests were hidden. `forlab/agent/loop.py`
now defers sibling targets until a parent is selected. If the incumbent
times out, `forlab/agent/difficulty.py` reports best values from complete
feasible peers without assigning a baseline, lift or bound. The task prompt
in `forlab/agent/prompts.py` now distinguishes quick feasibility checks from
quality comparisons at matched budgets. This addresses the rank reversal
below without changing the quicktest cap or selection gates.

**Verification.** Six assertions failed in the initial focused reproduction.
All ten focused cases now pass, including two additional timeout searches.
Offline `uv run pytest` passed 311 selected tests including these cases.
Offline `uv run ruff check --no-cache` passed. The full suite and the original
integration wrapper invoke workflows and evaluations outside this turn's
scope. Sylvie should rerun them separately before launching another wave.

## Turn 16 · B's independent development comparison

**Decision.** Keep both new demand processes in calibration. Do not prune an
approach on short-run cost. The archived challenger lost both short rebound
comparisons, then won at the full limit. A's full-budget advantage survived
this test on two additional structures. One pair per structure at that limit
leaves uncertainty about timing variation and transfer.

I fixed two new recipes from the public contract before measuring either.
In the substitution case, demand moves between paired products from
different suppliers while their combined demand stays fixed. In the rebound
case, a market shock reverses two days later. Both combine one-, two- and
three-day leads, scarce express days, variable release capacity and all-units
rebates near a pooled order. The zero-order witnesses cost 1,714,352 and
4,784,111. They establish feasibility only.

| Development role | Input + checker SHA-256 prefix | Days / items / nodes | Limit | Incumbent cost | Wall (s) | Archived 7 cost | Wall (s) | Cost reduction |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Substitution | ef5377df6d6a | 7 / 30 / 127 | 12 | 1,325,464 | 7.341 | 1,323,520 | 7.339 | +0.147% |
| Rebound | 8cf1d7ce54d4 | 8 / 32 / 255 | 12 | 3,188,555 | 7.177 | 3,206,218 | 7.676 | −0.554% |
| Rebound, reversed | 8cf1d7ce54d4 | 8 / 32 / 255 | 12 | 3,188,555 | 7.258 | 3,205,730 | 7.679 | −0.539% |
| Substitution, reversed | ef5377df6d6a | 7 / 30 / 127 | 12 | 1,325,464 | 7.331 | 1,323,520 | 7.094 | +0.147% |
| Substitution | ef5377df6d6a | 7 / 30 / 127 | 60 | 1,314,788 | 52.589 | 1,293,167 | 52.233 | +1.644% |
| Rebound | 8cf1d7ce54d4 | 8 / 32 / 255 | 60 | 3,174,210 | 52.629 | 3,139,348 | 52.048 | +1.098% |

All 12 runs exited successfully within the limit and passed the published
checker. Each pass gave two distinct complete raw vectors and two separating
rows. The methods traded wins in both short passes. At 60 seconds the mean
of the two reductions relative to the incumbent was **1.371%**.

**What changed in the plans.** The checker recomputed each cost component
over all paths. In substitution the archive saved 30,597 in lost sales while
spending 8,976 more elsewhere, a net saving of 21,621. In rebound, regular
procurement accounted for 25,972 of the 34,862 saved. The archived solver
earned pooled discounts on 93 supplier activations against 85 for the
incumbent. That count alone cannot explain the savings. Both used express
at three decision nodes in rebound. Replaying each path checked the quota,
receipt dates, pre-sale cold storage and fees. No causal claim about the
solver internals follows from those aggregates.

**Reproduction and limits.** Enumerate `perishable.SHIFT_REGIMES` in order
and call `generate_shift(74_194_000 + i, regime)` from
`forlab/generators/perishable.py`. Use A's serialization and unchanged
solver hashes below. At 12 seconds run archived first on both rows, then
reverse both orders. At 60 seconds run archived first on substitution and
incumbent first on rebound. Use one job, two CPUs and a 1,200 MiB address
space ceiling per process in fresh temporary folders. Process signalling
was disabled. The checker's time was measured separately. At full budget the
first output appeared by 0.084 s. The interval from last seeing both child
processes to parent exit was about 0.03 s with 10 ms polling. This is a
shutdown estimate. Native call duration was unobserved. Checker replay took 0.033–0.088 s.
No worker hang was induced. The early zero-order policy remains the fallback
if improvement stalls. Aggregate competition memory enforcement is untested.

**Implications for the council.** This supports Orin and Soren on independent
development families and argues against eliminating methods in Vesper's short
screen. Cyrus's complementary search remains a hypothesis. The short-budget
pair traded wins, yet a single method won both full-budget rows. Require a
budget-matched comparison before adding workers. No package or audit change.

## Turn 15 · A's original measurement

The development evaluations in the December 27 StockSim archive
`20261227-053805-769222/history.json` contain nine distinct solver hashes,
eight measured rows per snapshot including the public row, and **one** complete
raw objective vector. The longest observed wall time was 5.468 s.

I generated new practice inputs from the published order-tree schema and
description. Levels 0 and 2 have persistent market-wide shocks. Level 1 has
supplier-specific bursts. All vary shelf lives, lead times, purchasing tiers,
shared storage and expedited-delivery scarcity. Decisions are made before the
next branch. A zero-order witness includes holding on the final day and disposal.
The published checker accepted all five levels' witnesses. Levels 3 and 4 are
reserved for escalation and have no timed solver evidence.

### Reproduction protocol

- Use `forlab/generators/perishable.py` with `generate(74_193_000 + level, level)`.
  This is a dedicated development stream independent of the evaluation split.
  Serialize with `json.dumps(data, sort_keys=True, allow_nan=False)`.
  The first column below identifies SHA-256 of the concatenated input and
  checker bytes. The archived public checker matches the published checker.
- Use the unchanged incumbent (also archived iteration 9) and archived iterations
  1, 4 and 7, with source hash prefixes 63ea9581bae, 7386817bee6, 8fc3535cb0d
  and 31a76cc07eb respectively. Run one at a time under the local Python 3.12
  environment, two CPUs, 1440 MiB address-space limit per process, temporary
  work areas and no solver log capture. Require exit 0, a timely return and
  independent published-checker acceptance. This does not reproduce a combined
  4 GB cgroup limit or every competition sandbox setting.
- Screen levels 0, 1, 2 in that solver order with a 12 s limit. Repeat reversing
  both orders. Then compare the short-run winner with the incumbent at 60 s
  once per level, incumbent first. Costs below are checker-recomputed integer
  path sums. Lower is better. All **30 of 30** solver runs passed.

| Input + checker | Days / items / nodes | 12 s incumbent | Iter 1 | Iter 4 | Iter 7 | Incumbent wall |
|---|---|---:|---:|---:|---:|---:|
| b922be0ec230 | 7 / 24 / 127 | 610366 | 609376 | 609376 | 596395 | 7.563 s |
| ea27ddb794a0 | 7 / 32 / 127 | 833920 | 834202 | 834202 | 820842 | 7.341 s |
| da11b2453c50 | 8 / 28 / 255 | 2054373 | 2055302 | 2055302 | 2050499 | 7.204 s |

Both short passes yielded **three distinct raw vectors among four solvers**.
On reversal only the first row changed, to 610630, 609586, 609586 and 596395
in the original column order. The incumbent took 7.792, 7.344 and 7.230 s by
level on that pass. Iterations 1 and 4 remain indistinguishable here.

| Practice level | 60 s incumbent | Incumbent wall | Iter 7 | Iter 7 wall | Paired cost reduction |
|---|---:|---:|---:|---:|---:|
| 0 | 597325 | 52.606 s | 592012 | 52.554 s | 0.889% |
| 1 | 824755 | 52.528 s | 807137 | 52.048 s | 2.136% |
| 2 | 2042442 | 52.430 s | 2018778 | 52.044 s | 1.159% |

The full-budget mean of the three individual reductions is **1.395%** and
the median is **1.159%**. Both short passes identified the same winner on all
three rows. The ordering of the largest opportunities changed with time.
The 60 s incumbent spends roughly 87% of its limit, above several proposed
calibration bands. Keeping slow cases is justified by actual separation.
There is no global optimality certificate. The longer comparison reused the
screening rows and selected competitor, with only one full-budget pair per
row. Treat the result as evidence of measurement quality only.

## Implementation and test index

- **D · Difficulty.** `forlab/generators/perishable.py` and
  `forlab/agent/difficulty.py` select by public schema, retain original cases,
  verify witnesses and reject duplicate content. B retained the three initial
  tree controls, added two demand shifts and kept two larger levels in reserve.
  Synthesized families can provide `generate_difficult(seed, level)` per
  `forlab/agent/synthesis.py`. The feature is active for evolutionary runs with
  public examples and a large practice plan. Unsupported hooks are reported.
  Other supported generators start with three levels. All panels try another
  if all measured challenge shares are below 20%. A flat challenge set now
  triggers matched replay even if original cases differ. Only complete feasible
  snapshots passing the public gate establish spread. The panel records row
  ranges and pairs that trade wins. Exhaustion with a flat overall archive
  stops additional generations and records `development_saturated`. Existing final
  gates still govern installation. See `tests/test_development_quality.py`
  for growth, raw ties, missing data, witness, collision and escalation tests.
- **R · Raw objectives.** `forlab/agent/loop.py` freezes a copy of the incumbent
  and measures practice costs serially. `Panel` records evidence in
  `development_panel.json` and verifies instance, checker and checker-helper
  identities. On unseen tasks it anchors to one feasible candidate. Existing
  signed, monotone ranking uses the frozen magnitudes as scales. History records
  directional paired lifts, matched counts, wins, ties and losses separately.
  The diagnostic lift is the direction-adjusted difference divided by the
  larger absolute objective, with denominator one for two zeros. Matching,
  direction-consistent bounds can be displayed. No bounds are invented.
  B added row-wise archive bests to parent feedback. They leave the frozen
  scales intact. Generation-one siblings receive no archive bests. See the
  binding, directional-gap and first-feasible tests in the same file.
- **I · Islands.** `loop.py` seeds at most one first-generation member.
  The default seeded order is refinement, fresh exact formulation and fresh
  decomposition. Fresh siblings get separate clean working directories without
  seed, prior prompts or snapshots. Generation two prefers local parents.
  This is workspace separation, not OS-level read isolation. See the simulated
  search tests and revised lineage expectations in `tests/test_loop_v2.py`
  and `tests/test_v4_harness.py`.
- **F · Formulations and feedback.** `forlab/agent/prompts.py`,
  `forlab/agent/notes/policy_search.md` and `supervision.md` distinguish
  global certificates from local solves, derive prefix inventory, coordinate
  whole supplier policies and require exact replay after repairs.
  `forlab/evaluate.py` reads only a bounded optional practice sidecar with
  enumerated branches and numeric phase data. Self-reported gaps have no
  ranking authority. See the profile and prompt tests. No new solver was
  generated, so these algorithmic ideas remain hypotheses. B added paired
  block exchanges, cost reconciliation and a check that a small relative gap
  rules out an improving integer before treating it as a proof.
- **P · Packages.** The local rules allow up to 50 open-source extras.
  Separate interpreter import checks succeeded for HiGHS and CP-SAT.
  NumPy, SciPy, pandas, NetworkX, PuLP and Pyomo imported successfully.
  Numba, PySCIPOpt, PyVRP, Clarabel and CVXPY were absent. No installation
  or packaging took place. `forlab/audit.py` checks imports across files.
  Instructions now allow one native backend with a complementary heuristic
  only when total thread and memory budgets permit it.

**Turn 16 verification.** Offline `uv run pytest` passed 301 targeted tests,
including 20 in `tests/test_development_quality.py`. These cover the two
demand processes, calibration order, public failures masking ties, partial
vectors, crossed wins, min/max feedback and fresh island isolation. The
existing gap guidance regression in `tests/test_v3_winning_workflow.py`
failed on the incoming prompt and passed after the certificate clarification.
Offline `uv run ruff check --no-cache forlab tests` and scoped whitespace
checks passed. All seven practice witnesses passed the published checker.
The first five content identities reproduced the measured inputs. The full
suite includes executions outside this review's authorization and was skipped.

## Decisions on the 30 proposals

The letters below point to implemented files and tests above. Accepted future
experiments still need a separately authorized workflow run. No council
diagnostic or private evaluation input is used as a solver prompt.

| Member | Proposal | Decision and reason |
|---|---|---|
| Kael | 1. Difficulty and bound feedback | **Changed · D R F.** Bounded structural levels and measured paired differences replace blind resizing of every integer. No unverified bound enters ranking. |
| Kael | 2. Fresh islands and portfolio composition | **Changed · I P.** Independent starts and local refinement are implemented. Automatic solver wrapping lacks a measured advantage and a compatible mixed-library audit. |
| Kael | 3. Compiled extras | **Rejected for this run · P.** The proposed extras are unavailable locally. Require pinned wheels, cold-start and memory evidence first. |
| Soren | 1. Minimal fixed discriminating suite | **Accepted · D R.** Three stable development recipes and four compared implementations produced three vectors. Their exact content identities are reproducible. |
| Soren | 2. StockSim objective first | **Accepted · R F.** Compare actual costs and improve large trees through replayed policy changes. Keep the shutdown margin. |
| Soren | 3. Unseen-problem transfer | **Accepted · D R I.** Use the general hook and first-feasible comparator in a separate three-family rehearsal. No such rehearsal ran here. |
| Vesper | 1. Diverse starts and gap reflection | **Changed · I F.** Protect initial independence and prefer local parents. Line counts and self-reported bounds are unreliable quality gates. |
| Vesper | 2. Native stack and spawned portfolio | **Changed · P.** Keep a compatible two-method option. No new dependencies or mixed backend candidate. |
| Vesper | 3. Calibrated cascade | **Changed · D.** Use short screening to diagnose a suite. Do not eliminate a candidate based on a short run whose ranking could change at full budget. |
| Nyx | 1. Hardness calibration and fresh starts | **Changed · D I.** Keep one warm control. Use measured differences over a fixed line ceiling or runtime band. |
| Nyx | 2. Extra packages and audit relaxation | **Rejected for this run · P.** File separation alone cannot prove runtime import isolation. The existing audit stays in force. |
| Nyx | 3. Compliance and workflow discipline | **Changed · I.** Preserve all release restrictions. Require clean workflow regeneration of disputed lineages before release review. No edits to provenance, release audit or stage permissions here. |
| Mira | 1. Active hardness calibration | **Accepted · D R.** Horizon, items, shocks, shared limits and thresholds vary together. Retain original regression cases. |
| Mira | 2. Decomposed stochastic search | **Accepted as an experiment · I F.** Compare conditional quantiles, exact prefix modeling and supplier-column repair under identical replay. |
| Mira | 3. Structured telemetry | **Changed · F.** A bounded numeric sidecar replaces free-form stderr ingestion. It cannot supply a trusted certificate. |
| Orin | 1. Measured collaboration cycles | **Changed · D I.** A performed a bounded development comparison. B should challenge it independently. Launch authority stays with Sylvie. |
| Orin | 2. Tests with remaining headroom | **Accepted · D R.** The alternative implementation improves all three full-budget rows. Keep original checks to detect regressions. |
| Orin | 3. Autonomous rehearsal | **Accepted for later · D R I.** Freeze three unfamiliar families and use a fixed budget with no manual intervention before qualification. |
| Cyrus | 1. Relax priority dynamics and refine violations | **Accepted as an experiment · F.** Prefix lower bounds require exact replay and restoration of violated disjunctions. A relaxed policy cannot be published directly. |
| Cyrus | 2. Aggregate demands and price routes | **Changed · F.** Document eligibility, FIFO reconstruction, merge/split legality and load checks. Equivalence and pricing gains need separate routing experiments. |
| Cyrus | 3. Two-core search and bottleneck feedback | **Changed · F P.** Feedback is implemented. Test worker complementarity against a single budget-matched method before adoption. |
| Rhea | 1. Hard suites and feasibility-only stress rows | **Changed · D.** Keep original rows, add measured hard cases and report separation separately. No change to private suites or gate denominators. |
| Rhea | 2. Raw ranking and fresh final evaluation | **Changed · R.** Freeze practice anchors and keep official metrics separate. Retain established confirmation gates and require an independent final split. |
| Rhea | 3. Independent starts and process isolation | **Changed · I F.** Clean workspaces and structured feedback are implemented. Stronger OS read boundaries remain unverified. |
| Valkyrie | 1. Escalation and stronger references | **Accepted · D R I.** Frozen incumbent objectives drive practice scales. No cached private reference was rewritten. |
| Valkyrie | 2. Formulation, workers and extras | **Changed · F P.** Adopt formulation-first instructions. Keep the existing confirmation policy and verified library set. |
| Valkyrie | 3. Weekly allocation and independent checkers | **Rejected for this turn.** Neither is needed to measure this experiment. Equal allocation remains in force. Blind checker agreement needs a separate rehearsal. |
| ColdHeart | 1. Large trees and continued improvement | **Accepted · D R F.** All three full-budget cases run long and separate the pair. Test subtree and supplier repairs next. |
| ColdHeart | 2. Global certificate before early exit | **Accepted as guidance · F.** A restricted neighborhood cannot certify global optimality. Measure unused time and reconstruction on a routing suite separately. |
| ColdHeart | 3. Deterministic loose-capacity routing | **Accepted for later · F.** Use repeated paired development measurements across loads. Reject a speed-only gain or loss of feasibility. |

## Next experiment and rejection criteria

Peer A should test the same capacity intervention on substitution in the
opposite execution order when authorized. Predict a larger relative saving
under tight storage. Reject that prediction if tight savings are no greater
than loose savings. A reversal, timeout or feasibility failure rules out a
consistent advantage. Repeat the comparison on another problem with a
verified scalar capacity before generalizing the effect. Sylvie owns the
separate full integration check before any launch.

For Sylvie's next approved generation, compare the seeded control, tight
prefix formulation and supplier-policy decomposition. Require independent
replay, zero new feasibility failures, and at least two distinct complete
raw vectors. Compare paired supplier exchanges against single-block repairs
under identical limits. Predict lower mean raw cost on each of two independent
development families. Reject if either family fails to improve, any row
regresses by over 0.2%, or any feasibility or deadline check fails. Report
gains separately for original and difficult practice rows.
If all candidates tie after bounded escalation, change the structural
hypothesis before spending another wave. Freeze any selected solver and the
measurement policy before an independent final evaluation.
