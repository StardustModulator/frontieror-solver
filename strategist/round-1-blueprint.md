# FrontierOR Challenge — Master Winning Blueprint

**Round 1 · December 27, 2026 · Principal OR & Systems Strategy**

**Objective:** Win the Main track. Use Testing to validate the machinery that will win Qualification and the autonomous Final.

**Current position:** `1.034820`, approximately rank 175. First place is `1.041681`.

**Strategic verdict:** The existing workflow is capable of producing competitive solvers. Its greatest weakness is now its ability to determine which solver is actually better. That weakness has already affected promotion decisions.

I recommend holding the current ZIP, repairing the evaluation methodology immediately, and pursuing three targeted algorithmic experiments before Testing closes.

---

# 1. Executive findings

## 1.1 What the council missed

These are the six findings that most substantially change the plan.

| Priority | Finding | Consequence |
|---|---|---|
| **P0** | Wave 4 strong references were built on different instance contents from those subsequently evaluated. | Wave 4 absolute scores, apparent optimality gaps and generalization gaps are unreliable. |
| **P0** | Cordeau's installed provenance explicitly records a post-promotion human edit. Hoffman and Cordeau used a no-op backend to promote patched seeds. | Testing eligibility needs to be resolved before another upload. |
| **P0** | Wave 5b's identical StockSim development scores arise from identical raw objectives. **None of its seven development rows is capped.** | Stronger references alone cannot fix this saturation. We need harder development instances. |
| **P1** | Nagy's stall cutoff mathematically cannot explain the entire reported regression if its lower bound is valid. | Investigate algorithm selection, search diversification and bound validity before making the cutoff the primary intervention. |
| **P1** | A Python solver's GIL cannot prevent a separate harness process from issuing its deadline kill. | The 109–131 second measurements also implicate harness latency, scheduling or resource contention. |
| **P1** | The workflow's default evolutionary configuration requests nine solver-agent calls per problem, with additional synthesis and evaluation work. | Naively scaling to ten problems risks spending the first submission day optimizing a minority of the round. |

The first three are especially important. They change the immediate submission strategy.

## 1.2 Score recovery versus victory

There is a substantial distinction between recovering previous regressions and reaching first place.

Even under favorable assumptions:

- Recovering StockSim's reported regression contributes approximately `+0.001318` overall.
- Restoring Nagy's entire previous problem score contributes `+0.000645`.
- Transferring Wang's more conservative local lift of approximately `+0.005194` contributes `+0.000649`.

That would produce approximately **`1.037432`**, still below the supplied Top 100 threshold.

**We need genuine algorithmic improvement beyond recovery.**

The current plan potentially recovers ground. It does not yet explain how we reach first place.

---

# 2. Rules, calendar and competitive economics

## 2.1 Authoritative operating assumptions

I rely on the latest locally documented rules, checked against the official pages on December 26, 2026. I have not accessed the network or independently refreshed those pages.

Source: `docs/RULES.md:1–6, 15–35, 41–60, 62–104`.

| Item | Operating rule |
|---|---|
| Track | Main |
| Testing deadline | Wednesday, December 30, 10:29 AM IST |
| Testing quota | **4 submissions per team per day** |
| Testing revisions | Every algorithm and revision must be workflow-generated |
| Stage 1 | **4 weekly rounds × 10 problems = 40 problems** |
| Stage 1 submission quota | **5 per round, one per EST weekday** |
| Stage 1 manual editing | Allowed after workflow generation |
| Stage 1 scoring | Best completed submission per round |
| Skipped rounds | All ten problems score zero |
| Stage 2 | February 8–14, autonomous evaluation |
| Stage 2 detailed rules | Expected February 1 |
| Stage 2 deliverables | Algorithm code and agentic framework source |
| Testing time limit | 60 seconds per instance |
| Main sandbox | 2 vCPU, 4 GB RAM, no swap, no network |
| Default image | Python 3.12 |
| Archive | 4 MB compressed, 256 MB unpacked, 10,000 entries |
| Solution | One JSON object, at most 16 MB |

The Stage 1 briefing's 60 problems and seven weekly submissions are superseded by the more recent rules. January 30–31 is the weekend following the last qualification cutoff.

There is still an outdated quota warning in `forlab/cli.py:173–175` claiming seven submissions per week. Correct it before Qualification.

### Qualification calendar

| Round | Opens IST | Last submission cutoff IST |
|---|---|---|
| 1 | Mon Jan 4, 10:30 AM | Sat Jan 9, 10:29 AM |
| 2 | Mon Jan 11, 10:30 AM | Sat Jan 16, 10:29 AM |
| 3 | Mon Jan 18, 10:30 AM | Sat Jan 23, 10:29 AM |
| 4 | Mon Jan 25, 10:30 AM | Sat Jan 30, 10:29 AM |

There are **20 maximum Qualification submissions**, with unused attempts expiring.

Source: `docs/RULES.md:79–97`.

## 2.2 Optimize the actual scoring function

For a positive minimization objective \(z\) and frozen reference \(R\),

\[
s(z)=\min\left(2,\frac{R}{z}\right).
\]

For positive maximization objectives, invert the ratio. The repository implements sign changes, zero objectives and the cap correctly in `forlab/scoring.py:27–46`.

For an uncapped positive minimization result, reducing cost by fraction \(r\) changes its score by

\[
\Delta s=s\frac{r}{1-r}.
\]

This is the useful quantity for deciding where to spend computation.

At a score near 1.1:

- A 1% cost reduction gives approximately `+0.01111` instance points.
- A 3% reduction gives approximately `+0.03402`.
- A 5% reduction gives approximately `+0.05789`.

By contrast, one timeout destroys the entire instance contribution.

If an improvement increases failure probability by \(p\), with original failure probability approximately zero, its expected score improves only if

\[
(1-p)\frac{s}{1-r}>s
\quad\Longleftrightarrow\quad p<r.
\]

A technique promising 0.5% cost improvement cannot justify an additional 1% timeout probability.

A public-instance failure is considerably worse because it jeopardizes the whole problem. The rules and local evaluator reflect this in `docs/RULES.md:65–69` and `forlab/evaluate.py:103–151,159–188`.

**Time share should influence a decision after score and reliability have been established.** There is no fixed first-place plateau. A `1.041682` submission beats a `1.041681` submission regardless of their different time shares, subject to the leaderboard's actual precision.

---

# 3. Submission forensics

## 3.1 Verified archive hashes

I independently computed SHA-256 digests of the five local ZIPs, their eight `solve.py` members, the working tree and the relevant Git revisions.

All eight current solver files match their recorded provenance file digests. This establishes byte consistency only.

The table uses SHA-256 prefixes.

| Solver | Local ZIP 1 | Local ZIP 2 | ZIP 3 before fixes | ZIP 3 final | ZIP 4 / tree |
|---|---|---|---|---|---|
| barnhart2000 | `f93e03103e0d` | `ac4f2147bf97` | same | same | same |
| bodur2017 | `403d6144e7d7` | same | same | `4b7b952c6462` | same |
| cordeau2006 | `27aa1467f3e0` | same | `8e756cad09de` | `5c104f990672` | same |
| fischetti1998 | `64023364daa5` | `9bd0eac94914` | same | same | same |
| hoffman1993 | `bebce69554b1` | same | `c6fe0761758a` | same | same |
| nagy2015 | `5778826509e0` | same | `a0353a63b1c7` | same | same |
| stocksim2026 | `6a52effcef69` | `541a5adda344` | same | same | same |
| wang2019_lmts | `3b8a19dc58b9` | `b6fa60b82bbc` | `36bbd7914a29` | same | `73d2ff2b3041` |

| Archive | ZIP SHA-256 prefix | Independent verification |
|---|---|---|
| `/tmp/sylvieor_sub1.zip` | `5d16da87501e` | Early solver collection |
| `/tmp/sylvieor_sub2.zip` | `987cda4722e8` | Matches Git `e13185e` and `20e8102` across all eight solvers |
| `/tmp/sylvieor_sub3.before_bodur_cordeau_fix.zip` | `0c4cf2a5827c` | Different Bodur and Cordeau bytes |
| `/tmp/sylvieor_sub3.zip` | `b709cb978ae1` | Matches Git `d6b4702` across all eight |
| `/tmp/sylvieor_sub4.zip` | `3c18d2e29e77` | Matches current working tree across all eight |

Relevant provenance records include:

- `algorithms/stocksim2026/provenance.json:441–458`
- `algorithms/nagy2015/provenance.json:737–753`
- `algorithms/wang2019_lmts/provenance.json:855–869`
- `runs/agent/wang2019_lmts/20261226-185213-562234/history.json:508`

### Live mapping

| Live submission | Best-supported local mapping | Confidence |
|---|---|---|
| `4c85d272` | Local ZIP 2 is the working hypothesis | Plausible, unconfirmed |
| `9579eaf5` | Local ZIP 3 final | Council-confirmed mapping, independently verified local contents |
| Unsubmitted candidate | Local ZIP 4 | Verified local contents |

**I could not establish a cryptographic binding between either live submission ID and an archive from the local records inspected.** The live upload receipt or a recorded digest associated with the submission ID would establish that binding. The submission UUID itself is insufficient.

The consequences are important.

If Submission #1 was ZIP 2, **StockSim's executable did not change between the two live submissions**. Its regression would then demonstrate runtime-dependent variation, rather than an algorithmic regression between revisions.

If Submission #1 was ZIP 1, the comparison involves materially different StockSim implementations.

Until the receipt is reconciled, preserve both hypotheses.

## 3.2 Testing compliance incident

This requires immediate attention.

The installed Cordeau provenance explicitly describes a human crash fix after promotion, including modifications to `schedule()` and the exception-handling path.

Evidence:

- `algorithms/cordeau2006/provenance.json:737–755`
- `algorithms/cordeau2006/solve.py:143–147,2330–2347`

Additionally, the external promotion utility explicitly implements a backend that leaves an already patched seed untouched.

- `/workspace/wave3-watchdog/promote_patched.py:1–7,17–27,30–42`
- `algorithms/hoffman1993/provenance.json:15,721–727`
- `algorithms/cordeau2006/provenance.json:15,737–743`

The no-op backend establishes that those promotions did not themselves generate the patches. The original authorship of Hoffman's patched seed remains unverified.

The original workflow-generated candidates can be identified:

| Problem | Original generated candidate | SHA-256 |
|---|---|---|
| Cordeau | `runs/agent/cordeau2006/20261226-181111-896393/iter-3/solve.py` | `a590390f04eb` |
| Hoffman | `runs/agent/hoffman1993/20261226-181121-918362/iter-2/solve.py` | `4e21ce999e7a` |

Their generation records are at the respective `history.json:556` and `history.json:330`.

### Required recovery

1. Preserve all original records and archives.
2. Have a genuine workflow run independently implement the Cordeau precedence protection and reliable termination, starting from the original generated candidate.
3. Resolve Hoffman's patch authorship or regenerate its required protection through the same process.
4. Reevaluate and repack the resulting generated files.
5. Record the previous discrepancy accurately and have Shiva assess whether organizer clarification is required regarding the previous upload.

Do not rewrite historical provenance or treat a no-op promotion as evidence that a human revision was generated by the workflow.

This also rules out manually adding a watchdog to old Nagy during Testing.

---

# 4. The biggest discovery — Wave 4 reference contamination

## 4.1 What happened

The reference infrastructure identifies instances by name.

`forlab/agent/reference.py:26–59` stores:

- Instance name
- Objective
- Dual bound
- Source
- Runtime

It does not bind these values to the instance contents.

`forlab/agent/loop.py:778,857–871` loads the override and matches entries by name. `forlab/agent/reference.py:172–194` then applies those objectives.

Meanwhile, an unseen problem's generator can be synthesized again for every evolution run.

See `forlab/agent/loop.py:188–224,805–835`.

The offline reference builder selected an existing historic run:

- `/workspace/refbuild/build_refs.py:19–26`
- `/workspace/refbuild/rebuild_llm.py:5–10`
- `/workspace/refbuild/assemble_refs.py:14–75`

The reference-row metadata confirms the earlier development source directories:

- `/workspace/refbuild/strong/stocksim2026_rows.json:32–194`
- `/workspace/refbuild/strong/wang2019_lmts_rows.json:19–103`

I compared the permitted **development** inputs by parsed content.

| Problem | Same dev names between Waves 3 and 4 | Identical contents | Wave 4 feasible dev objectives better than attached lower bound |
|---|---:|---:|---:|
| StockSim | 7/7 | **0/7** | **3/7** |
| Wang | 7/7 | **0/7** | **4/7** |

The generator source digests also changed.

| Problem | Earlier generator | Wave 4 generator |
|---|---|---|
| StockSim | `f4f0e79f7888` | `f4435a2cf483` |
| Wang | `3224bd43970a` | `b2ee26c342e7` |

The recorded frozen-suite hashes changed independently:

- StockSim `572a2d8bf241` → `beccea7bc0cd`
- Wang `9be5fb7db9ca` → `880ec388e445`

Sources are the respective Wave 3 and Wave 4 `promotion_gates.json:46–56`.

Using only stored result and reference metadata, seven of Wang's ten held-out candidate objectives also contradict the attached lower bounds.

See `algorithms/wang2019_lmts/provenance.json:76–356,533–660`.

**Conclusion:** These reference files cannot be trusted for Wave 4 comparisons. The problem is more fundamental than weak references or capped scores.

I did not open held-out instance contents.

## 4.2 What remains reliable

The paired evaluation infrastructure did hash the actual comparison suite and evaluate both versions against matching reference metadata.

`forlab/agent/loop.py:304–365`.

Consequently:

- The recorded statuses remain evidence of observed success and failure.
- The two raw objectives on a jointly feasible row remain comparable.
- The sign of an uncapped, positive-minimization paired improvement remains meaningful.
- The numerical magnitude of a reference-normalized improvement can be distorted.
- The 2.0 cap can conceal genuine regressions or gains.
- The absolute reference score and dev-to-held-out generalization gap are compromised.

### Corrected interpretation of Wang Wave 4

I recomputed the nine jointly feasible comparisons from the stored objective values.

Source: `algorithms/wang2019_lmts/provenance.json:76–356,361–512`.

| Metric | Result |
|---|---:|
| Recorded promotion improvement | `+0.073959` |
| Contribution from incumbent timeout | `+0.068765` |
| Remaining contribution over ten-row denominator | `+0.005194` |
| Mean recorded score improvement over nine jointly feasible rows | `+0.005771` |
| Mean raw incumbent/candidate objective ratio improvement | **`+0.003942`** |
| Median raw improvement | **0** |
| Raw wins / ties / losses | **4 / 5 / 0** |
| Largest raw ratio improvement | `+3.2413%` |
| Mean raw improvement excluding that largest win | **`+0.0383%`** |

The council's approximately `+0.0052` is correct as the residual contribution over ten rows. It is not the arithmetic mean over the nine jointly feasible rows.

The candidate is still interesting. It demonstrated no raw objective regression on those nine rows. Its transferable lift is much more uncertain than the promotion verdict suggests.

**Revised verdict: retain Wang Wave 4 as an experimental candidate. Requalify before release.**

### Corrected interpretation of StockSim Wave 4

The recorded paired evaluation contains two candidate timeouts and one incumbent timeout. Across the seven jointly feasible cases, the recorded mean score difference is `+0.000440`.

Source: `runs/agent/stocksim2026/20261226-233742-297667/promotion_gates.json:3–7,44–149`.

The timeout failures justify blocking promotion. The apparently tiny absolute scores on two difficult OOD buckets do **not** establish a genuine 80–95% optimality deficit because their reference identity is compromised.

However, the independent stress diagnostics still establish a scalability problem:

- `/workspace/wave4-stress/b_plus1day.txt:1` reports 186,268 columns, 85,419 rows, an LP timeout around 60 seconds and no MIP incumbent after roughly 150 seconds of MIP time.
- `/workspace/wave4-stress/b_items2x.txt:1` reports 122,897 columns, 61,680 rows and similar failures.

These are useful development stress constructions derived by `/workspace/wave4-stress/make_hard.py:4–44`.

The scalability issue is real. Its magnitude on the live distribution remains unknown.

## 4.3 Required reference redesign

Replace the current reference identity with a versioned manifest containing:

```text
problem_slug
canonical_instance_sha256
checker_bundle_sha256
generator_source_sha256
generator_parameters
objective_direction
reference_objective
reference_solution_sha256
reference_source
dual_bound
dual_certificate_type
runtime_budget
dependency_image_digest
```

Accept an override only when the actual instance content, direction and checker identity match.

Further requirements:

1. Freeze one development suite before an evolution wave.
2. Preserve generator source and generation parameters.
3. Reuse that suite across competing candidates.
4. Generate strong primal references on those exact bytes.
5. Retain a separate genuine dual bound whenever available.
6. Reject contradictory primal/dual pairs.
7. Report reference coverage, source and saturation per bucket.
8. Never silently substitute a reference from another generated input.

There is a second mathematical issue in the offline StockSim bound builder.

`algorithms/stocksim2026/solve.py:910–951` can compress objective coefficients using common divisors or order-preserving positional encoding. The reference builder uses those transformed coefficients for MIP optimization, then reconstructs the dual using `offset + scale × bound` at `/workspace/refbuild/build_refs.py:72–99`.

That reconstruction does not generally reverse the coefficient transformation.

An order-preserving transformed objective can select an optimal integer policy while providing a dual bound in incompatible units.

**Use original objective coefficients for certified offline bounds.** Retain transformed objectives for primal search where independently replayed solutions establish the actual cost.

---

# 5. Winning the remaining Testing gap

## 5.1 Required score targets

The supplied leaderboard gap corresponds to approximately `0.054888` summed problem points. The small difference from `0.054887` is consistent with rounding.

| Target | Overall score | Additional summed problem points |
|---|---:|---:|
| Current | 1.034820 | — |
| Top 100 | 1.038782 | 0.031696 |
| Top 50 | 1.040138 | 0.042544 |
| Top 10 | 1.041515 | 0.053560 |
| Current #1 | 1.041681 | 0.054888 |
| Recommended attack target | **1.041945** | **0.057000** |

My proposed allocation is:

| Problem | Current | Attack target | Required gain | Approximate equivalent uniform cost reduction |
|---|---:|---:|---:|---:|
| StockSim | 1.044285 | **1.078285** | +0.034000 | 3.15% |
| Wang | 1.087315 | **1.104815** | +0.017500 | 1.58% |
| Nagy | 1.114864 | **1.120364** | +0.005500 | 0.49% |

These are engineering targets, not statistical forecasts. We do not have enough independent live observations to estimate calibrated expected gains.

I would allocate the remaining Testing optimization effort approximately:

- **50% StockSim**
- **25% Wang**
- **15% Nagy**
- **10% release reliability and cross-problem validation**

Reference integrity and compliance work precede this allocation.

---

# 6. StockSim — the highest-value breakthrough

## 6.1 What the incumbent already does

The current 3,101-line StockSim implementation is considerably more advanced than the council's high-level prescription suggests.

| Existing capability | Source in `algorithms/stocksim2026/solve.py` |
|---|---|
| Independent chronological replay | `39–107` |
| Preprocessing initial inventory, zero-order fallback | `108–175` |
| Atomic solution checkpoints | `177–208` |
| Pack-level marginal value calculations | `218–300` |
| Identical-subtree compression | `338–353` |
| Supplier menus and dominance filtering | `366–416` |
| Express quota tree dynamic programming | `764–813` |
| Alternating constructive improvements | `814–843` |
| Scenario-tree inventory flow formulation | `954–1080,1216–1391` |
| Warm-started LP/MIP | `1649–1747` |
| Compatible deviation packing | `1750–1906` |
| Compact quantity formulation with FEFO | `1909–2074` |
| Reduced-cost and joint repair | `2438–2672` |
| Connected subtree repair | `2696–2766` |
| Large-instance streaming construction | `2767–2856` |
| Supplier-block repair and routing | `2901–3063` |

A generic instruction to implement LP relaxation, warm starts or subtree LNS will often produce another variation of existing code.

The next breakthrough needs to change the **optimization granularity**.

## 6.2 Wave 5b assessment

At my last read, the live workspace had five completed candidates. Iteration six had a prompt and candidate workspace, with no completed sixth history entry.

Source: `/tmp/forlab-work-stocksim2026-x900qers/history.json:3–818`.

| Iteration | Paradigm | Agent duration | Dev score | Worst dev wall |
|---|---|---:|---:|---:|
| 1 | Exact MIP | 42.9 min | 1.268431880 | 5.468 s |
| 2 | Matheuristic | 21.0 min | 1.268431880 | 2.707 s |
| 3 | Metaheuristic | 12.3 min | 1.268431880 | 2.639 s |
| 4 | Exact MIP | 13.0 min | 1.268431880 | 2.995 s |
| 5 | Matheuristic | 12.0 min | 1.268431880 | 2.936 s |

All five returned identical objective values on every scored development case.

The development scores range approximately from `1.054` to `1.578`, all against frozen witness references. **Zero of seven are capped.**

The decisive selection criterion is therefore worst development runtime. Under `forlab/agent/evolution.py:23–25`, iteration 3 currently wins the tie.

This is an undesirable basis for selecting the algorithm that must solve substantially harder private instances.

### Good developments in Wave 5b

Iteration 3 implements:

- Explicit LP and MIP size caps, `iter-3/solve.py:24–30,1750–1792`.
- Physical removal of fixed columns before presolve, `1759–1789`.
- Express-calendar repair, `910–929,2669–2704`.
- Spawned optimization process with parent-controlled deadline, `3499–3533`.

Iteration 5 adds a useful terminal-subtree partitioning strategy at `iter-5/solve.py:3107–3143` and a separate spawned-worker lifecycle at `3685–3714`.

I would preserve both ideas for the next workflow-generated revision.

### Promotion decision after Wave 5b

| Outcome | Decision |
|---|---|
| All feasible, clean paired improvement on informative rows | Proceed to independent release validation |
| Improvement dominated by an incumbent timeout | Quarantine the comparison and rerun both under controlled conditions |
| Same raw objectives, stronger termination | Treat as a reliability upgrade and validate that property explicitly |
| Dev tie but poor large-tree quality | Retain the architectural improvements as candidate seeds |
| Failed held-out feasibility | Do not promote |

No selection among alternative iterations should be made by comparing their held-out scores after the winner is frozen.

## 6.3 Proposed formulation — supplier policies coordinated by shared capacities

This is my highest-priority StockSim experiment.

The published problem charges supplier fees and rebates per regular-order day, enforces common regular and express capacities, imposes cold capacity before sales, and counts express days separately along every path.

Source: `/workspace/frontieror-testing-round/stocksim2026/problem.json:7` and `checker/feasibility_check.py:34–126`.

### Core insight

Inventory evolution is item-specific. Regular supplier discount relationships are supplier-specific. The principal global coupling is through:

1. Regular dispatch capacity.
2. Express dispatch capacity.
3. Cold storage.
4. Shared express-day activation and path quotas.

Construct **columns representing complete feasible contingent policies for one supplier**, including all its products. Each column contains the supplier's proposed actions across the scenario tree or across a bounded repair region.

For supplier \(g\), policy \(p\), decision node \(b\), precompute:

- \(c_{gp}\), exact weighted policy cost excluding the shared express activation fee.
- \(r_{gpb}\), regular order volume.
- \(e_{gpb}\), express order volume.
- \(h_{gpb}\), cold volume before sales.
- \(a_{gpb}\), whether that supplier uses express.

Use binary policy-selection variables \(x_{gp}\) and shared express activation \(y_b\).

\[
\min \sum_{g,p}c_{gp}x_{gp}
+
F_E\sum_b w_b y_b
\]

subject to

\[
\sum_p x_{gp}=1 \qquad \forall g,
\]

\[
\sum_{g,p} r_{gpb}x_{gp}\le R_b,
\]

\[
\sum_{g,p} e_{gpb}x_{gp}\le E_b y_b,
\]

\[
\sum_{g,p} h_{gpb}x_{gp}\le H,
\]

\[
\sum_p a_{gpb}x_{gp}\le y_b \qquad \forall g,b,
\]

\[
\sum_{b\in\operatorname{path}(\ell)}y_b\le Q
\qquad \forall \ell.
\]

Use the existing node multiplicity convention \(w_b=2^{T-\operatorname{depth}(b)}\).

Charge shared costs exactly once. If initial inventory has already been removed from the supplier simulations, use residual cold capacity and the matching constant offset.

### Why this helps

The current DeltaModel rejects simultaneous deviations that touch the same item/morning pair. That makes its additive accounting valid but prevents many coordinated changes in the item's inventory trajectory.

See `solve.py:1750–1760,1785–1799,1869–1875`.

Whole-policy columns permit those internal interactions. Multiple alternative trajectories can be represented compactly without expanding the complete Cartesian product of every item's state and action history.

This is a restricted Dantzig–Wolfe master. A restricted master incumbent is valid after replay. Its LP objective is not automatically a global lower bound.

### Policy generation

Seed each supplier with:

1. Its existing incumbent policy.
2. The no-order policy.
3. A base-stock policy at several demand quantiles.
4. A regular-heavy policy.
5. An express-heavy policy.
6. Policies that deliberately cross a supplier's rebate threshold.
7. Variants obtained by moving orders across adjacent days.
8. Policies using shared express openings already paid for by other suppliers.

Use the master LP's resource prices to generate subsequent columns. Preserve the best ten to thirty materially different policies per active supplier, depending on instance scale.

For long horizons, generate columns over selected subtrees or a rolling three-to-five-day region, holding the inherited state and pipeline fixed.

**Implementation points:** `Search.effect`, `Search.optimize`, `construct`, `DeltaModel`, `cross_repair` and the main router at `solve.py:580–764,831–843,1750–1906,2857–3063`.

The practical first implementation should use the existing replay engine and generate columns heuristically. Exact pricing is a later optimization.

## 6.4 Improve the constructive policy before touching HiGHS

The current constructor builds a regular-first or express-first solution and iterates local sweeps. On wide instances it exits the outer construction loop after the first ordering.

`solve.py:831–843`.

This can eliminate a useful source of diversity precisely where the MIP is least able to recover.

### Proposed constructive approach

For each item and potential release day, compute conditional cumulative demand through receipt and expiration.

For a further pack of \(p\) units, estimate

\[
\Delta =
c_{\rm lost}\mathbb E[\text{additional sales}]
-c_{\rm purchase}
-c_{\rm expiry}\mathbb E[\text{additional waste}]
-c_{\rm hold}\mathbb E[\text{additional unit-days}].
\]

Then incorporate:

- Incremental supplier fee or threshold rebate.
- Scarcity prices for cold space and dispatch capacity.
- Opportunity cost of consuming an express day.
- Existing pending shipments.
- Worst-case cold-storage occupancy across affected descendant histories.

The incumbent already computes standalone marginal values in `solve.py:218–298`. Extend these to the **current pipeline and continuation policy**, where interactions matter.

Generate several candidate policies with different resource-price multipliers. Evaluate every accepted solution through the original full-tree replay.

Avoid using a single expected-demand trajectory for feasibility. Low-sales branches are exactly where upcoming regular deliveries can become illegal.

## 6.5 Exploit the scenario-tree separation exactly

Once the decisions above a chosen frontier are fixed, the subtrees below that frontier become independent conditional on their inherited:

- Inventory age vectors.
- Outstanding shipment pipelines.
- Remaining express quotas.

This makes Wave 5b iteration 5's terminal-region partitioning valuable.

The missing step is a feedback cycle from the frontier back to the root.

### Proposed neighborhood sequence

1. Fix the first two or three days.
2. Optimize terminal subtrees independently.
3. Measure the marginal cost of additional inherited stock, pipeline volume and express quota.
4. Reopen one ancestor together with its two child regions.
5. Reoptimize the affected supplier policies.
6. Replay, accept and repeat with a shifted frontier.

This permits a regular order near the root to be evaluated against its downstream consequences. Repeatedly optimizing terminal regions with a permanently fixed root can otherwise produce a locally excellent continuation of a poor upstream decision.

### Bounds

For development diagnosis, calculate a hierarchy of lower bounds:

- A relaxation removing shared cold and dispatch capacities.
- A supplier-separable Lagrangian bound with nonnegative capacity prices.
- The unrestricted original-objective tree LP where tractable.
- A complete small-instance MIP or enumeration certificate.

The first two require genuinely optimal subproblem solutions or independently valid subproblem lower bounds to certify the global bound. A heuristic supplier policy supplies an upper bound for minimization.

## 6.6 Proposed 60-second budget

| Elapsed time | Work |
|---|---|
| 0–0.5 s | Parse, calculate baseline, atomically write feasible fallback |
| 0.5–4 s | Diverse constructive policies |
| 4–10 s | Resource pricing, express-calendar alternatives |
| 10–23 s | Supplier-policy restricted master |
| 23–39 s | Terminal subtree and supplier repairs |
| 39–50 s | Ancestor reopening, quota and rebate exchanges |
| 50–53 s | Final short repair and complete replay |
| 53–54 s | Terminate or reap optimization children |
| By 55 s | Parent exits successfully |

For a demonstrably small exact model, go directly to proof after the first feasible construction.

For an oversized model, bypass the full-tree LP. The Wave 5b size caps provide initial thresholds, which should be tuned on informative development instances.

## 6.7 StockSim gain and risk assessment

The supplied three private scores reproduce the reported problem mean.

| Live role | Current score | Attack target | Equivalent cost reduction |
|---|---:|---:|---:|
| Stronger private case A | 1.048546 | 1.073546 | 2.33% |
| Stronger private case B | 1.066987 | 1.091987 | 2.29% |
| Previously regressed private case | 1.017323 | 1.069323 | 4.86% |

The target distribution is illustrative. We cannot infer the hidden instances' actual dimensions or regimes.

Recovering the regressed case alone contributes just `+0.010542` problem points. Reaching the entire StockSim target through that case alone would require substantially more than its previous performance.

**Planning range:** `+0.008` to `+0.020` problem points for a successful reliability and construction revision. `+0.025` to `+0.034` requires a genuinely better optimization architecture. These are hypothesis-based planning ranges.

**Primary regression risks:** restricted model caps excluding profitable policies, lost early regular-order opportunities, incorrect quota accounting, duplicate supplier charges, and worker shutdown overhead.

**Confirmation:** independent checked raw objectives improve across multiple difficult development families, including at least one family where the incumbent reaches its practical time limit.

---

# 7. Wang — optimize departures, solve boarding exactly

## 7.1 Existing solver assessment

This is already a highly developed specialized transportation optimization solver.

The working version is 4,844 lines. Relevant code in `algorithms/wang2019_lmts/solve.py` includes:

| Capability | Lines |
|---|---|
| Demand aggregation and lower bounds | `50–159` |
| Independent queue replay, vehicle allocation and atomic output | `162–221` |
| Route dominance and event-time grid | `1173–1243` |
| CP-SAT fleet and optimization machinery | `1245–1341` |
| Feasibility portfolio | `1640–1754` |
| LP column generation | `1756–1916` |
| Integer dual correction and candidate screening | `1918–2049` |
| Load enumeration and strengthening | `2051–2469` |
| Cut-aware repricing | `2470–2590` |
| Manifest rotations and pattern search | `3046–3422` |
| Congested windows | `3423–3470` |
| Exact boarding flow for fixed dispatches | `3712–3751` |
| Restricted integer dispatch master | `3753–3857` |
| Flow-based path search | `3859–4331` |
| Large-count projection | `4507–4599` |
| Runtime regime router | `4600–4809` |

Recommending min-cost flow or column generation in general would duplicate existing work.

## 7.2 Mathematical structure

The public checker confirms that identical passengers to each destination can be interchanged, batches can be split, vehicles can leave immediately on return, and final trips may return after the horizon.

Source: `/workspace/frontieror-testing-round/wang2019_lmts/problem.json:7`, `checker/feasibility_check.py:16–70`.

Let:

- \(x_{kt}\) be the number of vehicle departures on route \(k\) at time \(t\).
- \(f_{ikt}\) be the number of passengers of released batch \(i\) assigned to that departure.
- \(d_k\) be route duration.
- \(C\) and \(M\) be shuttle capacity and fleet size.

The essential model is:

\[
\min \sum_{i,k,t}
\left[W(t-a_i)+Rr_{ki}\right]f_{ikt}
\]

subject to

\[
\sum_{k,t}f_{ikt}=q_i,
\]

\[
\sum_i f_{ikt}\le Cx_{kt},
\]

\[
\sum_{k,t:\;t\le u<t+d_k}x_{kt}\le M
\qquad \forall u,
\]

with release and destination compatibility enforced on the arcs.

For fixed integer dispatch counts, the boarding subproblem is an integral transportation flow. Vehicle identities can be recovered by interval partitioning.

This is why the best next target is the dispatch schedule.

## 7.3 Proposed breakthrough — Benders-guided dispatch neighborhoods

The existing `dispatch_master` combines restricted trip counts and boarding arcs in one SCIP model. It limits compatible assignments using a time horizon and reduced costs.

See `solve.py:3753–3857`.

The proposed alternative is to maintain a substantially smaller master over dispatches and generate boarding-cost cuts from exact transportation subproblems.

For fixed \(x\), let \(Q(x)\) be the optimal compatible boarding cost.

A feasible transportation dual with demand prices \(\alpha_i\) and nonnegative seat scarcity prices \(\beta_{kt}\) yields

\[
\theta \ge
\sum_i q_i\alpha_i
-C\sum_{k,t}\beta_{kt}x_{kt},
\]

where

\[
\alpha_i-\beta_{kt}\le c_{ikt}
\]

for every allowed boarding arc.

Use these cuts to coordinate changes that affect multiple dispatch windows simultaneously.

For infeasible dispatch configurations, derive capacity cuts from a minimum cut in the boarding network. For example, a subset of demand batches \(S\) whose compatible dispatches are \(N(S)\) requires

\[
C\sum_{(k,t)\in N(S)}x_{kt}
\ge \sum_{i\in S} q_i.
\]

### Implementation strategy

- Start with the incumbent departure schedule.
- Add a restricted set of promising route-time alternatives.
- Build the fleet master with interval occupancy constraints.
- Add the current solution as a MIP hint.
- Evaluate proposed departure counts through the existing min-cost flow.
- Add validated transportation cuts.
- Expand the neighborhood where the dual prices indicate persistent passenger delay.

If dual extraction or repeated master construction is expensive, retain the existing monolithic dispatch master for small neighborhoods and use the flow prices only to guide candidate selection.

Use OR-Tools' compatible facilities or SciPy LP in the existing process. Do not introduce `highspy` alongside OR-Tools.

### Important correctness condition

Dual cuts must cover every allowed boarding arc of the intended subproblem. Duals from a truncated boarding graph can give invalid lower bounds for a larger graph.

Similarly, a restricted departure grid cannot support a global optimality claim unless completeness is established.

## 7.4 Build neighborhoods around expensive passenger chains

The reported difficult private case is an attractive target, but its score alone tells us nothing decisive about its underlying structure.

The current solver dispatches between methods using essentially static conditions such as:

- Density above `0.45`.
- Capacity above `50`.
- Passenger population above `1000`.
- More than `175` demand records.
- Fewer than `350` incumbent trips.

See `solve.py:4613–4626,4711–4744`.

These decisions could be selecting the wrong solver family near regime boundaries.

### Recommended changes

**A. Probe competing search methods briefly.**

Estimate improvement per second for:

- Exact-flow route exchanges.
- CP-SAT load windows.
- Dispatch-count optimization.
- Pattern repricing.

Allocate subsequent time according to observed improvement, congestion, bound quality and feasibility risk.

**B. Destroy high-delay passenger chains.**

Rank each incumbent trip by weighted excess cost:

\[
D_{kt}=
\sum_i f_{ikt}
\left[
W(t-a_i)+
R(r_{ki}-r_i^{\min})
\right].
\]

Select a high-delay region and expand the neighborhood along:

- Trips carrying the same destinations.
- Vehicles blocking attractive replacement departures.
- Passenger batches split across multiple trips.
- Subsequent trips affected by an earlier return.

Free a few linked rotations and reoptimize all corresponding passenger flows globally.

The existing congested-window implementation at `3423–3470` is the natural starting point. Extend it from time-contiguous neighborhoods to connected passenger/vehicle conflict neighborhoods.

**C. Remove unjustified restricted-model early exits.**

Two relevant examples:

- `4645–4656` returns after stagnation on restricted models.
- `4745–4755` exits after two restricted CP neighborhoods prove optimal while the global lower-bound gap may still be as large as 8%.

That 8% threshold is especially questionable when the victory target requires approximately 1.6% additional Wang improvement.

Replace these exits with a short complementary search phase unless a valid global certificate or a previously demonstrated lack of useful alternatives justifies stopping.

## 7.5 Development distribution is too narrow

The Wave 4 Wang generator uses tightly related fleet sizes, route counts, arrival structures and horizons. Its ordinary capacity is three, with distinct special-case scaling.

See `runs/agent/wang2019_lmts/20261226-233811-899539/synthesis/gen_instances.py:7–54,117–154`.

Increase development coverage across independently varied dimensions:

| Axis | Required coverage |
|---|---|
| Vehicle capacity | Small, medium, large, nondivisible batch ratios |
| Fleet utilization | Loose, near-saturated, tightly feasible |
| Route overlap | Sparse, hub-and-spoke, highly overlapping |
| Arrival process | Periodic, bursty, irregular, late concentrated |
| Route durations | Equal, mixed, coprime |
| Horizon | Short, long and sparse event grids |
| Objective weights | Waiting-dominated, riding-dominated, balanced |
| Batch size | Single passengers through large aggregates |

Start from known feasible assignments and derive demand and deadlines from those assignments. Verify the witness through the published checker.

The difficult live row may correspond to any of these regimes. No solver logic should depend on its identity.

## 7.6 Budget and expected gains

| Elapsed time | Work |
|---|---|
| 0–3 s | Feasibility construction, greedy and backward scheduling |
| 3–8 s | Event-grid construction, exact refill, initial LP pricing |
| 8–16 s | Probe complementary optimization methods |
| 16–34 s | Best-performing dispatch or pattern neighborhood |
| 34–47 s | Passenger-chain and rotation exchanges |
| 47–53 s | Expanded dispatch master or exact refill |
| By 55 s | Clean exit |

For tightly feasible instances, continue prioritizing feasibility until a valid solution exists. Wang does not have StockSim's universally valid zero-order fallback.

### Illustrative attack targets

| Live role | Current | Target |
|---|---:|---:|
| Stronger routing case A | 1.125000 | 1.130000 |
| Stronger routing case B | 1.117284 | 1.122284 |
| Lowest-scoring routing case | 1.019660 | 1.062160 |

The difficult case requires approximately 4.0% cost reduction under this allocation.

**Planning range:** Wave 4 alone deserves a conservative `0` to `+0.005` problem-point expectation. A successful conflict-neighborhood or dispatch-decomposition revision might yield `+0.005` to `+0.015`. The attack target of `+0.0175` is a stretch.

**Risk:** New pricing work can displace effective existing search, particularly on small-capacity cases. Preserve the existing incumbent path and evaluate the new method as an incremental phase first.

---

# 8. Nagy — fix the diagnosis before fixing the solver

## 8.1 The supplied score rows are incomplete

The three supplied private scores average to:

\[
\frac{1.071478+1.175410+1.054317}{3}
=1.100402.
\]

The reported problem mean is `1.114864`.

Therefore the three displayed rows do not constitute the complete set used for that average, or one of the reported values is inconsistent.

The problem mean itself is consistent with the supplied overall submission score.

We should obtain the complete per-instance result table from the existing submission records before attributing the full Nagy regression to any individual case.

## 8.2 Why the stall-cutoff hypothesis is insufficient

The current stopping rule is at `algorithms/nagy2015/solve.py:574–583`.

Its two thresholds are:

\[
UB-LB\le0.001UB
\]

and

\[
UB-LB\le0.003UB.
\]

The recorded regression on the identified private case corresponds to potential objective recovery of

\[
1-\frac{1.175410}{1.191906}
=1.384\%.
\]

If the terminating lower bound is valid, stopping within 0.3% implies that even a perfect continuation cannot improve the current score by more than

\[
1.175410\left(\frac1{0.997}-1\right)
\approx0.003537.
\]

The reported loss is `0.016496`.

**The cutoff cannot explain that entire loss under a valid lower bound.**

Additionally, `search_limit` is primarily consulted inside the pricing/refinement search path. The loose-capacity route-pool branch follows a different schedule at `solve.py:2087–2110`.

### Hypotheses requiring investigation

| Hypothesis | Evidence that would confirm it |
|---|---|
| Stall guard genuinely ends useful work | Instrumented developer runs show the guard firing and subsequent improvement consistent with the certified gap |
| Invalid pricing certificate | A verified feasible solution beats the stored lower bound beyond numerical tolerance |
| Wrong algorithm branch | Simpler annealing repeatedly beats the pricing branch on comparable development regimes |
| Lost parallel diversification | Independent long annealing trajectories improve upon the current combined search |
| Runtime variation | Identical solver bytes exhibit materially different final objectives over repeated process launches |
| Unreported private rows | Complete live result table explains the missing aggregate delta |

## 8.3 The change between historical and current Nagy is substantial

The old implementation contained in local ZIP 2 primarily used long simulated-annealing trajectories, including an independent second worker with a different seed.

ZIP member `nagy2015/solve.py:579–614,617–672`.

The current implementation includes:

- Elementary route enumeration, `643–679`.
- Set partitioning master and incumbent warm starts, `682–786`.
- Relaxed resource-DP pricing, `869–1073`.
- Subset-row cuts, `1103–1220`.
- Column generation and reduced-cost certification, `1471–1537`.
- Fractional support, agreement search and repricing, `1540–1820`.
- Local MIPs and parallel refinement, `1823–1978`.
- Structural algorithm selection, `2004–2110`.

For pricing-eligible instances the solver may use a short initial annealing phase before switching into column generation, then allocate half the remaining time to pricing.

`solve.py:2071–2086`.

It is entirely plausible that the previous solver found useful primal structures through long annealing that the sophisticated new solver seldom visits.

This is my leading Nagy hypothesis.

The current candidate did demonstrate five raw wins, five ties and zero losses against its paired local incumbent.

Evidence: `algorithms/nagy2015/provenance.json:77–372,378–529`, with promotion delta `+0.003645` at line 626.

The mismatch between that result and the live regression is direct evidence that the existing local suite does not sufficiently cover the live distribution.

## 8.4 Proposed breakthrough — independent primal search plus exact recombination

Use the two available cores for complementary search.

### Worker A: route pricing and exact recombination

Retain the current column generation and set-partitioning implementation with one native solver thread.

### Worker B: independent long-horizon annealing

Restore the beneficial characteristics of the historical search through a genuinely generated revision:

- Independent deterministic random stream.
- Different destruction size.
- Longer cooling trajectory.
- Regret insertion with partial joint delivery/pickup insertion.
- Repeated reheating after stagnation.
- Elite route extraction.

Worker B should not be constrained by Worker A's stall rule.

Periodically exchange a bounded number of promising routes and incumbent solutions. Worker A uses these columns to start or expand its restricted master.

The existing `SearchBranch` uses Python threads at `solve.py:586–604,1931–1944`. A separate spawned process for the long Python-intensive annealer is preferable to competing Python threads under the GIL.

Both workers should remain within one shared end-to-end deadline and memory envelope.

## 8.5 Mathematical neighborhood improvements

Each customer generates two separable requests. Each individual request remains indivisible.

`solve.py:45–67` and the published checker at `/workspace/frontieror-testing-round/nagy2015/checker/feasibility_check.py:193–245,588–663`.

For a route \(\pi\), let \(D\) be its total deliveries and \(P_k,D_k\) be cumulative pickups and deliveries through prefix \(k\).

The relevant capacity invariant is

\[
D+\max_k(P_k-D_k)\le C,
\]

including the empty prefix.

This permits constant-time feasibility evaluation of concatenated route segments if each segment stores its total deliveries, pickups and peak cumulative load change.

The current solver already stores closely related prefix and suffix structures at `solve.py:115–171`.

Exploit them more aggressively through:

1. **Delivery/pickup pair separation and reunification.** Jointly relocate both requests of one customer while allowing different destinations.
2. **Cross-exchange of request segments.** Exchange short segments across routes with cheap incremental feasibility checks.
3. **Ejection chains.** Insert a high-saving request into a saturated route and recursively reposition the displaced requests.
4. **Route-pool neighborhood repair.** Free several geographically adjacent routes and enumerate promising replacement columns.
5. **Incumbent disagreement repair.** Concentrate on customers whose placement differs across strong independent solutions.

Retain the final request-coverage and load validation in `Best.offer` at `solve.py:545–572`.

## 8.6 Validate the pricing bound

The existing pricer explicitly distinguishes exhaustive and truncated search at `solve.py:952–988`. Its certificate then informs `best.lower` at `1512–1528` and `1784–1818`.

Before trusting aggressive early stopping, establish the following through future development tests:

- Exhaustive pricing agrees with brute-force route enumeration on small instances.
- Rounded-resource suffix bounds remain optimistic.
- Every pricing truncation invalidates the relevant completeness flag.
- Cut dual signs are respected.
- The cost of an independently feasible solution never beats the purported lower bound.
- A restricted master proof is not propagated as a full-instance proof without a complete omission certificate.

I found no definitive invalid-bound counterexample through static reading. The mathematical discrepancy makes these checks necessary.

## 8.7 Development instances

The current Nagy generator uses a small collection of demand regimes, cyclic pickup relationships and a fixed large size of 199 customers.

`forlab/generators/nagy2015.py:1–13,21,34–51,71–76`.

Extend coverage to:

- Independent pickups and deliveries.
- Positive and negative demand correlations.
- Customer counts around the solver's branch thresholds.
- High capacity with long routes.
- Capacity near the largest individual demand.
- Clustered cities with a remote depot.
- Near-coincident locations.
- Zero-valued requests where permitted by the schema.
- Rounded-distance ties.

## 8.8 Budget and expected gain

| Elapsed time | Pricing worker | Independent primal worker |
|---|---|---|
| 0–2 s | Fallback and initial solution | Start |
| 2–12 s | Initial pool and LP | Long annealing |
| 12–30 s | Pricing and cuts | Annealing and diversification |
| 30–45 s | Restricted recombination | Cross-exchanges and reheating |
| 45–53 s | Recombine shared elite columns | Final polish |
| By 55 s | Clean shutdown | Clean shutdown |

**Planning range:** `+0.002` to `+0.006` problem points for a validated hybrid. Disabling the stall cutoff alone should receive a far smaller expected-value allocation.

A historical rollback would yield `+0.0006445` overall only if the old performance reproduced exactly and everything else stayed unchanged. It is not guaranteed.

---

# 9. Forlab v4 — structural changes required before January 4

## 9.1 P0 — Replace the safety model

### The current diagnosis is incomplete

The shared prompt states that a daemon watchdog prevents native C++ hangs from causing timeouts.

`forlab/agent/prompts.py:13–38`.

The static audit looks for a started daemon thread with an `os._exit` target.

`forlab/audit.py:179–265`.

Neither establishes end-to-end deadline safety.

The local harness starts the solver in its own process group and uses a separate polling process to monitor its deadline.

`forlab/sandbox.py:195–246`.

The solver holding its GIL can delay its own watchdog. A separate harness has its own interpreter and GIL.

The observed harness walls of approximately 109.5 and 131.3 seconds therefore require an additional explanation.

Potential causes include:

- Scheduling starvation.
- Host-wide contention.
- Long or blocked monitoring operations.
- Heavy process or memory pressure.
- Delayed process reaping.
- Virtual-machine suspension or timing discontinuities.

The harness also checks temporary-directory size and recursive RSS between deadline observations at `sandbox.py:220–243`.

It checks `proc.poll()` before checking the deadline, which creates another possible source of classification error when the monitor wakes late.

### Required architecture

```text
Lightweight parent
  ├── parse input
  ├── construct and validate fallback
  ├── atomically commit fallback
  ├── launch bounded optimization worker(s)
  ├── enforce independent wall deadline
  ├── validate and publish complete improvements
  └── terminate, reap and exit successfully
```

Use `multiprocessing.get_context("spawn")` for native solver isolation.

The parent should avoid native optimization calls. A single improving child can atomically publish a verified solution after the parent's initial fallback. Multiple improving workers need separate temporary files and a single publisher to prevent races or worse incumbents overwriting better ones.

Retain the daemon watchdog as a final defense while the existing audit requires it.

### Recommended initial budgets

| Official limit | Stop new expensive work | Worker hard stop | Parent target exit |
|---|---:|---:|---:|
| 10 s | 5.5 s | 6.2 s | 6.5–7 s |
| 60 s | 51–53 s | 54 s | ≤55.2 s |
| 300 s | 265–270 s | 274 s | ≤276 s |

The current standard deadline formula is `time_limit - max(3.5, 0.08*time_limit)` in `forlab/agent/evolution.py:18–20`.

Treat these as initial engineering margins. Validate startup, parsing, checkpointing and worker-termination costs separately.

### Verify dynamically

Add fault-injection tests covering:

- Native solve that ignores its requested time.
- Worker crash.
- Worker memory exhaustion.
- Stalled model construction.
- Partial checkpoint write.
- A worker that survives its first termination request.
- Repeated CPU contention.

For future diagnostic runs, timestamp the following:

```text
spawn_requested
solver_started
fallback_committed
last_improvement
native_call_started
native_call_finished
deadline_observed
kill_requested
process_reaped
checker_finished
```

Record parent and child CPU time, RSS and scheduler lag.

A feasible file alone must never override a nonzero exit or timeout. The existing evaluator appropriately rejects failed executions at `forlab/evaluate.py:85–93`.

## 9.2 P0 — Fix development saturation and selection

The present ranking is:

```python
dev_score, public_ok, feasible_rate, -max_wall_ratio, -iteration
```

`forlab/agent/evolution.py:23–25`.

The current score calculation prefers the reference-scored mean whenever even one reference-scored group exists. Unreferenced evaluation results can be relegated to a secondary statistic.

`forlab/agent/loop.py:531–560,580–593`.

Three problems follow.

1. Score can outrank completeness of development feasibility.
2. Weak references can dominate candidate ordering.
3. A tied score selects the fastest worst-case measurement, even when all instances are easy.

### Proposed replacement

Maintain separate metrics:

| Metric | Purpose |
|---|---|
| Official capped score | Competition-compatible reporting |
| Checked raw objective | Compare genuine primal progress |
| Relative improvement over incumbent | Detect gains hidden by the cap |
| Gap to certified bound | Estimate remaining mathematical headroom |
| Bucket-level worst regression | Control catastrophic losses |
| Failure count | Hard reliability constraint |
| Deadline margin distribution | Detect runtime risk |
| Mean time share | Final tie discriminator |

For positive minimization objectives, the uncapped diagnostic

\[
g_i=\log\left(\frac{z_{i,\mathrm{inc}}}{z_{i,\mathrm{cand}}}\right)
\]

is particularly convenient. Use direction-aware transformations or absolute normalized differences for zero or sign-changing objectives.

Rank eligible candidates by:

1. All public examples passing.
2. All mandatory development stress cases passing.
3. Acceptable memory and deadline behavior.
4. Paired objective improvements over informative development regimes.
5. Official capped score.
6. Robust runtime and time share.

Keep all metrics visible. Hidden composite weights make failures difficult to diagnose.

### Development saturation rule

If multiple candidates return identical objectives across every scored row, stop expensive ordinary evolution and change the experiment.

Possible responses:

- Increase horizon or structural dimension.
- Tighten a capacity.
- Increase dependence between decisions.
- Reduce the available solver budget on development probes.
- Introduce a different demand regime.
- Add instances close to a runtime router threshold.

For Wave 5b, the correct intervention is harder development data.

## 9.3 P0 — Redesign promotion Gate 4

The current comparison accepts a score increase of approximately `1e-4`, or sufficient time-share reduction within a score tolerance.

`forlab/agent/loop.py:366–402`.

The thresholds are defined at `loop.py:75–82`.

It also includes a separate watchdog upgrade rule at `506–521`.

The paired cache is a valuable improvement. Its identity covers solver entrypoint, suite, references, time limits, direction and checker.

`loop.py:327–365`.

However:

- A single cached incumbent timeout can drive promotion.
- It hashes `solve.py` rather than the complete algorithm bundle.
- It hashes the main checker file rather than the entire checker dependency bundle.
- It retains no systematic record of execution environment or machine load.
- It can accept time savings alongside a small measured score decrease.
- The watchdog exception evaluates a static code pattern.

### Gate 4.1 recommendation

For every finalist comparison:

1. Freeze the candidate on development evidence.
2. Evaluate incumbent and challenger under matching execution conditions.
3. Alternate execution order across repetitions.
4. Require same-content reference identities.
5. Repeat material timeout or crash discrepancies in a controlled qualification run.
6. Report raw wins, ties, losses, score deltas and maximum regression.
7. Recompute the mean excluding the largest positive contribution.
8. Separate reliability improvements from optimization improvements.

A candidate whose apparent lift disappears when one incumbent timeout is removed should be classified as a possible reliability improvement.

A candidate whose improvement disappears when one successful row is removed should be classified as a concentrated opportunity requiring further development coverage.

Do not erase genuine failure observations by rerunning until a success occurs.

### Cache policy

Cache stable mathematical outputs and ordinary repeated evaluations. Quarantine failures and timing-sensitive results from automatic promotion reuse until validated.

Hash the entire eligible solver directory, checker dependency bundle, Python/package environment and relevant harness configuration.

## 9.4 P1 — Replace the generalization gate's raw score gap

Gate 3 currently checks

\[
\max(0,S_{\mathrm{dev}}-S_{\mathrm{held}})\le0.05.
\]

`forlab/agent/loop.py:455–459`.

But the OOD generator deliberately uses medium examples for development and large examples for held-out evaluation.

`forlab/agent/synthesis.py:1468–1474`.

These distributions have different inherent difficulty.

The result can punish an excellent solver for encountering larger evaluation cases. A different reference-quality distribution makes this worse.

Instead measure incumbent-relative improvement separately in matched strata:

\[
G=
\Delta_{\mathrm{dev}}-
\Delta_{\mathrm{held}},
\]

where each delta compares challenger and incumbent on the same instances and reference scale.

Maintain separate robustness checks on deliberately harder extrapolation regimes.

Use the generalization statistic as an investigation trigger when the strata differ. Keep hard feasibility requirements.

## 9.5 P1 — Improve synthesis and OOD coverage

The current five buckets are useful:

- Degeneracy.
- Scale.
- Extreme density.
- Tight feasibility.
- Numerical scaling.

`forlab/agent/synthesis.py:41–46`.

However, the current implementation typically produces one development and one held-out example per bucket.

`forlab/agent/synthesis.py:1496–1555`.

That is insufficient to characterize a distribution.

Further issues:

- `_generator_accepts_regime` checks whether the parameter exists, `synthesis.py:1395–1405`.
- The subsequent duplicate checks detect some repeated inputs, `1463–1486`, but distinct seeded output can still ignore the intended regime.
- The safe tight-cliff fallback can perturb objectives or relax constraints, `1205–1248`. It may preserve feasibility while removing the intended tightness.
- `_certify_ood_instance` can return `None`, `1268–1285`. Generated examples can therefore remain uncertified.
- Ordinary generated inputs have their own duplication logic in `loop.py:198–224`, separate from OOD deduplication.
- The LLM generator is exercised on two ordinary structural scales at `synthesis.py:773–825`, providing limited evidence about its broader behavior.

### Proposed generator contract

Every generated family should report and validate quantitative properties.

| Property | Example |
|---|---|
| Structural size | Variables, nodes, arcs, scenarios, horizon |
| Density | Actual nonzero or compatibility fraction |
| Tightness | Capacity utilization of a verified witness |
| Symmetry | Repeated costs or interchangeable decisions |
| Numeric range | Coefficient magnitude and dynamic range |
| Dependence | Correlation, coupling and recourse depth |
| Difficulty | Incumbent runtime, primal-dual gap, search progress |
| Certification | Independently verified witness or explicit uncertainty |

Use a shared content digest registry across all development, ordinary synthetic and frozen suites.

Generate paired samples covering both scales in each regime. A separate extrapolation suite can deliberately exceed development dimensions.

### Practical suite sizes

For ordinary improvement waves:

- 2–5 public and edge-case checks, as available.
- 8–12 short developer cases.
- 4–8 full-budget difficult developer cases.
- 10–20 frozen validation cases for the selected finalist.

For a cold-start Qualification problem, begin smaller and expand adaptively. Ten simultaneous full-scale evolutions would otherwise become expensive.

The existing generic generators already cover ten useful practice families at `forlab/generators/__init__.py:20–38`. Reuse those implementations as development infrastructure and algorithmic examples.

## 9.6 P1 — Make references and bounds operational

The current reference selector can use published objectives, baseline runs or witnesses.

`forlab/agent/reference.py:109–169`.

This is appropriate for initialization. It becomes misleading when witnesses are treated as competitive objective benchmarks.

The diagnostics identify capped rows but principally flag witness references at `reference.py:197–219`.

Extend them to every source.

Additionally, `compute_dual_gap` exists at `reference.py:222–231`, and early stopping accepts a dual-gap argument at `234–254`. The actual search call at `loop.py:724–736` supplies time share but no dual gap.

Complete this integration.

A development instance should receive one of four explicit labels:

1. Certified optimum.
2. Feasible reference plus certified lower or upper bound.
3. Best verified feasible reference.
4. Feasibility witness only.

Use certified gap closure for mathematical stopping. Use heuristic stagnation for computational allocation.

The existing duel infrastructure provides useful reusable examples of independently verified bounds:

- Knapsack Lagrangian upper bounds, `forlab/knapsack_duel.py:18–28,61–80`.
- Network design dual potentials, `forlab/netdesign_duel.py:54–70,86–106`.
- Generalized assignment lower bounds, `forlab/gap_duel.py:18–31`.

Convert these patterns into reusable workflow guidance.

## 9.7 P1 — Improve evolutionary search

Current evolution rotates across three paradigms:

- Exact MIP.
- Matheuristic.
- Metaheuristic.

`forlab/agent/evolution.py:14–15`.

An island retains generated candidates and selects its own elite plus optional cross-island donors.

`evolution.py:64–109`.

The loop preloads the incumbent into every generation-one candidate, rotates paradigms, copies the first selected parent and starts a fresh session for evolutionary calls.

`forlab/agent/loop.py:651–678`.

This creates nominal diversity while permitting very similar implementations and objective vectors.

The large-incumbent seed instruction also explicitly discourages rewriting from scratch at `loop.py:633–640`.

### Recommended evolutionary policy

Organize trials around competing hypotheses.

| Trial | Responsibility |
|---|---|
| Control | Existing incumbent, independently evaluated |
| Safety | Preserve algorithm, improve termination and validation |
| Primal | Different construction and neighborhoods |
| Structural | Different decomposition or formulation |
| Challenger | Independent implementation based on the public specification |
| Recombination | Integrate complementary methods that have demonstrated distinct strengths |

Allow an independent construction when the incumbent's architecture is the bottleneck.

Track:

- Solver bundle digests.
- Raw objective vectors.
- Failure vectors.
- Phase-level timing.
- Structural decisions such as model sizes and selected branches.
- Improvement per agent-minute.

Reject identical solver bundles without reevaluating them. Downweight nearly identical objective vectors. Require crossover prompts to identify the specific complementary methods being combined.

### Preserve one good property

The loop freezes the best development candidate before evaluating it on held-out data.

`loop.py:888–910`.

Keep this discipline.

The repeated use of a fixed validation family across subsequent rounds of human and agent feedback still creates selection pressure. Maintain an additional untouched final validation suite and rotate it after consequential use.

## 9.8 P1 — Fix prompt contradictions and Codex timeout behavior

The prompt contains contradictory instructions.

- `forlab/agent/prompts.py:53–56` asks for short quicktests while showing a full-budget practice example.
- `prompts.py:90–91,113–116` explicitly requests practice tests at the full time limit.
- `forlab/agent/notes/stochastic.md:47–50` sets a 15-second cap.
- `forlab/agent/quicktest.py:20–29` defaults to 20 seconds and accepts arbitrary supplied limits.
- `quicktest.py:38–45` can still print a feasible checker result for an output written by a timed-out process.

The last behavior is useful diagnostically but can mislead an agent unless the output clearly distinguishes solution feasibility from execution success.

Both Wave 4 agent histories record the 2,400-second timeout at `history.json:355–368`.

`forlab/agent/backends.py:143–161,219–226` terminates the CLI process group on timeout. `forlab/agent/loop.py:693–700` stops the remaining search after an unsuccessful backend call.

### Required changes

- One authoritative quicktest budget, enforced in code.
- Maximum 10–15 seconds per ordinary internal quicktest.
- Full-budget evaluations owned by the outer harness.
- Explicit aggregate internal testing budget per agent call.
- Structured execution verdict containing separate process and checker statuses.
- Save generated candidate checkpoints before expensive verification.
- On backend timeout, retain earlier validated generations and continue with a fresh bounded task when resources permit.
- Never promote a partially edited snapshot from an unsuccessful call without a successful workflow completion and audit.

Recommended call durations:

| Task | Target duration | Initial hard ceiling |
|---|---:|---:|
| Feasible construction | 5–10 min | 15 min |
| Focused mutation | 8–15 min | 20 min |
| New decomposition | 15–25 min | 35 min |
| Exceptional architecture revision | 25–40 min | 60 min |

Wave 5b's first five calls already consumed approximately 101 agent-minutes, excluding additional synthesis and harness overhead. Increasing the timeout to an hour is reasonable for difficult experiments. It should not become the universal default.

### Prompt content

The stochastic note now contains a detailed diagnosis specific to StockSim at `forlab/agent/notes/stochastic.md:19–50`.

Extract reusable lessons into general notes. Keep problem-specific instructions in a dedicated problem supplement so future unseen stochastic problems do not inherit an inventory-specific prescription.

The notes pipeline should communicate:

- The exact objective and feasibility invariant.
- Current bottleneck and evidence.
- One proposed architectural intervention.
- Methods already implemented.
- A short development falsification experiment.
- Time and memory budgets.
- The requirement to preserve the best validated incumbent.

## 9.9 P0 — Improve leakage isolation

Current protection includes:

- Name-based separation at `forlab/agent/synthesis.py:75–90`.
- Substring rejection at `synthesis.py:93–97`.
- Backend prompt checking at `forlab/agent/loop.py:146–159`.
- Separate temporary work and frozen directories at `loop.py:790–800`.
- Frozen solver snapshots before final evaluation at `loop.py:705–719`.

These are useful controls.

However, the repository's own `docs/STATUS.md:12–17` acknowledges that the agent does not have OS-enforced read isolation.

The prompt guard also cannot establish semantic independence from prior held-out feedback. Merely removing instance names from detailed forensic notes does not eliminate adaptation to the held-out distribution.

### Required design

1. Run solver agents in a filesystem containing only public packet data, development inputs, approved notes and generated parents.
2. Keep held-out inputs, results, archive provenance and private diagnostics outside that accessible filesystem.
3. Apply an allowlist to prompt sources.
4. Preflight approved notes before opening an expensive backend session.
5. Quarantine a contaminated optional note and rebuild the prompt from clean material.
6. Fail closed if contamination reaches an actual solver prompt.
7. Keep held-out feedback limited to high-level aggregate qualification decisions.
8. Generate fresh independent development counterexamples to investigate a failed bucket.

The guard currently includes the offending identifier directly in its exception at `synthesis.py:97`. Replace that with a safe opaque diagnostic identifier in user-visible or reusable feedback.

Also review environment inheritance in `forlab/agent/backends.py:125–140`, `forlab/agent/quicktest.py:22–29` and `forlab/sandbox.py:350–356`. Generated code and checker processes should receive minimal, separately constructed execution environments.

## 9.10 P0 — Provenance and release integrity

The model metadata discrepancy is real.

`AgentConfig` stores Claude defaults alongside Codex-specific fields at `forlab/agent/loop.py:46–64`. The backend constructor selects the effective model at `84–89`, while `_cfg_dict` serializes the entire configuration at `526–528`.

Wang's record illustrates this at `algorithms/wang2019_lmts/provenance.json:7–23,855–857`.

Record separately:

- Requested backend, model and effort.
- Effective backend, model and effort.
- Actual fallback provider, if used.
- Original generated artifact digest.
- Parent artifact digests.
- Every subsequent transformation.
- Workflow revision and uncommitted workflow source digest.
- Prompt and approved notes digests.
- Complete solver-directory manifest.
- Matching evaluation and reference identities.
- Final archive digest and authorized submission receipt.

The current workflow also hardcodes a declaration of no human edits when installing a solver at `loop.py:950–970`. That declaration should derive from verifiable lineage.

### Audit limitations

`forlab/audit.py:47–87` verifies the recorded workflow identifier and file digests. It does not establish whether a revision was generated by the workflow.

The watchdog audit can also miss valid method targets. For example, Hoffman currently starts two watchdogs at `algorithms/hoffman1993/solve.py:107–126,148–150`. Cordeau does likewise at `algorithms/cordeau2006/solve.py:2239–2257`.

The audit's name recognition and scope logic at `forlab/audit.py:198–215,232–265` explains why a method or closure may be more difficult to recognize.

Improve the audit to recognize equivalent parent-supervisor patterns. Avoid incentivizing redundant code whose primary purpose is satisfying a static check.

### Release checklist

The existing packer checks limits and rejects links at `forlab/pack.py:26–96`. The ZIP audit performs additional content checks at `forlab/audit.py:463–525`.

Add a single mandatory release workflow:

- Exact expected round slug list.
- Stage-specific eligibility verification.
- Full provenance verification.
- Dependency and image validation.
- Audit of the actual packed archive.
- Fresh public evaluation of the extracted archive under sandbox conditions.
- Previously validated difficult development regression suite.
- Archive digest recorded before approval.
- Shiva's explicit approval of that specific digest.

The current API client does perform archive audit and a subsequent digest comparison at `forlab/api.py:230–263`. Its default audit call does not supply the expected round slugs or provenance root. Tighten that release boundary.

---

# 10. Qualification throughput — how to solve ten problems every week

## 10.1 Current capacity problem

The CLI defaults to:

- Three evolutionary generations.
- Three candidates per generation.
- A 2,400-second backend timeout.
- Three parallel round workers.

`forlab/cli.py:302–312,365–371`.

The loop multiplies generations by population at `forlab/agent/loop.py:653–656`.

That implies 90 solver-agent calls per ten-problem round before generator and checker synthesis.

At 15 minutes per call:

\[
90\times15=1,350\text{ agent-minutes}
=22.5\text{ agent-hours}.
\]

At the default timeout ceiling it becomes 60 agent-hours. Neither estimate includes outer evaluations.

There is also a CPU scheduling issue.

`forlab/orchestrator.py:227–235` creates a shared `CpuSlots` allocation for its evaluation wrapper. Inside each independent `run_agent` call, `loop.py:876–882` invokes the evaluator without that shared allocator.

`forlab/evaluate.py:50–71,119–128` creates a local allocator when none is provided. Multiple problem agents can therefore select overlapping CPU pairs.

This is a credible contributor to noisy timing and lost throughput, although the previous long timeouts cannot be causally attributed to it from static evidence alone.

## 10.2 Required scheduling architecture

Create a shared resource manager across the entire round.

It should allocate:

- Agent-generation concurrency.
- Disjoint two-core solver slots.
- Reserved memory per active evaluation.
- Separate lightweight checker capacity.
- One global critical path toward the next submission deadline.

The available-memory check in `forlab/agent/loop.py:92–99` reads host `MemAvailable`. Extend it to account for actual constrained memory limits and concurrent reservations.

### Three-pass search

**Pass A — complete coverage**

Every problem gets:

- Published contract extraction.
- A generated feasible solver.
- Public testing.
- Small developer stress tests.
- A stage-eligible recovery candidate.

Aim for one or two agent calls per problem.

**Pass B — competitive optimization**

Allocate two to four additional hypotheses to problems with the greatest measurable headroom.

Stop allocating expensive optimization work to certified or near-certified problems.

**Pass C — targeted advancement**

Spend the remaining time on the two or three problems with the strongest expected score improvement per hour.

### Compute allocation formula

For problem \(j\), estimate

\[
V_j=
\frac{
P(\text{successful change})\,
E[\Delta S_j]
-
E[\text{failure loss}]
}{
\text{agent-hours}+\lambda\cdot\text{solver-hours}
}.
\]

Use a separate minimum allocation for reliability and coverage. Thereafter prioritize high \(V_j\).

Do not give all ten problems the same number of generations.

## 10.3 Avoid accidental no-candidate outcomes

Current promotion logic can leave an unseen problem without an installed candidate when a synthesis or validation gate fails.

`forlab/agent/loop.py:818–834,899–900,940–948`.

The round wrapper only retains an existing solver through certain failure paths at `forlab/orchestrator.py:79–106`.

Introduce two distinct statuses:

- **Validated recovery solver** — generated and independently checked, available as a fallback.
- **Competitive promoted solver** — met the full improvement and robustness requirements.

A missing or structurally impossible synthetic bucket should trigger generator repair and explicit uncertainty. It should not automatically discard an otherwise proven public-safe generated recovery solver.

Never relax actual public feasibility or known hard constraints to fill a slot.

---

# 11. Statistical verification protocol

This is the procedure I recommend for all future promotion decisions.

## 11.1 Four data partitions

| Partition | Accessible to solver agent | Purpose |
|---|---|---|
| Public | Yes | Contract and feasibility |
| Development | Yes | Algorithm design |
| Frozen qualification | No | Finalist promotion |
| Final blind reserve | No | Periodic independent calibration |

The reserve suite should not be exposed through solver feedback or repeated human-directed selection.

## 11.2 Report the right statistics

Every candidate comparison should contain:

```text
candidate_digest
incumbent_digest
suite_digest
reference_identity_verified
public_pass_rate
development_pass_rate
frozen_pass_rate
official_capped_delta
uncapped_relative_objective_delta
median_relative_improvement
wins / ties / losses
worst_regression
largest_positive_contribution
delta_excluding_largest_gain
delta_on_jointly_feasible_rows
timeout_and_crash_counts
first_valid_solution_time
wall_time_distribution
peak_process_tree_memory
```

Report the complete score including failures and the jointly feasible conditional comparison separately.

Never replace the competition-compatible score with the jointly feasible comparison.

## 11.3 Repetition and noise

For time-sensitive finalists, use paired repetitions on representative difficult developer cases. Alternate the order of incumbent and challenger.

Start with three runs per critical case. Increase to five if performance is materially variable.

Bootstrap across independent instance families or generator seeds. Do not treat repeated measurements of one instance as independent distribution samples.

A suite with ten successes out of ten provides weak evidence about rare failure probability. Even with independent trials, zero failures in ten leaves a one-sided 95% binomial upper bound of approximately 26%.

We need cheap, extensive structural checks alongside expensive full-budget trials.

## 11.4 Test reduced budgets properly

`forlab/stress.py:107–137` multiplies observed runtime by a factor and projects timeout outcomes. This is useful for sensitivity analysis.

It cannot model how an anytime solver reacts when given a different time budget.

Run future developer qualification at genuinely different solver deadlines and measure solution quality at fixed checkpoints. Use the existing reserve experiment carefully, since `forlab/sandbox.py:125–129,165–169` changes the reported solver budget while preserving the outer deadline.

The most informative curves are typically:

\[
z(2),z(5),z(10),z(20),z(40),z(53).
\]

This exposes solvers that spend 40 seconds building a model before making any useful improvement.

---

# 12. Testing submission strategy

## 12.1 Available slots

From the December 27 IST reset onward, there are three complete Testing quota windows:

| IST window | Maximum attempts |
|---|---:|
| Dec 27 10:30 AM – Dec 28 10:29 AM | 4 |
| Dec 28 10:30 AM – Dec 29 10:29 AM | 4 |
| Dec 29 10:30 AM – Dec 30 10:29 AM | 4 |

That is up to 12 prospective attempts before closure, assuming none have already been consumed in those windows.

**Recommendation: plan for five further submissions, with a sixth reserved for a material late breakthrough or recovery.**

Four daily attempts provide enough capacity to conduct informative controlled comparisons. There is no reason to consume all twelve automatically.

Each upload requires Shiva's explicit approval.

## 12.2 Composition

First establish a clean release foundation containing the five protected problems, with Cordeau and Hoffman eligibility resolved.

For the other three, retain immutable versions corresponding to the known live incumbent.

| Proposed live attempt | StockSim | Wang | Nagy | Purpose |
|---|---|---|---|---|
| #3 | Validated Wave 5b | Requalified Wave 4 | Current incumbent unless hybrid ready | Reliability and first combined gain |
| #4 | Best confirmed version | Best confirmed version | Generated hybrid | Isolate routing recovery |
| #5 | Supplier-policy or strengthened subtree candidate | Best confirmed | Best confirmed | StockSim breakthrough |
| #6 | Best confirmed | New dispatch/conflict candidate | Best confirmed | Wang breakthrough |
| #7 | Strongest validated combination | Strongest validated combination | Strongest validated combination | Consolidate gains |
| #8 reserve | Only material new evidence | Only material new evidence | Only material new evidence | Final opportunity |

The current `/tmp/sylvieor_sub4.zip` should remain held.

If a clean, validated candidate is available earlier than another planned component, avoid unnecessary bundling delays. Individual problem scores are visible after evaluation, so coordinated submissions still provide useful attribution.

For every submission, preserve the complete row-level score report and digest.

## 12.3 Expected trajectory

| Scenario | StockSim gain | Wang gain | Nagy gain | Projected overall |
|---|---:|---:|---:|---:|
| Conservative improvements | +0.008 | +0.003 | +0.002 | **1.036445** |
| Credible strong revision | +0.018 | +0.008 | +0.004 | **1.038570** |
| Aggressive successful revision | +0.026 | +0.012 | +0.005 | **1.040195** |
| Victory target | +0.034 | +0.0175 | +0.0055 | **1.041945** |

These are conditional scenarios assuming the protected five maintain their scores.

First place in Testing is attainable as a stretch objective. Existing evidence does not support calling it the expected outcome.

The challenge's actual prize-winning phase begins after Testing.

---

# 13. Execution roadmap

All times below are IST. They describe the recommended future execution schedule. This review performed no modifications, solver executions, tests or submissions.

## December 27 — establish trustworthy measurements

| Time | Action | Success condition |
|---|---|---|
| 10:00–11:00 | Allow Wave 5b to finish independently. Review the completed history and frozen verdict when available. | Actual final candidate and gate outcome identified |
| 11:00–12:00 | Reconcile upload receipts, solver manifests and the complete Nagy private score table. | Reliable live-to-local mapping |
| 12:00–14:00 | Repair reference identity and reject stale overrides. | Same-name/different-content negative test passes |
| 14:00–15:00 | Establish clean Cordeau and Hoffman generation lineage. | Eligible originals and regeneration tasks identified |
| 15:00–17:00 | Generate genuine workflow revisions for the affected safety fixes. | Generated, audited and independently checked files |
| 17:00–19:00 | Build difficult independent development families and compare existing candidates. | At least several non-saturated objective comparisons |
| 19:00–21:00 | Launch Nagy hybrid experiment and focused StockSim continuation experiment after live-run resources are released. | Generated candidates with explicit hypotheses |
| 21:00–23:00 | Controlled release validation of the first eligible bundle. | All eight public contracts pass |
| 23:00 onward | Seek Shiva's approval for attempt #3 if ready. Otherwise continue qualification. | First trustworthy post-audit submission |

If Wave 5b finishes later, shift dependent activities. Do not introduce competing CPU-heavy work while it is active.

## December 28 — pursue measurable breakthroughs

| Time | Action |
|---|---|
| 07:00–09:00 | Review overnight candidate results and prior submission evidence |
| 09:00–10:00 | Decide whether the expiring Testing window contains a useful additional submission |
| 10:30–13:00 | Nagy hybrid and pricing-certificate diagnosis |
| 13:00–16:00 | StockSim supplier-policy restricted master |
| 16:00–18:00 | Validate Wang's ordinary and difficult regimes against correctly bound references |
| 18:00–20:00 | Prepare attempt #4 or #5 with controlled component changes |
| 20:00–23:00 | Launch focused Wang dispatch and StockSim frontier-repair searches |
| Overnight | Run only bounded evaluations with explicitly allocated resources |

## December 29 — consolidate the strongest package

| Time | Action |
|---|---|
| 07:00–10:00 | Analyze the previous live deltas and remaining score budget |
| 10:30–13:00 | Final major StockSim and Wang architecture decisions |
| 13:00–16:00 | Repeated reliability checks on finalists |
| 16:00–19:00 | Recombine the strongest proven versions per problem |
| 19:00–21:00 | Prepare and seek approval for the consolidated upload |
| 21:00 onward | Restrict further work to material opportunities with low regression risk |

## December 30 — deadline discipline

- **06:30 AM:** Review all completed live results.
- **07:00–08:00 AM:** Final independent archive validation if a material candidate exists.
- **08:30 AM:** Recommended latest planned upload time, subject to Shiva's approval.
- **09:30 AM:** Freeze experimentation.
- **10:29 AM:** Testing, registration and team formation close.

Confirm Main-track registration and team composition before the closure. `docs/RULES.md:73–77`.

Avoid last-minute submissions whose only purpose is reducing time share.

---

# 14. December 30–January 3 — turn the rehearsal into a winning platform

This is the most strategically valuable engineering period before Qualification.

| Date | Deliverable |
|---|---|
| Dec 30 afternoon | Reference identity, suite versioning and immutable submission manifests |
| Dec 31 | Shared CPU/memory manager, deadline telemetry and parent-supervisor template |
| Jan 1 | Harder development synthesis, feasibility certificates and objective-aware candidate ranking |
| Jan 2 | Ten-problem cold-start rehearsal with previously unused practice families |
| Jan 3 | Full qualification simulation, audit, recovery procedures and workflow freeze |

### Required regression suite additions

Build on the existing tests at:

- `tests/test_v4_harness.py:112–287,365–459,507`
- `tests/test_v3_winning_workflow.py:87–128,191,299,356–379`
- `tests/test_unseen_and_scoring.py:194–279,306–368,418–474`

Add explicit tests for:

1. Reference-name collision with changed contents.
2. Reference units after objective compression.
3. Missing or contradictory certified bounds.
4. Cached incumbent timeout driving a false promotion.
5. Equal capped scores hiding raw regression.
6. Identical uncapped objectives triggering harder development generation.
7. Parent termination of an unresponsive native child.
8. Shared resource scheduling across ten simultaneous problem jobs.
9. Packaging of unintended ancillary files.
10. Unauthorized or unverifiable Testing revision lineage.
11. Missing published checker with independently generated validation.
12. Correct per-instance budgets across the starter and round interfaces.

The January 3 acceptance criterion should be a complete ten-problem workflow rehearsal with every generated algorithm either validated or explicitly accounted for, a reproducible release artifact and sufficient time remaining for a second improvement pass.

---

# 15. Stage 1 Qualification strategy

## 15.1 Weekly operating cycle

The best completed submission counts for each round. This provides an opportunity to establish a reliable score floor and then take controlled upside risk.

| EST submission day | Recommended IST operating window | Objective |
|---|---|---|
| Monday | Mon evening through Tue morning | Full coverage and reliable initial submission |
| Tuesday | Tue evening through Wed morning | Repair failures and largest verified gaps |
| Wednesday | Wed evening through Thu morning | Major algorithmic advances |
| Thursday | Thu evening through Fri morning | Strong combined portfolio |
| Friday | Fri evening through Sat early morning | Final validated upside |

Aim to use all five attempts when each supplies useful information or improvement. There is no requirement to use an attempt when the archive is unchanged.

### Monday launch procedure

**10:30–11:00 AM**

- Verify ten problem packets and their actual time classes.
- Identify objective direction, feasibility difficulty and output semantics.
- Determine where exact methods are plausible.
- Assign complementary optimization hypotheses.

**11:00 AM–3:00 PM**

- Generate one recovery solver per problem.
- Independently validate feasibility.
- Start developer stress generation.
- Quarantine problematic packets early.

**3:00–7:00 PM**

- Resolve remaining public failures.
- Allocate secondary calls to the largest likely score opportunities.
- Build the first complete candidate archive.

**7:00–11:00 PM**

- Test the actual release archive.
- Review the expected contribution and downside of every replacement.
- Obtain Shiva's approval for the initial submission.

The Monday EST cutoff is Tuesday 10:29 AM IST, leaving an overnight contingency period.

## 15.2 Round-by-round priorities

### Round 1 — January 4–8

**Goal:** Establish complete coverage and measure live generalization.

- Prioritize public feasibility and stable termination.
- Record local-to-live performance divergence per problem family.
- Identify which synthetic regimes predict live performance.
- Use targeted permitted manual revisions where the generated solver has a clear correctable weakness.

Retain separate generated originals and Stage 1 revision records.

### Round 2 — January 11–15

**Goal:** Convert the strongest successful interventions into automated capabilities.

- Extend generator coverage for failure modes observed in Round 1.
- Improve family detection and portfolio routing.
- Automate successful manual formulation and neighborhood changes.
- Shorten time to first feasible solution across new problems.

### Round 3 — January 18–22

**Goal:** Allocate compute aggressively to score leverage.

- Spend fewer calls on problems with independently certified near-optimal solutions.
- Concentrate search on unsolved combinatorial bottlenecks.
- Explore independent architectures against the incumbent.
- Use live observations to calibrate problem-level expected gains without embedding private-case identities.

Begin a parallel autonomous rehearsal of the Round 3 public specifications with checkers withheld by the rehearsal harness.

### Round 4 — January 25–29

**Goal:** Maximize qualification standing and freeze the Final-ready workflow.

- Protect every previously reliable capability.
- Pursue high-upside changes once a safe submission is recorded.
- Require every successful manual intervention to have an automated analogue.
- Preserve a reproducible framework release for Final preparation.

The final Qualification cutoff is January 30 at 10:29 AM IST.

## 15.3 Qualification score economics

Each Qualification problem contributes \(1/40\) of the final Qualification average.

A complete problem loss near score 1 costs approximately:

\[
\frac{1}{40}=0.025
\]

overall.

A 1% improvement on one problem near score 1 contributes approximately `0.00025`.

One missing problem can therefore erase roughly one hundred such improvements.

This is why complete coverage is the first operational objective every Monday.

The problem weighting also means an unusually weak frozen reference on a difficult problem may provide more upside than sophisticated polishing on several nearly optimal problems. Pay attention to every opportunity to exceed 1.0, subject to rigorous feasibility and generalization checks.

---

# 16. Stage 2 readiness — where the prize is actually decided

The Final's private instances determine the final ranking. The organizers are expected to publish detailed rules February 1.

Source: `docs/RULES.md:99–104`.

The principal risk is the removal of public checkers.

## 16.1 Current self-checker weakness

`forlab/agent/synthesis.py:901–979` generates a local checker when the official checker is missing.

The offline fallback correctly refuses to certify feasibility from schema compliance alone at `858–879`. Preserve that conservative behavior.

The synthesized semantic model is tested primarily through a format example and objective mismatch probes. This does not establish that it catches every domain constraint.

A generated solver and generated checker can share exactly the same misunderstanding.

### Required autonomous verification architecture

For each Final problem, generate independently:

1. A structured mathematical contract extracted from the published description.
2. A constructive feasible witness generator.
3. A semantic decision validator.
4. A separately derived objective calculator.
5. A small-instance exact oracle where tractable.
6. Constraint-specific invalid mutations.

Examples of invalid mutations include:

- Duplicate coverage.
- Missing mandatory requests.
- One-unit capacity overflow.
- Incorrect indexing.
- Use before release.
- Invalid objective sign.
- Incorrect scenario aggregation.
- Missing nonanticipativity.
- Integer decisions replaced by fractional values.
- Exceeding a path-specific resource limit.

A checker should accept a demonstrably feasible construction and reject each applicable negative control.

The workflow's more elaborate synthesis prompt utilities at `forlab/agent/prompts.py:220–268` should be reconciled with the actual synthesis execution path at `forlab/agent/synthesis.py:229–249,828–839,964–974`.

## 16.2 Starter integration

The starter adapter deserves direct testing before the Final.

`starter_plugin/agent/main.py:26–71` stages the public packet and returns its minimum time limit. `_config` uses that limit as an explicit agent-level override at `74–78`.

This can impose the shortest public limit on every instance in a mixed-time packet.

The staged metadata at lines `30–32` also omits the formulation-type field used by the main loop's automatic technique selection.

Correct these issues and verify:

- Preservation of per-instance limits.
- Preservation of available public metadata.
- Safe fallback behavior when checker synthesis fails.
- Complete saving of algorithm dependencies.
- No dependence on the original development repository.
- No absolute paths or private testing records in the submission.
- Autonomous recovery from partial agent failure.

The adapter's current no-winner path simply returns at `starter_plugin/agent/main.py:121–126`. For a new Final problem with no previous solver, the workflow needs an independently validated recovery path.

## 16.3 February readiness schedule

| Date | Objective |
|---|---|
| Feb 1 | Reconcile detailed Final rules and operational limits |
| Feb 2–3 | Run cold-start rehearsals without published checker access |
| Feb 4 | Validate autonomous resource management and backend failure handling |
| Feb 5 | Test complete framework reproduction in a clean environment |
| Feb 6 | Freeze code, prompts, dependencies, generated assets and provenance |
| Feb 7 | Final eligibility and reproducibility review |
| Feb 8–14 | Autonomous evaluation under the published Final rules |

The Final framework should be capable of running from a clean environment with only the permitted inputs and dependencies.

Every useful human intervention during Stage 1 should be treated as evidence of a missing automated capability.

---

# 17. Final strategic assessment

The current work has demonstrated three genuine strengths:

- Specialized optimization code that combines exact and heuristic methods.
- Early feasible output with continuous incumbent improvement.
- An evolutionary architecture capable of preserving and refining previous work.

The most serious remaining weaknesses are experimental.

We have optimized against incorrectly associated references, selected among indistinguishable development candidates by runtime, and treated single timeout observations as unusually large optimization gains.

The remedy is a workflow that can reliably answer four questions for each generated solver:

1. Is it eligible?
2. Will it finish and produce a legal solution?
3. Is its objective genuinely better on matching inputs?
4. Does the improvement transfer beyond the development distribution?

Once those questions are answered reliably, further compute becomes much more valuable.

**Evidence boundary:** This blueprint is based on static source inspection, local document review, ZIP and solver hashing, development-input comparisons, and parsing existing evaluation metadata. I did not execute solvers, run tests, modify files, access the network, call the API or inspect held-out instance contents. The final Wave 5b outcome was unavailable at my last inspection. The proposed gain ranges and new algorithmic methods remain hypotheses until independently evaluated.

---

# Top 5 actions for the next 24 hours

1. **Hold ZIP 4 and resolve Testing eligibility.** Reconcile upload receipts. Regenerate the affected Cordeau and Hoffman revisions through a genuine workflow.

2. **Repair reference identity immediately.** Bind references to actual input and checker digests, invalidate mismatched Wave 4 comparisons, and rebuild informative development suites.

3. **Evaluate Wave 5b honestly.** Preserve its spawned-worker architecture, inspect raw objective improvements and independently validate difficult large-tree performance.

4. **Launch two focused algorithmic experiments.** Implement StockSim supplier-policy recombination with ancestor reopening, and Nagy independent long annealing alongside pricing and route-pool recombination.

5. **Requalify Wang and prepare the first clean combined submission.** Use correctly matched references, controlled timeout comparisons and full archive verification. Obtain Shiva's explicit approval before any upload.
