# Offline round rehearsal

The local calendar in `docs/RULES.md` gives four independent Monday–Friday EST rounds of ten problems in January 2027. Reset coverage and experiment keys each round. Only one approval opportunity exists per weekday, up to five per round. No automated submission is part of this harness.

## Planning assumptions

`forlab.schedule.plan_day` projects a day from midnight EST. A slot covers the entire problem pipeline, including model work, synthesis, evaluation, checking and failures. The one-hour estimate is an assumption for the rehearsal. Measure actual durations before scheduling a real round. An agent-call timeout alone cannot enforce a slot.

| EST day | Coverage target and order | Main slots | Retry reserve | Serial / two balanced workers | Failure policy |
|---|---|---:|---:|---:|---|
| Monday | 10/10 validated baselines | 10 × 60 min | 2 × 60 min | 12 / 6 h | Attempt all ten first. Retry distinct transient failures once. |
| Tuesday | Repair gaps first, then probe each covered problem | 10 × 60 min | 2 × 60 min | 12 / 6 h | Keep a valid incumbent after an unsuccessful probe. Diagnose repeated parser or checker failures. |
| Wednesday | Keep 10/10 with equal allocation | 10 × 60 min | 2 × 60 min | 12 / 6 h | Repair first. Preserve verified incumbents. |
| Thursday | Keep 10/10 and repeat equal allocation | 10 × 60 min | 2 × 60 min | 12 / 6 h | Preserve verified incumbents. Retry only transient failures. |
| Friday | Replay all ten and freeze by 18:00 EST | 10 × 30 min | 2 × 30 min | 6 / 3 h | Retain the last fully validated set if replay fails. Leave unresolved cases explicit. |

The weekly projection is 54 worker-hours, including nine retry hours. Balanced parallel execution takes 27 elapsed hours across the week. These are planning totals. The planner reserves retry windows and does not start work, enforce preemption or automatically retry failed operations.

## Development and confirmation costs

Before assessing an unseen family, freeze the workflow, split and policy. Inspect `development_coverage.json`
for missing large-scale levels or an unsupported generator. Coverage is marginal across declared controls.
It cannot establish that all interactions occurred. Charge extra development cases on every candidate.
The planner gives each missing level on the widest axis one slot. Its second seed can change the other
controls when a combination is infeasible. Unused large-case retries can change one control in a
successful combination. At capacity a replacement must preserve every previously covered level.
Duplicate inputs and invalid classifications earn no credit.
Synthesized variants must reach at least the smallest measured growth of the existing large development
examples, when available. Generic routing and graph generators measure load, edges per node and weight
balance from instance fields. These controls apply only to the additional development cases.

After selection, a timeout, at least 90% time share, at least 1% raw regression relative to the larger absolute
objective, or inconsistent development observations of the winning code trigger two fresh passes per affected
case. Setting `AgentConfig.confirm_all` before search requests this for every case. Run both sides in alternating
order under exclusive round capacity. Compare observed objective medians. An initial timeout needs two fresh
successes and uses the worse candidate or better incumbent observation. A fresh failure vetoes promotion.
Repeated observations of identical code on the same development role that cross the 90% threshold also
trigger review. Invalid measurements veto promotion even on an otherwise fast path.

For speed, subtract each candidate time share from the incumbent share on the same pass. Take the median
of the three differences, or the smaller fresh difference after an initial timeout. Average once per jointly
feasible role, including unchanged roles. Use `decision_time_share_reduction` for this decision. The selected
objective observation retains its original timing for inspection. A single unusually fast pass can coincide
with the median objective.

Keep the maximum observed memory. Keep private measurements, original work trees and logs separate from
solver feedback. Each private checker record includes elapsed seconds, status and violation count. Checker
failure text stays out of returned private measurements. Restrict access to the archive and budget storage
for all attempts.

At a limit of L seconds, reserve up to 4L solver seconds per flagged pair, or 2L for a first candidate,
plus checking and startup inside the main slot. At 60 seconds this adds up to four serial minutes per pair.
Other round evaluations wait during confirmation. Recompute admission from measured pipeline costs and
exclusive time before relying on the balanced estimate. Cut discretionary exploration first. Never skip
confirmation to fit a slot. Retain the verified incumbent if a replacement cannot finish.

## Admission and recovery

- Use a dedicated output directory for each independent experiment. For a recoverable public round, pass the same `--resume-key` to `round-run` on the initial run and each restart. Use a fresh key for a new attempt or a change to a custom callback. Recovery requires an indexed public packet. Unindexed inputs fail closed.
- Set `--memory-budget-mb` to the memory remaining after reserves. Admission uses the smallest of that budget, host availability and visible cgroup memory headroom on standard Linux v2 or v1 memory mounts. Unknown host memory or fewer than two available CPUs blocks dispatch. Each non-mock pipeline needs a CPU pair and at least 4096 MB, raised to the configured agent threshold where applicable. Mock dispatch uses the configured RSS estimate per CPU pair. Mock workers share one evaluation permit per 4096 MB, including baseline evaluations. With four CPUs and 7774 MB headroom, two default mock dispatches can overlap while only one evaluation runs. Check both `admitted_workers` and `evaluation_slots`. Verify CPU quotas, nonstandard mounts and concurrent pressure independently. Admission estimates capacity and cannot enforce process-tree limits. Custom callbacks own their resource bounds.
- Recovery binds each public packet to its index, schemas, description, sample solutions, root Python modules and checker tree. For additional public assets next to a root checker, supply `public_checker_files.json`, a JSON list of relative file paths such as `["costs/weights.csv"]`. Undeclared sidecars, links, traversal and dependencies outside the public packet are unsupported. Never include private materials. Also freeze the workflow, settings, seeds and overrides.
- Each indexed public row needs a unique safe name, a unique JSON filename and a positive integer time limit. Only the starter adapter supplies a 60-second fallback when its source object omits a limit. With a resume key, workers and callbacks receive a temporary copy containing only validated files. Keep results under the output directory. The harness checks the source and read-only copy for content and file metadata changes before recording a completion. This detects accidental changes but provides no OS isolation from an untrusted process.
- Completions are written atomically per problem. Built-in recovery requires a published checker, solver package and matching results. Requested OOD replay requires one distinct development and replay case per bucket, exact returned membership, feasibility and the result digest. Check `ood_replay` for unavailable or incomplete verification. A leftover file alone proves nothing. Local checks are separate. Custom callbacks own versioning of any external inputs.
- Use `published_passes` for verified public coverage. Inspect `worker_s`, `wall_s` and `resumed_problems` together. A cache hit adds zero new work. Each completion records an attempt ID. Keep the charge directory and its sibling inventory together across restarts. `campaign_worker_s` sums verified durations including failures and caught interruptions, or reports null when a problem has no verifiable time. With unresolved attempts the known sum is a lower bound. Pass `unresolved_attempts` to the planner and keep equal allocation until reconciled. Use one controller per output directory and keep the same problem set throughout the rehearsal.

## Allocation experiment

For each comparable public development suite, freeze a baseline and retain its input, checker and scale manifests. A zero or failed baseline uses a finite nonzero matched reference magnitude. Without one, the first nonzero feasible objective fixes the scale and restarts stall accounting. Recompute `dev_utility` on a common frozen scale before comparing runs. Keep capped official ratios and separately normalized histories out of the allocator.

Equal allocation remains the default. The experimental Wednesday and Thursday policy reserves one exploration slot and divides the sum of the last two nonnegative utility gains by their combined charged hours. Failed probes have zero gain and consume their elapsed time. Discount repeats by dividing by one plus the number already assigned that day. Allow at most two main slots per problem per day and one in a batch. Use `observe_batch` with synthetic traces to refresh measurements only after each batch. Replay equal allocation with the same observation protocol and record any overrun as a deadline failure.

The turn 12 peer report covers 160 synthetic traces per worker count. Pooled allocation lost ground on
diminishing returns at both worker counts and sometimes skipped roles. Keep equal allocation. To change
the default, require at least 5% higher median aggregate lift at both concurrency levels, no family median
regression, no lost coverage, no additional missed deadlines and no repeated validated completions on recovery.
If control lift is zero, report absolute delta and withhold a relative-gain claim.

## Autonomous replay checklist

- Freeze framework and adapter source, prompts, notes, dependency lock, interpreter and package versions, model and effort, settings, seeds, resource limits, packet and checker hashes, expected verdicts and recovery keys.
- Preserve per-instance budgets. Test mixed 10, 60 and 300 second examples and an explicit global override. Reject malformed packets before dispatch.
- Verify feasible decisions, a wrong objective, an infeasible decision with the correct objective and a schema-only result. Require independent objective reconstruction, zero false positives and no human intervention. Local checks cannot certify organizer feasibility.
- Interrupt a write and restart on the same public inputs. Confirm the prior completion is intact. Change one input or nested checker module and confirm the old result is rejected. Recheck failures and resource admission on a controlled host before claiming measured throughput or readiness for the autonomous Final.
