# Recovering an offline round

Use one writer and a dedicated output directory per experiment. Set a nonempty
`--resume-key` from the first attempt and keep it through restarts. The staged
winner protocol applies to recoverable `round-run --solve` runs. Ordinary agent
runs retain their existing installation behavior. The weekday plan and source
checklist are in [ROUND_REHEARSAL.md](ROUND_REHEARSAL.md).

## Before counting coverage

1. Require an indexed public packet, unambiguous visibility, a published checker
   and complete positive replay evidence. A requested OOD replay must also pass.
   Local checker results alone cannot replace a verified incumbent in recovery.
2. The workflow reads the previous winner for warm starts and paired gates. It
   writes its proposal into a separate directory on the winner filesystem.
   Recheck the proposal, previous winner and public input identities before
   installation. Keep all output, backup and input locations separate.
3. The harness checks installed replay files against the exact bytes serialized
   from the verdicts. It rechecks the artifact hashes before crediting a cache hit.
   A checkpoint exception rolls back both the directory swap and replay files. A hard machine stop
   between renames can still leave a missing winner or an unrecorded proposal.
   Inspect the completion, package and sibling backup directory before resuming
   after such a stop. Backups live in `.<winner-root-name>-round-backups` beside
   the winner root. Preserve both versions until independently verified.
4. A verified failed or interrupted charge contradicts a completion. Missing
   charge evidence leaves elapsed cost unresolved even if the completed result
   can be reused. Keep the charge directory and inventory together. Suspend
   adaptive allocation whenever `unresolved_attempts` is positive.

## Reserving time for uncertainty

Read `dev_margin_fraction` and `dev_deadlines` in development history. Round
summaries expose aggregate `replay_deadlines` for primary and requested OOD
replays. A 10% or smaller remaining fraction flags deadline risk. A timeout
consumes its budget, while a skipped row provides no timing measurement.

For an authorized agent run, reserve two additional sequential
candidate and incumbent pairs per disputed role. Four runs at a 60-second limit
require up to four minutes of solver time plus checker and harness overhead.
Alternate evaluation order and hold CPU assignment and input, checker and
package hashes fixed. Retain every timeout in the evidence. Do not automatically
promote on a successful retry. Use fresh development seeds to extend missing
regimes, such as low versus high resource utilization, before a new search.
Keep all private inputs, identifiers and diagnostics outside solver feedback.

## Allocation policy

Use equal allocation after coverage repairs. The [round rehearsal](ROUND_REHEARSAL.md)
records the latest comparison, the decision criteria and the confirmation budget.
