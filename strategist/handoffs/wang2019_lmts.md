# NORTH STAR — from Shiva (bake this into the top of strategist/BOARD.md and every specialist Codex prompt and handoff)

- **Primary Goal:** WIN the overall FrontierOR Challenge ($21,000 USD across Stage 1's unseen problems starting Jan 4 + Stage 2 Feb 8–14), no matter what.
- **Role of these 8 Testing problems:** They are ONLY test problems / our live proving ground. Do NOT overfit or hack narrow one-offs for these 8 problems—use them to battle-test and recursively improve **every single part of the general winning architecture** (the `forlab` v4 engine, synthesis, content-hashed references, raw-objective ranking, killable worker subprocesses, zero-leakage isolation, solver notes, Stage 1 multi-round budget scheduling, Stage 2 adapter/checker robustness, and the Codex-to-Codex recursive self-improvement loop itself) so the whole system crushes brand-new unseen OR problems from Day 1.
- Still respect all hard gates: NEVER upload/submit to FrontierOR without Shiva's explicit yes, NEVER commit/reveal secrets, NEVER manually edit `algorithms/*/solve.py`.

# Dispatch and passenger assignment

**Role** `wang2019_lmts` · Round 2 · A and B both review and implement in alternating turns

## Hypothesis

An exact assignment subproblem with dispatch neighborhoods driven by expensive passenger chains improves the primal objective even when both official scores hit 2.

## Investigation

Describe arrival bursts, capacity variation, terminal penalties and schedule conflicts. Test whether the assignment relaxation is integral before using it as a certificate. Account separately for excluded timeouts.

## Constraints

Both peers A and B review and implement. No solver execution, manual solver or provenance edits, live data access, submissions, secrets, held-out inputs, private identifiers, destructive operations, branch changes or process signals. Respect the Wave 5b freeze. Use only gpt-6.3-astra with xhigh reasoning. Only the forlab agent workflow may generate solver revisions.

## Acceptance criteria

Define an independent boarding replay and a paired, content-matched comparison on two large development families. Require a genuine cost reduction without increasing failures. Keep the protected solver and references byte-identical.

Return the structured evidence, critique and proposed upgrades described in README.md. Separate observations from hypotheses.
