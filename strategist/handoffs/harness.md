# NORTH STAR — from Shiva (bake this into the top of strategist/BOARD.md and every specialist Codex prompt and handoff)

- **Primary Goal:** WIN the overall FrontierOR Challenge ($21,000 USD across Stage 1's unseen problems starting Jan 4 + Stage 2 Feb 8–14), no matter what.
- **Role of these 8 Testing problems:** They are ONLY test problems / our live proving ground. Do NOT overfit or hack narrow one-offs for these 8 problems—use them to battle-test and recursively improve **every single part of the general winning architecture** (the `forlab` v4 engine, synthesis, content-hashed references, raw-objective ranking, killable worker subprocesses, zero-leakage isolation, solver notes, Stage 1 multi-round budget scheduling, Stage 2 adapter/checker robustness, and the Codex-to-Codex recursive self-improvement loop itself) so the whole system crushes brand-new unseen OR problems from Day 1.
- Still respect all hard gates: NEVER upload/submit to FrontierOR without Shiva's explicit yes, NEVER commit/reveal secrets, NEVER manually edit `algorithms/*/solve.py`.

# Cross-problem evaluation and adversarial review

**Role** `harness` · Round 2 · A and B both review and implement in alternating turns

## Hypothesis

A strong candidate can be lost to clipping or a weak incumbent can be rewarded for an unrelated timeout. A provenance record can also misstate its source.

## Investigation

Review forlab/agent/{loop,reference,quicktest,prompts,evolution,backends}.py and strategist peer controls. Trace one cache identity, a signed raw comparison, a censored time share and an unchanged seed. Try to falsify each invariant.

## Constraints

Both peers A and B review and implement. No solver execution, manual solver or provenance edits, live data access, submissions, secrets, held-out inputs, private identifiers, destructive operations, branch changes or process signals. Respect the Wave 5b freeze. Use only gpt-6.3-astra with xhigh reasoning. Only the forlab agent workflow may generate solver revisions.

## Acceptance criteria

Provide a failing counterexample or explain what each test establishes. Verify full offline pytest and Ruff. Propose one bounded change for a genuinely unseen task and one improvement to the peer protocol.

Return the structured evidence, critique and proposed upgrades described in README.md. Separate observations from hypotheses.
