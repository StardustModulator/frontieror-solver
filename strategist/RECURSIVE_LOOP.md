# NORTH STAR — from Shiva (bake this into the top of strategist/BOARD.md and every specialist Codex prompt and handoff)

- **Primary Goal:** WIN the overall FrontierOR Challenge ($21,000 USD across Stage 1's unseen problems starting Jan 4 + Stage 2 Feb 8–14), no matter what.
- **Role of these 8 Testing problems:** They are ONLY test problems / our live proving ground. Do NOT overfit or hack narrow one-offs for these 8 problems—use them to battle-test and recursively improve **every single part of the general winning architecture** (the `forlab` v4 engine, synthesis, content-hashed references, raw-objective ranking, killable worker subprocesses, zero-leakage isolation, solver notes, Stage 1 multi-round budget scheduling, Stage 2 adapter/checker robustness, and the Codex-to-Codex recursive self-improvement loop itself) so the whole system crushes brand-new unseen OR problems from Day 1.
- Still respect all hard gates: NEVER upload/submit to FrontierOR without Shiva's explicit yes, NEVER commit/reveal secrets, NEVER manually edit `algorithms/*/solve.py`.

# Two persistent peers, one reviewed experiment at a time

A is the Principal Strategist and harness architect. B is the adversarial builder and benchmark engineer. B takes separate assignments from the five role briefs. This keeps context across domains and avoids multiplying concurrent sessions. Both commands pin `gpt-6.3-astra` with `xhigh` and refuse other values.

## Round N

1. **A measures.** Update BOARD.md with the latest validated scoreboard, control hashes, failures and uncertainty. Name one transferable hypothesis, owner, acceptance test and opportunity cost in a brief. Update DIALOGUE.md with the handoff.
2. **B challenges.** Read the brief, board, previous reply and the current scoped diff. Reproduce a defect or propose a falsifying test. Report observed evidence, dissent, proposed changes, check counts and the smallest useful next experiment. The controller validates the structured reply and writes it to handoffs/. No raw transcripts enter the bus.
3. **A reviews.** Inspect the actual diff, code and tests. Accept, amend or reject each change with a reason. Implement only justified harness, new note or prompt changes. Run offline tests and lint. Reject shortcuts based on private identifiers, a single timing anomaly or a clipped score. No automatic copying into solver prompts.
4. **The workflow generates.** After the live-wave freeze ends, the operator may separately execute a reviewed recipe from BOARD.md. Only `forlab agent` generates solver revisions. Record PID, log path, split, resource limits, model and seed provenance. Treat all solver outputs as untrusted until checked.
5. **Freeze the dev winner, then evaluate.** Rank on raw objectives. Require public feasibility, OOD coverage, generalization, paired incumbent improvement and audit gates. Review excluded timing events and raw costs across families. Ties across repeated objectives trigger harder synthesis. Hold the release whenever lineage is unresolved.
6. **Round N+1.** Feed back aggregate failure roles and general tactics. Record one accepted change and one unresolved risk. Rehearse new packets, throughput and autonomous failure recovery before spending the next experimental budget.

## Running the bus

Use the repository root. Both entry points default to printing the next command and exact prompt. A prepared agent recipe is always print-only.

```bash
python3 strategist/orchestrate_specialist.py harness
python3 strategist/duo_loop.py harness
python3 strategist/orchestrate_specialist.py nagy2015 --prepare-agent
```

On the launch host with the reserved wave finished, use `--launch` for a real peer turn. `orchestrate_specialist.py` takes B's turn only. `duo_loop.py` follows the most recent dialogue heading and alternates B and A. It advances one turn by default, or one to four with `--turns`. Never resume A while A is already working. The controller holds an exclusive file lock during a turn, checks the branch and probes exactly PID 2284870. If the PID is invisible, the presence of its work directory still blocks dispatch. The explicit `--override-wave-guard` switch applies only to peer turns. Never use it to compete with an active wave. Check the launch host directly if process visibility is uncertain.

A's installed CLI UUID is in `session_a_id.txt`. After a successful, completed and schema-validated CLI turn, B's distinct UUID comes from the JSONL thread event and is saved in `session_b_id.txt`. Later turns use `codex exec resume` with that UUID, the same model, reasoning effort and sandbox configuration. Session storage must be writable on the host. Round 2's live B review used the native peer handle in `session_b_native.txt`. It belongs to its own runtime and cannot be passed as a CLI UUID. Preserve the dialogue and read the previous reply when moving between runtimes. Recover an interrupted turn by reviewing any unlinked file before retrying. Never invent an ID.

## Boundaries

Only reviewed peer briefs and dialogue are shared. Raw run logs, secrets, held-out paths and solution files stay outside the bus. The script supplies prompts via stdin, uses no shell for peer dispatch, and forwards no FrontierOR credentials. The content filter catches common private patterns, with human review still required. Workspace-write does not enforce file-level read isolation. No upload, network tools, solver source edits, provenance edits, concurrent evolutions or automated releases.
