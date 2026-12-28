# Round 2 report · December 27, 2026

**The first A → B → A review is complete. All 800 tests passed. Ruff reported zero violations. No evolution or submission was launched.**

The objective remains victory on unseen problems and an autonomous Final. Testing is a proving ground. The last supplied score is 1.034820, with 0.006861 remaining to 1.041681. No new leaderboard result was requested or measured.

## Coordination and the first live handoff

- [BOARD.md](BOARD.md) records all eight scores, stretch targets, the joint routing gap, postmortems, wave status and queue. [RECURSIVE_LOOP.md](RECURSIVE_LOOP.md) documents ownership and the review cycle. Both, each brief and every controller prompt begin with the exact [North Star](NORTH_STAR.md).
- [orchestrate_specialist.py](orchestrate_specialist.py) pins gpt-6.3-astra and xhigh. It prints a command and prompt by default, uses stdin for prompts, filters the environment, and launches a specialist only with `--launch`. The separate `--prepare-agent` operation only prints a guarded recipe. No upload operation exists. Branch, exact PID, work directory, peer identity and dialogue lock checks protect dispatch.
- [duo_loop.py](duo_loop.py) alternates two peers for one to four explicit turns. [DIALOGUE.md](DIALOGUE.md) points to reviewed findings and records what A adopted. The [handoff contract](handoffs/README.md) requires findings, evidence, critique, upgrades, checks and next action. The review sees the scoped working diff locally, keeping raw transcripts off the bus.
- A is the existing Strategist session in `session_a_id.txt`. B ran a live lightweight review as `gpt-6.3-astra` at `xhigh`. Its actual native handle is in `session_b_native.txt`. [B's reply](handoffs/turn-0002-B.json) caught a synthetic speed improvement after an incumbent crash, a contaminated seed exposed by file copy and premature session persistence. A implemented these corrections.
- **Persistence limitation.** The installed Codex session store is read-only in this sandbox. Native peer review worked. We have no verified CLI UUID for B. The controller creates `session_b_id.txt` only after a completed, validated CLI turn on a writable launch host and resumes that UUID thereafter. CLI start and resume were exercised with mock events. The first host turn should read the existing handoff to retain continuity.

## Harness changes and regression coverage

| Change | Implementation | Tests |
|---|---|---|
| Reference identity | `forlab/agent/reference.py:27–86,143–218` and `loop.py:965–1000` bind cache and override rows to SHA-256 of input bytes followed by checker bytes. Sibling checker modules have a separate manifest. Reject unbound or stale rows before reference selection, count stale overrides, and recheck before evaluation. Published references keep priority. | `tests/test_v4_harness.py:169–274,536–558,626–633` covers same-name content changes, checker changes, helper changes, legacy entries, override precedence and package invalidation. |
| Raw development ranking | `loop.py:584–684,799–835`, `evolution.py:58–61` compare matched development objectives to each row's feasible best. For columns spanning zero, use a common signed scale. Rebase archived parents and past champions. Preserve official scores and the one-sided generalization gate. | `tests/test_v4_harness.py:562–582,635–644,701–704` covers clipped min and max, signed values, elite selection, early stopping and unmatched suites. |
| Paired promotion | `loop.py:304–456,556–574` fingerprints the incumbent package and checker helpers. Failed pairs cannot populate or satisfy the cache. Exclude incumbent timeouts from score and speed decisions, require a comparable row and disallow the watchdog exception on such a suite. Restrict speed comparisons to jointly feasible observations. | `tests/test_v4_harness.py:585–633` exercises all-timeout, tie, real gain, loss, fresh reevaluation, false speed savings and helper edits. Existing threshold and watchdog tests remain active. |
| Quicktest and native supervision | `quicktest.py:15–62`, `loop.py:63,133,687–695,869–871`, `prompts.py:13–38,54–57,91–117` enforce a 15-second maximum shared by solver and checker, lowered for shorter budgets. [Supervision guidance](../forlab/agent/notes/supervision.md) calls for a parent-owned atomic fallback, killable spawned workers, bounded shutdown and exit 0. The daemon remains a last resort. | `tests/test_v4_harness.py:646–666,679–699` checks both prompt stages, worker guidance, solver arguments, environment and remaining checker time. |
| Lineage | `backends.py:307` and `loop.py:577–581,779–807,1065–1095` retain the configured wrapper and record the actual provider, model and effort. Seed and parent hashes, prompt hashes, sessions, identical inputs and the selected snapshot replace an unsupported claim of no human edits. | `tests/test_v4_harness.py:646–676` checks actual model, linear lineage, selected digest and unchanged seed. Existing failover and archive tests cover compatibility. |
| Leakage and synthesis | `loop.py:190–222,707–730,940`, `synthesis.py:93–97,1408–1489` withhold contaminated seeds before solver dispatch, omit identifiers from rejection messages and reserve ordinary generated contents during OOD synthesis. | `tests/test_v4_harness.py:112–127,706–717` verifies oversized clean seeds, cold start after contamination and synthetic duplicate rejection. |
| Peer dispatch | `strategist/orchestrate_specialist.py:27–219` and `strategist/duo_loop.py` check exact flags, resume identity, completion and validated replies. | `tests/test_strategist.py` covers North Star consistency, commands, locks, launch refusal, invisible PID with live directory, alternation and failed events. |

**How to interpret Gate 4.** The full official score delta and time reduction remain descriptive. Use `decision_delta` and `decision_time_share_reduction` for the gate. On a score tie the decision can use the mean direction-adjusted objective difference divided by the larger absolute value in each feasible pair. An equal zero pair contributes zero. Check `jointly_feasible_count`, `excluded_incumbent_timeouts`, `timeout_score_contribution` and `timeout_lift_share`. A positive lift share can exceed one if losses elsewhere offset the timeout. A genuine incumbent reliability problem still deserves an independent replay.

**Reference migration.** When generating a new override, write `content_sha256` from `reference.content_sha256(instance, checker)` and `checker_helpers_sha256` from `reference.checker_helpers_sha256(checker)` at measurement time. The latter is null without sibling modules. Never stamp old objectives with fresh digests. Existing files under references/ were left untouched. Two legacy test fixtures now construct bound overrides. The old leaking-seed case now verifies that neither seed copy reaches the backend.

## Verification

| Check | Result |
|---|---|
| `uv run pytest` | 800 collected, **800 passed, 0 failed, 0 skipped** in 110.14 seconds under the repository's default test settings |
| `uv run ruff check` | **89 files, 0 violations** |
| `git diff --check -- forlab tests` | Clean |
| Controller dry runs and `bash -n` | Specialist and duo previews worked. The Nagy recipe parsed without execution. |
| Protected-file SHA-256 comparison | **19/19 identical** across eight solvers, eight provenance files, stochastic.md and two reference files |

Verification used offline uv with the installed environment, a writable temporary uv cache, no dependency sync and single-thread native math settings. B's earlier independent pass reported 778 passes and one source-inspection failure while the harness was changing. That test passed in isolation and in the stationary full run. A new behavior test also verifies that unreferenced runs never call the stall detector.

`git status --short` still shows the original Wang solver and provenance and stochastic note modifications plus untracked references/. The other tracked edits are seven engine modules and `tests/test_v4_harness.py`. New files include the two notes, `tests/test_strategist.py` and the coordination files under strategist/. `git diff --stat` counted 11 tracked files, 1,967 insertions and 465 deletions including the original changes. Excluding those three protected tracked files leaves 8 tracked files, 499 insertions and 112 deletions. Untracked files are outside those totals. Branch remains `feat/forlab-v4-harness`. No commit, push, merge or branch switch.

## Wave 5b and next action

PID 2284870 was invisible in this sandbox. While I worked, its read-only history advanced from seven to **eight** completed iterations. All eight were 7/7 feasible at 1.2684318795830942, with **one distinct raw objective vector**. Prompt 9 appeared. No new run or promotion report was visible. Treat the wave as active. No process was signalled and no live file was changed. Review its paired measurements under the new interpretation after completion. The running process predates these changes.

**Queue Nagy first.** StockSim has the largest potential upside, but its outstanding result and indistinguishable dev vectors make another immediate generation expensive and hard to interpret. Nagy tests a reusable two-core architecture combining independent annealing with route pricing and exact recombination. The workflow receives [route portfolio guidance](../forlab/agent/notes/route_portfolio.md). Check capacity at every service prefix, cost replay, bound validity, resource usage and repeatable improvement across two families.

Only after the launch host confirms exit and the work directory has cleared, use this same print-only recipe from BOARD.md. Record the printed `$!` launcher PID and unique log path on the board. Both are pending.

```bash
(
  cd /workspace/forlab-v4 || exit 1
  [ "$(git branch --show-current)" = feat/forlab-v4-harness ] || exit 1
  [ -d /proc/self ] && [ ! -d /proc/2284870 ] || exit 1
  [ ! -d /tmp/forlab-work-stocksim2026-x900qers ] || exit 1
  umask 077
  log=$(mktemp /tmp/forlab-nagy2015-wave6.XXXXXX.log) || exit 1
  nohup uv run forlab agent nagy2015 --tasks-dir /workspace/frontieror-testing-round --backend codex --codex-model gpt-6.3-astra --codex-effort xhigh --iterations 2 --population-size 2 --paradigms matheuristic metaheuristic --held-out 5 --jobs 1 --agent-timeout 3600 --split-seed 20261227 >"$log" 2>&1 </dev/null &
  pid=$!
  printf 'PID=%s log=%s\n' "$pid" "$log"
)
```

## Next peer cycle and remaining work

The [harness](handoffs/harness.md), [Nagy](handoffs/nagy2015.md), [StockSim](handoffs/stocksim2026.md), [Wang](handoffs/wang2019_lmts.md) and [schedule](handoffs/schedule.md) briefs assign five specialties to B. A recorded decisions in turn 3. The next review should test the ten-problem schedule and autonomous adapter recovery. Run `python3 strategist/duo_loop.py schedule` to preview. A live peer turn requires the explicit launch flag and a free host. Only reviewed general findings move into workflow notes.

No solver, provenance or protected note edits, evolution runs, heavy benchmarks, API access, uploads or packaging occurred. No score gain is claimed. Worker isolation is guidance for generated solvers. Live termination behavior still needs bounded fault injection. Also outstanding are stronger same-content references, harder dev families, nested checker dependencies, verified seed ancestry, OS-enforced private read isolation and a ten-problem autonomous rehearsal. No CLI persistence claim should be made until a real host resume succeeds.
