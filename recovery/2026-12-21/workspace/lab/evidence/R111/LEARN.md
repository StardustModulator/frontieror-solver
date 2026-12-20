# Roster check

A valid ZIP can still be incomplete. `--roster` compares the selected folders with an independent list before
anything is written.

## Input -> process -> output

- **Input:** folders `cordeau2006 fischetti1998 barnhart2000 hoffman1993 bodur2017`; the roster also lists `nagy2015`.
- **Process:** validate the roster, then compare the two sets of names. Order and metadata do not matter.
- **Output:** exit 2, no ZIP, and an error containing `roster mismatch: missing=['nagy2015'], unexpected=[]`.

## Why it matters

If the judge scores an absent folder as zero, omitting `nagy2015` loses that problem's whole score, even though the
five-folder ZIP verifies as `ok`. Verification checks what was packed, not what should have been packed.

## Limit: currency

The check is offline. It proves the selection matches the roster file, not that the roster is current. An outdated
roster can approve an outdated bundle. Get the list from the official source, not from your own folders.
A match also says nothing about solver quality.

## Predict

The roster lists all six names. You select six folders, but `stale7` replaces `nagy2015`. Would a count check catch it?
Does the roster check?

**Answer:** The count check misses it because both counts are six. The roster check rejects it:
`missing=['nagy2015'], unexpected=['stale7']`.

## Reproduce

Run from the directory containing `forlab/` and `tests/` with a fresh, absolute, writable TMPDIR:

```sh
/usr/bin/python3 -B -S -m unittest discover -s tests -p test_pack_roster.py -v
```

Each case prints one line of JSON evidence. Case folders are kept for inspection.

## Local verification record · 2026-12-19 IST

- Claude Code `claude-opus-5-5` medium: `tests/test_pack_roster.py`, roster additions to `forlab/cli.py`, lesson above. Synthetic placeholders mapped locally; Ruff whitespace wrapping. R110's Claude-authored empty and duplicate selection guard retained in the same CLI. Sylvie: review, independent replay and measurements. Only these two Python files are candidates for separate private review. No runtime dependency on other evidence.
- Stock FrontierOR `50539ef1749bfef4c4e6ae08251acf986ca9386e`, Python 3.12.3. README pack names and saved `docs/refs/docs_main_api.md` List problems array; metadata synthetic, only slug membership validated. Inert comment bytes, no algorithm or contest data. `forlab/pack.py` stock SHA-256 `597ff2e6f9c7f6a5311657343994b494f5c3153898d387b91a7f74c276af8f05`. Candidate CLI SHA-256 `9b58be6a3a25c7e95a369fca65e239048ef9c9331b2cd91145f9c6ed1c9480fb`; test `9b6e793d8a0c4865231c28ab73b704ea29c13a87a3324459059f1897d3065c5b`.
- `red.log`: same command from `~/sylvie/repos/frontieror-solver` replacing `-s tests` with `-s "$HOME/sylvie/lab/evidence/R111/tests"`. TMPDIR under R111/red. Eight methods in 0.638 s: one pass, seven failing methods (12 failures counting subtests), no skips. Stock verified five folders, exit 0, 780 bytes, 166 unpacked; roster flag unrecognized. The tests reject a generic argument error even at exit 2.
- `green.log` then `final.log` after argument-line wrapping: from `~/sylvie/lab/evidence/R111`, fresh TMPDIR under green and final respectively. Final roster suite: 8 passed, 0 failed/skipped, 0.798 s. 13 CLI invocations: 10 rejected with exit 2, empty stdout and empty output directories. Five without roster, six reversed with roster and two discovered with roster: exit 0, exact member names and bytes, verified JSON, 780/922/330 bytes respectively. Additional regression command `/usr/bin/python3 -B -S -m unittest discover -s ../R110/tests -p test_pack_selection.py -v`: 7 passed, 0 failed/skipped, 0.508 s. All batches: headroom sim admitted; systemd user scope CPUQuota=65%, CPUQuotaPeriodSec=40ms, MemoryMax=3G, TasksMax=64; observed cpu.max 26000 40000, memory.max 3221225472, pids.max 64.
- Independent replay from R111: `/usr/bin/python3 -B -S -m forlab.cli pack red/roster-67d2d339de3f4580b7a0c534c68cb6e9/input --roster red/roster-67d2d339de3f4580b7a0c534c68cb6e9/roster.json -o independent/stale.zip --slugs stale7 bodur2017 hoffman1993 barnhart2000 fischetti1998 cordeau2006` returned 2 with both names above, independent directory empty. Use fresh output paths only. No links or .tmp files found.
- Ruff 0.15.19 check passed both candidate files; format passed test and changed CLI ranges only. Full suite, link and size-limit fixtures requiring links or deletion, live roster, score, delivery, CI and submission not verified. Single occurrence of each option tested. No published artifact, adoption or revenue measured.
