# Pack selection: reject ambiguous requests

## What can go wrong

A dictionary holds one value per key. If a bundler stores folders by name, a
repeated name overwrites its earlier entry instead of adding another. Six
requested names can then become five packed folders with no error. The guard
checks the original list, before that collapse can hide the repeat.

Omitted and empty are also different requests:

- Option omitted: `a.slugs` is `None`, meaning "pack every folder".
- `--slugs` with no values: `a.slugs` is `[]`, an explicit selection of nothing.

Both are falsy, so `if not a.slugs` alone would confuse them. The guard tests
`is not None` first, leaving the omitted case unchanged.

## Input, process, output

- Input: `--slugs cordeau2006 fischetti1998 barnhart2000 hoffman1993 bodur2017 cordeau2006`
- Process: the guard records each name and finds `cordeau2006` already seen.
- Output: exit 2, empty stdout, stderr naming duplicate `cordeau2006`, no archive.

## Prediction exercise

Assume the bundler uses a dictionary keyed by name and has no guard. All six
folders exist. Predict the result of:

    --slugs cordeau2006 fischetti1998 barnhart2000 hoffman1993 bodur2017 bodur2017

How many folders are packed, which one is missing, and does verification notice?

**Answer:** Five are packed and `nagy2015` is missing. With the guard, the command exits 2
and names `bodur2017`.

**Verification (stock):** Exit 0. `forlab/pack.py:112–114` checks membership for each requested name, including `bodur2017` twice, never `nagy2015`.

## Judging impact

A mistyped repeat can leave a solution out of a submission. A judge cannot
assess the absent `nagy2015`, even though the pack report looks healthy. Failing
early lets the author correct the list before submitting.

## Limitation

The guard proves only that an explicit selection is nonempty and has no exact
repeats. It does not know the real roster, so five unique names still pass when
six were required. Compare against an authoritative roster separately.
The missing-folder test for `ghost99` relies on the bundler's existing check,
not on this guard.

The tests assume each archive member is named `NAME/solve.py` and that `entries`
counts those members.

## Reproduce

Set `TMPDIR` to an existing writable directory, then run from the directory
containing `forlab` and `tests`:

    /usr/bin/python3 -B -S -m unittest discover -s tests -p test_pack_selection.py -v

Each test leaves its fixture directory under `TMPDIR` for inspection.

## Verification record · 2026-12-19 IST

- Local R110 only. FrontierOR practice inputs, Python 3.12.3, stock `50539ef1749bfef4c4e6ae08251acf986ca9386e`. Inert comment bytes, no algorithm execution or contest archive. Single `--slugs` occurrence only. No claim about other subcommands, full suite, remote CI, entry, results or delivery. Stock tests requiring link creation, removal or solver execution were not run. `forlab/pack.py` unchanged: SHA-256 `597ff2e6f9c7f6a5311657343994b494f5c3153898d387b91a7f74c276af8f05`.
- Claude Code `claude-opus-5-5`, medium: `tests/test_pack_selection.py`, guard in `forlab/cli.py`, lesson above (synthetic placeholders mapped locally). Sylvie: review, stock verification note and measurements. Only these two Python changes are candidates for separate private review. Unmodified package support files here are for offline reproduction only.
- Working directories: stock `~/sylvie/repos/frontieror-solver` with `-s "$HOME/sylvie/lab/evidence/R110/tests"` instead of `-s tests`; candidate `~/sylvie/lab/evidence/R110`. `TMPDIR` respectively `~/sylvie/lab/evidence/R110/red` and `~/sylvie/lab/evidence/R110/green` (absolute paths). Scope per run: `cpu.max=26000 40000`, `memory.max=3221225472`, `TasksMax=64`. Each invocation creates fresh directories.
- `red.log` stock: 4 pass, 3 fail, 0 skipped, 0.405 s. Both duplicates exited 0 with five members; empty exited 0 with six.
- `green.log` candidate: 7 pass, 0 fail, 0 skipped, 0.382 s. Adjacent, separated, empty and missing all exited 2 with empty output directories. Omitted, six unique reversed, single exited 0: 6, 6, 1 exact members and bytes respectively; JSON `verify=ok`. Ruff 0.15.19 check passed both candidates and format check passed the new test and inserted lines only; stock CLI file not uniformly formatted.
- Independent CLI check from candidate: `/usr/bin/python3 -B -S -m forlab.cli pack green/pack-case-4lqf2eg7/input -o independent/five.zip --slugs cordeau2006 fischetti1998 barnhart2000 hoffman1993 bodur2017` → 0, 753 bytes, 5 entries, 141 unpacked bytes, `verify=ok`. With fresh `-o independent/duplicate.zip` and `fischetti1998` appended → 2, duplicate named, no ZIP or `.tmp`. Use fresh output names for any replay.
