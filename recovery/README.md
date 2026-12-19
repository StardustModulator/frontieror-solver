# recovery/ (recovery-only archive)

This directory holds inert recovery copies of first-party work. It is not part of the build, not imported, and not tested by CI.

## File types
- `*.py.txt`: inert Python source or test file, stored as text so it is never collected, imported, or executed. To restore one, copy it to its original name without the `.txt` suffix.
- `*.patch.txt`: one independent unified diff against the pinned main-branch version of the single file named in its header. Each patch stands alone. Patches are not cumulative and do not need to be applied in order. Apply only after checking that the target file still matches the pinned base.

## Manifest
Each manifest line lists the following, in this order:
1. the archive path
2. the SHA256 of the archived bytes as stored here
3. the SHA256 of the restored file, which is the original source or the target file after the patch is applied

Check both hashes before relying on any entry.

## Dependencies and fixtures
- Several revisions load earlier revisions through relative paths, such as `../R25`, `../R36`, or `../R21`. Some of those earlier dependencies are not in this archive and may only exist on the branch `backup/2026-12-18-lab`.
- Test fixtures, sample models, configs, and demo assets are not included. Tests that reference them will not run without a locally supplied copy.

## Status
- Nothing here is claimed to pass QA. Entries may contain known failures, red or baseline-mode tests, or incomplete work.
- Treat everything as reference material for manual recovery only.

## Rules
- Never merge the backup branch into main.
- Never run or deploy code from the backup branch or from this directory as-is.
- Restore individual files deliberately, review them, and test them in a normal working branch.

Pinned main: `50539ef1749bfef4c4e6ae08251acf986ca9386e`. Manifest paths are relative to the repository root.
