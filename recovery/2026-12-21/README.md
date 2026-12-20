# frontieror-solver · private recovery · 2026-12-21

Solver drafts, first-party outputs, comparison tables, replay tools, and archive test cases. The corrupt ZIP in frontier-0200 is a deliberate CRC-negative test, not a candidate entry.

**188 stored paths** · 2,678,889 bytes in this folder’s payload · `backup/workspace-2026-12-21`

Preservation only. Do not merge these recovery directories into a product, publish their contents, or run historical commands without review. Test failures and alternative drafts can be intentional. File counts include repeated files in different places.

## Verify the downloaded copy

From this `recovery/2026-12-21` directory on Linux, run `sha256sum --quiet -c SHA256SUMS`. Exit status 0 means that every listed file matches. [PATHS.tsv](PATHS.tsv) records original relative paths, roles, byte sizes, file modes and Git blob IDs. [MANIFEST.json](MANIFEST.json) includes exact base commits, index state and target tree IDs.

## Contents

- [artifacts](workspace/artifacts/) — 73 paths
- [lab](workspace/lab/) — 103 paths
- [repos](workspace/repos/) — 4 paths
- [worktrees](workspace/worktrees/) — 8 paths

Standalone material is under its original path inside [workspace/](workspace/). A directory called `local-only` is its historical source name, not its present backup status. Some files hold old paths or instructions from other machines. A preserved draft or screenshot is not proof of a successful deployment, competition submission or functioning product.
