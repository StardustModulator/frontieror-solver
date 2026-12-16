# Starter-kit plugin (Claude Code backend)

`agent/` here is a drop-in replacement for the official starter's `agent/` package (see `docs/starter-kit/`).
It keeps the starter's entry point, `find_algorithm(problem, tools, settings)`, but asks the Claude Code CLI to write
`solve.py` instead of calling OpenRouter. Copy the folder over the starter's `agent/`, set `model`, `effort` and
`max_attempts` in `[agent]` of `frontieror.toml`, and run `uv run frontieror find-algorithms`. Our own, richer loop
(held-out instances, scores vs references, provenance) is `forlab agent` (see the main README).
