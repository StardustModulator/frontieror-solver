# E — FrontierOR offline depot-window regression

From the workspace root, with the installed system Python (3.12.3 here):

```sh
cd ~/sylvie
/usr/bin/python3.12 -ISB lab/evidence/E/test_pair.py
ruff check --no-cache lab/evidence/E
ruff format --no-cache --check lab/evidence/E
```

The test runs `pair.py` in a fresh `run-*` folder under E. Use the test command, not individual log lines, to avoid overwriting evidence. `run-hm0b45gc/commands.log` records exact invocations, CLI output, status codes and the single change. The same folder contains both candidates and both `.check.json` verdicts. Input: FrontierOR public benchmark (CC BY 4.0 per project README), `data/benchmark/tasks/cordeau2006/instance/tiny_instance.json`. The lab designates this case public (`algorithms/cordeau2006/provenance.json`, first evaluation); the live site's test selection is unconfirmed.

## Observed output

Before implementation: `AssertionError: False is not true : Missing paired solver/checker replay` (exit 1). After implementation (exit 0):

```text
test_control_vs_early_departure (__main__.DepotWindow.test_control_vs_early_departure) ... ok
Ran 1 test in 16.545s
OK
control: objective=313.1849434640531, feasible=True
Violated constraints: [11]
  - Constraint (11): Vehicle 0 origin depot: B=88.883841 < earliest=89.883841
early: objective=313.1849434640531, feasible=False
Independent distance: 313.184943464
```

1 passed, 0 failed, 0 skipped. Ruff 0.15.19: `All checks passed!` / `2 files already formatted`. The test checks every pickup and drop-off once, Euclidean distance to eight decimal places, a single changed timestamp and exactly one named window violation. Both checker exits were 0: process success alone is not the verdict.

**Limits:** Unmodified solver and checker, local CLI only; one foreground process at a time, seed 12345, solver budget 20 s. Time-bounded search may return different schedules. Not a full sandbox run, hidden test, official score or submission. Only the isolated regression was run, not the repository suite.

## Source identity

`repos/frontieror-solver` main `50539ef1749bfef4c4e6ae08251acf986ca9386e`. SHA-256:

```text
27aa1467f3e039bb8e5e4998291e37c4a5cfebad4bcd452ddf585d99da42cffe  algorithms/cordeau2006/solve.py
2b177d20faa563eec61abe23a069a8fd5b0b5af72459fca17e1ee5390f338d94  data/benchmark/tasks/cordeau2006/feasibility_check.py
3e9d4ea8891848e9d987e3c402814820d6b603b3d7c586a6a3c37cb60c470b62  data/benchmark/tasks/cordeau2006/instance/tiny_instance.json
```
