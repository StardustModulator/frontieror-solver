"""Run the unmodified single-process solver, then check a one-field mutation."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] / "repos/frontieror-solver"
TASK = REPO / "data/benchmark/tasks/cordeau2006"
INSTANCE = TASK / "instance/tiny_instance.json"


def replay():
    out = Path(mkdtemp(prefix="run-", dir=HERE))
    env = {"HOME": str(out), "TMPDIR": str(out), "OMP_NUM_THREADS": "1"}
    with (out / "commands.log").open("x") as log:
        print(f"Python {sys.version.split()[0]}\ncd {out}", file=log)

        def invoke(script, *args):
            cmd = [sys.executable, "-ISB", str(script), *map(str, args)]
            prefix = ["env", "-i", *(f"{k}={v}" for k, v in env.items())]
            print(shlex.join(prefix + cmd), file=log, flush=True)
            result = subprocess.run(
                cmd,
                cwd=out,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=22 if script.name == "solve.py" else 4,
            )
            print(f"exit={result.returncode}", file=log)
            result.check_returncode()

        invoke(
            REPO / "algorithms/cordeau2006/solve.py",
            "--problem",
            "cordeau2006",
            "--instance",
            INSTANCE,
            "--output",
            "control.json",
            "--time-limit",
            "20",
            "--workers",
            "1",
            "--seed",
            "12345",
        )
        instance = json.loads(INSTANCE.read_text())
        depot = next(n for n in instance["nodes"] if n["node_id"] == 0)
        candidate = json.loads((out / "control.json").read_text())
        times = candidate["service_times"]
        before = times["depot_start_0"]
        early = depot["earliest_time"] - 1
        times["depot_start_0"] = early
        with (out / "early.json").open("x") as f:
            json.dump(candidate, f, allow_nan=False)
        print(f"early.json only: depot_start_0 {before} -> {early}", file=log)
        for label in ("control", "early"):
            solution = f"{label}.json"
            verdict = f"{label}.check.json"
            invoke(
                TASK / "feasibility_check.py",
                "--instance_path",
                INSTANCE,
                "--solution_path",
                solution,
                "--result_path",
                verdict,
            )
            objective = json.loads((out / solution).read_text())["objective_value"]
            feasible = json.loads((out / verdict).read_text())["feasible"]
            print(f"{label}: objective={objective}, feasible={feasible}", file=log)
    return out.name


if __name__ == "__main__":
    print(replay())
