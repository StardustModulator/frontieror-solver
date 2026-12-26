"""Quick self-test the agent may run: `python3 quicktest.py [instance.json] [time_limit]`.

Run it with the interpreter named in the task prompt (or `"$FORLAB_PYTHON"`) if `python3` lacks the solver
packages. candidate/solve.py and the checker then run under that same interpreter (sys.executable).

Runs candidate/solve.py on a public instance the way the sandbox calls it, then the problem's checker, and prints
status, runtime and the checker verdict. (The workflow's full evaluation runs after the agent finishes.)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

here = Path(__file__).resolve().parent
inst = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((here / "instances").glob("*.json"))[0]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20
slug = (here / "SLUG").read_text().strip()
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "solution.json"
    env = {**os.environ, "SANDBOX_PROBLEM": slug, "SANDBOX_TIMEOUT_S": str(limit), "OMP_NUM_THREADS": "2"}
    t = time.time()
    try:
        p = subprocess.run([sys.executable, "solve.py", "--problem", slug, "--instance", str(inst.resolve()),
                            "--output", str(out), "--time-limit", str(limit)], cwd=here / "candidate",
                           capture_output=True, text=True, timeout=limit, env=env)
        status = "ok" if p.returncode == 0 else f"exit {p.returncode}"
        tail = (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        status, tail = "TIMEOUT (scores 0)", ""
    wall = time.time() - t
    print(f"run: {status} in {wall:.1f}s (limit {limit}s)")
    if tail.strip():
        print("output tail:\n" + tail)
    if out.exists():
        res = Path(tmp) / "result.json"
        subprocess.run([sys.executable, "feasibility_check.py", "--instance_path", str(inst.resolve()),
                        "--solution_path", str(out), "--result_path", str(res)], cwd=here / "problem",
                       capture_output=True, text=True, timeout=300)
        r = json.loads(res.read_text()) if res.exists() else {"feasible": False, "violations": ["checker failed"]}
        print("objective_value:", json.loads(out.read_text()).get("objective_value"))
        print("feasible:", r.get("feasible"), "violations:", r.get("violations", [])[:10])
    else:
        print("no solution file written")
