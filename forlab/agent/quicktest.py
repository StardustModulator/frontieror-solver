"""Run one local solver and checker within a shared wall-clock budget.

Use the task's Python interpreter with quicktest.py [instance.json] [seconds].
This file is also copied to standalone agent workspaces.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MAX_QUICK_SECONDS = 15


def quick_limit(request: int = MAX_QUICK_SECONDS) -> int:
    return max(1, min(request, MAX_QUICK_SECONDS))


def main() -> int:
    here = Path(__file__).resolve().parent
    inst = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((here / "instances").glob("*.json"))[0]
    limit = quick_limit(int(sys.argv[2])) if len(sys.argv) > 2 else MAX_QUICK_SECONDS
    cap = here / "QUICK_LIMIT"
    if cap.is_file():
        limit = min(limit, quick_limit(int(cap.read_text())))
    slug = (here / "SLUG").read_text().strip()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "solution.json"
        env = {**os.environ, "SANDBOX_PROBLEM": slug, "SANDBOX_TIMEOUT_S": str(limit), "OMP_NUM_THREADS": "2"}
        start = time.monotonic()
        try:
            p = subprocess.run([sys.executable, "solve.py", "--problem", slug, "--instance", str(inst.resolve()),
                                "--output", str(out), "--time-limit", str(limit)], cwd=here / "candidate",
                               capture_output=True, text=True, timeout=limit, env=env)
            print(f"run: exit {p.returncode} in {time.monotonic() - start:.1f}s (limit {limit}s)")
            if tail := (p.stdout + p.stderr)[-1500:].strip():
                print("output tail:\n" + tail)
            if p.returncode or not out.exists():
                print("solver failed or no solution file written")
                return 1
            res = Path(tmp) / "result.json"
            remaining = start + limit - time.monotonic()
            if remaining <= 0:
                print("no checker time remaining")
                return 1
            check = subprocess.run([sys.executable, "feasibility_check.py", "--instance_path", str(inst.resolve()),
                                    "--solution_path", str(out), "--result_path", str(res)], cwd=here / "problem",
                                   capture_output=True, text=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT during quicktest (limit {limit}s)")
            return 1
        r = json.loads(res.read_text()) if res.exists() else {"feasible": False, "violations": ["checker failed"]}
        print("objective_value:", json.loads(out.read_text()).get("objective_value"))
        print("feasible:", r.get("feasible"), "violations:", r.get("violations", [])[:10])
        return int(bool(check.returncode) or not r.get("feasible"))


if __name__ == "__main__":
    sys.exit(main())
