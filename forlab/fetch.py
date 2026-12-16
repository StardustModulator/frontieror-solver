"""Optional: download more FrontierOR benchmark tasks from the public Hugging Face dataset (CC BY 4.0).

Only the files an algorithm/agent needs are fetched (description, formulation, schemas, checker and its helper
modules, instances, reference solutions); never the whole 45 GB dataset. Uses plain HTTPS (no token needed for the
public dataset). Example: `forlab fetch adulyasak2015 wangk2020`.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from forlab import paths

REPO = "frontieror/FrontierOR"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main"
WANTED_DIRS = ("instance", "gurobi_solution")
WANTED_FILES = ("problem_description.txt", "mathematical_formulation.md", "instance_schema.json",
                "solution_schema.json", "feasibility_check.py", "solution_logger.py")
MAX_FILE_BYTES = 200 * 1024 * 1024


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "forlab-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _list(path: str) -> list[dict]:
    return _get_json(f"{API}/{path}?recursive=false")


def fetch_task(slug: str, dest: Path | None = None, include_large: bool = True, dry_run: bool = False) -> list[str]:
    dest = (dest or paths.FETCHED) / slug
    got = []
    entries = _list(f"tasks/{slug}")
    for e in entries:
        name = e["path"].split("/")[-1]
        if e["type"] == "directory":
            if name in WANTED_DIRS or name.endswith("_models") or name == "solverless_models":
                for sub in _list(e["path"]):
                    sname = sub["path"].split("/")[-1]
                    if sub["type"] != "file" or (not include_large and "large" in sname):
                        continue
                    got.append(_download(sub, dest / name / sname, dry_run))
        elif e["type"] == "file" and (name in WANTED_FILES or name.endswith(".py")) and name != "gurobi_code.py":
            got.append(_download(e, dest / name, dry_run))
    return got


def _download(entry: dict, target: Path, dry_run: bool) -> str:
    size = entry.get("size", 0) or 0
    if size > MAX_FILE_BYTES:
        return f"SKIPPED (too large: {size} B) {entry['path']}"
    if dry_run:
        return f"would fetch {entry['path']} ({size} B)"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size:
        return f"have {entry['path']}"
    req = urllib.request.Request(f"{RAW}/{entry['path']}", headers={"User-Agent": "forlab-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=300) as r, open(target, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return f"fetched {entry['path']}"
