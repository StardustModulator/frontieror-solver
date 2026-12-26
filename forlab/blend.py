"""Build the mixed candidate ZIP that forlab.portfolio recommends. Offline; prints JSON. Linux only.

    python -m forlab.blend results/baselines.json results/agent.json \\
        --first-root baselines --second-root algorithms --allow-stage1-manual -o stage1-review.zip

Each root must match its report's meta.algo_root (both relative to the repository). Each selected solver must
match its local workflow provenance. Only for Stage 1, --allow-stage1-manual exempts selected baselines/ folders
from that check. Review their origin before submission. The ZIP is audited in memory before creating a new file.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
import sys
import zipfile
from pathlib import Path

from forlab import paths
from forlab.audit import audit_zip
from forlab.pack import SLUG_RE, collect
from forlab.portfolio import SIDES, select

EVIDENCE = (
    "Bench reports do not record solver hashes, so there is no evidence that the benchmarked runs used the bytes "
    "packed here. The scores describe the saved runs, not this archive."
)


def _root(side: str, report: dict, root: Path) -> Path:
    """The explicit root, if the report names the same folder. The report's own path is only compared, never opened."""
    claimed, resolved = report["meta"].get("algo_root"), os.path.realpath(paths.ROOT / root)
    if not isinstance(claimed, str) or not claimed or os.path.realpath(paths.ROOT / claimed) != resolved:
        raise ValueError(f"the {side} report was made from algo_root {claimed!r}, not {str(root)!r}")
    return Path(resolved)


def _read(folder: Path) -> dict[str, bytes]:
    members = {}
    for p in collect(folder.parent, [folder.name])[folder.name]:
        if not stat.S_ISREG(p.lstat().st_mode):
            raise ValueError(f"not a regular file: {p}")
        members[p.relative_to(folder.parent).as_posix()] = p.read_bytes()
    return members


def _zip(members: dict[str, bytes]) -> bytes:
    """Same members, same bytes: sorted names, fixed timestamp and mode."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            z.writestr(info, data, zipfile.ZIP_DEFLATED, 9)
    return buffer.getvalue()


def _audit(data: bytes, roots: dict[str, Path], manual: frozenset[str]) -> dict:
    with os.fdopen(os.memfd_create("blend"), "wb") as f:  # audit_zip takes a path; this one never reaches the disk
        f.write(data)
        f.flush()
        audit = audit_zip(Path(f"/proc/self/fd/{f.fileno()}"), list(roots), provenance_root=roots, stage1_manual=manual)
    if not audit["passed"]:
        problems = []
        for problem in audit["problems"]:
            location = problem["file"] or "ZIP"
            if problem["line"] is not None:
                location += f":{problem['line']}"
            problems.append(f"{location}: {problem['error']}")
        raise ValueError("the archive does not pass the audit: " + "; ".join(problems))
    return audit


def blend(
    first: dict,
    second: dict,
    first_root: Path,
    second_root: Path,
    factor: float,
    output: Path,
    *,
    allow_stage1_manual: bool = False,
) -> dict:
    selection = select(first, second, factor)  # validates both reports
    for slug in selection["problems"]:
        if not SLUG_RE.fullmatch(slug):
            raise ValueError(f"unsafe problem slug {slug!r}")
    roots = {s: _root(s, rep, r) for s, rep, r in zip(SIDES, (first, second), (first_root, second_root))}
    chosen = {slug: roots[problem["choice"]] for slug, problem in selection["problems"].items()}
    baselines = paths.ROOT.resolve() / "baselines"
    manual = frozenset(
        slug for slug, root in chosen.items() if root.name == "baselines" or root.is_relative_to(baselines)
    )
    if manual:
        if not allow_stage1_manual:
            raise ValueError("baselines/ selected for an autonomous archive. For Stage 1 use --allow-stage1-manual")
        selection["warnings"].append(
            "Stage 1 only. No workflow provenance checked for baselines/ selections: " + ", ".join(sorted(manual))
        )
    members = {}
    for slug, root in chosen.items():
        members |= _read(root / slug)
    data = _zip(members)
    audit = _audit(data, chosen, manual)
    with open(output, "xb") as f:
        f.write(data)
    return {
        "output": str(output),
        **{k: audit[k] for k in ("sha256", "bytes", "python_files", "provenance")},
        "members": {name: hashlib.sha256(members[name]).hexdigest() for name in sorted(members)},
        "evidence": EVIDENCE,
        "roots": {"first": str(first_root), "second": str(second_root)},
        **selection,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m forlab.blend",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    for side in SIDES:
        p.add_argument(side, type=Path, help="JSON report written by `forlab bench`")
        p.add_argument(
            f"--{side}-root", type=Path, required=True, help=f"algorithm root the {side} report was made from"
        )
    p.add_argument("--factor", type=float, default=1.1, help="runtime multiplier, >= 1 (default 1.1)")
    p.add_argument(
        "--allow-stage1-manual",
        action="store_true",
        help="allow selected baselines/ folders without workflow provenance for Stage 1 only",
    )
    p.add_argument("-o", "--output", type=Path, required=True, help="ZIP to create; must not exist")
    a = p.parse_args(argv)
    try:
        reports = [json.loads(path.read_text()) for path in (a.first, a.second)]
        result = blend(
            *reports, a.first_root, a.second_root, a.factor, a.output, allow_stage1_manual=a.allow_stage1_manual
        )
    except (OSError, ValueError) as e:
        print(f"blend failed: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"reports": {"first": str(a.first), "second": str(a.second)}, **result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
