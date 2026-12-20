"""Offline practice: greedy weighted set cover vs exact small exchanges on it. Prints JSON."""

from __future__ import annotations

import argparse
import json
import sys
from functools import reduce
from itertools import chain, combinations
from operator import or_

from forlab.generators import SIZES, generic_setcover


def _index(inst):
    """(masks, candidates). Bit 0 is the rarest element, so the lowest set bit of any mask is its rarest element;
    candidates[bit] lists the sets that cover it, cheapest first."""
    sets = inst["sets"]
    owners = [[] for _ in range(inst["n_elements"])]
    for s in sorted(range(len(sets)), key=lambda s: (sets[s]["cost"], s)):
        for e in set(sets[s]["elements"]):
            owners[e].append(s)
    masks, candidates = [0] * len(sets), sorted(owners, key=len)
    for bit, group in enumerate(candidates):
        for s in group:
            masks[s] |= 1 << bit
    return masks, candidates


def _repair(holes, limit, cost, masks, candidates):
    """Cheapest one or two sets that cover `holes` for less than `limit`, or None. Exact for positive costs: some
    chosen set must cover the rarest hole, and the other must cover the rarest hole that is left."""
    best = None
    for a in candidates[(holes & -holes).bit_length() - 1]:
        if cost[a] >= limit:
            break
        rest = holes & ~masks[a]
        if not rest:
            return (a,)  # any later option starts with a set that costs at least as much
        for b in candidates[(rest & -rest).bit_length() - 1]:
            if cost[a] + cost[b] >= limit:
                break
            if not rest & ~masks[b]:
                best, limit = (a, b), cost[a] + cost[b]
                break
    return best


def _prune(chosen, cost, masks):
    """Drops redundant sets, most expensive first."""
    full = reduce(or_, (masks[s] for s in chosen), 0)
    for s in sorted(chosen, key=lambda s: (-cost[s], s)):
        rest = [t for t in chosen if t != s]
        if reduce(or_, (masks[t] for t in rest), 0) == full:
            chosen = rest
    return sorted(chosen)


def improve(inst, start) -> dict:
    """Applies the best drop of one or two sets with a cheaper repair by one or two, until no such exchange is left."""
    cost = [s["cost"] for s in inst["sets"]]
    masks, candidates = _index(inst)
    chosen = _prune(start["chosen"], cost, masks)
    while True:
        one = two = three = 0  # elements covered at least this many times
        for s in chosen:
            three |= two & masks[s]
            two |= one & masks[s]
            one |= masks[s]
        gain, move = 0, None
        for drop in chain(combinations(chosen, 1), combinations(chosen, 2)):
            a, b = masks[drop[0]], masks[drop[-1]]
            holes = (a | b) & ~two  # covered only once, or only by these two
            if len(drop) == 2:
                holes |= a & b & ~three
            spent = sum(cost[s] for s in drop)
            if add := _repair(holes, spent - gain, cost, masks, candidates):
                gain, move = spent - sum(cost[s] for s in add), (drop, add)
        if move is None:
            return {"objective_value": sum(cost[s] for s in chosen), "chosen": chosen}
        chosen = _prune([s for s in chosen if s not in move[0]] + list(move[1]), cost, masks)


def duel(inst) -> dict:
    """Both solutions, each validated by `evaluate`; ValueError if one is invalid or the search made things worse."""
    base = generic_setcover.baseline(inst)
    row = {"baseline": base, "improved": improve(inst, base)}
    for label, sol in row.items():
        ok, _, violations = generic_setcover.evaluate(inst, sol)
        if not ok:
            raise ValueError(f"{inst['name']}: {label} is invalid: {violations}")
    if row["improved"]["objective_value"] > base["objective_value"]:
        raise ValueError(f"{inst['name']}: improved cover is worse than baseline")
    return row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.cover_duel", description=__doc__)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 0")
    a = p.parse_args(argv)
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    try:
        rows = [{"seed": s, **duel(generic_setcover.generate(s, a.size))} for s in range(a.seeds)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    note = "generated practice instances, not a competition score; covers are not proven optimal"
    print(json.dumps({"note": note, "size": a.size, "rows": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
