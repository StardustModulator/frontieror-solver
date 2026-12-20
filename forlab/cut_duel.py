"""Offline practice: one-flip max-cut vs single and adjacent pair flips from several fixed starts. Prints JSON."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import deque

from forlab.generators import SIZES, generic_maxcut

STARTS = 32  # random starts tried after the baseline


def _descend(adj, side):
    """Flips nodes of `side` in place until no single flip and no pair flip gains. gain[i] is what flipping i adds to
    the cut. Flipping both ends of an edge leaves it as it was, but both gains count it, so it is taken off twice.
    Pairs without an edge just add their gains, so they cannot help once no single flip does."""
    gain = [sum(w if side[i] == side[j] else -w for j, w in near) for i, near in enumerate(adj)]
    queue, queued = deque(range(len(adj))), [True] * len(adj)

    def flip(i):
        side[i] ^= 1
        gain[i] = -gain[i]
        for j, w in adj[i]:
            gain[j] += 2 * w if side[i] == side[j] else -2 * w
            if not queued[j]:
                queued[j] = True
                queue.append(j)

    while queue:  # a node whose gain or edges changed is queued again, so an empty queue means nothing is left
        i = queue.popleft()
        queued[i] = False
        if gain[i] > 0:
            flip(i)  # queues every neighbour, which rechecks the pairs with i
            continue
        for j, w in adj[i]:
            if gain[i] + gain[j] > (2 * w if side[i] == side[j] else -2 * w):
                flip(i)
                flip(j)  # i and j are neighbours, so both are queued again
                break


def improve(inst, start) -> dict:
    """Best local optimum over `start` and STARTS fixed random sides; ties keep the earliest. Expects a simple graph
    with integer weights, as generated."""
    n, edges, rng = inst["n"], inst["edges"], random.Random(0)
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    best = None
    for k in range(STARTS + 1):
        side = [rng.getrandbits(1) for _ in range(n)] if k else list(start["side"])
        _descend(adj, side)
        cut = sum(w for u, v, w in edges if side[u] != side[v])
        if best is None or cut > best["objective_value"]:
            best = {"objective_value": cut, "side": side}
    return best


def duel(inst) -> dict:
    """Both solutions, each validated by `evaluate`; ValueError if one is invalid or the search made things worse."""
    base = generic_maxcut.baseline(inst)
    row = {"baseline": base, "candidate": improve(inst, base)}
    for label, sol in row.items():
        ok, _, violations = generic_maxcut.evaluate(inst, sol)
        if not ok:
            raise ValueError(f"{inst['name']}: {label} is invalid: {violations}")
    if row["candidate"]["objective_value"] < base["objective_value"]:
        raise ValueError(f"{inst['name']}: candidate cut is worse than baseline")
    return row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m forlab.cut_duel", description=__doc__)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        row = duel(generic_maxcut.generate(a.seed, a.size))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    note = "generated practice instance, not a competition score; cuts are not proven optimal"
    print(json.dumps({"note": note, "size": a.size, "seed": a.seed, **row}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
