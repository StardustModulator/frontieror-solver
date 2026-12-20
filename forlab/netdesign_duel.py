"""Offline practice: one-pass network design vs slope scaling, with a replayable lower bound. Prints JSON.

Bound: let D be the total supply, u[a] = min(capacity[a], D) and w[a] = S * unit[a] + floor(S * fixed[a] / max(1, u[a])).
For any integer node potentials p and scale S, no feasible flow costs less than
ceil((sum_i p[i] * supply[i] - sum_a u[a] * max(0, p[from[a]] - p[to[a]] - w[a])) / S).
Costs are non-negative, so removing cycles never costs more, and a flow without cycles puts at most D on an arc.
"""

from __future__ import annotations

import argparse
import json
import sys

import networkx as nx

from forlab.generators import SIZES, generic_netdesign

SCALE = 10_000


def limits(inst):
    """Most units each arc can carry in a flow without cycles."""
    demand = sum(s for s in inst["supply"] if s > 0)
    return [min(arc["capacity"], demand) for arc in inst["arcs"]]


def spread(inst, loads, scale=SCALE):
    """Scaled integer cost per unit with each fixed cost shared by loads[a] units, rounded down."""
    return [scale * a["unit_cost"] + scale * a["fixed_cost"] // max(1, x) for a, x in zip(inst["arcs"], loads)]


def lower_bound(inst, potentials, scale=SCALE):
    """Certified bound for any integer potentials (weak duality); integer data makes rounding up safe."""
    if any(min(arc["fixed_cost"], arc["unit_cost"]) < 0 for arc in inst["arcs"]):
        raise ValueError("costs must be non-negative")
    most = limits(inst)
    value = sum(p * s for p, s in zip(potentials, inst["supply"]))
    for arc, u, w in zip(inst["arcs"], most, spread(inst, most, scale)):
        value -= u * max(0, potentials[arc["from"]] - potentials[arc["to"]] - w)
    return -(-value // scale)


def route(inst, slopes):
    """Min-cost flow per arc index; edges are keyed by that index, so parallel arcs keep their own capacity."""
    g = nx.MultiDiGraph()
    g.add_nodes_from((i, {"demand": -s}) for i, s in enumerate(inst["supply"]))
    for a, (arc, u, w) in enumerate(zip(inst["arcs"], limits(inst), slopes)):
        g.add_edge(arc["from"], arc["to"], key=a, capacity=u, weight=w)
    flow = nx.min_cost_flow(g)
    return [flow[arc["from"]][arc["to"]][a] for a, arc in enumerate(inst["arcs"])]


def dual(inst, slopes, loads):
    """Node potentials from shortest residual paths; they prove the linearised flow `loads` is cheapest."""
    residual, dist = [], [0] * inst["num_nodes"]
    for arc, u, w, x in zip(inst["arcs"], limits(inst), slopes, loads):
        residual += [(arc["from"], arc["to"], w)] * (x < u) + [(arc["to"], arc["from"], -w)] * (x > 0)
    for _ in dist:
        before = list(dist)
        for i, j, w in residual:
            dist[j] = min(dist[j], dist[i] + w)
        if dist == before:
            break
    return [-d for d in dist]


def search(inst, start, rounds=50):
    """(best design, bound, its potentials); reprices used arcs at their real load until a flow repeats."""
    best, slopes, potentials, seen = start, spread(inst, limits(inst)), None, set()
    for _ in range(rounds):
        loads = route(inst, slopes)
        if potentials is None:  # only the first slopes understate every cost, so only they give a bound
            potentials = dual(inst, slopes, loads)
        if tuple(loads) in seen:
            break
        seen.add(tuple(loads))
        used = [a for a, x in enumerate(loads) if x]
        cost = sum(inst["arcs"][a]["fixed_cost"] + inst["arcs"][a]["unit_cost"] * loads[a] for a in used)
        if cost < best["objective_value"]:
            best = {"objective_value": cost, "open": used, "flow": loads}
        slopes = [new if x else old for new, old, x in zip(spread(inst, loads), slopes, loads)]
    return best, lower_bound(inst, potentials), potentials


def duel(inst) -> dict:
    """Both designs and the bound; ValueError if a design is invalid, got worse, or beats the bound."""
    try:
        base = generic_netdesign.baseline(inst)
    except nx.NetworkXUnfeasible as e:  # it keeps one arc per node pair, so it can fail on a feasible instance
        raise ValueError(f"{inst['name']}: baseline found no feasible flow") from e
    best, bound, potentials = search(inst, base)
    for label, sol in (("baseline", base), ("candidate", best)):
        ok, _, violations = generic_netdesign.evaluate(inst, sol)
        if not ok:
            raise ValueError(f"{inst['name']}: {label} is invalid: {violations}")
    old, new = base["objective_value"], best["objective_value"]
    if not bound <= new <= old:
        raise ValueError(f"{inst['name']}: candidate {new} is worse than baseline {old} or below the bound {bound}")
    return {
        "baseline": base,
        "candidate": best,
        "status": "proven_optimal" if new == bound else "feasible",
        "saved": old - new,
        "bound": bound,
        "gap": new - bound,
        "scale": SCALE,
        "potentials": potentials,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="forlab netdesign-duel", description=__doc__.splitlines()[0])
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 0")
    a = p.parse_args(argv)
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    try:
        rows = [{"seed": s, **duel(generic_netdesign.generate(s, a.size))} for s in range(a.seeds)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    summary = {f"{side}_cost": sum(r[side]["objective_value"] for r in rows) for side in ("baseline", "candidate")}
    summary |= {key: sum(r[key] for r in rows) for key in ("bound", "gap")}
    summary["proven_optimal"] = sum(r["status"] != "feasible" for r in rows)
    note = "generated practice instances, not a competition score"
    print(json.dumps({"note": note, "size": a.size, "summary": summary, "results": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
