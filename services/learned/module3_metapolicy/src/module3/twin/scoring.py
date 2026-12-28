"""Priority-weighted load served - the 'survival' number the reward is built on.

    served = sum over feeder groups of  weight(tier) * kW * (1 - shed) * energized
    total  = sum over feeder groups of  weight(tier) * kW

With the default weights {1: 3, 2: 2, 3: 1} a critical (F1) kilowatt counts 3x an F2 kilowatt.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .topology import LOAD_KW, NODES, PRIORITY_TIER

DEFAULT_TIER_WEIGHTS: dict[int, float] = {1: 3.0, 2: 2.0, 3: 1.0}


def shed_fractions(action: dict) -> dict[str, float]:
    """Collapse an action's `load_shed` list into {node_id: shed_fraction in 0..1}."""
    out: dict[str, float] = {}
    for cmd in action.get("load_shed") or []:
        node = str(cmd.get("node_id"))
        frac = max(0.0, min(1.0, float(cmd.get("shed_fraction", 0.0))))
        out[node] = max(out.get(node, 0.0), frac)
    return out


def priority_weighted_served(
    shed: Mapping[str, float],
    energized: Iterable[str],
    weights: Mapping[int, float] = DEFAULT_TIER_WEIGHTS,
    demand_kw: Mapping[str, float] | None = None,
) -> float:
    """Return the served fraction (0..1) for a shed plan and a set of energised buses."""
    live = set(energized)
    load = demand_kw or LOAD_KW
    served = total = 0.0
    for node in NODES:
        w = float(weights[PRIORITY_TIER[node]]) * load[node]
        total += w
        if node in live:
            served += w * (1.0 - float(shed.get(node, 0.0)))
    return served / total if total > 0 else 0.0
