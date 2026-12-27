"""System 1 - the cheap reactive rule. It sees this hour only.

For each island whose bus vulnerability is above M1's event threshold `tau`, shed part of the
non-critical feeder group F2, in proportion to the excess. Never F1. Shed less when M2 reports lost
sensing (missing data -> a conservative fallback, not deliberation). It does not look at the
forecast, at spare generation or at what is broken - that is the contrast with System 2.
"""

from __future__ import annotations

from module3.situation import Situation
from module3.twin import topology as topo

GAIN = 2.0  # shed fraction per unit of vulnerability above tau
MAX_SHED = 0.5
SENSING_SCALE = 0.5


def reactive_plan(s: Situation) -> dict:
    """Input: this hour's `Situation`. Output: a ProposedControlAction-shaped dict."""
    scale = SENSING_SCALE if s.reason_sensing else 1.0
    load_shed = []
    for isl, state in s.islands.items():
        frac = min(MAX_SHED, GAIN * (state.vulnerability - s.tau)) * scale
        if frac <= 0.0:
            continue
        for node in topo.FEEDERS[isl]:
            if topo.PRIORITY_TIER[node] != 1:
                load_shed.append(
                    {"node_id": node, "shed_fraction": round(float(frac), 4),
                     "priority_tier": topo.PRIORITY_TIER[node]}
                )
    worst = max(i.vulnerability for i in s.islands.values())
    tag = "sensing-fallback" if s.reason_sensing else "reactive"
    return {
        "origin": "SYSTEM1",
        "breakers": [],
        "load_shed": load_shed,
        "dispatch": [],
        "rationale": f"S1 {tag}: worst island-bus vulnerability {worst:.2f} vs tau {s.tau:.2f}",
    }
