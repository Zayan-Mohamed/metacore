"""System 2 - the look-ahead planner. It reads the forecast and the spare generation.

For each island:
  1. DEAD FEEDERS  A feeder whose line SCADA reports tripped is shed entirely. (Live: no SCADA, so
                   none is ever known.)
  2. CAPACITY      The units in service in this hour's snapshot, less any SCADA reports lost.
  3. STORM         If wind reaches 40 km/h now or in the next six hours, plan for the loss of the
                   largest unit still running (N-1) and start the standby units.
  4. SHORTFALL     The demand that does not fit: this hour against what is known to be running, and
                   in a storm the six-hour peak against what is left after N-1.
  5. SHED          F2 first, F1 only when F2 is gone. Fractions are rounded up.

A standby dispatch changes nothing in M4's adequacy check, which counts every unit in service
whether or not it is running; it is in the plan because an operator would have to do it.
No breaker is ever re-closed: no line can join islands or bypass a damaged feeder.
"""

from __future__ import annotations

import math

from module3.situation import ELEVATED_KMH, Situation
from module3.twin import topology as topo
from module3.twin.scoring import DEFAULT_TIER_WEIGHTS

_EPS = 1e-6
RESERVE_MARGIN = 0.05


def shed_priority_order(nodes) -> list[str]:
    """The order loads are given up: least important first, biggest first inside a tier."""
    return sorted(
        nodes,
        key=lambda n: (DEFAULT_TIER_WEIGHTS[topo.PRIORITY_TIER[n]], -topo.LOAD_KW[n], n),
    )


def critical_load_ranking() -> list[dict]:
    """Every feeder group, most critical first."""
    order = list(reversed(shed_priority_order(topo.NODES)))
    return [
        {"rank": i + 1, "node_id": n, "tier": topo.PRIORITY_TIER[n], "load_kw": topo.LOAD_KW[n]}
        for i, n in enumerate(order)
    ]


def deliberative_plan(s: Situation, *, reserve_margin: float = RESERVE_MARGIN) -> dict:
    """Input: this hour's `Situation`. Output: a ProposedControlAction-shaped dict."""
    t = s.telemetry
    shed: dict[str, float] = {}
    dispatch: list[dict] = []
    notes: list[str] = []
    for isl, state in s.islands.items():
        feeders = topo.FEEDERS[isl]
        dead = [n for n in feeders if t and topo.FEED_LINE[n] in t.tripped_lines]
        for n in dead:
            shed[n] = 1.0
        if dead:
            notes.append(f"{isl}: tripped {dead}")
        live = [n for n in feeders if n not in dead]

        lead_lost = bool(t and t.lead_lost == isl)
        units = [
            topo.UNITS[u]
            for u in state.units
            if not (t and u in t.units_lost) and not (lead_lost and topo.UNITS[u].grid_forming)
        ]
        cap = sum(u.kva for u in units)
        storm = max(state.wind_kmh) >= ELEVATED_KMH
        share = len(live) / len(feeders)
        now_kva = state.load_kw[0] * share / topo.POWER_FACTOR
        excess = now_kva - cap * (1.0 - reserve_margin)
        if storm and units:
            left = cap - max(u.kva for u in units)
            peak_kva = max(state.load_kw) * share / topo.POWER_FACTOR
            n1 = peak_kva - left * (1.0 - reserve_margin)
            if n1 > excess:
                excess = n1
                if n1 > _EPS:
                    notes.append(f"{isl}: N-1 short by {n1:.0f} kVA")
        excess_kw = excess * topo.POWER_FACTOR
        per_feeder = state.load_kw[0] / len(feeders)
        for n in shed_priority_order(live):
            if excess_kw <= _EPS or per_feeder <= _EPS:
                break
            # excess may come from the forecast peak, so it can exceed this hour's feeder load
            take = min(per_feeder, excess_kw)
            shed[n] = take / per_feeder
            excess_kw -= take

        standby = [u for u in units if not u.grid_forming and u.kind in ("DIESEL", "BESS")]
        if standby and (storm or lead_lost):
            demand = sum(per_feeder * (1.0 - shed.get(n, 0.0)) for n in live)
            total = sum(u.kva for u in units if u.kind in ("DIESEL", "BESS"))
            for u in standby:
                p_kw = min(u.kva * topo.POWER_FACTOR, demand * u.kva / total)
                if p_kw > _EPS:
                    dispatch.append({"node_id": u.name, "p_kw": round(p_kw, 2), "q_kvar": 0.0})

    load_shed = [
        {
            "node_id": n,
            # round UP: rounding down would shed a hair too little
            "shed_fraction": min(1.0, math.ceil(shed[n] * 1e4) / 1e4),
            "priority_tier": topo.PRIORITY_TIER[n],
        }
        for n in topo.NODES
        if shed.get(n, 0.0) > 0.0
    ]
    if dispatch:
        notes.append(f"start standby {[d['node_id'] for d in dispatch]}")
    return {
        "origin": "SYSTEM2",
        "breakers": [],
        "load_shed": load_shed,
        "dispatch": dispatch,
        "rationale": "S2 look-ahead: " + ("; ".join(notes) if notes else "nothing to do"),
    }
