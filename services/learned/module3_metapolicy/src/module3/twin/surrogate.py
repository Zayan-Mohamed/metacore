"""SurrogateTwin - a fast stand-in for M4's firewall on northern-islands-v1.

What it models, following M4's rules:
  1. CONNECTIVITY. A feeder group is energised while its line from the power station is closed.
  2. DEAD BUS.     A de-energised feeder that still carries load breaks the voltage limit; one
                   whose load is fully shed does not.
  3. ADEQUACY.     Per island: apparent-power demand against the rating of every unit in service
                   (M4 counts units whether or not they are running, so dispatch changes nothing).
  4. MALFORMED.    Unknown names, or dispatch to a unit the ledger has out, reject the action.

What it does NOT model: line thermal loading and voltage drop (both far inside limits at the
recorded demand), and anything with a time dimension (ramping, battery state of charge).

Two assumptions M4 cannot check:
  * a LOST LEAD GENSET removes its rating (M4 holds it as a stiff source that never fails);
  * an island whose demand exceeds its capacity COLLAPSES - nothing on it is served. M4 only
    reports the inadequacy.
`scripts/validate_surrogate.py` compares the rest against the real M4.
"""

from __future__ import annotations

from collections.abc import Mapping

from .base import Disturbance, TwinOutcome
from .scoring import DEFAULT_TIER_WEIGHTS, priority_weighted_served, shed_fractions
from .topology import (
    FEED_LINE,
    FEEDERS,
    ISLANDS,
    LINE_BY_NAME,
    LOAD_KW,
    NODES,
    POWER_FACTOR,
    UNITS,
    capacity_kva,
)

_EPS = 1e-6


class SurrogateTwin:
    """Microsecond-scale grid verdict. Implements the `Twin` protocol."""

    def __init__(self, tier_weights: Mapping[int, float] | None = None) -> None:
        self.tier_weights = dict(tier_weights or DEFAULT_TIER_WEIGHTS)

    def evaluate(self, action: dict, disturbance: Disturbance) -> TwinOutcome:
        d = disturbance
        demand = d.demand_kw or LOAD_KW
        shed = shed_fractions(action)
        opened = {
            str(b.get("edge_id"))
            for b in (action.get("breakers") or [])
            if not b.get("closed", True)
        }

        malformed = [
            str(b.get("edge_id"))
            for b in (action.get("breakers") or [])
            if str(b.get("edge_id")) not in LINE_BY_NAME
        ]
        malformed += [n for n in shed if n not in LOAD_KW]
        malformed += [
            str(c.get("node_id"))
            for c in (action.get("dispatch") or [])
            if str(c.get("node_id")) not in UNITS
            or str(c.get("node_id")) in d.base_out
            or UNITS[str(c.get("node_id"))].grid_forming
        ]
        if malformed:
            bad = sorted(set(malformed))
            return TwinOutcome(False, bad, 0.0, frozenset(), detail={"malformed": bad})

        out = d.base_out | d.units_out
        violating: list[str] = []
        live: set[str] = set()
        short_kva: dict[str, float] = {}
        for isl in ISLANDS:
            left = {n: demand[n] * (1.0 - shed.get(n, 0.0)) for n in FEEDERS[isl]}
            cap = capacity_kva(isl, out)
            if d.lead_lost == isl:
                cap -= sum(u.kva for u in UNITS.values() if u.island == isl and u.grid_forming)
            need = sum(left.values()) / POWER_FACTOR
            if need > cap + _EPS:
                violating += list(FEEDERS[isl])
                short_kva[isl] = need - cap
                continue
            for n in FEEDERS[isl]:
                if FEED_LINE[n] not in d.tripped_lines | opened:
                    live.add(n)
                elif left[n] > _EPS:
                    violating.append(n)

        served = priority_weighted_served(shed, live, self.tier_weights, demand)
        return TwinOutcome(
            approved=not violating,
            violating_buses=[n for n in NODES if n in violating],
            served_fraction=served,
            energized=frozenset(live),
            detail={"short_kva": short_kva},
        )
