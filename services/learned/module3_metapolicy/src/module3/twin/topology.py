"""The four islands as M3 sees them, read from the `northern-islands-v1` pin.

The pin (`packages/contracts/.../module1_topology_v1.json`) is the same file M1's snapshots and
M4's circuit are generated from, so names cannot drift. `tests/test_twin_topology.py` also checks
these against the `.dss` text M4 solves. M3 does not import OpenDSS (ADR 0003).

What is an assumption rather than a fact from the pin:
  * **F1 is the critical feeder group** on every island (the pin says "assumed, interview"), so
    F1 is priority tier 1 and F2 tier 3. There is no tier 2 on this grid.
  * **Every LV line can be damaged by wind and rain.** The pin does not say which are overhead.

Each island is radial (power station -> F1, F2) and no line joins two islands, so a tripped feeder
cannot be re-fed and no breaker command can move power between islands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PIN_PATH = (
    Path(__file__).resolve().parents[6]
    / "packages/contracts/python/metacore_contracts/schema/module1_topology_v1.json"
)
_PIN = json.loads(PIN_PATH.read_text(encoding="utf-8"))

POWER_FACTOR = float(_PIN["assumptions"]["power_factor"])

# Island order is Module 1's graph order, so per-node arrays line up with M1 and M2 messages.
ISLANDS: tuple[str, ...] = ("Eluvaitivu", "Analaitivu", "Nainativu", "Delft-Neduntivu")

ISLAND_OF: dict[str, str] = {b["node_id"]: b["island"] for b in _PIN["buses"]}
STATION: dict[str, str] = {
    b["island"]: b["node_id"] for b in _PIN["buses"] if b["role"] == "power_station"
}

# The controllable load buses: the feeder groups.
NODES: tuple[str, ...] = tuple(b["node_id"] for b in _PIN["buses"] if b["role"] == "feeder_group")
FEEDERS: dict[str, tuple[str, ...]] = {
    isl: tuple(n for n in NODES if ISLAND_OF[n] == isl) for isl in ISLANDS
}
LOAD_KW: dict[str, float] = {ld["bus"]: float(ld["base_kw"]) for ld in _PIN["loads"]}
LOAD_NAMES: dict[str, str] = {ld["element"]: ld["bus"] for ld in _PIN["loads"]}
PRIORITY_TIER: dict[str, int] = {n: (1 if n.endswith("_F1") else 3) for n in NODES}


@dataclass(frozen=True)
class Unit:
    """One generating unit. The grid-forming lead genset is M4's stiff source."""

    name: str
    bus: str
    island: str
    kind: str  # "DIESEL" | "PV" | "BESS" | "WIND"
    kva: float
    grid_forming: bool


UNITS: dict[str, Unit] = {
    a["element"]: Unit(
        a["element"],
        a["bus"],
        a["island"],
        a["asset_type"],
        float(a["rating_kva"]),
        bool(a["grid_forming"]),
    )
    for a in _PIN["assets"]
}
# Units the pin marks as out of service whatever the hour (the wind turbines).
PIN_OUT: frozenset[str] = frozenset(a["element"] for a in _PIN["assets"] if not a["in_service"])


@dataclass(frozen=True)
class Line:
    name: str
    bus1: str
    bus2: str
    ampacity_a: float


LINES: tuple[Line, ...] = tuple(
    Line(ln["edge_id"], ln["from_node"], ln["to_node"], float(ln["ampacity_a"]))
    for ln in _PIN["lines"]
)
LINE_BY_NAME: dict[str, Line] = {ln.name: ln for ln in LINES}
OVERHEAD_LINES: tuple[str, ...] = tuple(ln.name for ln in LINES)
# The line that feeds each feeder group from its power station.
FEED_LINE: dict[str, str] = {
    ln.bus2: ln.name for ln in LINES if ln.bus1 == STATION[ISLAND_OF[ln.bus1]]
}


def capacity_kva(island: str, out: frozenset[str] | set[str] = frozenset()) -> float:
    """Generating capacity of one island, counted the way M4 counts it: every unit in service."""
    return sum(
        u.kva
        for u in UNITS.values()
        if u.island == island and u.name not in out and u.name not in PIN_OUT
    )


def tier_weight(tier: int, weights: dict[int, float]) -> float:
    """Weight of a priority tier in the 'priority-weighted load served' score."""
    return float(weights[int(tier)])
