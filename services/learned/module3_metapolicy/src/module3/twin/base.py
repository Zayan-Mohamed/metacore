"""The `Twin` interface - the only thing the environment knows about grid physics.

* `SurrogateTwin` (surrogate.py) - fast reduced-order model, used for TRAINING.
* `LiveM4Twin`    (live_m4.py)   - asks the real M4 over HTTP, used to check the surrogate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Disturbance:
    """The physical state of the grid at one hour.

    Fields:
        tripped_lines: LV lines that are physically out (damaged), e.g. {"NAI_PS_F2"}.
        units_out:     generating units the storm has taken (M4 can represent this).
        lead_lost:     island whose grid-forming lead genset is lost. NOT representable in M4
                       (it is M4's stiff source); only the surrogate models it.
        base_out:      units already out of service this hour according to the ledger.
        demand_kw:     demand per feeder group; None = the model's base case.
        comms_up:      False when telemetry is lost.
        hour:          recorded hour, so the live twin can ask M4 about the same one.
    """

    tripped_lines: frozenset[str] = frozenset()
    units_out: frozenset[str] = frozenset()
    lead_lost: str | None = None
    base_out: frozenset[str] = frozenset()
    demand_kw: Mapping[str, float] | None = None
    comms_up: bool = True
    hour: str | None = None


@dataclass
class TwinOutcome:
    """What the grid did in response to an action.

    Fields:
        approved:         True if the firewall would APPROVE (no violations).
        violating_buses:  feeder buses with a violation (or unknown names, if malformed).
        served_fraction:  priority-weighted share of load actually served, 0..1.
        energized:        buses connected to a working source.
        latency_ms:       solve latency reported by the twin (informational).
        source:           "surrogate" or "live_m4".
        detail:           backend-specific extras.
    """

    approved: bool
    violating_buses: list[str]
    served_fraction: float
    energized: frozenset[str]
    latency_ms: float = 0.0
    source: str = "surrogate"
    detail: dict = field(default_factory=dict)


class Twin(Protocol):
    def evaluate(self, action: dict, disturbance: Disturbance) -> TwinOutcome:
        """Apply `action` (ProposedControlAction-shaped dict) under `disturbance`."""
        ...
