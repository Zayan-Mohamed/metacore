"""One live hour as Module 3 sees it, and the gate's observation built from it.

**The training environment and the live `decide()` both go through this file**, from messages in the
same shapes (M1's live step, M2's per-node output). There is no second observation builder to drift.

`read_situation(m1, m2, telemetry)` -> `Situation`; `observe(situation, budget_fraction)` -> vector.

The islands have no SCADA, so live `telemetry` is always None. Slots 12-14 are then **-1** (a value
no real reading can take) and `scada_present` is 0: missing is marked as missing, not as zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from module3.twin import topology as topo

NOW = 23  # M1's island series: 24 h of history, then the forecast hours; index 23 is "now"
HORIZON = 6
ELEVATED_KMH, SEVERE_KMH, EXTREME_KMH = 40.0, 60.0, 80.0  # 50 m wind; docs/module3.md section 31
WIND_SCALE_KMH = 140.0
RAIN_SCALE = 30.0

_FIELDS = (
    ("epistemic_uncertainty_max", "M2", "highest quality-adjusted u over all nodes"),
    ("epistemic_uncertainty_mean", "M2", "mean u over all nodes"),
    ("reason_value", "M2", "1 if any node's trigger is value/both"),
    ("reason_sensing", "M2", "1 if any node's trigger is sensing/both"),
    ("state_class", "M2", "worst safety class scaled to 0..1"),
    ("class_prob_0", "M2", "mean P(safe)"),
    ("class_prob_1", "M2", "mean P(stressed)"),
    ("class_prob_2", "M2", "mean P(critical)"),
    ("observed_fraction", "M2", "lowest share of features measured"),
    ("vulnerability_now", "M1", "worst island-bus vulnerability this hour"),
    ("budget_remaining", "M3", "System 2 calls left, fraction of budget"),
    ("vulnerability_forecast", "M1", "worst island-bus vulnerability over t+1..t+6"),
    ("tripped_visible", "SCADA", "share of lines known tripped; -1 = no telemetry"),
    ("gen_available_visible", "SCADA", "share of capacity known available; -1 = no telemetry"),
    ("lead_lost_visible", "SCADA", "1 if a lead genset is known lost; -1 = no telemetry"),
    ("scada_present", "M3", "0 = slots 12-14 are missing"),
    ("above_tau_share", "M1", "share of nodes forecast above tau at t+1"),
    ("wind_now", "weather", "strongest 50 m wind this hour / 140 km/h"),
    ("wind_forecast", "weather", "strongest 50 m wind over t+1..t+6 / 140 km/h"),
    ("rain_forecast", "weather", "heaviest rain over t+1..t+6 / 30"),
    ("hours_to_elevated_wind", "weather", "hours until 40 km/h, /12; 1 = not within 6 h"),
    ("supply_margin_n1", "M1+pin", "worst island margin after losing its largest unit, -1..1"),
)
OBS_FIELDS = [
    {"index": i, "name": n, "source": s, "meaning": m} for i, (n, s, m) in enumerate(_FIELDS)
]
OBS_DIM = len(OBS_FIELDS)
BUDGET_SLOT = 10
SCADA_SLOTS = (12, 13, 14)


@dataclass(frozen=True)
class Telemetry:
    """What SCADA would report. The islands have none; this exists for simulation only."""

    tripped_lines: frozenset[str] = frozenset()
    units_lost: frozenset[str] = frozenset()
    lead_lost: str | None = None  # island whose lead genset is lost


@dataclass(frozen=True)
class IslandState:
    load_kw: tuple[float, ...]  # this hour, then t+1..t+6
    wind_kmh: tuple[float, ...]
    rain: tuple[float, ...]
    vulnerability: float  # the island bus, this hour
    units: tuple[str, ...]  # in service according to this hour's snapshot


@dataclass(frozen=True)
class Situation:
    hour: str
    tau: float
    islands: Mapping[str, IslandState]
    vulnerability_forecast: float
    above_tau_share: float
    u_max: float
    u_mean: float
    reason_value: bool
    reason_sensing: bool
    state_class: int
    class_probs: tuple[float, ...]
    observed_fraction: float
    telemetry: Telemetry | None = None

    @property
    def trigger_reason(self) -> str:
        if self.reason_value and self.reason_sensing:
            return "both"
        return "value" if self.reason_value else "sensing" if self.reason_sensing else "none"

    @property
    def wind_now(self) -> float:
        return max(i.wind_kmh[0] for i in self.islands.values())

    @property
    def wind_forecast(self) -> float:
        return max(max(i.wind_kmh[1:]) for i in self.islands.values())


def read_situation(m1: dict, m2: dict, telemetry: Telemetry | None = None) -> Situation:
    """Build a `Situation` from M1's live step and M2's runner output."""
    if not m2 or not m2.get("nodes"):
        raise ValueError("no Module 2 output for this hour: M3 does not guess uncertainty")
    out = set(m1["snapshots"][0].get("assets_out_of_service", []))
    nodes = m1["nodes"]
    bus = {n["island"]: n for n in nodes if n["asset"] == "bus"}
    span = slice(NOW, NOW + HORIZON + 1)
    islands = {}
    for isl in topo.ISLANDS:
        series = m1["islands"][isl]
        islands[isl] = IslandState(
            load_kw=tuple(float(x) for x in series["load_kw"][span]),
            wind_kmh=tuple(float(x) * 3.6 for x in series["wind_50m_ms"][span]),
            rain=tuple(float(x) for x in series["precip_mm_hr"][span]),
            vulnerability=float(bus[isl]["current"]),
            units=tuple(
                u.name
                for u in topo.UNITS.values()
                if u.island == isl and u.name not in out and u.name not in topo.PIN_OUT
            ),
        )
    tau = float(m1["tau"])
    per_node = m2["nodes"]
    reasons = [str(n.get("trigger_reason", "none")) for n in per_node]
    us = [float(n["epistemic_uncertainty"]) for n in per_node]
    probs = np.mean([n["class_probabilities"][:3] for n in per_node], axis=0)
    return Situation(
        hour=str(m1["issued_for"]),
        tau=tau,
        islands=islands,
        vulnerability_forecast=max(max(n["forecast"]["stgnn"]) for n in bus.values()),
        above_tau_share=float(np.mean([n["forecast"]["stgnn"][0] > tau for n in nodes])),
        u_max=max(us),
        u_mean=float(np.mean(us)),
        reason_value=any(r in ("value", "both") for r in reasons),
        reason_sensing=any(r in ("sensing", "both") for r in reasons),
        state_class=max(int(n["state_class"]) for n in per_node),
        class_probs=tuple(float(p) for p in probs),
        observed_fraction=min(float(n.get("observed_fraction", 1.0)) for n in per_node),
        telemetry=telemetry,
    )


def _supply_margin(s: Situation) -> float:
    worst = 1.0
    for isl in s.islands.values():
        cap = sum(topo.UNITS[u].kva for u in isl.units)
        largest = max((topo.UNITS[u].kva for u in isl.units), default=0.0)
        demand = max(isl.load_kw) / topo.POWER_FACTOR
        left = cap - largest
        worst = min(worst, (left - demand) / max(left, demand, 1e-6))
    return float(np.clip(worst, -1.0, 1.0))


def _hours_to_elevated(s: Situation) -> float:
    for h in range(HORIZON + 1):
        if any(i.wind_kmh[h] >= ELEVATED_KMH for i in s.islands.values()):
            return h / (2 * HORIZON)  # "none" sits well apart at 1.0
    return 1.0


def _scada(s: Situation) -> list[float]:
    t = s.telemetry
    if t is None:
        return [-1.0, -1.0, -1.0]
    units = [u for i in s.islands.values() for u in i.units]
    total = sum(topo.UNITS[u].kva for u in units)
    lost = sum(
        topo.UNITS[u].kva
        for u in units
        if u in t.units_lost or (topo.UNITS[u].grid_forming and topo.UNITS[u].island == t.lead_lost)
    )
    return [
        len(t.tripped_lines) / len(topo.LINES),
        1.0 - lost / max(total, 1e-6),
        1.0 if t.lead_lost else 0.0,
    ]


def observe(s: Situation, budget_fraction: float) -> np.ndarray:
    """The gate's observation. Order is `OBS_FIELDS`."""
    probs = list(s.class_probs) + [0.0] * (3 - len(s.class_probs))
    obs = [
        s.u_max,
        s.u_mean,
        float(s.reason_value),
        float(s.reason_sensing),
        s.state_class / 2.0,
        probs[0],
        probs[1],
        probs[2],
        s.observed_fraction,
        max(i.vulnerability for i in s.islands.values()),
        budget_fraction,
        s.vulnerability_forecast,
        *_scada(s),
        0.0 if s.telemetry is None else 1.0,
        s.above_tau_share,
        s.wind_now / WIND_SCALE_KMH,
        s.wind_forecast / WIND_SCALE_KMH,
        max(max(i.rain[1:]) for i in s.islands.values()) / RAIN_SCALE,
        _hours_to_elevated(s),
        _supply_margin(s),
    ]
    return np.clip(np.array(obs, dtype=np.float32), -1.0, 1.0)


def describe_observation(obs) -> list[dict]:
    """Attach names and sources to an observation vector (for the dashboard)."""
    vec = [float(x) for x in obs]
    if len(vec) != OBS_DIM:
        raise ValueError(f"expected {OBS_DIM}-d observation, got {len(vec)}")
    return [{**f, "value": vec[f["index"]]} for f in OBS_FIELDS]
