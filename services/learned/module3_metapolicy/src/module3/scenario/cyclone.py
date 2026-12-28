"""Storm episodes on the real record - the 'weather' the Meta-RL gate is trained against.

One step is one hour, as in the live pipeline. An episode takes a real stretch of the 2024-2025
record (weather and demand), lays a synthetic wind and rain pulse over it, and computes what M1
would report. The damage is simulated, because no record of damage exists:

    1. LV line trips      probability grows with the island's hazard cubed; permanent
    2. standby unit loss  possible each hour at 60 km/h or more; permanent
    3. lead genset loss   optional, lasts 12-30 h (M4 cannot represent it)
    4. communications cut telemetry drops; M2 then sees missing features

The storm does not depend on what the controller does, so it is generated up front from a seed
and every policy is scored on the identical storm.

`ditwah_2025` replays the recorded weather of Cyclone Ditwah (held out of training); only its
damage is simulated. The `*_like` profiles are synthetic shapes, not track data.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from module3.scenario import record
from module3.situation import ELEVATED_KMH, EXTREME_KMH, HORIZON, NOW, SEVERE_KMH, Telemetry
from module3.twin import topology as topo
from module3.twin.base import Disturbance

HAZARD_STAGES = ("normal", "elevated", "severe", "extreme")
RAIN_PER_KMH = 0.4  # peak rain per km/h of peak wind (Ditwah: 75 km/h, 30 mm/h)
TAU = 0.3838  # M1's event threshold on the live model


@dataclass(frozen=True)
class CycloneParams:
    """The knobs that define one storm. A 'task' in the meta-RL sense."""

    name: str = "random"
    peak_wind_kmh: float = 70.0  # strongest 50 m wind of the pulse
    peak_frac: float = 0.55  # where in the episode the peak falls (0..1)
    width_frac: float = 0.12  # how long the storm lasts (std of the pulse, as a fraction)
    ood: bool = False  # trips more likely than the hazard alone suggests
    ood_trip_boost: float = 1.5
    trip_scale: float = 0.03  # per-hour trip probability at hazard 1.0
    comms_rate: float = 0.10  # per-hour chance telemetry drops, at peak wind
    comms_len: tuple[int, int] = (3, 8)
    diesel_loss_prob: float = 0.05  # per severe hour, chance a standby unit is lost
    grid_loss_prob: float = 0.0  # chance the storm takes one island's lead genset
    grid_loss_len: tuple[int, int] = (12, 30)
    replay: str | None = None  # first hour of a recorded window to replay instead of a pulse


PROFILES: dict[str, CycloneParams] = {
    "burevi_like": CycloneParams(
        name="burevi_like", peak_wind_kmh=65.0, peak_frac=0.5, width_frac=0.16
    ),
    "ditwah_like": CycloneParams(
        name="ditwah_like", peak_wind_kmh=80.0, peak_frac=0.55, width_frac=0.10, ood=True
    ),
    "ditwah_2025": CycloneParams(name="ditwah_2025", peak_wind_kmh=75.0, replay="2025-11-27T00:00"),
}


def sample_params(rng: np.random.Generator, cfg: dict | None = None) -> CycloneParams:
    """Draw a random storm from the training distribution (the 'task distribution')."""
    c = {
        "peak_wind_kmh": (30.0, 100.0),
        "peak_frac": (0.35, 0.70),
        "width_frac": (0.07, 0.20),
        "p_ood": 0.30,
        "trip_scale": 0.03,
        "comms_rate": 0.10,
        "diesel_loss_prob": 0.05,
        "p_grid_loss": 0.0,
        **(cfg or {}),
    }
    return CycloneParams(
        name="random",
        peak_wind_kmh=float(rng.uniform(*c["peak_wind_kmh"])),
        peak_frac=float(rng.uniform(*c["peak_frac"])),
        width_frac=float(rng.uniform(*c["width_frac"])),
        ood=bool(rng.random() < c["p_ood"]),
        trip_scale=float(c["trip_scale"]),
        comms_rate=float(c["comms_rate"]),
        diesel_loss_prob=float(c["diesel_loss_prob"]),
        grid_loss_prob=float(c["p_grid_loss"]),
    )


def resolve_params(spec, rng: np.random.Generator, cfg: dict | None = None) -> CycloneParams:
    """Turn None / a profile name / a CycloneParams into a CycloneParams."""
    if spec is None:
        return sample_params(rng, cfg)
    if isinstance(spec, CycloneParams):
        return spec
    if isinstance(spec, str):
        if spec not in PROFILES:
            raise KeyError(f"unknown cyclone profile {spec!r}; known: {sorted(PROFILES)}")
        prof = PROFILES[spec]
        p_loss = float((cfg or {}).get("p_grid_loss", 0.0))
        return replace(prof, grid_loss_prob=p_loss) if p_loss > 0 else prof
    raise TypeError(f"cannot resolve cyclone spec of type {type(spec).__name__}")


def stage_of(wind_kmh: float) -> str:
    if wind_kmh >= EXTREME_KMH:
        return "extreme"
    if wind_kmh >= SEVERE_KMH:
        return "severe"
    return "elevated" if wind_kmh >= ELEVATED_KMH else "normal"


def storm_window(params: CycloneParams, n_steps: int, rng: np.random.Generator):
    """(hours, {island: wind m/s}, {island: rain}, {island: load kW}) for the episode plus the
    history before it and the forecast hours after it."""
    rec = record.load()
    total = NOW + n_steps + HORIZON + 1
    if params.replay:
        start = rec.index(params.replay) - NOW
    else:
        lo, hi = (rec.index(s) for s in record.DITWAH_WINDOW)
        while True:
            start = int(rng.integers(0, len(rec.stamps) - total))
            if start + total <= lo or start >= hi:
                break
    span = slice(start, start + total)
    hours = rec.stamps[span]
    wind = {i: rec.wind_ms[i][span].copy() for i in record.ISLANDS}
    rain = {i: rec.rain[i][span].copy() for i in record.ISLANDS}
    load = {i: rec.load_kw[i][span].copy() for i in record.ISLANDS}
    if not params.replay:
        t = np.arange(total, dtype=float) - NOW
        sigma = max(params.width_frac * n_steps, 1.0)
        pulse = np.exp(-0.5 * ((t - params.peak_frac * n_steps) / sigma) ** 2)
        for i in record.ISLANDS:
            peak = params.peak_wind_kmh * rng.uniform(0.85, 1.15)
            gust = np.clip(peak * pulse + rng.normal(0.0, 2.0, total), 0.0, None) / 3.6
            wind[i] = np.maximum(wind[i], gust)
            rain[i] = np.maximum(rain[i], RAIN_PER_KMH * peak * pulse**2)
    return hours, wind, rain, load


@dataclass
class CycloneEpisode:
    """A fully pre-computed storm. Index it by step with `t`."""

    params: CycloneParams
    n_steps: int
    hours: list[str]  # (T,) the recorded hours behind each step
    wind: np.ndarray  # (T,) strongest island wind, km/h
    stage: list[str]  # (T,)
    tripped: list[frozenset[str]]  # (T,) lines physically out
    units_lost: list[frozenset[str]]  # (T,) standby units the storm has taken
    lead_lost: list[str | None]  # (T,) island whose lead genset is out
    comms_up: np.ndarray  # (T,) bool
    top_at_risk: list[list[str]] = field(default_factory=list)
    # series with NOW hours of history before step 0 and HORIZON hours after the last step
    series_wind_ms: dict = field(default_factory=dict)
    series_rain: dict = field(default_factory=dict)
    series_load: dict = field(default_factory=dict)
    vuln: dict = field(default_factory=dict)  # (island, asset) -> series
    wind_error: np.ndarray | None = None  # (T, HORIZON) forecast error, multiplicative
    vuln_error: np.ndarray | None = None  # (T, HORIZON) forecast error, additive
    base_out: list[frozenset[str]] = field(default_factory=list)

    def m1_message(self, t: int) -> dict:
        """What M1's live step would have said at step t (the fields M3 reads)."""
        k = NOW + t
        nodes = []
        for isl, asset in record.GRAPH_NODES:
            v = self.vuln[(isl, asset)]
            fc = np.clip(v[k + 1 : k + 1 + HORIZON] + self.vuln_error[t], 0.0, 1.0)
            nodes.append(
                {
                    "id": f"{isl}/{asset}",
                    "island": isl,
                    "asset": asset,
                    "current": float(v[k]),
                    "forecast": {"stgnn": [float(x) for x in fc]},
                }
            )
        islands = {}
        for isl in record.ISLANDS:
            wind = self.series_wind_ms[isl][t : k + HORIZON + 1].copy()
            wind[NOW + 1 :] *= self.wind_error[t]
            islands[isl] = {
                "load_kw": [float(x) for x in self.series_load[isl][t : k + HORIZON + 1]],
                "wind_50m_ms": [float(x) for x in wind],
                "precip_mm_hr": [float(x) for x in self.series_rain[isl][t : k + HORIZON + 1]],
            }
        return {
            "issued_for": self.hours[t],
            "tau": TAU,
            "nodes": nodes,
            "islands": islands,
            "snapshots": [{"assets_out_of_service": sorted(self.base_out[t])}],
        }

    def disturbance(self, t: int) -> Disturbance:
        """Ground truth: the physical state of the grid at step t."""
        demand = {
            n: float(self.series_load[isl][NOW + t]) / len(topo.FEEDERS[isl])
            for isl in topo.ISLANDS
            for n in topo.FEEDERS[isl]
        }
        return Disturbance(
            tripped_lines=self.tripped[t],
            units_out=self.units_lost[t],
            lead_lost=self.lead_lost[t],
            base_out=self.base_out[t],
            demand_kw=demand,
            comms_up=bool(self.comms_up[t]),
            hour=self.hours[t],
        )

    def truth_grid_lost(self, t: int) -> bool:
        """True while some island's lead genset is lost."""
        return self.lead_lost[t] is not None

    def known(self, t: int) -> Telemetry:
        """What SCADA would show at step t, if the islands had it: frozen while comms are down."""
        s = t
        while s > 0 and not self.comms_up[s]:
            s -= 1
        if not self.comms_up[s]:  # down from the first step: assume healthy
            return Telemetry()
        return Telemetry(self.tripped[s], self.units_lost[s], self.lead_lost[s])

    def context(self, t: int) -> dict:
        """Plain-terms summary of step t (dashboard only; the gate never sees this)."""
        v = [float(self.vuln[(i, "bus")][NOW + t]) for i in record.ISLANDS]
        onset = next((s for s in range(self.n_steps) if self.wind[s] >= ELEVATED_KMH), None)
        return {
            "max_node_vulnerability": max(v),
            "mean_node_vulnerability": float(np.mean(v)),
            "top_at_risk_nodes": list(self.top_at_risk[t]),
            "time_to_hazard_onset_min": 0.0 if onset is None else float((onset - t) * 60),
            "severity": self.stage[t],
            "wind_kmh": float(self.wind[t]),
        }


def generate_episode(
    params: CycloneParams, n_steps: int, rng: np.random.Generator
) -> CycloneEpisode:
    """Build one storm. All randomness comes from `rng`, so a seed reproduces it exactly."""
    rec = record.load()
    hours, wind_ms, rain, load = storm_window(params, n_steps, rng)
    haz = {i: record.hazard(rec, i, wind_ms[i], rain[i]) for i in record.ISLANDS}
    step_hours = hours[NOW : NOW + n_steps]
    vuln = {
        (isl, asset): record.vulnerability(rec, isl, asset, haz[isl], load[isl], step_hours[0])
        for isl, asset in record.GRAPH_NODES
    }
    wind = np.max([wind_ms[i][NOW : NOW + n_steps] * 3.6 for i in record.ISLANDS], axis=0)
    stage = [stage_of(float(w)) for w in wind]
    top = []
    for t in range(n_steps):
        order = sorted(record.ISLANDS, key=lambda i: -haz[i][NOW + t])
        top.append(
            [n for i in order[: max(1, HAZARD_STAGES.index(stage[t]))] for n in topo.FEEDERS[i]]
        )

    lead_time = np.arange(1, HORIZON + 1)
    wind_error = 1.0 + rng.normal(0.0, 0.03, (n_steps, HORIZON)) * np.sqrt(lead_time)
    vuln_error = rng.normal(0.0, 0.008, (n_steps, HORIZON)) * np.sqrt(lead_time)

    # --- 1. line trips (permanent) ---
    boost = 1.0 + (params.ood_trip_boost if params.ood else 0.0)
    out: set[str] = set()
    tripped = []
    for t in range(n_steps):
        for line in topo.OVERHEAD_LINES:
            isl = topo.ISLAND_OF[topo.LINE_BY_NAME[line].bus1]
            p = min(1.0, params.trip_scale * float(haz[isl][NOW + t]) ** 3 * boost)
            if rng.random() < p:
                out.add(line)
        tripped.append(frozenset(out))

    # --- 2. standby units (permanent) ---
    standby = [
        u.name for u in topo.UNITS.values() if not u.grid_forming and u.name not in topo.PIN_OUT
    ]
    gone: set[str] = set()
    units_lost = []
    for t in range(n_steps):
        if wind[t] >= SEVERE_KMH and rng.random() < params.diesel_loss_prob:
            left = [u for u in standby if u not in gone]
            if left:
                gone.add(left[int(rng.integers(0, len(left)))])
        units_lost.append(frozenset(gone))

    # --- 3. communications cuts ---
    comms = np.ones(n_steps, dtype=bool)
    t = 0
    while t < n_steps:
        p_drop = params.comms_rate * min(1.0, float(wind[t]) / 80.0) ** 2
        if rng.random() < p_drop:
            length = int(rng.integers(params.comms_len[0], params.comms_len[1] + 1))
            comms[t : t + length] = False
            t += length
        else:
            t += 1

    # --- 4. lead genset: drawn LAST and only when enabled, so the rest of a storm is the same
    #        with and without it ---
    lead: list[str | None] = [None] * n_steps
    if params.grid_loss_prob > 0.0 and rng.random() < params.grid_loss_prob:
        rough = [i for i, s in enumerate(stage) if s != "normal"]
        if rough:
            start = int(rough[int(rng.integers(0, len(rough)))])
            island = topo.ISLANDS[int(rng.integers(0, len(topo.ISLANDS)))]
            length = int(rng.integers(params.grid_loss_len[0], params.grid_loss_len[1] + 1))
            for s in range(start, min(n_steps, start + length)):
                lead[s] = island

    return CycloneEpisode(
        params=params,
        n_steps=n_steps,
        hours=step_hours,
        wind=wind,
        stage=stage,
        tripped=tripped,
        units_lost=units_lost,
        lead_lost=lead,
        comms_up=comms,
        top_at_risk=top,
        series_wind_ms=wind_ms,
        series_rain=rain,
        series_load=load,
        vuln=vuln,
        wind_error=wind_error,
        vuln_error=vuln_error,
        base_out=[rec.base_out(h) for h in step_hours],
    )


def with_overrides(params: CycloneParams, **kw) -> CycloneParams:
    """Return a copy of `params` with some fields changed."""
    return replace(params, **kw)
