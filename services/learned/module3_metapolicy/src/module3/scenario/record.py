"""The 2024-2025 record the storms are built on: the same data Module 1 is trained on.

  * weather: `data/raw/open_meteo` (the source the live pipeline fetches from);
  * demand:  `data/processed/island_load_hourly.csv`;
  * ledger:  `data/processed/ceb_generation_tidy.csv` (is the hybrid plant down that month?).

`hazard` and the vulnerability terms restate `module1.train.target` (M1's constructed proxy);
`tests/test_cyclone_env.py` checks them against M1's own functions.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from module3.twin import topology as topo

DATA = Path(__file__).resolve().parents[6] / "data"
ISLANDS = topo.ISLANDS
TRAIN_END = "2025-06-30T23:00"  # M1's training split: hazard scaling is fitted on it only
DITWAH_WINDOW = ("2025-11-25T00:00", "2025-12-04T00:00")  # held out of every random storm
EXPOSURE = {"bus": 1.0, "diesel": 0.4, "pv": 0.8, "bess": 0.3}
BASE_FRAGILITY = {"bus": 0.5, "diesel": 0.4, "pv": 0.4, "bess": 0.5}
HYBRID_ASSETS = ("pv", "bess")
# M1's graph nodes, in its order (module1.graph.build).
GRAPH_NODES: tuple[tuple[str, str], ...] = tuple(
    (isl, asset)
    for isl in ISLANDS
    for asset in (("bus", "diesel", "pv", "bess") if isl == "Eluvaitivu" else ("bus", "diesel"))
)
_HYBRID_PLANT = "Eluvaitivu-Hybrid"
_HYBRID_UNITS = frozenset({"ELU_HYB_PV", "ELU_HYB_BESS"})
_CORE_RATIO = 0.50  # module1.data.scenarios.CORE_RATIO


@dataclass
class Record:
    stamps: list[str]
    wind_ms: dict[str, np.ndarray]
    rain: dict[str, np.ndarray]
    load_kw: dict[str, np.ndarray]
    installed_kva: dict[str, float]  # "2025/Nainativu" -> kVA
    hybrid_kwh: dict[str, float]  # "2025-11" -> ledger energy
    train_range: tuple[int, int]
    hazard_ref: dict[str, tuple[tuple[float, float], tuple[float, float]]]

    def index(self, stamp: str) -> int:
        return self.stamps.index(stamp)

    def hybrid_down(self, stamp: str) -> bool:
        key = stamp[:7]
        if key not in self.hybrid_kwh:
            return False
        return self.hybrid_kwh[key] / statistics.median(self.hybrid_kwh.values()) < _CORE_RATIO

    def base_out(self, stamp: str) -> frozenset[str]:
        """Units out of service that hour, as M1's snapshot would list them."""
        return topo.PIN_OUT | (_HYBRID_UNITS if self.hybrid_down(stamp) else frozenset())

    def decay(self, stamp: str) -> float:
        """Hybrid ledger decay from the month before (module1.live.state.live_decay)."""
        year, month = int(stamp[:4]), int(stamp[5:7])
        prev = f"{year - 1}-12" if month == 1 else f"{year}-{month - 1:02d}"
        months = sorted(self.hybrid_kwh)
        train = [self.hybrid_kwh[m] for m in months if m <= TRAIN_END[:7]]
        kwh = self.hybrid_kwh.get(prev, self.hybrid_kwh[months[0]])
        return max(0.0, 1.0 - kwh / float(np.median(train)))


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=1)
def load() -> Record:
    weather = {i: _rows(DATA / "raw" / "open_meteo" / f"{i}_hourly.csv") for i in ISLANDS}
    stamps = [r["timestamp_lst"] for r in weather[ISLANDS[0]]]
    wind = {i: np.array([float(r["wind_50m_ms"]) for r in weather[i]]) for i in ISLANDS}
    rain = {i: np.array([float(r["precip_mm_hr"]) for r in weather[i]]) for i in ISLANDS}
    by_island: dict[str, dict[str, float]] = {i: {} for i in ISLANDS}
    for r in _rows(DATA / "processed" / "island_load_hourly.csv"):
        by_island[r["island"]][r["timestamp_lst"]] = float(r["load_kw"])
    load_kw = {i: np.array([by_island[i][s] for s in stamps]) for i in ISLANDS}
    params = json.loads((DATA / "processed" / "load_parameters.json").read_text(encoding="utf-8"))
    hybrid = {
        f"{r['year']}-{int(r['month_num']):02d}": float(r["units_kwh"])
        for r in _rows(DATA / "processed" / "ceb_generation_tidy.csv")
        if r["island_system"] == _HYBRID_PLANT
    }
    n_train = sum(s <= TRAIN_END for s in stamps)
    ref = {
        i: tuple(
            (float(np.median(x[i][:n_train])), float(np.percentile(x[i][:n_train], 99.9)))
            for x in (wind, rain)
        )
        for i in ISLANDS
    }
    return Record(
        stamps,
        wind,
        rain,
        load_kw,
        {k: float(v) for k, v in params["measured_inputs"]["installed_kva"].items()},
        hybrid,
        (0, n_train),
        ref,
    )


def hazard(rec: Record, island: str, wind_ms: np.ndarray, rain: np.ndarray) -> np.ndarray:
    """M1's island hazard exposure in [0, 1]."""
    (wlo, whi), (rlo, rhi) = rec.hazard_ref[island]
    hw = np.clip((wind_ms - wlo) / (whi - wlo), 0.0, 1.0)
    hr = np.clip((rain - rlo) / (rhi - rlo), 0.0, 1.0)
    return 1.0 - (1.0 - hw) * (1.0 - hr)


def vulnerability(
    rec: Record, island: str, asset: str, haz: np.ndarray, load_kw: np.ndarray, stamp: str
) -> np.ndarray:
    """M1's equal-weight vulnerability: (exposure x hazard + fragility + stress) / 3."""
    fragility = BASE_FRAGILITY[asset]
    if asset in HYBRID_ASSETS:
        fragility = max(fragility, rec.decay(stamp))
    kva = rec.installed_kva[f"{stamp[:4]}/{island}"]
    stress = np.clip(load_kw / (kva * topo.POWER_FACTOR), 0.0, 1.0)
    return (EXPOSURE[asset] * haz + fragility + stress) / 3.0
