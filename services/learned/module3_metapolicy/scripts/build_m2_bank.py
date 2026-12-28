"""Build `m2_bank_islands.json`: what Module 2's real head says about simulated hours.

For each sampled hour of the record, Module 1's own live code builds the 28-feature contract state
and Module 2's own engine scores it, as `services/orchestrator/app/m2_runner.py` does live (a
two-hour stream per node). Three groups:

    observed  record hours with a synthetic wind/rain pulse on half of them
    sensing   the same, with the temporal block marked missing (telemetry lost)
    replay    every hour of the Cyclone Ditwah window, weather untouched

Needs `edl_real.onnx` (module2: python train_real.py && python export_onnx.py --real).
    python scripts/build_m2_bank.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
M2_DIR = ROOT.parent / "module2_auq_engine"
sys.path[:0] = [
    str(ROOT / "src"),
    str(M2_DIR),
    str(ROOT.parent / "module1_state_forecasting" / "src"),
    str(REPO / "packages" / "contracts" / "python"),
]

from module1 import assemble as asm  # noqa: E402
from module1.data.nasa_power import COLUMNS  # noqa: E402
from module1.live import state as live  # noqa: E402
from module3.scenario import m2_bank, record  # noqa: E402

N_OBSERVED, N_SENSING, SEED = 2400, 800, 0
HISTORY, AHEAD = 24, 6


def read_weather() -> dict[str, list[dict]]:
    out = {}
    for isl in record.ISLANDS:
        with (REPO / "data" / "raw" / "open_meteo" / f"{isl}_hourly.csv").open(newline="") as fh:
            out[isl] = [
                {k: (r[k] if k in ("island", "timestamp_lst") else float(r[k])) for k in COLUMNS}
                for r in csv.DictReader(fh)
            ]
    return out


def use_recorded_load() -> None:
    """These hours are in the record, so read their load instead of estimating it: Module 1's
    estimate is for hours after the ledger and is far too slow to run thousands of times."""
    rec = record.load()
    at = {s: i for i, s in enumerate(rec.stamps)}
    live.live_load = lambda fz, isl, stamps, temps: rec.load_kw[isl][[at[s] for s in stamps]]


def overlay(weather, i: int, peak_kmh: float, rng) -> dict[str, list[dict]]:
    """The hours around index i, with a storm of strength `peak_kmh` blowing."""
    out = {}
    for isl, rows in weather.items():
        span = [dict(r) for r in rows[i - HISTORY : i + AHEAD + 1]]
        gain = peak_kmh * rng.uniform(0.85, 1.15) / 3.6
        for r in span[HISTORY - 3 : HISTORY + 1]:
            v = max(r["wind_50m_ms"], gain + rng.normal(0, 0.5))
            r["wind_10m_ms"] *= v / max(r["wind_50m_ms"], 0.1)
            r["wind_50m_ms"] = v
            r["precip_mm_hr"] = max(r["precip_mm_hr"], 0.4 * gain * 3.6 * rng.uniform(0, 1))
        out[isl] = span
    return out


def main() -> int:
    import serve_real

    auq, card = serve_real.load_engine()
    use_recorded_load()
    weather = read_weather()
    stamps = [r["timestamp_lst"] for r in weather[record.ISLANDS[0]]]
    rng = np.random.default_rng(SEED)
    lo, hi = (stamps.index(s) for s in record.DITWAH_WINDOW)
    nodes: list[str] = []

    def score(window, now: str, sensing: bool) -> tuple[float, list]:
        inputs = live.build_inputs(window, now)
        fz = inputs["fz"]
        cur, prev = live.contract_state(fz, inputs), live.contract_state(fz, inputs, lag=1)
        mask = list(cur["quality_mask"])
        if sensing:
            for name in asm._temporal(now):  # the time-and-calendar block
                mask[cur["feature_names"].index(name)] = "QUALITY_MISSING"
        if not nodes:
            nodes.extend(f"{isl}/{asset}" for isl, asset in record.GRAPH_NODES)
        row = []
        for before, after in zip(prev["node_features"], cur["node_features"], strict=True):
            auq.reset()
            auq.score_state(before, mask)
            out = auq.score_state(after, mask)
            value_u = float(auq.uncertainty(auq.evidence(np.asarray(after, np.float32)))[0])
            row.append(
                [
                    round(value_u, 4),
                    round(float(out.epistemic_uncertainty), 4),
                    m2_bank.REASONS.index(out.trigger_reason),
                    int(out.state_class),
                    *[round(float(p), 4) for p in out.class_probabilities[:3]],
                    round(float(out.observed_fraction), 4),
                ]
            )
        wind = max(window[i][-1 - AHEAD]["wind_50m_ms"] for i in record.ISLANDS) * 3.6
        return round(float(wind), 2), row

    def sample(n: int, sensing: bool) -> list:
        rows = []
        while len(rows) < n:
            i = int(rng.integers(HISTORY, len(stamps) - AHEAD - 1))
            if lo - AHEAD <= i < hi + HISTORY:
                continue
            if rng.random() < 0.5:
                window = overlay(weather, i, float(rng.uniform(30, 100)), rng)
            else:
                window = {k: v[i - HISTORY : i + AHEAD + 1] for k, v in weather.items()}
            rows.append(score(window, stamps[i], sensing))
            if len(rows) % 100 == 0:
                print(f"  {len(rows)}/{n}", flush=True)
        return rows

    observed = sample(N_OBSERVED, False)
    sensing = sample(N_SENSING, True)
    replay = {}
    for i in range(lo, hi):
        window = {k: v[i - HISTORY : i + AHEAD + 1] for k, v in weather.items()}
        replay[stamps[i]] = score(window, stamps[i], False)[1]

    bank = {
        "meta": {
            "built_by": "scripts/build_m2_bank.py",
            "seed": SEED,
            "m2_onnx_sha256": hashlib.sha256(serve_real.MODEL_PATH.read_bytes()).hexdigest(),
            "value_threshold": float(auq.value_threshold),
            "row": [
                "value_u",
                "epistemic_uncertainty",
                "reason",
                "state_class",
                "p0",
                "p1",
                "p2",
                "observed_fraction",
            ],
        },
        "nodes": nodes,
        "observed": observed,
        "sensing": sensing,
        "replay": replay,
    }
    m2_bank.BANK_PATH.write_text(json.dumps(bank, separators=(",", ":")), encoding="utf-8")
    for name in ("observed", "sensing"):
        u = np.array([[n[1] for n in row] for _, row in bank[name]])
        fired = np.mean([any(n[2] for n in row) for _, row in bank[name]])
        print(
            f"{name}: {len(bank[name])} hours, median max-u {np.median(u.max(1)):.3f}, "
            f"trigger on any node {fired:.1%}"
        )
    print(f"wrote {m2_bank.BANK_PATH} ({m2_bank.BANK_PATH.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
