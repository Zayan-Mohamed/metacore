"""Module 2's real outputs, sampled for simulated hours.

`scripts/build_m2_bank.py` runs M2's real EDL head on M1 contract states built from the record
(calm hours, storm-overlaid hours, the Ditwah replay, and each with the temporal block lost) and
writes `m2_bank_islands.json`. The environment picks a recorded output whose wind is close to the
simulated hour's. So the gate learns on the distribution M2 really produces, not on a mock.
What is lost: hour-to-hour correlation between M2's outputs.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

import numpy as np

BANK_PATH = Path(__file__).resolve().parents[3] / "m2_bank_islands.json"
REASONS = ("none", "value", "sensing", "both")
NEIGHBOURS = 40


def decode(nodes: list[str], row: list) -> dict:
    """A stored row back into the M2 runner's message shape."""
    out = []
    for node, (value_u, u, reason, state, p0, p1, p2, of) in zip(nodes, row, strict=True):
        out.append(
            {
                "node": node,
                "value_u": value_u,
                "epistemic_uncertainty": u,
                "trigger_reason": REASONS[reason],
                "competence_drop": reason != 0,
                "state_class": state,
                "class_probabilities": [p0, p1, p2],
                "observed_fraction": of,
            }
        )
    return {"nodes": out}


@lru_cache(maxsize=1)
def load(path: str | None = None) -> dict:
    bank = json.loads(Path(path or BANK_PATH).read_text(encoding="utf-8"))
    for name in ("observed", "sensing"):
        bank[name].sort(key=lambda r: r[0])
        bank[f"{name}_wind"] = [r[0] for r in bank[name]]
    return bank


def draw(wind_kmh: float, comms_up: bool, hour: str | None, rng: np.random.Generator) -> dict:
    """M2's message for one simulated hour. `hour` is given for a replayed recorded hour."""
    bank = load()
    if comms_up and hour and hour in bank["replay"]:
        return decode(bank["nodes"], bank["replay"][hour])
    name = "observed" if comms_up else "sensing"
    rows, winds = bank[name], bank[f"{name}_wind"]
    lo = max(0, min(bisect_left(winds, wind_kmh) - NEIGHBOURS // 2, len(rows) - NEIGHBOURS))
    pick = lo + int(rng.integers(0, min(NEIGHBOURS, len(rows))))
    return decode(bank["nodes"], rows[pick][1])
