"""LiveM4Twin - evaluates an action on the REAL M4 firewall through the gateway.

It talks HTTP to `POST {base_url}/api/module4/verify` (plain mode, Check A), so M3 never imports
OpenDSS (ADR 0003). M4 is asked about the same recorded hour, with the storm's damage sent the way
the endpoint accepts it: lost units as `outages`, damaged lines as open breakers.

A lost lead genset cannot be represented (it is M4's stiff source), so it raises.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .base import Disturbance, TwinOutcome
from .scoring import DEFAULT_TIER_WEIGHTS, priority_weighted_served, shed_fractions
from .topology import FEEDERS, NODES

# A bus below this per-unit voltage is treated as not serving load.
SERVED_V_MIN_PU = 0.95


def merge_with_overlay(action: dict, disturbance: Disturbance, action_id: str) -> dict:
    """Combine the policy's action with the storm's damage into one verify request.

    A damaged line stays open whatever the policy says. A dispatch to a unit the storm took is
    dropped: the unit would not start, which is not the same as a malformed command.
    """
    tripped = sorted(disturbance.tripped_lines)
    breakers = [{"edge_id": ln, "closed": False} for ln in tripped] + [
        {"edge_id": b["edge_id"], "closed": bool(b["closed"])}
        for b in (action.get("breakers") or [])
        if b["edge_id"] not in tripped
    ]
    request = {
        "action_id": action_id,
        "origin": str(action.get("origin", "SYSTEM1")),
        "rationale": str(action.get("rationale", "")),
        "breakers": breakers,
        "load_shed": [
            {
                "node_id": c["node_id"],
                "shed_fraction": float(c["shed_fraction"]),
                "priority_tier": int(c.get("priority_tier", 3)),
            }
            for c in (action.get("load_shed") or [])
        ],
        "dispatch": [
            {
                "node_id": d["node_id"],
                "p_kw": float(d["p_kw"]),
                "q_kvar": float(d.get("q_kvar", 0.0)),
            }
            for d in (action.get("dispatch") or [])
            if d["node_id"] not in disturbance.units_out
        ],
        "outages": sorted(disturbance.units_out),
        "mode": "plain",
    }
    if disturbance.hour:
        request["hour"] = disturbance.hour
    return request


class LiveM4Twin:
    """Implements the `Twin` protocol against a running gateway."""

    def __init__(
        self, base_url: str = "http://127.0.0.1:8000", timeout_s: float = 30.0, tier_weights=None
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.tier_weights = dict(tier_weights or DEFAULT_TIER_WEIGHTS)
        self._n = 0

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/api/module4/verify",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:  # gateway down, wrong port, ...
            raise ConnectionError(
                f"live M4 not reachable at {self.base_url} ({exc}). Start the gateway: "
                "uv run uvicorn gateway.main:app --app-dir services/gateway --port 8000"
            ) from exc

    def evaluate(self, action: dict, disturbance: Disturbance) -> TwinOutcome:
        if disturbance.lead_lost:
            raise NotImplementedError(
                "The real M4 cannot represent a lost lead genset (it is its stiff source). "
                "Evaluate with p_grid_loss=0."
            )
        self._n += 1
        resp = self._post(merge_with_overlay(action, disturbance, f"m3-live-{self._n:07d}"))
        approved = resp["decision"] == "DECISION_APPROVE"
        inadequate = {a["island"] for a in resp.get("adequacy", []) if a["status"] == "INADEQUATE"}
        violating = {v["element_id"].upper() for v in resp.get("violations", [])}
        for isl in inadequate:  # report the feeders, as the surrogate does
            violating |= set(FEEDERS[isl])
        voltages = {b["bus_name"].upper(): float(b["voltage_pu"]) for b in resp.get("buses", [])}
        dead = {n for isl in inadequate for n in FEEDERS[isl]}
        energized = frozenset(
            n for n in NODES if voltages.get(n, 0.0) >= SERVED_V_MIN_PU and n not in dead
        )
        served = priority_weighted_served(
            shed_fractions(action), energized, self.tier_weights, disturbance.demand_kw
        )
        return TwinOutcome(
            approved=approved,
            violating_buses=[n for n in NODES if n in violating] or sorted(violating),
            served_fraction=served,
            energized=energized,
            latency_ms=float(resp.get("solve_latency_ms", 0.0)),
            source="live_m4",
            detail={"violations": resp.get("violations", [])},
        )
