"""Hand-built M1 / M2 messages in the live pipeline's shapes (only the fields M3 reads)."""

from __future__ import annotations

ISLANDS = ("Nainativu", "Delft-Neduntivu", "Analaitivu", "Eluvaitivu")
HYBRID_DOWN = ["ELU_HYB_BESS", "ELU_HYB_PV", "ELU_HYB_WIND"]


def m1_message(
    hour="2026-12-27T06:00", *, wind_ms=7.0, rain=0.0, vuln=0.27, load=None, out=tuple(HYBRID_DOWN)
) -> dict:
    load = load or {
        "Nainativu": 96.0,
        "Delft-Neduntivu": 108.0,
        "Analaitivu": 42.0,
        "Eluvaitivu": 18.0,
    }
    nodes = []
    for isl in ISLANDS:
        for asset in ("bus", "diesel"):
            nodes.append(
                {
                    "id": f"{isl}/{asset}",
                    "island": isl,
                    "asset": asset,
                    "current": vuln,
                    "forecast": {"stgnn": [vuln] * 6},
                }
            )
    islands = {
        isl: {
            "load_kw": [load[isl]] * 30,
            "wind_50m_ms": [wind_ms] * 30,
            "precip_mm_hr": [rain] * 30,
        }
        for isl in ISLANDS
    }
    return {
        "issued_for": hour,
        "tau": 0.3838,
        "nodes": nodes,
        "islands": islands,
        "snapshots": [{"assets_out_of_service": list(out)}],
    }


def m2_message(*, u=0.1, reason="none", state_class=0, observed=0.43) -> dict:
    node = {
        "epistemic_uncertainty": u,
        "value_u": u / 2,
        "trigger_reason": reason,
        "competence_drop": reason != "none",
        "state_class": state_class,
        "class_probabilities": [0.9, 0.05, 0.05],
        "observed_fraction": observed,
    }
    return {"nodes": [dict(node, node=f"{i}/bus") for i in ISLANDS]}
