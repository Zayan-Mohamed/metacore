"""``value_u`` is what the control room compares with Module 2's threshold.

Needs Module 2's derived ``edl_real.onnx``; skipped where it has not been built, as in CI.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "app" / "m2_runner.py"
ISLANDS = ("Eluvaitivu", "Analaitivu", "Nainativu", "Delft-Neduntivu")


def _levels(*weather: dict) -> list[dict]:
    pytest.importorskip("opendssdirect")
    out = subprocess.run([sys.executable, str(RUNNER.with_name("storm_runner.py"))],
                         input=json.dumps({"meteorology": weather}), capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])["hours"]


def _weather(wind: float, rain: float) -> dict:
    return {"wind_50m_ms": dict.fromkeys(ISLANDS, wind),
            "precip_mm_hr": dict.fromkeys(ISLANDS, rain)}


def _run(storm: list[dict] | None = None) -> dict:
    pytest.importorskip("onnxruntime")
    if not (RUNNER.parents[2] / "learned" / "module2_auq_engine" / "edl_real.onnx").exists():
        pytest.skip("edl_real.onnx not built on this machine")
    mask = ["QUALITY_OBSERVED"] * 28
    payload = {"node_ids": ["Nainativu/bus"], "node_features": [[0.2] * 28],
               "node_features_prev": [[0.2] * 28], "quality_mask": mask}
    if storm is not None:
        payload["storm"] = storm
    out = subprocess.run([sys.executable, str(RUNNER)], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_value_u_is_reported_apart_from_the_quality_adjusted_score() -> None:
    pytest.importorskip("onnxruntime")
    if not (RUNNER.parents[2] / "learned" / "module2_auq_engine" / "edl_real.onnx").exists():
        pytest.skip("edl_real.onnx not built on this machine")
    mask = ["QUALITY_OBSERVED"] * 12 + ["QUALITY_MISSING"] * 16  # as on the live path
    payload = {"node_ids": ["Nainativu/bus"], "node_features": [[0.2] * 28],
               "node_features_prev": [[0.2] * 28], "quality_mask": mask}
    out = subprocess.run([sys.executable, str(RUNNER)], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    node = json.loads(out.stdout.strip().splitlines()[-1])["nodes"][0]
    assert 0.0 < node["value_u"] <= 1.0
    # discounting for unobserved inputs can only raise the uncertainty
    assert node["epistemic_uncertainty"] > node["value_u"]


def test_a_storm_raises_the_flag() -> None:
    out = _run(_levels(_weather(3.0, 0.0), _weather(30.0, 40.0)))
    assert out["storm_alert"] and out["hazard_level"] == "EXTREME"
    node = out["nodes"][0]
    assert node["competence_drop"] and node["trigger_reason"] in ("value", "both")


def test_calm_weather_adds_no_warning() -> None:
    calm = _run(_levels(_weather(3.0, 0.0), _weather(3.0, 0.0)))
    assert not calm["storm_alert"] and calm["hazard_level"] == "NORMAL"
    assert calm["nodes"][0]["competence_drop"] == _run()["nodes"][0]["competence_drop"]


def test_a_storm_warning_is_held_for_one_more_hour() -> None:
    out = _run(_levels(_weather(30.0, 40.0), _weather(3.0, 0.0)))
    assert out["storm_alert"] and out["hazard_level"] == "NORMAL"
    assert out["nodes"][0]["competence_drop"]
