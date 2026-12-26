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
