"""decide(m1, m2, previous): one live hour in, a plan and a GatingDecision out."""

from __future__ import annotations

import json

import pytest
import torch
import yaml
from helpers_live import m1_message, m2_message
from module3.policy.recurrent_gate import RecurrentGate
from module3.serve.live import DEFAULT_CKPT, decide
from module3.serve.storm import CONFIG_PATH


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    torch.manual_seed(0)
    model = RecurrentGate(hidden=8, feedback=False)
    path = tmp_path_factory.mktemp("gate") / "deployed.pt"
    torch.save({"state_dict": model.state_dict(), "arch": "gru", "hidden": 8, "config": cfg}, path)
    return path


def _run(ckpt, hour="2026-12-27T06:00", previous=None, **kw):
    return decide(m1_message(hour, **kw), m2_message(), previous, ckpt=ckpt)


def test_plan_and_decision_share_an_id_and_match_the_contract(ckpt):
    out = _run(ckpt)
    plan, dec = out["plan"], out["decision"]
    assert set(plan) == {"action_id", "origin", "rationale", "breakers", "load_shed", "dispatch"}
    assert plan["action_id"] == dec["action_id"]
    assert dec["chosen"] == plan["origin"]
    assert dec["epistemic_at_decision"] == pytest.approx(0.1)
    assert dec["expected_survival_benefit"] is None  # not estimated live, so not reported as 0
    assert dec["latency_ms"] > 0 and dec["budget_exhausted_fallback"] is False
    assert out["missing_inputs"] == [
        "tripped_visible",
        "gen_available_visible",
        "lead_lost_visible",
    ]
    json.dumps(out)


def test_the_gru_memory_is_carried_in_previous(ckpt):
    first = _run(ckpt)
    second = _run(ckpt, "2026-12-27T07:00", json.loads(json.dumps(first)))
    fresh = _run(ckpt, "2026-12-27T07:00")
    assert second["state"]["step"] == 2 and fresh["state"]["step"] == 1
    assert second["state"]["hidden"] != fresh["state"]["hidden"]


@pytest.mark.parametrize("hour", ["2026-12-27T06:00", "2026-12-27T05:00", "2026-12-27T20:00"])
def test_memory_restarts_on_a_repeat_an_earlier_hour_or_a_long_gap(ckpt, hour):
    first = _run(ckpt)
    assert _run(ckpt, hour, first)["state"]["step"] == 1


def test_memory_restarts_for_a_different_gate(ckpt):
    first = _run(ckpt)
    first["state"]["checkpoint_sha256"] = "other"
    assert _run(ckpt, "2026-12-27T07:00", first)["state"]["step"] == 1


def test_an_exhausted_budget_forces_system1(ckpt):
    first = _run(ckpt)
    first["state"]["budget_used"] = 10_000
    out = _run(ckpt, "2026-12-27T07:00", first)
    assert out["plan"]["origin"] == "SYSTEM1"


def test_no_module2_output_is_an_error_not_a_guess(ckpt):
    with pytest.raises(ValueError, match="Module 2"):
        decide(m1_message(), None, None, ckpt=ckpt)


@pytest.mark.skipif(not DEFAULT_CKPT.is_file(), reason="no deployed gate")
def test_the_deployed_gate_loads_and_decides():
    out = decide(m1_message(), m2_message(), None)
    assert out["plan"]["origin"] in ("SYSTEM1", "SYSTEM2")
