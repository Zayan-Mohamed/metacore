"""One observation builder, shared by training and the live decision."""

from __future__ import annotations

from helpers_live import m1_message, m2_message
from module3.situation import OBS_DIM, OBS_FIELDS, SCADA_SLOTS, Telemetry, observe, read_situation


def _obs(**kw):
    telemetry = kw.pop("telemetry", None)
    return observe(read_situation(m1_message(**kw), m2_message(), telemetry), 1.0)


def test_shape_and_range():
    obs = _obs()
    assert obs.shape == (OBS_DIM,) and len(OBS_FIELDS) == OBS_DIM
    assert obs.min() >= -1.0 and obs.max() <= 1.0


def test_scada_slots_are_marked_missing_not_zero_when_there_is_no_telemetry():
    obs = _obs()
    assert SCADA_SLOTS == (12, 13, 14)
    assert [float(obs[i]) for i in SCADA_SLOTS] == [-1.0, -1.0, -1.0]
    assert float(obs[15]) == 0.0  # scada_present


def test_a_healthy_telemetry_reading_differs_from_a_missing_one():
    obs = _obs(telemetry=Telemetry())
    assert [float(obs[i]) for i in SCADA_SLOTS] == [0.0, 1.0, 0.0]
    assert float(obs[15]) == 1.0


def test_wind_is_converted_to_kmh_and_lead_time_reflects_the_forecast():
    calm, windy = _obs(wind_ms=5.0), _obs(wind_ms=15.0)  # 18 and 54 km/h
    assert windy[18] > calm[18]
    assert float(calm[20]) == 1.0 and float(windy[20]) == 0.0


def test_capacity_drops_the_units_the_ledger_has_out_of_service():
    s = read_situation(m1_message(), m2_message())
    assert "ELU_HYB_BESS" not in s.islands["Eluvaitivu"].units
    assert "ELU_HYB_DG" in s.islands["Eluvaitivu"].units
