"""System 1 (reactive, this hour) and System 2 (look-ahead) on the four islands."""

from __future__ import annotations

from helpers_live import m1_message, m2_message
from module3.control.planner import deliberative_plan
from module3.control.reactive import reactive_plan
from module3.situation import Telemetry, read_situation
from module3.twin.topology import NODES


def _sit(telemetry=None, m2=None, **kw):
    return read_situation(m1_message(**kw), m2 or m2_message(), telemetry)


def _shed(plan):
    return {c["node_id"]: c["shed_fraction"] for c in plan["load_shed"]}


def test_calm_hour_neither_path_does_anything():
    for plan in (reactive_plan(_sit()), deliberative_plan(_sit())):
        assert plan["load_shed"] == [] and plan["dispatch"] == [] and plan["breakers"] == []


def test_system1_sheds_only_non_critical_groups_above_tau():
    shed = _shed(reactive_plan(_sit(vuln=0.55)))
    assert shed and all(n.endswith("_F2") for n in shed)


def test_system1_sheds_less_when_sensing_is_lost():
    full = _shed(reactive_plan(_sit(vuln=0.5)))
    blind = _shed(reactive_plan(_sit(vuln=0.5, m2=m2_message(reason="sensing"))))
    assert blind["NAI_F2"] < full["NAI_F2"]


def test_system2_starts_standby_units_ahead_of_a_storm_and_names_only_units_in_service():
    plan = deliberative_plan(_sit(wind_ms=16.0))
    units = {d["node_id"] for d in plan["dispatch"]}
    assert {"NAI_DG2", "DEL_DG2", "ANA_DG2", "ELU_HYB_DG"} <= units
    assert "ELU_HYB_BESS" not in units and "NAI_DG1" not in units


def test_system2_sheds_what_losing_the_largest_unit_would_require():
    shed = _shed(
        deliberative_plan(
            _sit(
                wind_ms=16.0,
                load={
                    "Nainativu": 96.0,
                    "Delft-Neduntivu": 108.0,
                    "Analaitivu": 42.0,
                    "Eluvaitivu": 40.0,
                },
            )
        )
    )
    assert set(shed) == {"ELU_F2"}  # 100 kVA lead lost leaves 30 kVA against 47 kVA of demand


def test_system2_covers_a_loss_it_can_see_and_not_one_it_cannot():
    load = {"Nainativu": 96.0, "Delft-Neduntivu": 108.0, "Analaitivu": 42.0, "Eluvaitivu": 40.0}
    assert _shed(deliberative_plan(_sit(load=load))) == {}
    seen = Telemetry(lead_lost="Eluvaitivu")
    assert "ELU_F2" in _shed(deliberative_plan(_sit(telemetry=seen, load=load)))


def test_system2_sheds_a_feeder_it_knows_is_tripped():
    seen = Telemetry(tripped_lines=frozenset({"NAI_PS_F2"}))
    assert _shed(deliberative_plan(_sit(telemetry=seen)))["NAI_F2"] == 1.0


def test_plans_only_name_real_feeder_groups():
    for plan in (reactive_plan(_sit(vuln=0.9)), deliberative_plan(_sit(wind_ms=20.0, vuln=0.9))):
        assert set(_shed(plan)) <= set(NODES)
