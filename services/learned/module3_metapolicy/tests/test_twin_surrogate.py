"""The surrogate grid twin on northern-islands-v1."""

from __future__ import annotations

from module3.twin import Disturbance, LiveM4Twin, SurrogateTwin
from module3.twin.live_m4 import merge_with_overlay

twin = SurrogateTwin()
LOAD = {
    f"{p}_F{i}": kw
    for p, kw in (("NAI", 50.0), ("DEL", 60.0), ("ANA", 20.0), ("ELU", 20.0))
    for i in (1, 2)
}
HYBRID_DOWN = frozenset({"ELU_HYB_BESS", "ELU_HYB_PV", "ELU_HYB_WIND"})


def dist(**kw):
    return Disturbance(demand_kw=LOAD, base_out=HYBRID_DOWN, **kw)


def act(shed=None, dispatch=(), breakers=()):
    return {
        "origin": "SYSTEM1",
        "load_shed": [
            {"node_id": n, "shed_fraction": f, "priority_tier": 3} for n, f in (shed or {}).items()
        ],
        "dispatch": [{"node_id": n, "p_kw": 10.0, "q_kvar": 0.0} for n in dispatch],
        "breakers": [{"edge_id": e, "closed": False} for e in breakers],
    }


def test_intact_grid_is_approved_and_fully_served():
    out = twin.evaluate(act(), dist())
    assert out.approved and abs(out.served_fraction - 1.0) < 1e-9


def test_a_tripped_feeder_is_a_violation_unless_its_load_is_fully_shed():
    d = dist(tripped_lines=frozenset({"NAI_PS_F2"}))
    assert twin.evaluate(act(), d).violating_buses == ["NAI_F2"]
    assert twin.evaluate(act({"NAI_F2": 1.0}), d).approved


def test_lead_loss_with_demand_above_the_rest_collapses_that_island_only():
    out = twin.evaluate(act(), dist(lead_lost="Eluvaitivu"))  # 47 kVA against 30 kVA
    assert set(out.violating_buses) == {"ELU_F1", "ELU_F2"}
    assert "NAI_F1" in out.energized and "ELU_F1" not in out.energized
    assert twin.evaluate(act({"ELU_F2": 1.0}), dist(lead_lost="Eluvaitivu")).approved


def test_names_the_real_grid_does_not_have_are_malformed():
    assert not twin.evaluate(act({"N8": 0.1}), dist()).approved
    assert not twin.evaluate(act(dispatch=["ELU_HYB_BESS"]), dist()).approved  # ledger: down
    assert not twin.evaluate(act(breakers=["E_crit_1"]), dist()).approved


def test_dispatch_to_a_unit_the_storm_took_has_no_effect_and_is_not_malformed():
    out = twin.evaluate(act(dispatch=["NAI_DG2"]), dist(units_out=frozenset({"NAI_DG2"})))
    assert out.approved


def test_live_overlay_sends_the_damage_as_breakers_and_outages():
    d = dist(
        tripped_lines=frozenset({"NAI_PS_F2"}),
        units_out=frozenset({"NAI_DG2"}),
        hour="2025-11-28T19:00",
    )
    req = merge_with_overlay(act(dispatch=["NAI_DG2", "NAI_DG3"]), d, "a1")
    assert req["hour"] == "2025-11-28T19:00" and req["outages"] == ["NAI_DG2"]
    assert req["breakers"] == [{"edge_id": "NAI_PS_F2", "closed": False}]
    assert [c["node_id"] for c in req["dispatch"]] == ["NAI_DG3"]


def test_live_m4_refuses_what_it_cannot_represent():
    import pytest

    with pytest.raises(NotImplementedError, match="lead genset"):
        LiveM4Twin("http://127.0.0.1:1").evaluate(act(), dist(lead_lost="Nainativu"))
