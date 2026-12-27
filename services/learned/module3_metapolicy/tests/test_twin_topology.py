"""M3's grid facts come from the northern-islands-v1 pin; check them against the .dss M4 solves.

M3 cannot import OpenDSS (ADR 0003). This parses the .dss text and fails if the two drift.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from module3.twin import topology as topo

DSS = (
    Path(__file__).resolve().parents[4]
    / "deterministic-core/module4_verification/src/verification/opendss/models"
    / "northern_islands_v1.dss"
)


def _entries(kind: str) -> dict[str, dict[str, str]]:
    out = {}
    for raw in DSS.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"\s*New {kind}\.(\w+)\s+(.*)", raw)
        if m:
            out[m.group(1)] = dict(re.findall(r"(\w+)=([^\s]+)", m.group(2)))
    return out


def test_nodes_are_the_eight_feeder_groups():
    assert set(topo.NODES) == {f"{p}_F{i}" for p in ("NAI", "DEL", "ANA", "ELU") for i in (1, 2)}


def test_loads_match_the_model():
    dss = {kv["Bus1"]: float(kv["kW"]) for kv in _entries("Load").values()}
    assert dss == topo.LOAD_KW


def test_lines_match_the_model():
    dss = {n: (kv["Bus1"], kv["Bus2"]) for n, kv in _entries("Line").items()}
    assert dss == {ln.name: (ln.bus1, ln.bus2) for ln in topo.LINES}


def test_no_line_joins_two_islands():
    for ln in topo.LINES:
        assert ln.bus1.split("_")[0] == ln.bus2.split("_")[0]


def test_dispatchable_units_match_the_model():
    standby = set(_entries("Generator"))
    assert standby == {u.name for u in topo.UNITS.values() if not u.grid_forming}
    assert {u.name for u in topo.UNITS.values() if u.grid_forming} == {
        "NAI_DG1",
        "DEL_DG1",
        "ANA_DG1",
        "ELU_DG1",
    }


@pytest.mark.parametrize("node,tier", [("NAI_F1", 1), ("ELU_F1", 1), ("NAI_F2", 3), ("DEL_F2", 3)])
def test_feeder_one_is_the_critical_group(node, tier):
    assert topo.PRIORITY_TIER[node] == tier
