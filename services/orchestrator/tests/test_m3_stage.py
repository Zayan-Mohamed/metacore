"""Module 3 between M2 and M4: its plan is checked by Module 4 and its memory is carried."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from app import db, pipeline

APP = Path(__file__).resolve().parents[1] / "app"


def _snapshot():
    pytest.importorskip("opendssdirect")
    from module1.topology.snapshot import snapshot_from
    from module1.topology.spec import build_spec

    loads = {"Nainativu": 96.0, "Delft-Neduntivu": 108.0, "Analaitivu": 42.0, "Eluvaitivu": 18.0}
    return snapshot_from("2026-12-27T06:00", loads, True, build_spec(pipeline.REPO), "test")


def _m4(plan):
    env = {**os.environ, "PYTHONPATH": pipeline.PYTHONPATH}
    payload = {
        "snapshots": [_snapshot()],
        "meteorology": [
            {
                k: {i: 0.0 for i in ("Nainativu", "Delft-Neduntivu", "Analaitivu", "Eluvaitivu")}
                for k in ("wind_50m_ms", "precip_mm_hr")
            }
        ],
        "plan": plan,
    }
    out = subprocess.run(
        [sys.executable, str(APP / "m4_runner.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def _plan(node):
    return {
        "action_id": "a1",
        "origin": "SYSTEM1",
        "rationale": "test",
        "breakers": [],
        "load_shed": [{"node_id": node, "shed_fraction": 0.5, "priority_tier": 3}],
        "dispatch": [],
    }


def test_module4_checks_the_plan_beside_the_unchanged_no_action_hours():
    pytest.importorskip("module1", reason="module1 not importable")
    base, planned = _m4(None), _m4(_plan("NAI_F2"))
    assert base["plan_check"] is None
    assert planned["plan_check"]["action_id"] == "a1"
    assert planned["plan_check"]["decision"] == "DECISION_APPROVE"
    demand = {a["island"]: a["demand_kva"] for a in planned["plan_check"]["adequacy"]}
    noop = {a["island"]: a["demand_kva"] for a in planned["hours"][0]["adequacy"]}
    assert demand["Nainativu"] < noop["Nainativu"]  # the shed is applied in the read-back


def test_module4_rejects_a_plan_that_names_the_old_grid():
    assert _m4(_plan("N12"))["plan_check"]["decision"] == "DECISION_REJECT"


URL = os.environ.get("METACORE_TEST_DB_URL", "postgresql://metacore@127.0.0.1:5433/metacore_test")


@pytest.fixture()
def conn():
    psycopg = pytest.importorskip("psycopg")
    try:
        c = psycopg.connect(URL, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("no test database")
    c.execute(
        "DROP TABLE IF EXISTS gating, live_scores, grid_checks, uncertainty, forecasts, "
        "weather_fetches, runs CASCADE"
    )
    db.migrate(c)
    yield c
    c.close()


def test_the_previous_decision_is_the_latest_earlier_hour(conn):
    for hour, step in (
        ("2026-12-27T04:00", 1),
        ("2026-12-27T05:00", 2),
        ("2026-12-27T06:00", 3),
        ("2026-12-27T07:00", 4),
    ):
        run = conn.execute(
            "INSERT INTO runs (issued_for) VALUES (%s) RETURNING id", (hour,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO gating (run_id, payload) VALUES (%s, %s)",
            (run, db.Jsonb({"state": {"step": step}})),
        )
    assert pipeline.previous_gating(conn, "2026-12-27T06:00")["state"]["step"] == 2
    assert pipeline.previous_gating(conn, "2026-12-27T04:00") is None
