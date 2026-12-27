"""Storm episodes on the real record, and the gating environment."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from module3.env import OBS_DIM, CycloneGatingEnv, describe_observation
from module3.scenario import PROFILES, generate_episode, record, sample_params
from module3.situation import SCADA_SLOTS
from module3.twin.topology import OVERHEAD_LINES

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**env):
    cfg = yaml.safe_load((ROOT / "pipeline.yaml").read_text(encoding="utf-8"))
    cfg["env"].update(env)
    return cfg


def test_hazard_and_vulnerability_match_module1s_formula():
    from module1.train import target as tgt

    rec = record.load()
    train = slice(*rec.train_range)
    for isl in record.ISLANDS:
        wind, rain = rec.wind_ms[isl], rec.rain[isl]
        ref = tgt.hazard_reference(wind[train], rain[train])
        np.testing.assert_allclose(
            record.hazard(rec, isl, wind[:500], rain[:500]), tgt.hazard(wind[:500], rain[:500], ref)
        )
    assert record.EXPOSURE == {k: tgt.EXPOSURE[k] for k in record.EXPOSURE}
    assert record.BASE_FRAGILITY == {k: tgt.BASE_FRAGILITY[k] for k in record.BASE_FRAGILITY}


def test_same_seed_same_storm():
    a = generate_episode(PROFILES["ditwah_like"], 80, np.random.default_rng(3))
    b = generate_episode(PROFILES["ditwah_like"], 80, np.random.default_rng(3))
    assert np.array_equal(a.wind, b.wind) and a.tripped == b.tripped


def test_random_storms_never_use_the_ditwah_week():
    rng = np.random.default_rng(0)
    for _ in range(200):
        ep = generate_episode(sample_params(rng), 80, rng)
        assert not any("2025-11-25" <= h < "2025-12-04" for h in ep.hours)


def test_the_ditwah_replay_is_the_recorded_weather():
    ep = generate_episode(PROFILES["ditwah_2025"], 80, np.random.default_rng(0))
    assert ep.hours[0] == "2025-11-27T00:00"
    assert 70.0 < ep.wind.max() < 80.0


def test_trips_are_permanent_and_name_real_lines():
    ep = generate_episode(PROFILES["ditwah_like"], 80, np.random.default_rng(0))
    for t in range(1, 80):
        assert ep.tripped[t - 1] <= ep.tripped[t] <= set(OVERHEAD_LINES)


def test_lead_loss_is_opt_in_and_does_not_change_the_rest_of_the_storm():
    a = generate_episode(PROFILES["ditwah_like"], 80, np.random.default_rng(3))
    b = generate_episode(
        replace(PROFILES["ditwah_like"], grid_loss_prob=1.0), 80, np.random.default_rng(3)
    )
    assert a.tripped == b.tripped and np.array_equal(a.wind, b.wind)
    assert not any(a.truth_grid_lost(t) for t in range(80))
    assert any(b.truth_grid_lost(t) for t in range(80))


def test_the_live_world_env_never_shows_scada():
    env = CycloneGatingEnv(_cfg(), rng=np.random.default_rng(0))
    obs, _ = env.reset(seed=1, options={"cyclone": "ditwah_like"})
    done = False
    while not done:
        assert all(float(obs[i]) == -1.0 for i in SCADA_SLOTS)
        obs, _, _, done, _ = env.step(1)
        if done:
            break


def test_env_shapes_and_reward_parts():
    env = CycloneGatingEnv(_cfg(), rng=np.random.default_rng(0))
    obs, _ = env.reset(seed=1)
    assert obs.shape == (OBS_DIM,) and len(describe_observation(obs)) == OBS_DIM
    assert obs.min() >= -1.0 and obs.max() <= 1.0
    _, r, term, trunc, info = env.step(0)
    parts = info["reward_parts"]
    assert r == parts["serve"] - parts["violation"] - parts["deliberation"] - parts["latency"]
    assert not term and not trunc


def test_budget_exhaustion_forces_system1():
    env = CycloneGatingEnv(_cfg(budget_per_episode=2, episode_len=10), rng=np.random.default_rng(0))
    env.reset(seed=0)
    assert [env.step(1)[4]["effective_action"] for _ in range(5)] == [1, 1, 0, 0, 0]


def test_policies_face_the_identical_storm():
    env = CycloneGatingEnv(_cfg(), rng=np.random.default_rng(0))
    env.reset(seed=7)
    w1 = env._episode.wind.copy()
    m2 = list(env._m2)
    env.step(1)
    env.reset(seed=7)
    assert np.array_equal(w1, env._episode.wind) and env._m2 == m2
