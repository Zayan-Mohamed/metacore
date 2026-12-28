"""CycloneGatingEnv - the training environment for the Meta-RL gate.

One episode = one storm, one step = one hour. At every step the gate sees the observation built by
`module3.situation` (the same code the live decision uses) and picks System 1 (0) or System 2 (1).
The chosen path proposes an action; the grid twin scores it under the storm's damage.

    storm on the record (scenario.cyclone) --> M1-shaped message --\
    M2's recorded real-head outputs (scenario.m2_bank) ------------+--> observation --> GATE
                        reward <-- twin (surrogate or live M4) <-- S1 or S2 plan <-----/

`env.telemetry: false` (the default, and the live situation) gives the gate and System 2 no SCADA.
`true` is a what-if: what the gate would be worth if the islands reported their state.

Budget: when `budget_remaining <= 0` System 1 is forced and `budget_exhausted_fallback` is
reported. That is not an agent action.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from module3.control.planner import deliberative_plan
from module3.control.reactive import reactive_plan
from module3.env.reward import RewardConfig, step_reward
from module3.scenario import m2_bank
from module3.scenario.cyclone import generate_episode, resolve_params
from module3.situation import (
    OBS_DIM,
    OBS_FIELDS,
    describe_observation,
    observe,
    read_situation,
)

__all__ = ["OBS_DIM", "OBS_FIELDS", "CycloneGatingEnv", "describe_observation"]
from module3.twin.base import Twin
from module3.twin.scoring import DEFAULT_TIER_WEIGHTS
from module3.twin.surrogate import SurrogateTwin


class CycloneGatingEnv(gym.Env):
    """Gymnasium env: observation (OBS_DIM,) float32, action Discrete(2), episode = one storm."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict, twin: Twin | None = None, rng: np.random.Generator | None = None):
        super().__init__()
        self.cfg = cfg
        env_cfg = cfg["env"]
        self.episode_len = int(env_cfg["episode_len"])
        self.budget_total = float(env_cfg["budget_per_episode"])
        self.telemetry = bool(env_cfg.get("telemetry", False))
        self.reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
        weights = {
            int(k): float(v) for k, v in (cfg.get("tier_weights") or DEFAULT_TIER_WEIGHTS).items()
        }
        self.twin: Twin = twin if twin is not None else SurrogateTwin(weights)
        self._scenario_cfg = cfg.get("scenario") or {}
        # Memory test (docs section 26): observation slots the gate is NOT shown (zeroed).
        self._hidden = sorted({int(i) for i in env_cfg.get("hide_obs", [])})
        if any(not 0 <= i < OBS_DIM for i in self._hidden):
            raise ValueError(f"env.hide_obs must be indices in 0..{OBS_DIM - 1}")
        self._rng = rng if rng is not None else np.random.default_rng(int(cfg.get("seed", 0)))

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

        self._episode = None
        self._m2: list[dict] = []
        self._sit = None
        self._t = 0
        self._budget = self.budget_total

    # ------------------------------------------------------------------ episode set-up
    def reset(self, *, seed=None, options=None):
        """Start a new storm. options={"cyclone": None | profile name | CycloneParams}."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        params = resolve_params((options or {}).get("cyclone"), self._rng, self._scenario_cfg)
        ep = self._episode = generate_episode(params, self.episode_len, self._rng)
        self._m2 = [
            m2_bank.draw(
                float(ep.wind[t]),
                bool(ep.comms_up[t]),
                ep.hours[t] if params.replay else None,
                self._rng,
            )
            for t in range(self.episode_len)
        ]
        self._t = 0
        self._budget = self.budget_total
        return self._obs(0), {
            "cyclone": params.name,
            "ood": params.ood,
            "peak_wind_kmh": params.peak_wind_kmh,
        }

    # ------------------------------------------------------------------ observation
    def _obs(self, t: int) -> np.ndarray:
        ep = self._episode
        self._sit = read_situation(
            ep.m1_message(t), self._m2[t], ep.known(t) if self.telemetry else None
        )
        obs = observe(self._sit, self._budget / max(self.budget_total, 1e-6))
        if self._hidden:
            obs[self._hidden] = 0.0
        return obs

    # ------------------------------------------------------------------ one step
    def _plan(self, action: int) -> dict:
        return deliberative_plan(self._sit) if action == 1 else reactive_plan(self._sit)

    def peek(self) -> tuple[float, float]:
        """Reward each path WOULD earn this step, without taking it (the hindsight ceiling)."""
        disturbance = self._episode.disturbance(self._t)
        return tuple(
            step_reward(self.twin.evaluate(self._plan(a), disturbance), a == 1, self.reward_cfg)[0]
            for a in (0, 1)
        )

    def step(self, action):
        t, ep, sit = self._t, self._episode, self._sit
        exhausted = self._budget <= 0
        effective = 0 if exhausted else int(action)
        proposed = self._plan(effective)
        if effective == 1:
            self._budget -= 1.0

        outcome = self.twin.evaluate(proposed, ep.disturbance(t))
        reward, parts = step_reward(outcome, effective == 1, self.reward_cfg)

        info = {
            "requested_action": int(action),
            "effective_action": effective,
            "budget_exhausted_fallback": bool(exhausted and int(action) == 1),
            "proposed": proposed,
            "approved": outcome.approved,
            "violating_buses": outcome.violating_buses,
            "served_fraction": outcome.served_fraction,
            "reward_parts": parts,
            "severity": ep.stage[t],
            "trigger_reason": sit.trigger_reason,
            "epistemic_uncertainty": sit.u_max,
            "observed_fraction": sit.observed_fraction,
            "n_tripped_truth": len(ep.tripped[t]),
            "n_units_lost_truth": len(ep.units_lost[t]),
            "grid_lost_truth": ep.truth_grid_lost(t),
            "comms_up": bool(ep.comms_up[t]),
            "twin_source": outcome.source,
        }

        self._t += 1
        truncated = self._t >= self.episode_len
        obs = np.zeros(OBS_DIM, dtype=np.float32) if truncated else self._obs(self._t)
        return obs, reward, False, truncated, info
