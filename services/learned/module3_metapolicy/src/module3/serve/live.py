"""`decide(m1, m2, previous)`: one live hour in, a plan and a GatingDecision out.

    m1        Module 1's live step (module1.live.state.step)
    m2        Module 2's output for that hour (the orchestrator's m2_runner)
    previous  what this function returned for the hour before, or None

The gate's memory (GRU state) and its System 2 budget travel in `previous["state"]`, so this module
keeps nothing between calls. They restart together: after `episode_len` hours (the length it was
trained on), after a gap of more than `MAX_GAP_H` hours, when the hour does not move forward, or
when the gate file changes.

The islands have no SCADA, so the three SCADA inputs are marked missing and reported in
`missing_inputs`. `expected_survival_benefit` is None: it is not estimated live.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime
from pathlib import Path

import torch

from module3.control.planner import deliberative_plan
from module3.control.reactive import reactive_plan
from module3.serve.step import gate_logits
from module3.serve.storm import load_gate_file
from module3.situation import SCADA_SLOTS, describe_observation, observe, read_situation

DEFAULT_CKPT = Path(__file__).resolve().parents[3] / "artifacts/pipeline/live_islands/gate_seed0.pt"
MAX_GAP_H = 6.0


def _carried(previous: dict | None, sha: str, hour: str, episode_len: int) -> dict | None:
    """The previous hour's state if this hour continues it, else None."""
    state = (previous or {}).get("state")
    if not state or state.get("checkpoint_sha256") != sha or state.get("step", 0) >= episode_len:
        return None
    gap = datetime.fromisoformat(hour) - datetime.fromisoformat(state["hour"])
    hours = gap.total_seconds() / 3600.0
    return state if 0.0 < hours <= MAX_GAP_H else None


def decide(
    m1: dict, m2: dict | None, previous: dict | None = None, *, ckpt: Path | None = None
) -> dict:
    """Return {"plan", "decision", "observation", "missing_inputs", "action_probs", "state"}."""
    path = Path(ckpt or DEFAULT_CKPT)
    model, cfg = load_gate_file(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    sit = read_situation(m1, m2)
    total = float(cfg["env"]["budget_per_episode"])
    state = _carried(previous, sha, sit.hour, int(cfg["env"]["episode_len"]))
    if state:
        used, step, prev_a = float(state["budget_used"]), int(state["step"]), int(state["action"])
        hidden = torch.tensor(state["hidden"], dtype=torch.float32).view(1, 1, -1)
    else:
        used, step, prev_a = 0.0, 0, 0
        hidden = model.initial_state(1)
    obs = observe(sit, max(total - used, 0.0) / max(total, 1e-6))

    started = time.perf_counter()
    logits, hidden = gate_logits(model, obs, hidden, prev_a, 0.0)
    requested = int(torch.argmax(logits).item())
    exhausted = used >= total
    action = 0 if exhausted else requested
    plan = deliberative_plan(sit) if action == 1 else reactive_plan(sit)
    latency_ms = (time.perf_counter() - started) * 1000.0

    action_id = str(uuid.uuid4())
    origin = plan["origin"]
    delib = float(cfg["reward"]["deliberation_cost"]) if action == 1 else 0.0
    return {
        "plan": {
            "action_id": action_id,
            "origin": origin,
            "rationale": plan["rationale"],
            "breakers": plan["breakers"],
            "load_shed": plan["load_shed"],
            "dispatch": plan["dispatch"],
        },
        "decision": {
            "action_id": action_id,
            "chosen": origin,
            "epistemic_at_decision": sit.u_max,
            "expected_survival_benefit": None,
            "deliberation_cost": delib,
            "latency_ms": latency_ms,
            "budget_exhausted_fallback": bool(exhausted),
        },
        "observation": describe_observation(obs),
        "missing_inputs": [describe_observation(obs)[i]["name"] for i in SCADA_SLOTS],
        "action_probs": dict(
            zip(("SYSTEM1", "SYSTEM2"), torch.softmax(logits, dim=-1).tolist(), strict=True)
        ),
        "state": {
            "checkpoint_sha256": sha,
            "hour": sit.hour,
            "step": step + 1,
            "action": action,
            "budget_used": used + action,
            "budget_total": total,
            "hidden": hidden.flatten().tolist(),
        },
    }
