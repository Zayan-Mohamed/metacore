"""Write `sample_m3_to_m4.jsonl`: example ProposedControlAction / GatingDecision pairs.

Plans from both paths along the Cyclone Ditwah replay (recorded weather, simulated damage). Module
4's `test_m3_integration.py` loads this file. Fixed ids and seed, so it reproduces.
    python scripts/make_sample.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from module3.env.cyclone_env import CycloneGatingEnv
from module3.serve.storm import CONFIG_PATH
from module3.train.evaluate import _baseline_action

OUT = Path(__file__).resolve().parents[1] / "sample_m3_to_m4.jsonl"
PAIRS = 8


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    env = CycloneGatingEnv(cfg, rng=np.random.default_rng(0))
    obs, _ = env.reset(seed=0, options={"cyclone": "ditwah_2025"})
    lines, seen, done = [], set(), False
    while not done and len(seen) < PAIRS:
        t = env._t
        action = _baseline_action("weather_rule", obs, env, 0.4)
        obs, _, _, done, info = env.step(action)
        plan = info["proposed"]
        shape = (
            plan["origin"],
            tuple(c["node_id"] for c in plan["load_shed"]),
            tuple(d["node_id"] for d in plan["dispatch"]),
        )
        if shape in seen:
            continue
        seen.add(shape)
        action_id = f"sample-{t:02d}"
        lines.append(
            {
                "action_id": action_id,
                "origin": plan["origin"],
                "breakers": plan["breakers"],
                "load_shed": plan["load_shed"],
                "dispatch": plan["dispatch"],
                "rationale": plan["rationale"],
                "schema_version": "m3-out/0.1",
                "message_type": "ProposedControlAction",
            }
        )
        lines.append(
            {
                "action_id": action_id,
                "chosen": plan["origin"],
                "epistemic_at_decision": info["epistemic_uncertainty"],
                "expected_survival_benefit": None,
                "deliberation_cost": info["reward_parts"]["deliberation"],
                "latency_ms": info["reward_parts"]["latency_ms"],
                "budget_exhausted_fallback": info["budget_exhausted_fallback"],
                "schema_version": "m3-out/0.1",
                "message_type": "GatingDecision",
            }
        )
    OUT.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8", newline="\n")
    print(f"wrote {len(lines) // 2} pairs to {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
