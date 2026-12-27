"""Compare the retrained gates with the simple rules on identical storms, on the four islands.

    python scripts/train_live_gate.py          # first: trains five seeds per world
    python scripts/compare_live_gate.py

Writes `artifacts/pipeline/live_islands/comparison.json` and `.md`. Surrogate twin. Every number
comes from fixed seeds, so it reproduces from the tracked checkpoints and M2 bank.

Worlds:
    main        the live situation: no SCADA
    lead_loss   the same gate; 60% of storms also take one island's lead genset (surrogate only)
    scada       a what-if: a gate trained and run WITH telemetry the islands do not have
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from module3.control import reactive
from module3.env.cyclone_env import CycloneGatingEnv
from module3.serve.storm import CONFIG_PATH, load_gate
from module3.train.evaluate import BASELINES, evaluate_policy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "pipeline" / "live_islands"
WORLDS = {  # name: (checkpoint directory, p_grid_loss, telemetry)
    "main": (OUT, 0.0, False),
    "lead_loss": (OUT, 0.6, False),  # the same gate, stress test
    "scada": (OUT / "scada", 0.0, True),
}
TRAINED = ("main", "scada")
SUITES = ("random", "burevi_like", "ditwah_like", "ditwah_2025")
SEEDS = range(5)
TEST_OFFSET = 7_000_000  # storms no training or selection run draws from


def storms(suite: str, n: int) -> list[int]:
    return [TEST_OFFSET + 10_000 * SUITES.index(suite) + i for i in range(n)]


def score(world: str, n: int) -> dict:
    ckpts, p_loss, telemetry = WORLDS[world]
    base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    base["scenario"]["p_grid_loss"] = p_loss
    base["env"]["telemetry"] = telemetry
    env = CycloneGatingEnv(base, rng=np.random.default_rng(0))
    gates = [load_gate(ckpts, s)[0] for s in SEEDS]
    thr = float(base["eval"]["threshold_u"])
    out: dict = {}
    for suite in SUITES:
        spec, seeds = (None if suite == "random" else suite), storms(suite, n)
        rows = {p: [evaluate_policy(env, p, seeds, spec, None, thr)] for p in BASELINES}
        rows["gate"] = [evaluate_policy(env, "gate", seeds, spec, m, thr) for m in gates]
        out[suite] = {
            p: {
                m: {
                    "mean": float(np.mean([r[m] for r in rs])),
                    "std": float(np.std([r[m] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                }
                for m in ("return", "served_fraction", "reject_rate", "s2_rate")
            }
            for p, rs in rows.items()
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storms", type=int, default=100, help="storms per suite")
    ap.add_argument(
        "--no-s1-shed",
        action="store_true",
        help="sensitivity: System 1 sheds nothing on the vulnerability index",
    )
    ap.add_argument("--worlds", nargs="*", default=list(WORLDS), choices=list(WORLDS))
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.no_s1_shed:
        reactive.GAIN = 0.0
    res = {w: score(w, a.storms) for w in a.worlds if (WORLDS[w][0] / "gate_seed0.pt").is_file()}
    name = "comparison_no_s1_shed" if a.no_s1_shed else "comparison"
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = [f"# Gate vs simple rules, northern-islands-v1 ({a.storms} storms per suite)", ""]
    for world, suites in res.items():
        lines += [
            f"## {world}",
            "",
            "| policy | " + " | ".join(SUITES) + " | S2 rate (random) |",
            "|---" * (len(SUITES) + 2) + "|",
        ]
        for p in suites["random"]:
            cells = [
                f"{suites[s][p]['return']['mean']:.2f}"
                + (f" +/- {suites[s][p]['return']['std']:.2f}" if p == "gate" else "")
                for s in SUITES
            ]
            lines.append(
                f"| {p} | "
                + " | ".join(cells)
                + f" | {suites['random'][p]['s2_rate']['mean']:.2f} |"
            )
        lines.append("")
    text = "\n".join(lines)
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
