"""Train the island gates: five seeds in each trained world of `compare_live_gate.py`.

    python scripts/train_live_gate.py [--workers 5] [--worlds main scada]

Recipe: pipeline.yaml (PPO + GRU, no feedback of the unobservable previous reward, value
normalisation, no warm start). Deterministic per seed on one CPU thread.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import torch
import yaml
from compare_live_gate import TRAINED, WORLDS
from module3.serve.storm import CONFIG_PATH
from module3.train.pipeline import train_seed


def train_one(job: tuple[str, int]) -> str:
    world, seed = job
    torch.set_num_threads(1)
    out, p_loss, telemetry = WORLDS[world]
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["scenario"]["p_grid_loss"] = p_loss
    cfg["env"]["telemetry"] = telemetry
    t0 = time.time()
    model, hist, _ = train_seed(cfg, cfg["policy"]["arch"], seed, lambda *_: None)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": model.arch,
            "hidden": model.hidden,
            "config": cfg,
        },
        out / f"gate_seed{seed}.pt",
    )
    (out / f"history_seed{seed}.json").write_text(json.dumps(hist), encoding="utf-8")
    return (
        f"{world} seed {seed}: return {hist[-1]['mean_return_per_trial']:.2f}, "
        f"S2 rate {hist[-1]['s2_rate']:.2f}, {time.time() - t0:.0f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--worlds", nargs="*", default=list(TRAINED), choices=list(TRAINED))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    jobs = [(w, s) for w in a.worlds for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        for line in ex.map(train_one, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
