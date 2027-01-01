"""Multi-seed evaluation of the real-data head: baselines and robustness.

    python evaluate_real.py            # 5 seeds -> real_eval_seeds.json
    python evaluate_real.py --quick    # smoke test only

Does not change the shipped head. Labels are a constructed proxy and the OOD case is one
episode; seeds measure training luck only and add no real events.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import m1_real
import numpy as np
import torch
import train_real as tr
import yaml
from baselines import (
    DROPOUT_P,
    score_edl,
    score_mc_dropout,
    score_softmax,
    train_softmax,
)
from edl import uncertainty
from evaluate import aupr, auroc, fpr95

HERE = Path(__file__).parent
OUT = HERE / "real_eval_seeds.json"

ENSEMBLE_SIZE = 5
NOISE_SIGMAS = (0.1, 0.25, 0.5, 1.0, 2.0)
MISSING_SHARES = (0.25, 0.5, 0.75)
SPIKE_SIGMA = 10.0
DITWAH = ("2025-11-25", "2025-11-30")


def score_ensemble(members, x):
    """Deep ensemble: predictive entropy of the members' mean probability."""
    p = np.mean([score_softmax(m, x)[1] for m in members], axis=0)
    return -(p * np.log(p + 1e-9)).sum(1), p


def ood_scores(seed, epochs):
    """train_real.ood_case_study at one seed, plus the ensemble and the ablation."""
    import real_data as rd
    from eluvaitivu_decay import _operating_class

    columns = rd.PLANT_FEATURES
    nominal, decay = rd.split_plant_months(rd.read_plant_months())
    base = rd.plant_baselines(nominal)
    order = np.random.default_rng(seed).permutation(len(nominal))
    cut = int(0.75 * len(nominal))
    xtr_raw = rd.plant_month_matrix([nominal[i] for i in order[:cut]], base, columns)
    nz = tr.fit_normalizer(xtr_raw)
    xtr = nz(xtr_raw)
    xheld = nz(rd.plant_month_matrix([nominal[i] for i in order[cut:]], base, columns))
    xdecay = nz(rd.plant_month_matrix(decay, base, columns))
    weights = {"energy_rel": -0.5, "sfc_l_per_kwh": 0.3,
               "fuel_cost_rs_per_kwh": 0.2, "diesel_rel": 0.2}
    y = _operating_class(xtr_raw, list(columns), weights)

    cfg = {"lr": 2e-3, "weight_decay": 1e-5, "batch_size": 32, "kl_anneal_epochs": 50,
           "ood_reg_weight": 0.1, "ood_proxy_sigma": 4.0}
    edl_m = tr.train_edl_real(xtr, y, epochs, cfg, seed=seed)
    bare = tr.train_edl_real(xtr, y, epochs, {**cfg, "ood_reg_weight": 0.0}, seed=seed)
    soft = train_softmax(xtr, y, epochs, seed=seed)
    mc = train_softmax(xtr, y, epochs, dropout=DROPOUT_P, seed=seed)
    ens = [soft] + [train_softmax(xtr, y, epochs, seed=1000 * (seed + 1) + i)
                    for i in range(1, ENSEMBLE_SIZE)]

    out = {}
    for name, score in (("softmax", lambda a: score_softmax(soft, a)),
                        ("mc_dropout", lambda a: score_mc_dropout(mc, a)),
                        ("ensemble", lambda a: score_ensemble(ens, a)),
                        ("edl", lambda a: score_edl(edl_m, a)),
                        ("edl_no_ood_reg", lambda a: score_edl(bare, a))):
        held, dec = score(xheld)[0], score(xdecay)[0]
        out[name] = {"auroc": float(auroc(dec, held)), "aupr": float(aupr(dec, held)),
                     "fpr95": float(fpr95(dec, held))}
    return out


def edl_state(model, x, observed_fraction):
    """(u, u', probabilities) from the evidential head. u' = K / (f * S + K)."""
    with torch.no_grad():
        u, p, _ = uncertainty(model(torch.as_tensor(x)))
    u, p = u.numpy(), p.numpy()
    k = p.shape[1]
    total = k / u - k
    u_quality = k / (np.asarray(observed_fraction) * total + k)
    return u, u_quality, p


def measure(model, x, y, f, vthr, floor):
    """One condition: accuracy, both uncertainties, and how often the trigger fires."""
    u, u_quality, p = edl_state(model, x, f)
    value = u > vthr
    sensing = np.broadcast_to(np.asarray(f) < floor, value.shape)
    return {"accuracy": float((p.argmax(1) == y).mean()), "u": float(u.mean()),
            "u_quality": float(np.mean(u_quality)),
            "fires": float((value | sensing).mean())}


def robustness(model, xte, y, timestamps, f0, vthr, floor, seed):
    """Stress one head, in standardised units, on the test split.

    Only columns that vary are touched; the five electrical ones are always zero offline.
    """
    rng = np.random.default_rng(seed)
    live = np.flatnonzero(xte.std(0) > 1e-6)
    mask = m1_real.quality_mask()
    out = {"clean": measure(model, xte, y, f0, vthr, floor)}

    for sigma in NOISE_SIGMAS:
        x = xte.copy()
        x[:, live] += rng.normal(0.0, sigma, (len(x), len(live))).astype(np.float32)
        out[f"noise_{sigma}"] = measure(model, x, y, f0, vthr, floor)

    for share in MISSING_SHARES:
        # A lost reading is filled with the training mean (0 after standardising) and is
        # no longer counted as observed.
        lost = rng.choice(live, size=int(round(share * len(live))), replace=False)
        x = xte.copy()
        x[:, lost] = 0.0
        seen = sum(1 for i, q in enumerate(mask)
                   if q == "QUALITY_OBSERVED" and i not in set(lost.tolist()))
        out[f"missing_{share}"] = measure(model, x, y, seen / len(mask), vthr, floor)

    x = xte.copy()
    x[np.arange(len(x)), rng.choice(live, size=len(x))] += SPIKE_SIGMA
    out["spike"] = measure(model, x, y, f0, vthr, floor)

    day = np.array([t[:10] for t in timestamps])
    storm = (day >= DITWAH[0]) & (day <= DITWAH[1])
    for name, keep in (("ditwah_hours", storm), ("other_test_hours", ~storm)):
        out[name] = {**measure(model, xte[keep], y[keep], f0, vthr, floor),
                     "n": int(keep.sum())}
    return out


def summarise(runs):
    """Mean and standard deviation over seeds, for any nesting of dicts of numbers."""
    first = runs[0]
    if isinstance(first, dict):
        return {k: summarise([r[k] for r in runs]) for k in first}
    return {"mean": round(float(np.mean(runs)), 4),
            "std": round(float(np.std(runs, ddof=1)) if len(runs) > 1 else 0.0, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-seed evaluation of the real-data head.")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--ood-epochs", type=int, default=400)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs, args.ood_epochs = 2, 2, 20

    with open(HERE / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    train_cfg = {**cfg["train"], "batch_size": 256}
    floor = cfg["trigger"]["observed_fraction_floor"]
    far = cfg["trigger"]["value_false_alarm_rate"]

    states = m1_real.load()
    train, test = states.where("train"), states.where("test")
    stride = tr.TRAIN_STRIDE * tr.N_NODES
    keep = np.zeros(len(train.x), dtype=bool)
    for k in range(tr.N_NODES):
        keep[k::stride] = True
    xtr_raw, ytr = train.x[keep], train.y[keep]
    nz = tr.fit_normalizer(xtr_raw)
    xtr, xte = nz(xtr_raw), nz(test.x)
    weights = m1_real.class_weights(ytr)
    f0 = states.observed_fraction

    classification, ood, stress, thresholds = [], [], [], []
    started = time.perf_counter()
    for seed in range(args.seeds):
        edl_m = tr.train_edl_real(xtr, ytr, args.epochs, train_cfg, weights, seed)
        bare = tr.train_edl_real(xtr, ytr, args.epochs,
                                 {**train_cfg, "ood_reg_weight": 0.0}, weights, seed)
        soft = train_softmax(xtr, ytr, args.epochs, seed=seed)
        mc = train_softmax(xtr, ytr, args.epochs, dropout=DROPOUT_P, seed=seed)
        ens = [soft] + [train_softmax(xtr, ytr, args.epochs, seed=1000 * (seed + 1) + i)
                        for i in range(1, ENSEMBLE_SIZE)]

        methods = [
            ("softmax", lambda a, m=soft: score_softmax(m, a)),
            ("mc_dropout", lambda a, m=mc: score_mc_dropout(m, a)),
            ("ensemble", lambda a, m=ens: score_ensemble(m, a)),
            ("edl", lambda a, m=edl_m: score_edl(m, a)),
            ("edl_no_ood_reg", lambda a, m=bare: score_edl(m, a)),
        ]
        rows = tr.classification_table(methods, xte, test.y)
        classification.append({r.pop("method"): r for r in rows})

        vthr = float(np.quantile(edl_state(edl_m, xtr, f0)[0], 1.0 - far))
        thresholds.append(vthr)
        stress.append(robustness(edl_m, xte, test.y, test.timestamp, f0, vthr, floor, seed))
        ood.append(ood_scores(seed, args.ood_epochs))
        print(f"seed {seed} done ({time.perf_counter() - started:.0f}s)", flush=True)

    payload = {
        "seeds": args.seeds, "epochs": args.epochs, "ensemble_size": ENSEMBLE_SIZE,
        "n_train": int(len(xtr)), "n_test": int(len(xte)),
        "label_disclosure": m1_real.PROXY_DISCLOSURE,
        "ood_disclosure": m1_real.OOD_DISCLOSURE,
        "classification_on_real_hourly_states": summarise(classification),
        "ood_case_study": summarise(ood),
        "value_threshold": summarise(thresholds),
        "robustness_edl": summarise(stress),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"({args.out.name} written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
