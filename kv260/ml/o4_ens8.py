"""Overnight O4 8.3: GCaMP8 delay ensemble from specialist banks (EXPERIMENTS.md "O4: protocols", one attempt).

Banks: GCaMP8 leave-one-dataset-out, variant a, seeds 0-2, at d = 4, 6, 8 (ml/n1_banks.py; d = 6 trained tonight).
Ensemble: plain average of the three delay-aligned outputs, available at 8 frames:
    ens[t] = (y_d4[t-4] + y_d6[t-2] + y_d8[t]) / 3        (all three estimate target frame t - 8)
against the single d = 8 bank of the same fold and seed, on the fold's held-out dataset; native + nu 2/4/6/8, five noise
seeds (the same noise for every bank); per cell group r, error and bias (ml/metrics.group_metrics at delay 8), means
over seeds and noise seeds. [float-sim]
Gate (as HE4): mean over the five levels of the median paired r difference >= +0.01 with a bootstrap interval (10,000
resamples of cell groups) excluding 0, and no level worse than -0.005.
-> results/overnight/o4_ens8.csv (per level), o4_ens8.json
usage: python ml/o4_ens8.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics, predict  # noqa: E402
from n1_banks import CK, by_groups, folds, manifest  # noqa: E402
from spec import SpecGRU  # noqa: E402

RES = os.path.join(ROOT, "results", "overnight")
NAME = {4: "gcamp8_d4_%s_a_s%d", 6: "gcamp8_d6_%s_a_s%d", 8: "gcamp8_%s_a_s%d"}


def bank(mid):
    m = SpecGRU(16, 1, "relu")
    m.load_state_dict(torch.load(os.path.join(CK, mid + ".pt"), map_location="cpu", weights_only=False)["state"])
    return m.cuda().eval()


def main():
    man = manifest()
    acc = {}                                                # (level, group) -> dict of lists
    for heldout, tr, va, te in folds("gcamp8", man):
        test = load(by_groups(te), kinds=("gauss",))
        for seed in (0, 1, 2):
            ms = {d: bank(NAME[d] % (heldout, seed)) for d in (4, 6, 8)}
            for nu in LEVELS:
                lv = "native" if nu is None else "nu%g" % nu
                for s in range(1 if nu is None else N_SEEDS):
                    with torch.no_grad():
                        P = {d: predict(ms[d], test, nu, "gauss", 8, noise_seed_base=noise_base(s)) for d in (4, 6, 8)}
                    ens = []
                    for (p4, t, k), (p6, _, k6), (p8, _, k8) in zip(P[4], P[6], P[8]):
                        assert k == k6 == k8
                        e = np.zeros_like(p8)
                        e[4:] = (p4[:-4] + p6[2:-2] + p8[4:]) / 3.0
                        ens.append((e, t, k))
                    for name, preds in (("bank", P[8]), ("ens", ens)):
                        for g in group_metrics(preds, test, 8):
                            a = acc.setdefault((lv, g["group"]), dict(ds=g["ds"]))
                            for f in ("r", "bias", "error"):
                                a.setdefault(name + "_" + f, []).append(g[f])
            print("fold %s seed %d done" % (heldout, seed), flush=True)
    levels = ["native", "nu2", "nu4", "nu6", "nu8"]
    groups = sorted({g for _, g in acc})
    D = np.full((len(levels), len(groups)), np.nan)
    rows = []
    for i, lv in enumerate(levels):
        rb, re_, bb, be = [], [], [], []
        for j, g in enumerate(groups):
            a = acc.get((lv, g))
            if a is None:
                continue
            D[i, j] = np.nanmean(a["ens_r"]) - np.nanmean(a["bank_r"])
            rb.append(np.nanmean(a["bank_r"])); re_.append(np.nanmean(a["ens_r"]))
            bb.append(np.nanmean(a["bank_bias"])); be.append(np.nanmean(a["ens_bias"]))
        rows.append(dict(level=lv, n=int(np.isfinite(D[i]).sum()), median_r_bank_d8=round(float(np.nanmedian(rb)), 4),
                         median_r_ens=round(float(np.nanmedian(re_)), 4), median_bias_bank=round(float(np.nanmedian(bb)), 4),
                         median_bias_ens=round(float(np.nanmedian(be)), 4), median_paired_d_r=round(float(np.nanmedian(D[i])), 4)))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(groups), (10000, len(groups)))
    bs = np.stack([np.nanmedian(D[i][idx], axis=1) for i in range(len(levels))])           # [level][boot]
    for i, r in enumerate(rows):
        r["lo"], r["hi"] = round(float(np.percentile(bs[i], 2.5)), 4), round(float(np.percentile(bs[i], 97.5)), 4)
    mean_d = float(np.mean([r["median_paired_d_r"] for r in rows]))
    lo, hi = float(np.percentile(bs.mean(0), 2.5)), float(np.percentile(bs.mean(0), 97.5))
    worst = min(r["median_paired_d_r"] for r in rows)
    verdict = dict(mean_over_levels=round(mean_d, 4), ci=[round(lo, 4), round(hi, 4)], worst_level=round(worst, 4), groups=len(groups),
                   gate_pass=bool(mean_d >= 0.01 and lo > 0 and worst >= -0.005))
    import csv
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "o4_ens8.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(verdict, open(os.path.join(RES, "o4_ens8.json"), "w"), indent=1)
    for r in rows:
        print(r)
    print(json.dumps(verdict))


if __name__ == "__main__":
    main()
