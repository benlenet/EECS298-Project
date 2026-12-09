"""200 ms bank test (user request, 2026-11-30): is the team model's lead on its own metric (target smoothed with
sigma = 200 ms) on the fast indicators just the training target?

Fixed before the run (EXPERIMENTS.md "200 ms bank test: protocol"):
  model      our GCaMP8 bank recipe unchanged (ml/n1_banks.py: fine-tune of the generalist S0, variant a, 4,000
             iterations, lr 2e-3, early stopping on the fold's validation groups, d = 8) except the target: Gaussian
             sigma = 200 ms instead of 50 ms (for training and for the early-stopping score); leave one GCaMP8 dataset
             out (3 folds), seeds 0-2
  comparison ml/teamcmp.py's common-ground protocol, fast-indicator neurons only: GCaMP8s (DS32, 38 neurons; the fold
             model that held out DS32) and XCaMP-Gf (DS28, 8 neurons; the fold model that held out DS30, as in
             teamcmp); the team's metric (per-recording r, mean per neuron, median) at sigma 200 ms and 50 ms, native
             noise and nu 4 / 8; paired per neuron against the team model retrained at 267 ms (and at its own 100 ms)
             and against our 50 ms GCaMP8 bank; 10,000-resample bootstrap
  outcome    "the lead is the training target" if the 200 ms bank is at least level with the team model at 267 ms on
             sigma 200 ms at native noise (paired interval reaching or above 0) on GCaMP8s; one attempt.
-> ckpt/n1/gcamp8t200_<heldout>_a_s<seed>.pt, results/t200_bank.csv
usage: python ml/t200_bank.py --team-preds <npz> --team-s005 <dir>
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import load, make_target  # noqa: E402
from eval import noise_base  # noqa: E402
from metrics import predict  # noqa: E402
from n1_banks import CK, RECIPE, by_groups, folds, manifest, s0  # noqa: E402
from spec import SpecGRU  # noqa: E402
from spec_run import fit  # noqa: E402
from teamcmp import LEVELS, rec_r, team_id  # noqa: E402

RES = os.path.join(ROOT, "results")
FAST = {"DS32": ("GCaMP8s", "DS32"), "DS28": ("XCaMP-Gf", "DS30")}       # dataset -> (label, fold whose model is used)


def train():
    man = manifest()
    for heldout, tr, va, te in folds("gcamp8", man):
        trn = load(by_groups(tr), smoothing=0.2, kinds=("gauss",))
        val = load(by_groups(va), smoothing=0.2, kinds=("gauss",))
        for seed in (0, 1, 2):
            path = os.path.join(CK, "gcamp8t200_%s_a_s%d.pt" % (heldout, seed))
            if os.path.exists(path):
                continue
            m = s0(seed).cuda()
            info = fit(m, trn, val, "all", spec="all", seed=seed, **RECIPE)
            torch.save(dict(state=m.state_dict(), heldout=heldout, seed=seed, target_sigma_ms=200, info=info), path)
            print("gcamp8t200_%s_a_s%d: %d it, val score %.4f -> %.4f" % (heldout, seed, info["iters"], info["start_score"], info["best_score"]), flush=True)


def bank(mid):
    m = SpecGRU(16, 1, "relu")
    m.load_state_dict(torch.load(os.path.join(CK, mid + ".pt"), map_location="cpu", weights_only=False)["state"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-preds", required=True)
    ap.add_argument("--team-s005", required=True)
    a = ap.parse_args()
    train()
    st = load(lambda r: r["split"] == "external" and r["ds"] in FAST, kinds=("gauss",))
    tg = {}
    for k, r in enumerate(st.recs):
        a0 = int(st.starts[k])
        s = st.s[a0:a0 + r.n].cpu().numpy()
        tg[k] = {50: make_target(s, "gauss", 0.05), 200: make_target(s, "gauss", 0.2)}
    rows = []
    for name, fmt in (("ours: GCaMP8 bank, 200 ms target", "gcamp8t200_%s_a_s%d"), ("ours: GCaMP8 bank, 50 ms target", "gcamp8_%s_a_s%d")):
        for seed in (0, 1, 2):
            for nu in LEVELS:
                lv = "native" if nu is None else "nu%g" % nu
                preds = {}
                for ds, (_, fold) in FAST.items():
                    m = bank(fmt % (fold, seed)).cuda().eval()
                    with torch.no_grad():
                        for y, _, k in predict(m, st, nu, "gauss", 0, noise_seed_base=noise_base(0)):
                            if st.recs[k].ds == ds:
                                preds[k] = y
                for sg in (50, 200):
                    per = {}
                    for k, p in preds.items():
                        v = rec_r(p, tg[k][sg], 8)
                        if v == v:
                            per.setdefault(team_id(st.recs[k].group), []).append(v)
                    for (ds, stem), v in per.items():
                        rows.append(dict(model=name, delay_ms=267, seed=seed, level=lv, sigma_ms=sg, ds=ds, neuron=stem, r=float(np.mean(v))))
    # the team model's rows on the same neurons, from ml/teamcmp.py's output
    t = pd.read_csv(os.path.join(RES, "teamcmp_rows.csv.gz"))
    t = t[t.model.str.startswith("team") & t.ds.isin(list(FAST))]
    d = pd.concat([pd.DataFrame(rows), t], ignore_index=True)
    d["cat"] = d.ds.map(lambda x: FAST[x][0])
    g = d.groupby(["model", "delay_ms", "level", "sigma_ms", "cat", "neuron"]).r.mean().reset_index()
    rng = np.random.default_rng(0)
    out = []
    for (lv, sg, cat), x in g.groupby(["level", "sigma_ms", "cat"]):
        med = {(m, D): float(v.r.median()) for (m, D), v in x.groupby(["model", "delay_ms"])}
        A = x[x.model == "ours: GCaMP8 bank, 200 ms target"].set_index("neuron").r
        for bname, bD in (("team: GRU H16 (their recipe)", 267), ("team: GRU H16 (their recipe)", 100), ("ours: GCaMP8 bank, 50 ms target", 267)):
            Bv = x[(x.model == bname) & (x.delay_ms == bD)].set_index("neuron").r
            j = (A - Bv).dropna().values
            if len(j) < 3:
                continue
            bs = np.median(j[rng.integers(0, len(j), (10000, len(j)))], axis=1)
            out.append(dict(level=lv, sigma_ms=sg, cat=cat, vs="%s (%d ms)" % (bname, bD), n=len(j),
                            r_200bank=round(med[("ours: GCaMP8 bank, 200 ms target", 267)], 4), r_other=round(med[(bname, bD)], 4),
                            diff=round(float(np.median(j)), 4), lo=round(float(np.percentile(bs, 2.5)), 4), hi=round(float(np.percentile(bs, 97.5)), 4)))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(RES, "t200_bank.csv"), index=False)
    pd.set_option("display.width", 220)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
