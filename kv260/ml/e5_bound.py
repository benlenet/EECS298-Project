"""Phase E5 pre-check (fixed before any E5 result; EXPERIMENTS.md "Fourth round E5: pre-check"): how much count |bias|
can per-neuron calibration remove at best, with the bank each neuron would actually use?

Active sensing can at best give every neuron its true scale. If even that oracle gain does not halve the count |bias|
of the bank the session uses, the active-sensing gate ("count |bias| at least halved against no calibration") cannot
pass, whatever the trigger, budget or window.
  neurons    E5's data: datasets with a native rate >= 60 Hz (E1): EXC validation neurons of DS03, DS09-16; DS28-33
  model      the metadata bank (P1), bit-exact fixed point at 30 Hz, d = 8: generalist (S0 seed 0) for EXC; GCaMP8 bank
             (variant a, seed 0) for DS28-32: the fold model that held out the neuron's dataset for DS30-32, the
             final bank gcamp8_all_a_s0 for DS28-29 (never trained on them); interneuron bank (variant b, seed 0) fold
             model that held out DS33 for DS33
  gains      none; oracle = bank reference / the neuron's true scale (E1, 30 Hz isolated-spike peak); the reference =
             median true scale of the bank's training neurons (generalist: EXC train; GCaMP8 fold: the other two
             GCaMP8 datasets; GCaMP8 final: DS30-32; interneuron fold: the other interneuron datasets);
             c120 = the same with E2's step-counting estimate at 120 Hz, 5 min, seed 0 (reference = median confident
             estimate of the bank's training neurons in the same configuration); unconfident -> gain 1
  levels     native, nu 2, nu 4 (E5's levels); five ml/eval.py noise seeds; gain applied after the noise
  verdict    per gain: median |bias| over neurons with vs without, paired median r difference; if the oracle does not
             halve |bias| at native noise, the active-sensing gate is unreachable and E5 reports the bound.
-> results/e5_bound.csv, results/e5_bound_rows.csv.gz
"""
import csv
import gzip
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
from datasets import load  # noqa: E402
from e2_downstream import predict_gain  # noqa: E402
from eval import N_SEEDS, noise_base  # noqa: E402
from final_test import FixedModule  # noqa: E402
from fixed_gru import FixedGRU  # noqa: E402
from metrics import group_metrics  # noqa: E402
from n1_banks import CK as CKN1, s0  # noqa: E402
from n1_fixed import SPEC, arrays  # noqa: E402

RES = os.path.join(ROOT, "results")
EXC_FAST = ["DS03", "DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16"]
G8 = ["DS30", "DS31", "DS32"]
INH = ["DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS33"]
LEVELS = [None, 2.0, 4.0]


def fixed_of(state):
    return FixedModule(FixedGRU(arrays({k: v.cpu() for k, v in state.items()}), SPEC)).eval()


def bank_for(ds):
    """(model id, reference datasets)"""
    if ds in EXC_FAST:
        return "S0_s0", None
    if ds in G8:
        return "gcamp8_%s_a_s0" % ds, [d for d in G8 if d != ds]
    if ds in ("DS28", "DS29"):
        return "gcamp8_all_a_s0", G8
    if ds == "DS33":
        return "interneurons_DS33_b_s0", [d for d in INH if d != "DS33"]
    raise ValueError(ds)


def main():
    ts = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    ts["sta"] = pd.to_numeric(ts.sta_amp, errors="coerce")
    t30 = ts[ts.rate.astype(str) == "30"].set_index("group")
    e2 = pd.read_csv(os.path.join(RES, "e2_neuron.csv.gz"), low_memory=False)
    e2 = e2[(e2.rate.astype(str) == "120") & (e2.estimator == "c") & (e2.minutes == 5) & (e2.seed == 0)]
    e2 = e2.assign(scale=pd.to_numeric(e2.scale, errors="coerce"))
    exc_tr = t30[(t30.split == "train") & (t30.ds <= "DS20") & (t30.sta > 0)]
    store = load(lambda r: (r["split"] == "val" and r["ds"] in EXC_FAST) or (r["split"] == "external" and r["ds"] in ["DS28", "DS29"] + G8 + ["DS33"]),
                 device="cpu")
    groups_by_model = {}
    for r in store.recs:
        groups_by_model.setdefault(bank_for(r.ds)[0], set()).add(r.group)
    rows = []
    for mid, gs in sorted(groups_by_model.items()):
        ds0 = next(r.ds for r in store.recs if r.group in gs)
        _, refds = bank_for(ds0)
        if mid == "S0_s0":
            state = s0(0).state_dict()
            ref_true = float(exc_tr.sta.median())
            ref_c = e2[(e2.split == "train") & (e2.confident == 1)].scale.median()
        else:
            state = torch.load(os.path.join(CKN1, mid + ".pt"), map_location="cpu", weights_only=False)["state"]
            ref_true = float(t30[t30.ds.isin(refds) & (t30.sta > 0)].sta.median())
            ref_c = e2[e2.ds.isin(refds) & (e2.confident == 1)].scale.median()
        model = fixed_of(state)
        sub = load(lambda r, gs=gs: r["group"] in gs and r["split"] in ("val", "external"), device="cpu")
        for cfg in ("none", "oracle", "c120"):
            gmap = {}
            for g in gs:
                for nu in LEVELS:
                    lv = "native" if nu is None else "nu%g" % nu
                    if cfg == "oracle" and g in t30.index and t30.loc[g, "sta"] > 0:
                        gmap[(g, lv)] = ref_true / float(t30.loc[g, "sta"])
                    if cfg == "c120":
                        q = e2[(e2.group == g) & (e2.level == lv) & (e2.confident == 1)].scale
                        if len(q) and q.iloc[0] > 0 and ref_c == ref_c:
                            gmap[(g, lv)] = float(ref_c / q.iloc[0])
            for nu in LEVELS:
                lv = "native" if nu is None else "nu%g" % nu
                acc = {}
                for s in range(1 if nu is None else N_SEEDS):
                    preds = predict_gain(model, sub, nu, gmap, noise_base(s))
                    for gm in group_metrics(preds, sub, 8):
                        a = acc.setdefault(gm["group"], dict(ds=gm["ds"], r=[], bias=[]))
                        a["r"].append(gm["r"])
                        a["bias"].append(gm["bias"])
                for g, a in acc.items():
                    rows.append(dict(model=mid, config=cfg, level=lv, group=g, ds=a["ds"], gain=round(gmap.get((g, lv), 1.0), 4),
                                     r=round(float(np.nanmean(a["r"])), 5), bias=round(float(np.nanmean(a["bias"])), 4)))
            print("%s %s done" % (mid, cfg), flush=True)
    with gzip.open(os.path.join(RES, "e5_bound_rows.csv.gz"), "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = pd.DataFrame(rows)
    d["cls"] = np.where(d.ds.isin(EXC_FAST), "EXC >= 60 Hz", np.where(d.ds.isin(G8), "GCaMP8", np.where(d.ds == "DS33", "DS33", "GCaMP7f / XCaMP-Gf")))
    out = []
    rng = np.random.default_rng(0)
    for (cls, lv), g in list(d.groupby(["cls", "level"])) + [(("all", lv), g) for lv, g in d.groupby("level")]:
        base = g[g.config == "none"].set_index("group")
        for cfg in ("oracle", "c120"):
            c = g[g.config == cfg].set_index("group").join(base, rsuffix="_0", how="inner")
            dr = (c.r - c.r_0).dropna().values
            bs = np.median(dr[rng.integers(0, len(dr), (10000, len(dr)))], axis=1) if len(dr) > 1 else np.array([np.nan])
            ab, ab0 = c.bias.abs().median(), c.bias_0.abs().median()
            out.append(dict(subset=cls, level=lv, config=cfg, neurons=len(c), corrected=int((c.gain != 1).sum()), absbias_none=round(ab0, 3),
                            absbias=round(ab, 3), cut=round(1 - ab / ab0, 3) if ab0 > 0 else "", dr=round(float(np.median(dr)), 4),
                            dr_lo=round(float(np.percentile(bs, 2.5)), 4), dr_hi=round(float(np.percentile(bs, 97.5)), 4)))
    pd.DataFrame(out).to_csv(os.path.join(RES, "e5_bound.csv"), index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
