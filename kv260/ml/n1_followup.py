"""Follow-up review items on the GCaMP8 bank (all held-out, paired per cell group, 95% bootstrap over cell groups,
10,000 resamples) -> results/n1_followup.json and printed tables.

  1. GCaMP8 bank at output delay 2 and 4 frames against the deployed-delay bank (d = 8): same folds, recipe and variant
     (a), each starting from the EXC generalist at its own delay; seed-matched pairs (bank seed s vs bank seed s).
     "d holds" if the paired median difference to the d = 8 bank is >= -0.01 at native noise (the N2 adoption
     tolerance); the interval is reported alongside.
  3. GCaMP8 bank (d = 8, a) against the CASCADE-style CNN fine-tuned on the same folds with the same recipe (seed-matched)
     and against OASIS (offline AR(1), smoothed; 5 noise seeds, ml/n0_baselines.py -> results/n1_oasis_gcamp8.csv;
     paired against the bank's seed mean). Both comparators are non-causal (CNN: 31 frames ahead; OASIS: whole trace);
     the bank looks 8 frames ahead.
  4. GCaMP8 bank (trained on DS30-32, never saw GCaMP7f) against the GCaMP7f-only bank on the 4 held-out GCaMP7f cell
     groups of the gcamp7f fold (seed-matched; the GCaMP8 bank averaged over its 3 folds).
Levels: native, nu 8, and the mean over native + nu 2/4/6/8 per cell group.
usage: python ml/n1_followup.py
"""
import collections
import csv
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from n1_banks import folds, manifest  # noqa: E402

RES = os.path.join(ROOT, "results")
LEVELS = ["native", "nu2", "nu4", "nu6", "nu8"]
rng = np.random.default_rng(0)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load():
    v = {}
    with gzip.open(os.path.join(RES, "n1_eval.csv.gz"), "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["eval_set"] == "external":
                v[(r["model"], r["group"], r["level"])] = f(r["r"])
    return v


def lv_value(v, model, g, which):
    if which == "avg":
        xs = [v.get((model, g, l)) for l in LEVELS]
        xs = [x for x in xs if x is not None and np.isfinite(x)]
        return float(np.mean(xs)) if xs else np.nan
    return v.get((model, g, which), np.nan)


def stat(d):
    d = np.array([x for x in d if np.isfinite(x)])
    if len(d) < 2:
        return dict(n=int(len(d)), median=float(np.median(d)) if len(d) else None, ci=None, values=[round(x, 4) for x in d])
    b = np.median(d[rng.integers(0, len(d), (10000, len(d)))], axis=1)
    out = dict(n=int(len(d)), median=round(float(np.median(d)), 4), ci=[round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)])
    if len(d) <= 6:
        out["values"] = [round(x, 4) for x in d]
    return out


def main():
    v = load()
    man = manifest()
    fl = {h: te for h, _, _, te in folds("gcamp8", man)}
    res = {}
    # ---- 1: delay of the GCaMP8 bank ----------------------------------------------------------------------------
    for d in (2, 4):
        for which in ("native", "nu8", "avg"):
            diffs, rb, r8 = [], [], []
            for h, te in fl.items():
                for g in te:
                    xs = [lv_value(v, "gcamp8_d%d_%s_a_s%d" % (d, h, s), g, which) - lv_value(v, "gcamp8_%s_a_s%d" % (h, s), g, which) for s in (0, 1, 2)]
                    xs = [x for x in xs if np.isfinite(x)]
                    if xs:
                        diffs.append(np.mean(xs))
                        rb.append(np.nanmean([lv_value(v, "gcamp8_d%d_%s_a_s%d" % (d, h, s), g, which) for s in (0, 1, 2)]))
                        r8.append(np.nanmean([lv_value(v, "gcamp8_%s_a_s%d" % (h, s), g, which) for s in (0, 1, 2)]))
            res["delay_d%d_vs_d8_%s" % (d, which)] = dict(stat(diffs), median_r_bank=round(float(np.nanmedian(rb)), 4) if rb else None,
                                                          median_r_d8=round(float(np.nanmedian(r8)), 4) if r8 else None)
        nat = res["delay_d%d_vs_d8_native" % d]
        res["delay_d%d_holds" % d] = bool(nat["median"] is not None and nat["median"] >= -0.01)
    # ---- 3: bank vs CNN (fine-tuned, seed-matched) and vs OASIS -----------------------------------------------------
    oas = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RES, "n1_oasis_gcamp8.csv"))):
        oas[(r["group"], r["level"])].append(f(r["r"]))
    for which in ("native", "nu8", "avg"):
        dc, dce, do = [], [], []
        for h, te in fl.items():
            for g in te:
                bank = [lv_value(v, "gcamp8_%s_a_s%d" % (h, s), g, which) for s in (0, 1, 2)]
                cnn = [lv_value(v, "cnn_gcamp8_%s_s%d" % (h, s), g, which) for s in (0, 1, 2)]
                xs = [b - c for b, c in zip(bank, cnn) if np.isfinite(b) and np.isfinite(c)]
                if xs:
                    dc.append(np.mean(xs))
                ce = lv_value(v, "cnn_exc", g, which)
                if np.isfinite(ce):
                    dce.append(np.nanmean(bank) - ce)
                if which == "avg":
                    o = [np.nanmean(oas[(g, l)]) for l in LEVELS if oas.get((g, l))]
                    o = float(np.mean(o)) if o else np.nan
                else:
                    o = float(np.nanmean(oas[(g, which)])) if oas.get((g, which)) else np.nan
                if np.isfinite(o):
                    do.append(np.nanmean(bank) - o)
        res["bank_vs_cnn_finetuned_%s" % which] = stat(dc)
        res["bank_vs_cnn_exc_%s" % which] = stat(dce)
        res["bank_vs_oasis_%s" % which] = stat(do)
    # ---- 4: GCaMP8 bank vs GCaMP7f-only bank on the GCaMP7f test groups ----------------------------------------------
    (_, _, _, te7), = folds("gcamp7f", man)
    for which in ("native", "nu8", "avg"):
        d = []
        for g in sorted(te7):
            xs = []
            for s in (0, 1, 2):
                b8 = np.nanmean([lv_value(v, "gcamp8_%s_a_s%d" % (h, s), g, which) for h in fl])
                b7 = lv_value(v, "gcamp7f_DS29_a_s%d" % s, g, which)
                if np.isfinite(b8) and np.isfinite(b7):
                    xs.append(b8 - b7)
            if xs:
                d.append(np.mean(xs))
        res["gcamp8_bank_vs_gcamp7f_bank_%s" % which] = stat(d)
    json.dump(res, open(os.path.join(RES, "n1_followup.json"), "w"), indent=1)
    for k, x in res.items():
        print("%-36s %s" % (k, x))


if __name__ == "__main__":
    main()
