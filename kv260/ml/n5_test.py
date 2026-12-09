"""Phase N5: SECOND USE of the EXC test split (the first was ref/final_test.py for the deployed model). Run once.

Families evaluated (all chosen on validation before this run; nothing is tuned on these numbers):
  N2  separate single-delay models SEP d = 2, 4, 16 and the plain multi-head model mh_eq (every head), seeds 0-2,
      for the delay curve on test; the deployed d = 8 model is the reference (its numbers come from the first use,
      results/final_test.json, and it is re-run here in float with seeds 0-2 only to pair the comparisons)
  N1  the exported banks (GCaMP8, interneuron, spinal; final versions, seed 0) on EXC test neurons: the cost of
      assigning an EXC neuron to the wrong bank
Protocol as ml/eval.py: native + nu 2/4/6/8, five noise seeds; float [float-sim]; per cell group means over noise seeds.
Writes results/n5_test.csv (one row per model x head x level x cell group) and results/n5_test_summary.json.
usage: python ml/n5_test.py     (refuses to run twice: delete results/n5_test.csv only with a written reason)
"""
import csv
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
from n2_multihead import CK as CK2, MHGRU, Head  # noqa: E402
from spec import SpecGRU  # noqa: E402
from spec_run import CK3  # noqa: E402

OUT = os.path.join(ROOT, "results", "n5_test.csv")
CKN1 = os.path.join(os.path.dirname(CK3), "n1")


def models():
    for seed in (0, 1, 2):
        s0 = SpecGRU(16, 1, "relu")
        s0.load_state_dict(torch.load(os.path.join(CK3, "S0_s%d.pt" % seed), map_location="cpu", weights_only=False)["state"])
        yield "sep8 (deployed family)", seed, 8, s0
        for v in ("sep2", "sep4", "sep16", "mh_eq"):
            ck = torch.load(os.path.join(CK2, "%s_s%d.pt" % (v, seed)), map_location="cpu", weights_only=False)
            m = MHGRU(ck["delays"])
            m.load_state_dict(ck["state"])
            for k, d in enumerate(ck["delays"]):
                yield v, seed, d, Head(m, k)
    for name in ("gcamp8_all_a_s0", "interneurons_all_b_s0", "spinal_all_b_s0"):
        m = SpecGRU(16, 1, "relu")
        m.load_state_dict(torch.load(os.path.join(CKN1, name + ".pt"), map_location="cpu", weights_only=False)["state"])
        yield "bank " + name, 0, 8, m


def main():
    if os.path.exists(OUT):
        raise SystemExit("%s exists: the second use of the test split has already run" % OUT)
    store = load(("test",))
    rows = []
    for name, seed, d, m in models():
        m = m.cuda().eval()
        for nu in LEVELS:
            acc = {}
            for s in range(1 if nu is None else N_SEEDS):
                with torch.no_grad():
                    preds = predict(m, store, nu, "gauss", d, noise_seed_base=noise_base(s))
                for g in group_metrics(preds, store, d):
                    acc.setdefault(g["group"], []).append((g["r"], g["error"], g["bias"]))
            for g, v in acc.items():
                rows.append(dict(model=name, seed=seed, delay=d, level="native" if nu is None else "nu%g" % nu, group=g,
                                 r=round(float(np.nanmean([x[0] for x in v])), 5), error=round(float(np.nanmean([x[1] for x in v])), 4),
                                 bias=round(float(np.nanmean([x[2] for x in v])), 4)))
        print("%-28s seed %d d=%2d done" % (name, seed, d), flush=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # summary: per model x delay x level, median over groups of the seed-mean; paired difference to sep8 (same seed)
    summ = {}
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["delay"], r["level"], r["group"]), {})[r["seed"]] = r
    keys = sorted({(r["model"], r["delay"]) for r in rows})
    rng = np.random.default_rng(0)
    for mk, d in keys:
        for lv in LEVELS:
            lvn = "native" if lv is None else "nu%g" % lv
            gs = [g for (m2, d2, l2, g) in by if m2 == mk and d2 == d and l2 == lvn]
            r = [np.mean([by[(mk, d, lvn, g)][s]["r"] for s in by[(mk, d, lvn, g)]]) for g in gs]
            b = [np.mean([by[(mk, d, lvn, g)][s]["bias"] for s in by[(mk, d, lvn, g)]]) for g in gs]
            diffs = []
            for g in gs:
                ref = by.get(("sep8 (deployed family)", 8, lvn, g), {})
                ds_ = [by[(mk, d, lvn, g)][s]["r"] - ref[s]["r"] for s in by[(mk, d, lvn, g)] if s in ref]
                if ds_:
                    diffs.append(np.mean(ds_))
            diffs = np.array([x for x in diffs if np.isfinite(x)])
            ci = (np.nan, np.nan)
            if len(diffs) > 1 and mk != "sep8 (deployed family)":
                bs = np.median(diffs[rng.integers(0, len(diffs), (10000, len(diffs)))], axis=1)
                ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
            summ["%s | d=%d | %s" % (mk, d, lvn)] = dict(n_groups=len(gs), median_r=round(float(np.nanmedian(r)), 4),
                                                         median_bias=round(float(np.nanmedian(b)), 3),
                                                         diff_vs_deployed_family=round(float(np.median(diffs)), 4) if len(diffs) else None,
                                                         diff_ci=[round(ci[0], 4), round(ci[1], 4)])
    json.dump(dict(note="second use of the EXC test split (N5); float; families chosen on validation", results=summ),
              open(os.path.join(ROOT, "results", "n5_test_summary.json"), "w"), indent=1)
    for k, v in summ.items():
        if "| native" in k or "| nu8" in k:
            print("%-48s r %.4f  bias %+.3f  vs deployed %s %s" % (k, v["median_r"], v["median_bias"], v["diff_vs_deployed_family"], v["diff_ci"]))


if __name__ == "__main__":
    main()
