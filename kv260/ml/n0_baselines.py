"""Phase N0 optional baselines on the external datasets: pretrained CASCADE and OASIS (both non-causal; delay 0).

Runs in the separate venv C:/Users/areeb/sagru-work/venv_baselines (tensorflow, oasis-deconv, torch CPU), so the
project venv stays unchanged. Inputs are built exactly as ml/metrics.predict builds them (same per-recording noise
seeds, ml/datasets.add_noise), but each recording is processed on its own, unpadded: CASCADE estimates every trace's
noise level itself, and zero padding would distort that.

Models (label [float-sim]; CASCADE runs its ensemble per noise level, as its predict() does):
  cascade_global  Global_EXC_30Hz_smoothing50ms (the default 30 Hz model; Gaussian 50 ms target like ours). Trained by
                  its authors on DS03-DS20, i.e. on our EXC neurons too, so it is reported only on external datasets.
  cascade_gc8     GC8_EXC_30Hz_smoothing50ms_high_noise (GCaMP8-trained; GCaMP8 datasets only, for reference: its
                  training data include DS30-32 themselves, so it is not a held-out result either)
  oasis           oasis-deconv `deconvolve` (AR(1), offline; parameters estimated per trace), spike estimate smoothed with
                  the same Gaussian (sigma 50 ms) as the target. Its scale is arbitrary, so only r is meaningful.
Protocol (cheaper than the main N0 run, stated in the output): native + nu 2/4/6/8, one noise seed (seed 0 of
ml/eval.py), CASCADE's NaN edge frames set to 0. Rows are appended to results/n0_groups_baselines.csv (same columns as n0_groups.csv).

usage: <venv_baselines>/python ml/n0_baselines.py [--models cascade_global oasis] [--datasets DS30 DS31 ...]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import add_noise, load  # noqa: E402
from eval import LEVELS, noise_base  # noqa: E402
from metrics import group_metrics  # noqa: E402
from n0_eval import event_stats  # noqa: E402

CASCADE = r"C:\Users\areeb\sagru-work\external\Cascade"
MODELS = dict(cascade_global="Global_EXC_30Hz_smoothing50ms", cascade_gc8="GC8_EXC_30Hz_smoothing50ms_high_noise")


def traces(store, nu, seed_base):
    """Yield (k, x) per recording, x the native or noised trace exactly as ml/metrics.predict makes it."""
    for k, rec in enumerate(store.recs):
        if nu is not None and rec.nu >= nu:
            continue
        a = int(store.starts[k])
        x = store.x[a:a + rec.n].clone()[None]
        if nu is not None:
            g = torch.Generator().manual_seed(seed_base + 1000 * rec.i + int(100 * nu))
            eps = torch.randn(rec.n, generator=g)[None]
            x = add_noise(x, torch.tensor([rec.nu]), torch.tensor([float(nu)]), eps, torch.ones_like(x, dtype=torch.bool))
        yield k, x[0].numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cascade_global", "oasis"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--noise-seeds", type=int, default=1, help="noise seeds per noisy level (ml/eval.py has 5)")
    ap.add_argument("--out", default="n0_groups_baselines.csv", help="output file name in results/")
    a = ap.parse_args()
    sys.path.insert(0, CASCADE)
    store = load(("external",), device="cpu", kinds=("gauss",))
    if a.datasets:
        keep = set(a.datasets)
    else:
        keep = {r.ds for r in store.recs}
    out = os.path.join(ROOT, "results", a.out)
    fields = ["model", "set", "level", "seed", "group", "ds", "r", "mse", "error", "bias", "rate", "n",
              "n_single", "single_mean", "n_burst", "burst_true", "burst_inferred"]
    for mname in a.models:
        dss = keep & {"DS30", "DS31", "DS32"} if mname == "cascade_gc8" else keep
        if mname.startswith("cascade"):
            from cascade2p import cascade
            folder = os.path.join(CASCADE, "Pretrained_models")
            if not os.path.isdir(os.path.join(folder, MODELS[mname])):
                cascade.download_model(MODELS[mname], model_folder=folder, verbose=1)
        else:
            from oasis.functions import deconvolve
        for nu, nseed in [(nu, s) for nu in LEVELS for s in range(1 if nu is None else a.noise_seeds)]:
            t0 = time.time()
            items = [(k, x) for k, x in traces(store, nu, noise_base(nseed)) if store.recs[k].ds in dss]
            ys = {}
            if mname.startswith("cascade"):
                # batches of similar length, NaN-padded (CASCADE's noise estimate uses nanmedian and the network gives
                # NaN only in windows touching NaN, i.e. the same edge frames an unpadded trace gets); one model load
                # per batch instead of per recording
                items.sort(key=lambda kx: len(kx[1]))
                i = 0
                while i < len(items):
                    j = i + 1
                    while j < len(items) and (j + 1 - i) * len(items[j][1]) <= 1_500_000:
                        j += 1
                    T = len(items[j - 1][1])
                    arr = np.full((j - i, T), np.nan)
                    for r, (k, x) in enumerate(items[i:j]):
                        arr[r, :len(x)] = x
                    out_b = cascade.predict(MODELS[mname], arr, model_folder=folder, verbosity=0)
                    for r, (k, x) in enumerate(items[i:j]):
                        y = np.nan_to_num(out_b[r, :len(x)], nan=0.0)
                        y[len(x) - 31:] = 0.0      # an unpadded call leaves these NaN (window past the end)
                        ys[k] = y
                    # checked on 3 recordings of different length: identical to one call per recording except one frame
                    # per trace (len-32, |diff| <= 0.007 spikes; cause not found)
                    i = j
            else:
                for k, x in items:
                    c, s, b, g, lam = deconvolve(x, penalty=1)
                    ys[k] = gaussian_filter1d(np.asarray(s, float), 0.05 * 30.0)
            preds = []
            for k, _ in items:
                tgt = store.targets["gauss"][int(store.starts[k]):int(store.starts[k]) + store.recs[k].n].numpy()
                preds.append((np.asarray(ys[k], np.float32), tgt, k))
            gm = group_metrics(preds, store, 0)
            ev = event_stats(preds, store, 0)
            new = not os.path.exists(out)
            with open(out, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new:
                    w.writeheader()
                for gr in gm:
                    row = dict(model=mname, set="external", level="native" if nu is None else "nu%g" % nu, seed=nseed, **gr)
                    row.update(ev.get(gr["group"], {}))
                    w.writerow({k2: row.get(k2, "") for k2 in fields})
            print("%s seed %d %s: %d groups, median r %.4f (%.0f s)" % (mname, nseed, "native" if nu is None else "nu%g" % nu, len(gm),
                  float(np.nanmedian([g["r"] for g in gm])) if gm else float("nan"), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
