"""Physics and Bayesian run, R1 item 2: OASIS as a fixed-lag method, a standard reference beside the smoother.

Runs in the separate environment C:/Users/areeb/sagru-work/venv_baselines (oasis-deconv 0.3.2, torch on the CPU):

    <venv_baselines>/python ml/r1_oasis.py [--sets val external] [--procs 14]   -> results/r1_oasis.csv.gz

Per trace (native or with the evaluation noise of ml/eval.py, same seeds as everything else):
  1. `oasis.functions.deconvolve(trace, penalty=1)` on the whole trace gives the decay g, the baseline b and the
     sparsity weight lam. This is a calibration on the trace itself (no ground truth), like the smoother's EM.
  2. For every frame e: `oasisAR1` on the 256 frames ending at e (baseline removed, g and lam from step 1). The estimate at
     delay d is read from that solve: sum_k gauss(k) * s[e - d - k] over the frames the window has (k >= -d), the same
     Gaussian as the target. So the number reported for delay d uses the trace up to e only: a fixed-lag method.
OASIS's spike amplitudes are in dF/F units, not spikes, so only r is meaningful; bias and counts are not reported.
"""
import argparse
import csv
import gzip
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datasets import add_noise, load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics  # noqa: E402

DELAYS = (2, 4, 6, 8)
W, RAD, SIG = 256, 6, 1.5
FIELDS = ["variant", "seed", "eval_set", "level", "rho", "group", "ds", "r", "error", "bias", "rate", "n", "n_single", "single_mean",
          "n_burst", "burst_true", "burst_inferred"]


def work(item):
    k, x = item
    from oasis.functions import deconvolve
    from oasis.oasis_methods import oasisAR1
    g = np.exp(-0.5 * (np.arange(-RAD, RAD + 1) / SIG) ** 2)
    g /= g.sum()
    try:
        c, s, b, gam, lam = deconvolve(x, penalty=1)
        gam, lam, b = float(np.ravel(gam)[0]), float(lam), float(b)
        if not (0.0 < gam < 1.0) or not np.isfinite(lam):
            raise ValueError
    except Exception:
        gam, lam, b = 0.95, 0.0, float(np.percentile(x, 15))
    y = np.ascontiguousarray(x - b)
    n = len(y)
    out = {d: np.zeros(n, np.float32) for d in DELAYS}
    # taps for delay d: spike index e - d - k, k = -min(d, RAD) .. RAD, i.e. window positions (len - 1 - d - RAD) .. (len - 1 - d + min(d, RAD))
    for e in range(n):
        a = max(0, e - W + 1)
        _, sw = oasisAR1(y[a:e + 1], gam, lam)
        m = e + 1 - a
        for d in DELAYS:
            hi = m - 1 - d + min(d, RAD)                         # last usable position (spike index e - d + min(d, RAD))
            lo = m - 1 - d - RAD
            if hi < 0:
                continue
            kk = g[::-1]                                         # position p <-> k = (m - 1 - d) - p; g is symmetric anyway
            p0 = max(lo, 0)
            out[d][e] = float(sw[p0:hi + 1] @ kk[p0 - lo:hi - lo + 1])
    return k, out


def traces(store, nu, seed_base):
    for k, rec in enumerate(store.recs):
        if nu is not None and rec.nu >= nu:
            continue
        a = int(store.starts[k])
        x = store.x[a:a + rec.n].clone()[None]
        if nu is not None:
            gen = torch.Generator().manual_seed(seed_base + 1000 * rec.i + int(100 * nu))
            eps = torch.randn(rec.n, generator=gen)[None]
            x = add_noise(x, torch.tensor([rec.nu]), torch.tensor([float(nu)]), eps, torch.ones_like(x, dtype=torch.bool))
        yield k, x[0].numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["val", "external"])
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "r1_oasis.csv.gz"))
    a = ap.parse_args()
    rows = []
    t0 = time.time()
    with Pool(a.procs) as pool:
        for sname in a.sets:
            store = load((sname,), device="cpu")
            for nu in LEVELS:
                level = "native" if nu is None else "nu%g" % nu
                acc = {d: {} for d in DELAYS}
                for s in range(1 if nu is None else a.seeds):
                    items = sorted(traces(store, nu, noise_base(s)), key=lambda kx: -len(kx[1]))
                    res = dict(pool.imap_unordered(work, items, chunksize=1))
                    for d in DELAYS:
                        preds = []
                        for k in res:
                            tgt = store.targets["gauss"][int(store.starts[k]):int(store.starts[k]) + store.recs[k].n].numpy()
                            preds.append((res[k][d], tgt, k))
                        for gm in group_metrics(preds, store, d):
                            acc[d].setdefault(gm["group"], dict(ds=gm["ds"], r=[], rate=gm["rate"], n=gm["n"]))["r"].append(gm["r"])
                    print("%s %s noise seed %d done (%.0f s)" % (sname, level, s, time.time() - t0), flush=True)
                for d in DELAYS:
                    for grp, v in acc[d].items():
                        rows.append(dict(variant="oasis_d%d" % d, seed=0, eval_set=sname, level=level, rho=0.0, group=grp, ds=v["ds"],
                                         r=round(float(np.nanmean(v["r"])), 5), rate=round(v["rate"], 4), n=v["n"]))
                with gzip.open(a.out, "wt", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=FIELDS)
                    w.writeheader()
                    w.writerows(rows)
    print("wrote %d rows" % len(rows), flush=True)


if __name__ == "__main__":
    main()
