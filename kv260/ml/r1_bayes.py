"""Physics and Bayesian run, R1: the fixed-lag smoother on EXC validation and the held-out datasets (HR3, R2 item 4).

    python ml/r1_bayes.py [--sets val external] [--variants fam self] [--seeds 5] [--rho 0]
        -> results/r1_bayes.csv.gz (rows as ml/r_eval.py), results/r1_bayes_params.csv

Variants (ml/r_smoother.py is the model; no ground truth of the evaluated data is used by either):
  fam    (a) decay, onset shift, spike amplitude and starting rate of the recording's indicator family, fitted on the EXC
         training cell groups (results/r_kernels.json); an indicator that is not in the training set gets the pooled
         ("all") values. Baseline, noise and rate are then fitted to each trace by 3 EM steps.
  self   (b) self-calibration: amplitude and rate per cell group, baseline and noise per recording, by EM on the traces
         alone, from 6 starts (amplitude 0.5, 1, 2 times the pooled value; decay 0.5 s or 1.5 s; pooled onset shift), 8 EM
         steps each on at most `--cal-frames` frames per cell group; the start with the highest likelihood is kept.
Each variant gives estimates at d = 2..8 from one run. Also written: the aligned average of its d = 2, 4, 6 estimates
("<variant>_avg246", delay 6), for R2 item 4.
Noise: the levels and seeds of ml/eval.py; every noisy trace is calibrated on itself.
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402
import r_smoother as S  # noqa: E402
from datasets import load  # noqa: E402
from eval import LEVELS, noise_base  # noqa: E402
from r_eval import GroupAcc  # noqa: E402
from r_kernels import family_of  # noqa: E402

DELAYS = (2, 3, 4, 5, 6, 7, 8)
KERN = json.load(open(os.path.join(R.RES, "r_kernels.json")))["families"]


def dataset_names():
    with open(os.path.join(R.DEFAULT_PROC, "manifest.json")) as f:
        return {r["i"]: r["dataset"] for r in json.load(f)["recordings"]}


def noisy(store, nu, seed_base, rho=0.0):
    """The traces of a store with evaluation noise, as ml/metrics.predict makes them (same seeds, same rule).
    Returns the flat tensor and the list of recordings that take part in this level."""
    x = store.x.clone()
    keep = []
    for k, rec in enumerate(store.recs):
        if nu is None:
            keep.append(k)
            continue
        if rec.nu >= nu:
            continue
        keep.append(k)
        a, n = int(store.starts[k]), rec.n
        g = torch.Generator(device=x.device).manual_seed(seed_base + 1000 * rec.i + int(100 * nu))
        eps = torch.randn(n, generator=g, device=x.device)[None]
        base = torch.tensor([rec.nu], device=x.device)
        x[a:a + n] = R.add_noise_rho(store.x[a:a + n][None], base, torch.full_like(base, float(nu)), eps, None, getattr(store, "fs", 30.0), rho)[0]
    return x, keep


def family_params(store, names):
    """Per recording: (gamma, shift, A, rate, family used)."""
    out = []
    for rec in store.recs:
        fam = family_of(names[rec.i])
        fam = fam if fam in KERN else "all"
        a = KERN[fam]["ar1"]
        out.append((a["gamma"], a["shift"], a["A"], KERN[fam]["rate"], fam))
    return out


def calibrate_fam(sm, x, store, keep, fam):
    par = S.init_params(x, store.starts, store.lens, [f[0] for f in fam], [f[1] for f in fam], [f[2] for f in fam], [f[3] for f in fam])
    grp = torch.arange(len(store.recs), device=x.device)
    par, _ = S.fit(sm, x, store.starts, store.lens, par, grp, {"b", "sig", "lam"}, 3, only=keep)
    return par


def calibrate_self(sm, x, store, keep, cal_frames):
    dev = x.device
    groups = sorted({r.group for r in store.recs})
    gid = torch.tensor([groups.index(r.group) for r in store.recs], device=dev)
    used, frames = [], {}
    for k in keep:                                              # at most cal_frames frames per cell group for the fit
        g = store.recs[k].group
        if frames.get(g, 0) < cal_frames:
            used.append(k)
            frames[g] = frames.get(g, 0) + store.recs[k].n
    allp = KERN["all"]["ar1"]
    best_par, best_ll = None, None
    for tau in (0.5, 1.5):
        for mult in (0.5, 1.0, 2.0):
            par = S.init_params(x, store.starts, store.lens, float(np.exp(-1.0 / (30.0 * tau))), allp["shift"], mult * allp["A"], KERN["all"]["rate"])
            par, ll = S.fit(sm, x, store.starts, store.lens, par, gid, {"A", "b", "sig", "lam"}, 8, only=used)
            llg = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gid, ll)[gid]
            if best_par is None:
                best_par, best_ll = par, llg
            else:
                better = llg > best_ll
                best_par = {k: torch.where(better, par[k], best_par[k]) for k in par}
                best_ll = torch.maximum(llg, best_ll)
    # baseline and noise of the recordings that were not part of the fit
    rest = [k for k in keep if k not in set(used)]
    if rest:
        best_par, _ = S.fit(sm, x, store.starts, store.lens, best_par, torch.arange(len(store.recs), device=dev), {"b", "sig"}, 2, only=rest)
    return best_par


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["val", "external"])
    ap.add_argument("--variants", nargs="+", default=["fam", "self"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rho", type=float, default=0.0, help="noise law assumed by the smoother (0: shot-like, 1: constant)")
    ap.add_argument("--cal-frames", type=int, default=5400)
    ap.add_argument("--out", default=os.path.join(R.RES, "r1_bayes.csv.gz"))
    a = ap.parse_args()
    names = dataset_names()
    sm = S.Smoother(L=14, rho=a.rho)
    rows, prow = [], []
    t0 = time.time()
    for sname in a.sets:
        store = load((sname,))
        fam = family_params(store, names)
        for nu in LEVELS:
            level = "native" if nu is None else "nu%g" % nu
            accs = {}
            for s in range(1 if nu is None else a.seeds):
                x, keep = noisy(store, nu, noise_base(s))
                for v in a.variants:
                    par = calibrate_fam(sm, x, store, keep, fam) if v == "fam" else calibrate_self(sm, x, store, keep, a.cal_frames)
                    outs = sm.run(x, store.starts, store.lens, par, delays=DELAYS, only=keep)
                    P = {}
                    for d in DELAYS:
                        o = outs[d].cpu().numpy()
                        P[d] = {k: o[int(store.starts[k]):int(store.starts[k]) + store.recs[k].n] for k in keep}
                    tg = store.targets[R.KIND].cpu().numpy()
                    T = {k: tg[int(store.starts[k]):int(store.starts[k]) + store.recs[k].n] for k in keep}
                    for d in DELAYS:
                        accs.setdefault(("bay_%s" % v, d), GroupAcc(store, d)).add([(P[d][k], T[k], k) for k in keep])
                    al = R.align({"d%d" % d: P[d] for d in (2, 4, 6)}, [("d%d" % d, d, 1.0) for d in (2, 4, 6)], 6)
                    accs.setdefault(("bay_%s_avg246" % v, 6), GroupAcc(store, 6)).add([(al[k], T[k], k) for k in keep])
                    if s == 0:
                        for k in keep:
                            rec = store.recs[k]
                            prow.append(dict(eval_set=sname, level=level, variant=v, ds=rec.ds, group=rec.group, rec=rec.i, family=fam[k][4],
                                             gamma=round(float(par["gamma"][k]), 5), shift=int(par["shift"][k]), A=round(float(par["A"][k]), 4),
                                             b=round(float(par["b"][k]), 4), sig=round(float(par["sig"][k]), 4), lam=round(float(par["lam"][k]), 5)))
                print("%s %s noise seed %d done (%.0f s)" % (sname, level, s, time.time() - t0), flush=True)
            for (v, d), acc in accs.items():
                name = v if v.endswith("avg246") else "%s_d%d" % (v, d)
                rows += acc.rows(dict(variant=name, seed=0, eval_set=sname, level=level, rho=0.0))
            with gzip.open(a.out, "wt", newline="") as fh:        # rewritten after every level, so a stop loses little
                w = csv.DictWriter(fh, fieldnames=R.FIELDS)
                w.writeheader()
                w.writerows(rows)
        del store
        torch.cuda.empty_cache()
    with open(a.out.replace(".csv.gz", "_params.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prow[0].keys()))
        w.writeheader()
        w.writerows(prow)
    print("wrote %d rows" % len(rows), flush=True)


if __name__ == "__main__":
    main()
