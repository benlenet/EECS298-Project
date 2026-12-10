"""Physics and Bayesian run, R4 (HR6): the smoother's estimate as a second input to the GRU.

The second input at frame t is the smoother's estimate, at the model's own delay d, of the target at t - d (variant
"fam" of ml/r1_bayes.py: family parameters from the EXC training cell groups, baseline / noise / rate fitted to the trace
at hand). It uses the trace up to t only, so the combined model's delay stays d.

Running the smoother inside the training loop would take about an hour per model, so the training traces are prepared
once: K noise realisations of the whole training set (per recording: a level uniform in [0, 9], never below native, as
the recipe draws it per chunk), each with its smoother estimates at d = 4 and d = 8. Training chunks are drawn from
these (trace, estimate) pairs; everything else is the deployed recipe. Early stopping scores EXC validation with the
smoother run on each validation trace.

    python ml/r4_bayes_input.py prepare [--k 16]     -> <work>/r4_train_feats.pt
    python ml/r_run.py bay4 bay8                      trains (ml/r_run.py calls hooks() below)
    python ml/r4_bayes_input.py eval                  -> results/r_eval_r4.csv.gz (bay4, bay8, base4, base8; rows as r_eval.py)
"""
import argparse
import csv
import gzip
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
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics, summarize  # noqa: E402
from r1_bayes import calibrate_fam, dataset_names, family_params, noisy  # noqa: E402
from r_eval import GroupAcc  # noqa: E402

FEATS = os.path.join(os.path.dirname(R.DEFAULT_PROC), "r4_train_feats.pt")
DELAYS = (4, 8)


def prepare(k):
    train = load(("train",))
    fam = family_params(train, dataset_names())
    sm = S.Smoother(L=14, rho=0.0)
    dev = train.device
    g = torch.Generator(device=dev).manual_seed(20261201)
    allrec = list(range(len(train.recs)))
    X, F = [], {d: [] for d in DELAYS}
    t0 = time.time()
    for j in range(k):
        x = train.x.clone()
        nu = torch.maximum(torch.rand(len(train.recs), generator=g, device=dev) * 9.0, train.nu)
        for r, rec in enumerate(train.recs):
            a, n = int(train.starts[r]), rec.n
            eps = torch.randn(n, generator=g, device=dev)[None]
            x[a:a + n] = R.add_noise_rho(train.x[a:a + n][None], train.nu[r:r + 1], nu[r:r + 1], eps, None, getattr(train, "fs", 30.0), 0.0)[0]
        par = calibrate_fam(sm, x, train, allrec, fam)
        outs = sm.run(x, train.starts, train.lens, par, delays=DELAYS)
        X.append(x.half().cpu())
        for d in DELAYS:
            F[d].append(outs[d].half().cpu())
        print("realisation %d of %d (%.0f s)" % (j + 1, k, time.time() - t0), flush=True)
    torch.save(dict(x=torch.stack(X), f={d: torch.stack(F[d]) for d in DELAYS}), FEATS)


class FeatSampler(R.ChunkSampler):
    """Chunks of (noisy trace, smoother estimate) pairs from the prepared realisations."""

    def __init__(self, store, T, seed, x, f, x_only=False):
        super().__init__(store, T, seed)
        self.xr, self.fr, self.x_only = x.to(store.device).float(), f.to(store.device).float(), x_only

    def rbatch(self, B, nu_lo, nu_hi, kind, rho=0.0):
        st, T = self.st, self.T
        idx = torch.from_numpy(self.cpu.choice(len(st.recs), size=B, p=self.p)).to(st.device)
        j = torch.from_numpy(self.cpu.integers(0, self.xr.shape[0], size=B)).to(st.device)
        L = st.lens[idx]
        maxoff = torch.clamp(L - T, min=0).float()
        off = (torch.rand(B, generator=self.g, device=st.device) * (maxoff + 1)).long()
        t = torch.arange(T, device=st.device)[None] + off[:, None]
        valid = t < L[:, None]
        pos = st.starts[idx][:, None] + torch.minimum(t, L[:, None] - 1)
        x = self.xr[j[:, None], pos] * valid
        if not self.x_only:
            x = torch.stack([x, self.fr[j[:, None], pos] * valid], -1)
        y = torch.where(valid, st.targets[kind][pos], torch.zeros((), device=st.device))
        return x, y, valid, None, idx, pos


def run_flat(model, xin, store, keep, batch=64):
    """model on (trace, estimate) pairs given as a flat (N, 2) tensor -> {recording: prediction}."""
    out = {}
    order = sorted(keep, key=lambda k: -store.recs[k].n)
    with torch.no_grad():
        for i in range(0, len(order), batch):
            ids = order[i:i + batch]
            L = [store.recs[k].n for k in ids]
            x = torch.zeros(len(ids), max(L), xin.shape[1], device=xin.device)
            for q, k in enumerate(ids):
                a = int(store.starts[k])
                x[q, :L[q]] = xin[a:a + L[q]]
            y = model(x)
            for q, k in enumerate(ids):
                out[k] = y[q, :L[q]].float().cpu().numpy()
    return out


def val_features(val, d, sm, fam, seed_base=1234):
    """The validation traces at the recipe's five selection levels, with their smoother estimates at delay d."""
    feats = []
    for nu in R.SELECT:
        x, keep = noisy(val, nu, seed_base)
        par = calibrate_fam(sm, x, val, keep, fam)
        f = sm.run(x, val.starts, val.lens, par, delays=(d,), only=keep)[d]
        feats.append((torch.stack([x, f], -1), keep))
    return feats


def hooks(delay, stage, train, val, x_only=False):
    """Sampler and early-stopping score for ml/r_lib.train_r. x_only: the control that trains a one-input GRU on the
    same prepared noise realisations (no smoother input), to separate the effect of the fixed realisations."""
    assert stage == "B", "R4 has nothing to tune: Stage B only"
    ck = torch.load(FEATS)
    xr, fr = ck["x"], ck["f"][delay]
    if x_only:
        return dict(sampler=lambda tr, seed: FeatSampler(tr, R.RECIPE["T"], seed + 1, xr, fr, True))
    sm = S.Smoother(L=14, rho=0.0)
    feats = val_features(val, delay, sm, family_params(val, dataset_names()))
    tg = val.targets[R.KIND].cpu().numpy()

    def score_fn(model):
        med = []
        for xin, keep in feats:
            P = run_flat(model, xin, val, keep)
            s = summarize(group_metrics([(P[k], tg[int(val.starts[k]):int(val.starts[k]) + val.recs[k].n], k) for k in keep], val, delay))
            if s["n_nan"] or not np.isfinite(s["median_r"]):
                return float("-inf")
            med.append(s["median_r"])
        return float(np.mean(med))

    return dict(n_in=2, sampler=lambda tr, seed: FeatSampler(tr, R.RECIPE["T"], seed + 1, xr, fr), score_fn=score_fn)


def evaluate(sets, out):
    names = dataset_names()
    sm = S.Smoother(L=14, rho=0.0)
    models = {}
    for d in DELAYS:
        for s in (0, 1, 2):
            for v in ("bay", "base"):
                p = os.path.join(R.CK, "%s%d_s%d.pt" % (v, d, s))
                if os.path.exists(p):
                    models[(v, d, s)] = R.load_core(p).cuda().eval()
    print("models:", sorted(models), flush=True)
    rows = []
    t0 = time.time()
    for sname in sets:
        store = load((sname,))
        fam = family_params(store, names)
        tg = store.targets[R.KIND].cpu().numpy()
        for nu in LEVELS:
            level = "native" if nu is None else "nu%g" % nu
            accs = {key: GroupAcc(store, key[1]) for key in models}
            for s in range(1 if nu is None else N_SEEDS):
                x, keep = noisy(store, nu, noise_base(s))
                par = calibrate_fam(sm, x, store, keep, fam)
                outs = sm.run(x, store.starts, store.lens, par, delays=DELAYS, only=keep)
                T = {k: tg[int(store.starts[k]):int(store.starts[k]) + store.recs[k].n] for k in keep}
                for (v, d, sd), m in models.items():
                    xin = torch.stack([x, outs[d]], -1) if v == "bay" else x[:, None]
                    P = run_flat(m, xin, store, keep)
                    accs[(v, d, sd)].add([(P[k], T[k], k) for k in keep])
            for (v, d, sd), acc in accs.items():
                rows += acc.rows(dict(variant="%s%d" % (v, d), seed=sd, eval_set=sname, level=level, rho=0.0))
            print("%s %s done (%.0f s)" % (sname, level, time.time() - t0), flush=True)
            with gzip.open(out, "wt", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=R.FIELDS)
                w.writeheader()
                w.writerows(rows)
        del store
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "eval"))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--sets", nargs="+", default=["val", "external"])
    ap.add_argument("--out", default=os.path.join(R.RES, "r_eval_r4.csv.gz"))
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.k)
    else:
        evaluate(a.sets, a.out)
