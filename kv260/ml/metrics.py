"""Evaluation shared by every phase: per-cell-group Pearson r, MSE, error, bias.

Cell group = conservative cell identity (see data/preprocess.py). For each group the
recordings are concatenated (burn-in frames dropped per recording) and r is computed on
the concatenation.

error = sum|pred - gt| / sum(gt), bias = sum(pred - gt) / sum(gt), the formulas in CASCADE's
benchmark scripts ("Demo scripts/Demo_benchmark_model*.py", commit 5c5ccef3). The paper's
Methods text could not be accessed, so these are confirmed from the authors' code only.
Differences from that code: gt here is the smoothed training target, the prediction is not
smoothed a second time, and the values are per cell group instead of per dataset."""
import numpy as np
import torch

BURN = 64


@torch.no_grad()
def predict(model, store, target_nu=None, kind="gauss", delay=0, batch=64, seed=0, noise_seed_base=1234):
    """Run every recording from a zero state. Returns list of (pred, target, rec_index).
    target_nu None = native traces; otherwise add deterministic noise (seeded per recording)
    where target_nu exceeds the recording's native level (others are dropped)."""
    model.eval()
    out = []
    order = sorted(range(len(store.recs)), key=lambda k: -store.recs[k].n)
    dev = store.device
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        if target_nu is not None:
            ids = [k for k in ids if store.recs[k].nu < target_nu]
            if not ids:
                continue
        L = [store.recs[k].n for k in ids]
        T = max(L)
        x = torch.zeros(len(ids), T, device=dev)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            x[j, :L[j]] = store.x[a:a + L[j]]
        if target_nu is not None:
            base = torch.tensor([store.recs[k].nu for k in ids], device=dev)
            eps = torch.zeros(len(ids), T, device=dev)
            for j, k in enumerate(ids):
                g = torch.Generator(device=dev).manual_seed(noise_seed_base + 1000 * store.recs[k].i + int(100 * target_nu))
                eps[j, :L[j]] = torch.randn(L[j], generator=g, device=dev)
            from datasets import add_noise
            valid = torch.arange(T, device=dev)[None] < torch.tensor(L, device=dev)[:, None]
            x = add_noise(x, base, torch.full_like(base, float(target_nu)), eps, valid, getattr(store, "fs", 30.0))
        if getattr(model, "needs_nu", False):      # oracle noise level: native, or the raised target
            nat = torch.tensor([store.recs[k].nu for k in ids], device=dev)
            y = model(x, nat if target_nu is None else torch.clamp(nat, min=float(target_nu)))
        elif getattr(model, "needs_rec", False):   # per-neuron context models (ml/o4_algo.py): the recordings of the batch
            y = model(x, [store.recs[k] for k in ids])
        else:
            y = model(x)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            tgt = store.targets[kind][a:a + L[j]]
            out.append((y[j, :L[j]].cpu().numpy(), tgt.cpu().numpy(), k))
    return out


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def group_metrics(preds, store, delay=0, burn=BURN, scale=30.0):
    """Per-group dict of r, mse (Hz^2), error and bias (CASCADE definitions below)."""
    groups = {}
    for p, t, k in preds:
        n = len(p)
        idx = np.arange(burn + delay, n)
        if len(idx) < 30:
            continue
        g = store.recs[k].group
        groups.setdefault(g, [[], [], store.recs[k].ds])
        groups[g][0].append(p[idx])
        groups[g][1].append(t[idx - delay])
    res = []
    for g, (P, Q, ds) in groups.items():
        p, t = np.concatenate(P) * scale, np.concatenate(Q) * scale
        r = pearson(p, t)
        sig = t.sum()
        err = float(np.abs(p - t).sum() / sig) if sig > 0 else np.nan
        bias = float((p - t).sum() / sig) if sig > 0 else np.nan
        res.append(dict(group=g, ds=ds, r=r, mse=float(np.mean((p - t) ** 2)), rate=float(t.mean()),
                        error=err, bias=bias, n=len(p)))
    return res


def summarize(res):
    r = np.array([x["r"] for x in res], float)
    ok = np.isfinite(r)
    return dict(n=int(ok.sum()), n_nan=int((~ok).sum()), median_r=float(np.median(r[ok])) if ok.any() else float("nan"),
                mean_r=float(np.mean(r[ok])) if ok.any() else float("nan"),
                iqr=[float(np.percentile(r[ok], 25)), float(np.percentile(r[ok], 75))] if ok.any() else [],
                mse=float(np.mean([x["mse"] for x in res])),
                median_error=float(np.nanmedian([x["error"] for x in res])),
                median_bias=float(np.nanmedian([x["bias"] for x in res])))
