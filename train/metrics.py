"""Accuracy metrics shared by training, quantization and the paper's results."""

import numpy as np

from data.pipeline import NOISE_BINS


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def per_neuron(values, neuron_ids):
    """Average per-recording values into one value per neuron."""
    by_neuron = {}
    for v, nid in zip(values, neuron_ids):
        if not np.isnan(v):
            by_neuron.setdefault(nid, []).append(v)
    return {nid: float(np.mean(v)) for nid, v in by_neuron.items()}


def score(preds, recs, warmup):
    """Correlation of each prediction with its recording's target rate, after `warmup` frames,
    averaged per neuron and summarized over all neurons and per noise bin. Every accuracy
    number (training, fixed point, OASIS) goes through here, so all are scored alike."""
    return by_bin([pearson(p[warmup:], r["rate"][warmup:]) for p, r in zip(preds, recs)], recs)


def r2(pred, target):
    """1 - squared error / variance of the target. Unlike correlation it also penalizes a
    prediction with the wrong scale or offset; 0 is no better than predicting the mean."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    sst = np.sum((target - target.mean()) ** 2)
    return float(1.0 - np.sum((pred - target) ** 2) / sst) if sst > 0 else float("nan")


def r2_score(preds, recs, warmup):
    """r2 of each prediction after `warmup` frames, summarized like score()."""
    return by_bin([r2(p[warmup:], r["rate"][warmup:]) for p, r in zip(preds, recs)], recs)


def by_bin(values, recs):
    """One value per recording -> averaged per neuron, summarized over all neurons and per noise bin."""
    by_neuron = per_neuron(values, [r["neuron_id"] for r in recs])
    bins = {r["neuron_id"]: r["noise_bin"] for r in recs}
    out = {"all": summarize(by_neuron.values())}
    for b in NOISE_BINS:
        out[b] = summarize(v for k, v in by_neuron.items() if bins[k] == b)
    return out


def summarize(values):
    """Median and spread across neurons, as the paper reports them."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "std": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "q25": float(np.quantile(v, 0.25)),
        "q75": float(np.quantile(v, 0.75)),
    }
