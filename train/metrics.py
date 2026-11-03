"""Accuracy metrics shared by training, quantization and the paper's results."""

import numpy as np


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
