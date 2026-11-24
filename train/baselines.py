"""Trained linear-filter baseline: the simplest learned reference for the recurrent models.

Raw dF/F is a weak baseline. This one is a causal FIR filter fitted on the training neurons:

    rate[t - D] ~ max(0, b + sum_k w[k] * x[t - k]),   k = 0 .. taps - 1,   x = dF/F / input_scale

fitted by weighted least squares with the same per-neuron weights as train.py --loss nmse
(each neuron counts about equally). Same recordings, target delay D, warmup and scoring
(train.metrics.score, r2_score) as train.py. Frames before a recording starts count as zero
input, like the recurrent model's zero initial state.

    python -m train.baselines                         # 64 taps, D = 3
    python -m train.baselines --taps 32,64,128        # pick taps on validation

Writes runs/linear_D<delay>_taps<taps>/metrics.json with the same val / test layout as train.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from data.pipeline import NOISE_BINS
from train.metrics import r2_score, score
from train.train import load_scored, neuron_weights, parser as train_parser


def lagged(x, taps):
    """(T, taps + 1) design matrix: x[t], x[t-1], ..., x[t-taps+1] (zeros before the start), then 1."""
    xp = np.concatenate([np.zeros(taps - 1), x])
    cols = [xp[taps - 1 - k:len(xp) - k] for k in range(taps)]
    return np.stack(cols + [np.ones(len(x))], axis=1)


def fit(recs, scale, taps, warmup, ridge=1e-3):
    """Weighted least squares over every scored training frame (rates already delayed)."""
    w = neuron_weights(recs)
    A = np.zeros((taps + 1, taps + 1))
    b = np.zeros(taps + 1)
    for r, wi in zip(recs, w):
        X = lagged(r["dff"].astype(np.float64) / scale, taps)[warmup:]
        y = r["rate"][warmup:].astype(np.float64)
        A += wi * X.T @ X
        b += wi * X.T @ y
    A[np.diag_indices(taps)] += ridge * np.trace(A) / (taps + 1)   # tiny ridge on the taps, not the bias
    return np.linalg.solve(A, b)


def predict(coef, dff, scale):
    taps = len(coef) - 1
    return np.maximum(lagged(dff.astype(np.float64) / scale, taps) @ coef, 0.0)


def evaluate(coef, recs, scale, warmup):
    """Correlation and R^2 in train.py's metrics layout."""
    preds = [predict(coef, r["dff"], scale) for r in recs]
    out, r2 = score(preds, recs, warmup), r2_score(preds, recs, warmup)
    out["r2"] = r2["all"]
    for b in NOISE_BINS:
        out[f"r2_{b}"] = r2[b]
    return out


def run(args):
    split, meta = load_scored(args.data, args.target_delay, args.warmup + args.length)
    scale = meta["input_scale"]
    results = {}
    for taps in (int(t) for t in str(args.taps).split(",")):
        coef = fit(split["train"], scale, taps, args.warmup)
        res = {s: evaluate(coef, split[s], scale, args.warmup) for s in ("val", "test") if split[s]}
        name = f"linear_D{args.target_delay}_taps{taps}"
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(
            {"config": vars(args) | {"taps": taps, "name": name, "n_params": taps + 1}, "data_meta": meta} | res, indent=2))
        np.save(out / "coef.npy", coef)
        results[taps] = res
        print(f"taps {taps:4d}  val median corr {res['val']['all']['median']:.4f}"
              f"  val median R2 {res['val']['r2']['median']:.4f}")
    return results


def parser():
    t = train_parser().parse_args([])   # same data, delay, warmup and recordings as train.py
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=t.data)
    p.add_argument("--out", default=t.out)
    p.add_argument("--target-delay", type=int, default=t.target_delay)
    p.add_argument("--taps", default="64", help="filter length in frames; a comma-separated list fits each")
    p.add_argument("--warmup", type=int, default=t.warmup, help="must match train.py")
    p.add_argument("--length", type=int, default=t.length, help="must match train.py (sets the minimum recording length)")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
