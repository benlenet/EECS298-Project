"""Profile value ranges over the training set to choose integer bits (research guide, Step 4.1).

    python -m quant.profile_ranges --weights runs/H32_all_s0/weights.npz --data data/processed/cascade_30hz.npz
"""

import argparse

import numpy as np

from data.pipeline import load_processed
from quant.cells_numpy import forward
from quant.gru_numpy import load_weights


def int_bits(lo, hi):
    """ap_fixed I (sign bit included) that holds [lo, hi]; zero or negative for values under 0.5."""
    m = max(abs(lo), abs(hi))
    return int(np.floor(np.log2(m))) + 2 if m > 0 else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="data/processed/cascade_30hz.npz")
    p.add_argument("--max-recordings", type=int, default=200)
    a = p.parse_args()

    w = load_weights(a.weights)
    recs, meta = load_processed(a.data)
    train = [r for r in recs if r["split"] == "train"][:a.max_recordings]
    ranges = {}
    for r in train:
        x = (r["dff"] / meta["input_scale"])[:, None]
        ranges.setdefault("input", (np.inf, -np.inf))
        ranges["input"] = (min(ranges["input"][0], x.min()), max(ranges["input"][1], x.max()))
        forward(w, x, record=ranges)
    for k, v in w.items():   # every weight tensor, whatever the cell
        if v.ndim >= 1 and np.issubdtype(v.dtype, np.floating):
            ranges[k] = (float(v.min()), float(v.max()))

    print(f"{'value':20s} {'min':>10s} {'max':>10s} {'int bits':>8s}")
    for k, (lo, hi) in ranges.items():
        print(f"{k:20s} {lo:10.4f} {hi:10.4f} {int_bits(lo, hi):8d}")


if __name__ == "__main__":
    main()
