"""Trivial predictors on the validation split (nothing is trained).

The noise samples use the same seeds as metrics.predict but the CPU generator, so they are
equal in distribution to the GPU evaluation noise and not sample-identical to it.
"""
import json
import os

import numpy as np
import torch

from datasets import add_noise, load
from metrics import group_metrics, summarize

st = load(("val",), device="cpu")
LEVELS = (None, 2.0, 4.0, 6.0, 8.0)


def traces(nu):
    for k, r in enumerate(st.recs):
        if nu is not None and r.nu >= nu:
            continue
        a = int(st.starts[k])
        x = st.x[a:a + r.n]
        if nu is not None:
            g = torch.Generator().manual_seed(1234 + 1000 * r.i + int(100 * nu))
            x = add_noise(x[None], torch.tensor([r.nu]), torch.tensor([nu]), torch.randn(1, r.n, generator=g))[0]
        yield k, x.numpy(), st.targets["gauss"][a:a + r.n].numpy()


def ema(x, tau):
    y, s, a = np.empty_like(x), x[0], 1 - np.exp(-1 / tau)
    for i, v in enumerate(x):
        s += a * (v - s)
        y[i] = s
    return y


def rect_diff(x, tau):
    return np.maximum(np.diff(ema(x, tau), prepend=x[0]), 0)


PREDICTORS = {"raw dF/F": lambda x: x,
              "rectified derivative, EMA 2 frames": lambda x: rect_diff(x, 2.0),
              "rectified derivative, EMA 4 frames": lambda x: rect_diff(x, 4.0)}


def main():
    cache = {nu: list(traces(nu)) for nu in LEVELS}
    out = {}
    for name, f in PREDICTORS.items():
        fx = {nu: [(f(x), y, k) for k, x, y in cache[nu]] for nu in LEVELS}
        for d in (0, 2, 4, 8):
            row = {"native" if nu is None else "nu%g" % nu: summarize(group_metrics(fx[nu], st, d))["median_r"]
                   for nu in LEVELS}
            row["mean"] = float(np.mean(list(row.values())))
            out["%s | d=%d" % (name, d)] = row
            print("%-36s d=%d " % (name, d), {k: round(v, 3) for k, v in row.items()}, flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "results", "phase2_baselines_val.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
