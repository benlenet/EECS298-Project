"""Run the team's trained models (their own code, EECS298-Project main) on their pipeline's traces of the common held-out
datasets, at native noise and with added noise nu = 4 and 8 (the sagru-kv260 rule: sd = sqrt(nu^2 - nu0^2) sqrt(30) /
(100 MAD_DIFF) scaled by sqrt(|1 + dF/F|) / its median; nu0 = the neuron's native CASCADE nu from sagru-kv260's
manifest; recordings with nu0 >= nu are left out, as in sagru-kv260's evaluation).
usage (from the team repo root): python <this> --data <proc_common_s02> --runs <runs dir> --nu0 <json> --out <npz>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from data.pipeline import load_processed  # noqa: E402
from train.model import SpikeRNN  # noqa: E402

MAD_DIFF = 0.6744897501960817 * np.sqrt(2.0)


def noisy(x, nu0, nu, seed):
    if nu is None:
        return x
    g = np.random.default_rng(seed)
    sd = np.sqrt(max(nu ** 2 - nu0 ** 2, 0.0)) * np.sqrt(30.0) / (100.0 * MAD_DIFF)
    lvl = np.sqrt(np.clip(np.abs(x + 1.0), 1e-6, None))
    return (x + sd * lvl / np.median(lvl) * g.standard_normal(len(x))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--nu0", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs, meta = load_processed(os.path.join(a.data, "cascade_30hz.npz"))
    nu0 = json.load(open(a.nu0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"neuron_id": np.array([r["neuron_id"] for r in recs]), "lens": np.array([len(r["dff"]) for r in recs])}
    for run in sorted(os.listdir(a.runs)):
        w = dict(np.load(os.path.join(a.runs, run, "weights.npz"), allow_pickle=True))
        model = SpikeRNN.from_weights(w).to(dev).eval()
        scale = float(w["input_scale"])
        for nu in (None, 4.0, 8.0):
            preds = []
            for k, r in enumerate(recs):
                v0 = nu0.get(r["neuron_id"], np.nan)
                if nu is not None and not (v0 < nu):
                    preds.append(np.full(len(r["dff"]), np.nan, np.float32))
                    continue
                x = noisy(r["dff"], v0, nu, 1000 * k + int(100 * nu)) if nu is not None else r["dff"]
                xt = torch.from_numpy(x / scale).float()[None].to(dev)
                ys, h = [], None
                with torch.no_grad():           # cuDNN fails on very long sequences: 16,384-frame chunks, state carried
                    for a0 in range(0, xt.shape[1], 16384):
                        y, h = model(xt[:, a0:a0 + 16384].contiguous(), h)
                        ys.append(y[0].cpu().numpy())
                preds.append(np.concatenate(ys))
            out["%s|%s" % (run, "native" if nu is None else "nu%g" % nu)] = np.concatenate(preds)
        print(run, "input_scale", scale, flush=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
