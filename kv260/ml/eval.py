"""Evaluate checkpoints: median r (IQR), mean r, error, bias, MSE at native noise and nu 2, 4, 6, 8.

Each noisy level is averaged over N_SEEDS noise realisations that are disjoint from the one used
for checkpoint selection during training (base 1234): one realisation moves the median r by about
+-0.005 (nu 2) to +-0.009 (nu 8), see EXPERIMENTS.md 2026-11-24.

usage: python eval.py <stage: coarse|final> <out.jsonl> [--split val] [--device cuda|cpu] [--cells gpu|cpu] [--worker w n]
"""
import argparse
import json
import os

import numpy as np
import torch

from datasets import load
from metrics import group_metrics, predict, summarize
from models import build
from sweep import CKPT, RES

N_SEEDS = 5
LEVELS = (None, 2.0, 4.0, 6.0, 8.0)
FIELDS = ("median_r", "mean_r", "mse", "median_error", "median_bias")
LOOP = ("ligru", "mgu", "gruh")            # Python-loop cells: slow on the GPU


def noise_base(s):
    return 1234 + 10_000_000 * (s + 1)


def make(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    fam = "gru" if c["family"] == "gruref" else c["family"]
    m = build(family=fam, H=c["H"], layers=c["layers"], front=c["front"], out=c["out"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval(), c


def evaluate(model, store, kind, delay, levels=LEVELS, n_seeds=N_SEEDS):
    out = {}
    for nu in levels:
        rs = []
        for s in range(1 if nu is None else n_seeds):
            rs.append(summarize(group_metrics(predict(model, store, nu, kind, delay, noise_seed_base=noise_base(s)), store, delay)))
        e = {f: float(np.mean([r[f] for r in rs])) for f in FIELDS}
        e.update(n=rs[0]["n"], n_nan=max(r["n_nan"] for r in rs), iqr=[float(np.mean([r["iqr"][i] for r in rs])) for i in (0, 1)],
                 noise_std=float(np.std([r["median_r"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0)
        out["native" if nu is None else "nu%g" % nu] = e
    out["score"] = float(np.mean([out[q]["median_r"] for q in ("native", "nu2", "nu4", "nu6", "nu8")]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("out")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cells", default="gpu", choices=("gpu", "cpu"))
    ap.add_argument("--worker", type=int, nargs=2, default=(0, 1))
    a = ap.parse_args()
    assert a.split == "val", "the test split is only for the final numbers"
    if a.device == "cpu":
        torch.set_num_threads(1)
    import glob
    rows = {}
    for p in sorted(glob.glob(os.path.join(RES, "phase2_%s_*.jsonl" % a.stage))):
        if "reeval" in os.path.basename(p):      # our own output
            continue
        for line in open(p):
            r = json.loads(line)
            if "error" not in r:
                rows[r["key"]] = r
    store = load((a.split,), device=a.device)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["key"] for x in open(a.out) if x.strip()}
    todo = [r for r in rows.values() if r["key"] not in done and ((r["cfg"]["family"] in LOOP) == (a.cells == "cpu"))]
    todo = todo[a.worker[0]::a.worker[1]]
    for i, r in enumerate(todo):
        model, c = make(os.path.join(CKPT, r["key"] + ".pt"), a.device)
        e = evaluate(model, store, c["kind"], c["delay"], n_seeds=N_SEEDS if a.cells == "gpu" else 3)
        row = dict(key=r["key"], cfg=r["cfg"], cost=r["cost"], params=r["params"], old_score=r["val_score"], eval=e)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("%d/%d %s H%d d%d %s old %.4f new %.4f" % (i + 1, len(todo), r["cfg"]["family"], r["cfg"]["H"], r["cfg"]["delay"],
                                                       r["cfg"]["kind"], r["val_score"], e["score"]), flush=True)


if __name__ == "__main__":
    main()
