"""Phase 2 sweeps. Resumable (results are JSON lines, one file per worker).

usage: python sweep.py gpu                         coarse: one seed, short schedule
       python sweep.py cpu <worker> <n_workers>    coarse, Python-loop cells
       python sweep.py final_gpu                   finalists: seeds 0-2, full schedule
       python sweep.py final_cpu <worker> <n>      seeds 1-2 of the cpu grid's cell comparison
"""
import glob
import hashlib
import json
import os
import sys
import time

import torch

from datasets import load
from train import train_one

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")       # one file per worker: phase2_coarse_<tag>.jsonl
CKPT = os.path.join(os.environ.get("SAGRU_WORK", r"C:\Users\areeb\sagru-work"), "ckpt", "phase2")
BASE = dict(seed=0, alpha=0.5, lr=5e-3, iters=4000, eval_every=400, patience=5)


def gpu_grid():
    g = []
    for d in (0, 2, 4, 8):
        for H in (8, 12, 16, 24, 32, 48, 64):
            g.append(dict(family="gru", H=H, delay=d, kind="gauss"))
        for H in (16, 32):
            g.append(dict(family="gru", H=H, delay=d, kind="causal"))
    for d in (4, 8):
        for H in (16, 32):
            for fr in ("dx", "fir8"):
                g.append(dict(family="gru", H=H, delay=d, kind="gauss", front=fr))
            g.append(dict(family="gru", H=H, delay=d, kind="gauss", out="relu"))
            for L in (1, 2, 3):
                g.append(dict(family="mingru", H=H, layers=L, delay=d, kind="gauss"))
        for H in (12, 16, 24):
            g.append(dict(family="gru2", H=H, delay=d, kind="gauss"))
    g += [dict(family="cnn", delay=0, kind=k, batch=16, T=512) for k in ("gauss", "causal")]
    return g


def cpu_grid():
    # Python-loop cells: shorter chunks and fewer steps than the GPU grid, so their scores are
    # a lower bound relative to it (recorded in EXPERIMENTS.md).
    return [dict(family=f, H=H, delay=d, kind="gauss", T=512, iters=1500, eval_every=300)
            for d in (4, 8) for H in (16, 32) for f in ("ligru", "mgu", "gruh", "gruref")]


def final_gpu_grid():
    """Seed is the outer loop, so a partial run still compares complete sets of configurations."""
    return [dict(family="gru", H=H, delay=d, kind="gauss", seed=s, iters=12000, eval_every=400, patience=8)
            for s in (0, 1, 2) for d in (4, 8) for H in (8, 16, 32)] + [
            dict(family="gru", H=H, delay=d, kind="gauss", out="relu", seed=s, iters=12000, eval_every=400, patience=8)
            for s in (0, 1, 2) for H, d in ((16, 4), (16, 8), (32, 8))] + [  # seed 2 of relu H=16 d=8 died (all-zero output from the first evaluation); extra seed, reported with it
            dict(family="gru", H=16, delay=8, kind="gauss", out="relu", seed=3, iters=12000, eval_every=400, patience=8)]


def final_cpu_grid():
    """Same reduced budget as cpu_grid (seed 0 is already there): which cell, not how good."""
    cells = [(16, 4, "ligru"), (16, 4, "gruref"), (16, 8, "ligru"), (16, 8, "gruref"), (16, 8, "gruh"),
             (16, 8, "mgu"), (32, 8, "ligru"), (32, 8, "gruref")]
    return [dict(family=f, H=H, delay=d, kind="gauss", T=512, iters=1500, eval_every=300, seed=s)
            for s in (1, 2) for H, d, f in cells]


def cell_cpu_grid():
    """Light GRU against GRU: same budget, relu output, all seeds trained after the noise fix."""
    return [dict(family=f, H=16, delay=8, kind="gauss", out="relu", T=512, iters=6000, eval_every=300, patience=10, seed=s)
            for s in (0, 1, 2) for f in ("ligru", "gruref")]


GRIDS = dict(gpu=gpu_grid, cpu=cpu_grid, final_gpu=final_gpu_grid, final_cpu=final_cpu_grid, cell_cpu=cell_cpu_grid)


def key(c):
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def done(stage):
    keys = set()
    for p in glob.glob(os.path.join(RES, "phase2_%s_*.jsonl" % stage)):
        if "reeval" in os.path.basename(p):
            continue
        with open(p) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        keys |= {r["key"] for r in rows if "error" not in r}      # failed runs are retried, rows kept
    return keys


def main():
    mode = sys.argv[1]
    stage, hw = ("coarse", mode) if "_" not in mode else tuple(mode.split("_"))
    dev = "cuda" if hw == "gpu" else "cpu"
    grid = GRIDS[mode]()
    if hw == "cpu":
        torch.set_num_threads(1)
        w, n = int(sys.argv[2]), int(sys.argv[3])
        grid = grid[w::n]
    out = os.path.join(RES, "phase2_%s_%s.jsonl" % (stage, hw if hw == "gpu" else "cpu%d" % w))
    os.makedirs(CKPT, exist_ok=True)
    tr, va = load(("train",), device=dev), load(("val",), device=dev)
    for i, c in enumerate(grid):
        cfg = dict(BASE, **c)
        k = key(cfg)
        if k in done(stage):
            continue
        t0 = time.time()
        run = dict(cfg)
        if run["family"] == "gruref":       # standard GRU under the CPU grid's reduced budget
            run["family"] = "gru"
        try:
            m, r, restarts = None, None, 0
            for attempt in range(4):        # a relu output can be dead from the start: new init, counted
                try:
                    m, r = train_one(dict(run, seed=run["seed"] + 100 * attempt), tr, va, device=dev)
                    restarts = attempt
                    break
                except RuntimeError as e:
                    if "no evaluation gave a finite r" not in str(e) or attempt == 3:
                        raise
        except Exception as e:              # record the failure and keep going
            row = dict(key=k, cfg=cfg, error="%s: %s" % (type(e).__name__, e))
        else:
            torch.save(dict(state=m.state_dict(), cfg=r["cfg"]), os.path.join(CKPT, k + ".pt"))
            keep = ("n", "median_r", "mean_r", "iqr", "mse", "median_error", "median_bias")
            row = dict(key=k, cfg=dict(r["cfg"], family=cfg["family"], seed=cfg["seed"]), restarts=restarts, device=dev, val_score=r["val_score"],
                       skipped=r["skipped_steps"], seconds=r["seconds"], params=r["params"], cost=r["cost"],
                       hist=r["hist"], val={q: {z: v[z] for z in keep} for q, v in r["val_detail"].items()})
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("%d/%d %s %s %.0fs" % (i + 1, len(grid), c, row.get("error") or "val %.4f" % row["val_score"],
                                     time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
