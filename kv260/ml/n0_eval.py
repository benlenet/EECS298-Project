"""Phase N0: the deployed model (bank 0: S0 seed 0, GRU H=16 d=8 relu) on the held-out (external) datasets and on EXC
validation, in float [float-sim] and in the bit-exact fixed point used by the kernel [fixed-sim]. No training.

Levels: native + nu 2/4/6/8, five noise seeds per noisy level (ml/eval.py convention: recordings whose native level is
at or above the target are dropped at that level). Per cell group: r, error, bias, rate (ml/metrics.group_metrics),
plus an event breakdown computed from the same predictions.

Event definitions (fixed before looking at any result; 30 Hz frames, binned ground-truth spikes):
  isolated single spike  a frame with exactly 1 spike and no other spike within +-15 frames (+-500 ms)
  burst                  spikes clustered with gaps <= 3 frames (100 ms); the cluster holds >= 3 spikes inside some
                         3-frame (100 ms) window, and no spike outside the cluster lies within +-15 frames of it
  inferred count         sum of the delay-aligned prediction (spikes per frame) from 10 frames before the event's first
                         spike frame to 10 frames after its last (+-333 ms), true count = spikes in the event
Only events whose whole +-15-frame neighbourhood lies inside the scored part of the recording (after the 64-frame
burn-in, before the last `delay` frames) count.

usage: python ml/n0_eval.py [--models float fixed] [--sets external val]
  -> results/n0_groups.csv (one row per model x set x level x seed x cell group), results/logs/n0_eval.log
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
from datasets import load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import BURN, group_metrics, predict  # noqa: E402

ISO, GAP, WIN, W3 = 15, 3, 10, 3


def events(spk, pred_al, lo, hi):
    """spk, pred_al: per-frame arrays of one recording (pred aligned to the spike frames); scored frames [lo, hi).
    Returns (singles: list of inferred counts, bursts: list of (true, inferred))."""
    f = np.nonzero(spk > 0)[0]
    singles, bursts = [], []
    if len(f) == 0:
        return singles, bursts
    # clusters with gaps <= GAP frames
    cl, cur = [], [f[0]]
    for a in f[1:]:
        if a - cur[-1] <= GAP:
            cur.append(a)
        else:
            cl.append(cur)
            cur = [a]
    cl.append(cur)
    for i, c in enumerate(cl):
        a, b = c[0], c[-1]
        if a - ISO < lo or b + ISO >= hi:
            continue
        prev_end = cl[i - 1][-1] if i > 0 else -10 ** 9
        next_start = cl[i + 1][0] if i + 1 < len(cl) else 10 ** 9
        if a - prev_end <= ISO or next_start - b <= ISO:
            continue
        true = float(spk[a:b + 1].sum())
        inf = float(pred_al[a - WIN:b + WIN + 1].sum())
        if len(c) == 1 and true == 1:
            singles.append(inf)
        else:
            cs = np.cumsum(np.concatenate([[0.0], spk[a:b + 1]]))
            win3 = max(cs[j + W3] - cs[j] for j in range(0, max(1, b - a + 2 - W3))) if b - a + 1 >= W3 else cs[-1]
            if win3 >= 3:
                bursts.append((true, inf))
    return singles, bursts


def event_stats(preds, store, delay):
    """Per cell group: n_single, mean inferred count for singles, n_burst, sum true / sum inferred for bursts."""
    out = {}
    for p, _, k in preds:
        rec = store.recs[k]
        a = int(store.starts[k])
        spk = store.s[a:a + rec.n].cpu().numpy()
        L = len(p)
        pred_al = np.zeros(L)
        pred_al[:L - delay] = p[delay:]                      # prediction for frame j is emitted at j + delay
        s, b = events(spk, pred_al, BURN, L - delay)
        g = out.setdefault(rec.group, [[], []])
        g[0] += s
        g[1] += b
    res = {}
    for g, (s, b) in out.items():
        bt = sum(x[0] for x in b)
        bi = sum(x[1] for x in b)
        res[g] = dict(n_single=len(s), single_mean=float(np.mean(s)) if s else np.nan,
                      n_burst=len(b), burst_true=bt, burst_inferred=bi)
    return res


class Chunked(torch.nn.Module):
    """Runs a SpecGRU over long recordings in time chunks, carrying the hidden state exactly (cuDNN refuses the
    external set's longest recordings, up to 97,677 frames, in one call). Output identical to one long call."""

    def __init__(self, m, T=16384):
        super().__init__()
        self.m, self.T = m, T

    def forward(self, x):
        outs, h = [], None
        for a in range(0, x.shape[1], self.T):
            y, h = self.m(x[:, a:a + self.T].contiguous(), h0=h, ret_state=True)
            outs.append(y)
        return torch.cat(outs, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["float", "fixed"])
    ap.add_argument("--sets", nargs="+", default=["external", "val"])
    a = ap.parse_args()
    from final_test import deployed
    m, fxm, arch = deployed()
    kind, delay = arch.get("kind", "gauss"), arch.get("delay", 8)
    models = dict(float=Chunked(m.cuda().eval()).eval(), fixed=fxm.eval())
    # check: chunked output equals one call on a sequence both can handle
    with torch.no_grad():
        xt = torch.randn(3, 5000, device="cuda") * 0.3
        d = (Chunked(m, 1500)(xt) - m(xt)).abs().max().item()
    assert d < 1e-5, "chunked GRU differs from a single call by %g" % d
    print("chunked float check: max |diff| %.2e" % d, flush=True)
    out = os.path.join(ROOT, "results", "n0_groups.csv")
    fields = ["model", "set", "level", "seed", "group", "ds", "r", "mse", "error", "bias", "rate", "n",
              "n_single", "single_mean", "n_burst", "burst_true", "burst_inferred"]
    new = not os.path.exists(out)
    log = open(os.path.join(ROOT, "results", "logs", "n0_eval.log"), "a")
    t0 = time.time()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for sname in a.sets:
            store = load((sname,), device="cuda")
            for mname in a.models:
                for nu in LEVELS:
                    for s in range(1 if nu is None else N_SEEDS):
                        t1 = time.time()
                        with torch.no_grad():
                            preds = predict(models[mname], store, nu, kind, delay, noise_seed_base=noise_base(s))
                        gm = group_metrics(preds, store, delay)
                        ev = event_stats(preds, store, delay)
                        for g in gm:
                            row = dict(model=mname, set=sname, level="native" if nu is None else "nu%g" % nu, seed=s, **g)
                            row.update(ev.get(g["group"], {}))
                            w.writerow({k: row.get(k, "") for k in fields})
                        fh.flush()
                        msg = "%s %s %s seed %d: %d groups, median r %.4f (%.0f s)" % (
                            sname, mname, "native" if nu is None else "nu%g" % nu, s, len(gm),
                            float(np.nanmedian([g["r"] for g in gm])), time.time() - t1)
                        print(msg, flush=True)
                        log.write(msg + "\n")
    log.write("total %.0f s\n" % (time.time() - t0))
    print("total %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
