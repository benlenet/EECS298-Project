"""Phase 3 switch transients (8.2.3) and warm-up curves (8.2.4). Validation split only.

usage: python switch.py <family> <seed>        family: S1 or an S2 tag such as S2a
Writes results/phase3_switch_<family>_s<seed>.json

Streams: recordings with at least 60 s; switch frame t_s random (seeded) with 10 s before and 31 s after.
Noise steps from band A to band B at t_s (nu targets: low = native or 2, mid = 4, high = 7), same noise
sample path for every strategy. Specialist B is run from t_s on with the hidden state
  carry   the state of specialist A at t_s
  reset   zeros
  warmW   obtained by running B from zeros over the last W frames before t_s (input still has noise A)
References: steady (B run on a stream with noise B throughout; the best a switch can reach), stay (A
keeps running), S0 (the generalist keeps running). r is computed per cell group over windows
[0,1), [1,5), [5,30) s after t_s, pooled over recordings and switch times of the group, then the
median over groups is reported. The output delay d is accounted for (target index t - d).
Warm-up curve: specialist at its own noise; state reset at random times; r versus time since the reset,
against the same model running without a reset.
"""
import json
import os
import sys

import numpy as np
import torch

from datasets import FS, load
from estimator import make_noisy
from metrics import pearson
from spec import SpecGRU
from spec_run import ARCH, CK3

LEVEL = dict(low=2.0, mid=4.0, high=7.0)
WINDOWS = [(0, 1), (1, 5), (5, 30)]
WARM = [30, 60, 120]
D = ARCH["delay"]
KIND = ARCH["kind"]


def model(name, seed):
    c = torch.load(os.path.join(CK3, "%s_s%d.pt" % (name, seed)), map_location="cpu", weights_only=False)
    m = SpecGRU(c["H"], c["D"], c["out"], c["rank"], c["cond"])
    m.load_state_dict(c["state"])
    return m.eval().cuda()


@torch.no_grad()
def run(m, x, h0=None):
    y, h = m(x, h0=h0, ret_state=True)
    return y, h


class Streams:
    """Noisy streams on the GPU: one row per (recording, switch time)."""

    def __init__(self, store, n_switch=3, seed=0):
        rng = np.random.default_rng(seed)
        self.rows = []
        for k, r in enumerate(store.recs):
            if r.n < int(60 * FS):
                continue
            lo, hi = int(10 * FS), r.n - int(31 * FS)
            for j in range(n_switch):
                if hi <= lo:
                    continue
                self.rows.append((k, r, int(rng.integers(lo, hi))))
        self.store = store

    def level(self, r, band):
        return max(r.nu, LEVEL[band])

    def make(self, a, b, seed=5):
        """Stream with noise A before t_s and B after; and steady stream B throughout (same noise sample path)."""
        xs, xb, tg, ts, g, rows = [], [], [], [], [], []
        for k, r, t in self.rows:
            s = int(self.store.starts[k])
            x = self.store.x[s:s + r.n].cpu().numpy().astype(np.float64)
            na, nb = self.level(r, a), self.level(r, b)
            nu_t = np.where(np.arange(r.n) < t, na, nb)
            base = r.nu
            xs.append(make_noisy(x, base, nu_t, 100 + r.i + t % 1000))
            xb.append(make_noisy(x, base, np.full(r.n, nb), 100 + r.i + t % 1000))
            tg.append(self.store.targets[KIND][s:s + r.n].cpu().numpy())
            rows.append((r.group, t, r.n))
        return xs, xb, tg, rows


def windows_r(preds, tg, rows, ts_list):
    """preds[i] array (T,) output of stream i; returns {window: median over groups of r}."""
    out = {}
    for w0, w1 in WINDOWS:
        groups = {}
        for i, (g, t, n) in enumerate(rows):
            a, b = t + int(w0 * FS), min(t + int(w1 * FS), n)
            idx = np.arange(a, b)
            idx = idx[idx >= D]
            if len(idx) < 15:
                continue
            e = groups.setdefault(g, [[], []])
            e[0].append(preds[i][idx])
            e[1].append(tg[i][idx - D])
        rs = [pearson(np.concatenate(p) * 30, np.concatenate(q) * 30) for p, q in groups.values()]
        rs = np.array([r for r in rs if np.isfinite(r)])
        out["%g-%gs" % (w0, w1)] = dict(median_r=float(np.median(rs)) if len(rs) else None, n_groups=int(len(rs)))
    return out


def batch_run(m, xs, idx_h=None, chunk=32):
    """Run model m on a list of streams (different lengths padded); returns outputs and final states."""
    outs = [None] * len(xs)
    for i in range(0, len(xs), chunk):
        part = xs[i:i + chunk]
        T = max(len(x) for x in part)
        X = torch.zeros(len(part), T, device="cuda")
        for j, x in enumerate(part):
            X[j, :len(x)] = torch.from_numpy(x.astype(np.float32))
        h0 = None
        if idx_h is not None:
            h0 = torch.cat([idx_h[i + j] for j in range(len(part))], 0)[None]      # (1, B, H)
        y, _ = run(m, X, h0)
        for j, x in enumerate(part):
            outs[i + j] = y[j, :len(x)].cpu().numpy()
    return outs


def states_at(m, xs, rows, chunk=32):
    """Hidden state of m at each stream's t_s, having run from zeros on the stream up to t_s."""
    out = [None] * len(xs)
    for i in range(0, len(xs), chunk):
        part = xs[i:i + chunk]
        ts = [rows[i + j][1] for j in range(len(part))]
        T = max(ts)
        X = torch.zeros(len(part), T, device="cuda")
        for j, x in enumerate(part):
            X[j, :ts[j]] = torch.from_numpy(x[:ts[j]].astype(np.float32))
        with torch.no_grad():
            # state at t_s of each row: run in reversed-length batches via masking (simple: per row)
            for j in range(len(part)):
                _, h = m(X[j:j + 1, :ts[j]], ret_state=True)
                out[i + j] = h[:, 0]
    return out


def tails(xs, rows):
    return [x[t:] for x, (_, t, _) in zip(xs, rows)]


def run_tail(m, xt, h0, rows, chunk=32):
    """Outputs for frames >= t_s given start states (list of (H,)) or None = zero state."""
    if h0 is None:
        return batch_run(m, xt)
    return batch_run(m, xt, idx_h=list(h0))          # states of shape (1, H)


def transitions(models, S0, streams, seeds=5):
    res = {}
    for a, b in (("low", "mid"), ("mid", "high"), ("low", "high"), ("high", "low"), ("high", "mid"), ("mid", "low")):
        xs, xb, tg, rows = streams.make(a, b)
        tails_x = tails(xs, rows)
        A, B = models[a], models[b]
        hA = states_at(A, xs, rows)

        pred = {}
        def expand(tail_preds):
            return [np.concatenate([np.zeros(t), p]) for (_, t, _), p in zip(rows, tail_preds)]

        pred["carry"] = expand(run_tail(B, tails_x, hA, rows))
        pred["reset"] = expand(run_tail(B, tails_x, None, rows))
        for W in WARM:
            hW = []
            for i, x in enumerate(xs):
                t = rows[i][1]
                w = torch.from_numpy(x[max(0, t - W):t].astype(np.float32))[None].cuda()
                with torch.no_grad():
                    _, h = B(w, ret_state=True)
                hW.append(h[:, 0])
            pred["warm%d" % W] = expand(run_tail(B, tails_x, hW, rows))
        pred["stay"] = [p for p in batch_run(A, xs)]
        pred["steady"] = [p for p in batch_run(B, xb)]
        pred["S0"] = [p for p in batch_run(S0, xs)]
        res["%s>%s" % (a, b)] = {k: windows_r(v, tg, rows, None) for k, v in pred.items()}
    return res


def warmup(models, streams, offsets=(0, 0.2, 0.5, 1, 2, 4, 8)):
    """r of a specialist at its own noise in windows after a state reset, against no reset."""
    bins = [(0.0, 0.33), (0.33, 0.67), (0.67, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0)]
    res = {}
    for b, m in models.items():
        xs, xb, tg, rows = streams.make(b, b)
        tail = [x[t:] for x, (_, t, _) in zip(xb, rows)]
        reset = [np.concatenate([np.zeros(t), p]) for (_, t, _), p in zip(rows, run_tail(m, tail, None, rows))]
        cont = batch_run(m, xb)
        out = {}
        for lo, hi in bins:
            for name, pr in (("reset", reset), ("continuous", cont)):
                groups = {}
                for i, (g, t, n) in enumerate(rows):
                    idx = np.arange(t + int(lo * FS), min(t + int(hi * FS), n))
                    if len(idx) < 8 or idx[0] < D:
                        continue
                    e = groups.setdefault(g, [[], []])
                    e[0].append(pr[i][idx])
                    e[1].append(tg[i][idx - D])
                rs = [pearson(np.concatenate(p) * 30, np.concatenate(q) * 30) for p, q in groups.values()]
                rs = np.array([r for r in rs if np.isfinite(r)])
                out["%s_%g-%gs" % (name, lo, hi)] = float(np.median(rs)) if len(rs) else None
        res[b] = out
    return res


def main():
    fam, seed = sys.argv[1], int(sys.argv[2])
    store = load(("val",), device="cpu")
    st = Streams(store)
    print("%d streams from %d recordings" % (len(st.rows), len({k for k, _, _ in st.rows})))
    names = {b: ("%s_%s" % (fam, b)) for b in LEVEL}
    models = {b: model(n, seed) for b, n in names.items()}
    S0 = model("S0", seed)
    tr = transitions(models, S0, st)
    wu = warmup(models, st)
    json.dump(dict(family=fam, seed=seed, transitions=tr, warmup=wu, n_streams=len(st.rows)),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase3_switch_%s_s%d.json" % (fam, seed)), "w"), indent=1)
    for p, d in tr.items():
        print(p, {k: {w: (round(v["median_r"], 3) if v["median_r"] is not None else None) for w, v in x.items()} for k, x in d.items()}, flush=True)


if __name__ == "__main__":
    main()
