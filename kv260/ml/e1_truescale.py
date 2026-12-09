"""Phase E1 step 3 (PROMPT_ENSEMBLE.md): the true one-spike size of every neuron, from the ground-truth spikes.

This is the yardstick for every scale estimator of the round; the estimators never see it. Defined before any estimator
result, per cell group (= neuron) and per frame rate (30 / 60 / 120 Hz / native), on native-noise traces:
  primary    isolated-spike-triggered average (isolated = one spike with no other spike within +-500 ms, the N0
             definition), computed per recording on its own frames, interpolated to a 1 ms grid over [-0.5, +1.0] s and
             averaged over the neuron's isolated spikes; amplitude = max over [0, +0.5] s minus the mean over
             [-0.5, -0.1] s. Needs >= 5 isolated spikes ("too few" otherwise).
  secondary  kernel regression dF/F = A (s * k) + b_rec, k a peak-normalized difference of exponentials (rise tau_r,
             decay tau_d) on a grid (tau_r 5/10/20/40/80 ms, tau_d 50/100/200/400/800/1600 ms), baseline per recording;
             A by least squares, (tau_r, tau_d) by the smallest residual. Uses every spike (assumes linear summation).
The peak of a fast indicator's response is lower at 30 Hz than at 120 Hz (low-pass), so the scale is reported per rate;
each estimator is scored against the scale at its own rate. EXC test neurons are skipped (not used in this round).
-> results/e1_truescale.csv, printed agreement and coverage per rate and dataset
usage: python ml/e1_truescale.py
"""
import csv
import json
import os

import numpy as np
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
WORK = r"C:\Users\areeb\sagru-work"
RATES = {"30": "processed", "60": "processed_60", "120": "processed_120", "native": "processed_native"}
GRID = np.arange(-500, 1001) / 1000.0
ISO, MIN_ISO = 0.5, 5
TAU_R = (0.005, 0.01, 0.02, 0.04, 0.08)
TAU_D = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


def records(rate):
    d = os.path.join(WORK, RATES[rate])
    man = json.load(open(os.path.join(d, "manifest.json")))
    z = np.load(os.path.join(d, "traces.npz"))
    fs_glob = man.get("fs", 30.0)
    out = {}
    for r in man["recordings"]:
        if r["split"] == "test":
            continue
        fs = r["fs"] if man.get("per_record_fs") or rate != "30" else 30.0
        out.setdefault(r["group"], []).append((r, z["x%d" % r["i"]].astype(np.float64), z["s%d" % r["i"]].astype(np.float64), float(fs)))
    return out, fs_glob


def isolated_frames(s, fs):
    f = np.repeat(np.arange(len(s)), s.astype(int))
    w = int(round(ISO * fs))
    iso = []
    for k, t in enumerate(f):
        if s[t] != 1:
            continue
        prev = f[k - 1] if k > 0 else -10 ** 9
        nxt = f[k + 1] if k + 1 < len(f) else 10 ** 9
        if t - prev > w and nxt - t > w:
            iso.append(t)
    return np.array(iso, int)


def sta(recs):
    acc, n = np.zeros(len(GRID)), 0
    for _, x, s, fs in recs:
        lo, hi = int(np.ceil(0.5 * fs)) + 1, int(np.ceil(1.0 * fs)) + 1
        t = np.arange(-lo, hi + 1) / fs
        for f in isolated_frames(s, fs):
            if f - lo < 0 or f + hi >= len(x):
                continue
            acc += np.interp(GRID, t, x[f - lo:f + hi + 1])
            n += 1
    if n < MIN_ISO:
        return np.nan, n
    m = acc / n
    base = m[(GRID >= -0.5) & (GRID <= -0.1)].mean()
    return float(m[(GRID >= 0) & (GRID <= 0.5)].max() - base), n


def kernel(fs, tr, td):
    t = np.arange(int(np.ceil(6 * td * fs)) + 1) / fs
    k = np.exp(-t / td) - np.exp(-t / tr)
    return k / k.max() if k.max() > 0 else k


def kreg(recs):
    best = (np.inf, np.nan, np.nan, np.nan)
    if sum(s.sum() for _, _, s, _ in recs) < MIN_ISO:
        return best[1:]
    for tr in TAU_R:
        for td in TAU_D:
            if tr >= td:
                continue
            num = den = sse0 = 0.0
            parts = []
            for _, x, s, fs in recs:
                u = fftconvolve(s, kernel(fs, tr, td))[:len(s)]
                u, xx = u - u.mean(), x - x.mean()
                parts.append((u, xx))
                num += float(u @ xx)
                den += float(u @ u)
            if den <= 0:
                continue
            A = num / den
            sse = sum(float(((xx - A * u) ** 2).sum()) for u, xx in parts)
            if sse < best[0]:
                best = (sse, A, tr, td)
    return best[1:]


def main():
    rows = []
    for rate in RATES:
        groups, _ = records(rate)
        for g, recs in sorted(groups.items()):
            a, n = sta(recs)
            A, tr, td = kreg(recs)
            r0 = recs[0][0]
            rows.append(dict(rate=rate, ds=r0["ds"], group=g, split=r0["split"], n_isolated=n, sta_amp=round(a, 5) if a == a else "",
                             kr_amp=round(A, 5) if A == A else "", kr_tau_r=tr, kr_tau_d=td,
                             minutes=round(sum(len(x) / fs for _, x, _, fs in recs) / 60, 2),
                             fs=round(float(np.median([fs for *_, fs in recs])), 1)))
        rr = [r for r in rows if r["rate"] == rate]
        ok = [r for r in rr if r["sta_amp"] != "" and r["kr_amp"] != "" and r["sta_amp"] > 0 and r["kr_amp"] > 0]
        lr = np.array([np.log(r["kr_amp"] / r["sta_amp"]) for r in ok])
        print("rate %s: %d neurons, %d with >= %d isolated spikes; kernel / STA: median log ratio %+.3f, median |log ratio| %.3f" % (
            rate, len(rr), sum(r["sta_amp"] != "" for r in rr), MIN_ISO, np.median(lr), np.median(np.abs(lr))), flush=True)
    with open(os.path.join(RES, "e1_truescale.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
