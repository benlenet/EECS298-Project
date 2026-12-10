"""Phase E1 (PROMPT_ENSEMBLE.md): multi-rate versions of the CASCADE ground truth.

Same conventions as data/preprocess.py (whose 30 Hz output stays the reference; this script reproduces it exactly when
asked for 30 Hz, checked with --check):
  - resample only downward: a recording supports rate R if its native rate is >= 0.95 R; a native rate within 5% of R
    is kept as is (as the 30 Hz pipeline keeps 29-31 Hz); FFT resampling with reflected padding (preprocess.to_30hz)
  - nu is the native-rate CASCADE noise level (100 * median|diff| / sqrt(native rate)); it is per sqrt(Hz), so the same
    nu means more noise per frame at a higher rate (the photon-budget trade-off), and noise is added with that rule
    (ml/datasets.add_noise with the store's rate)
  - spikes are binned on the output frames; targets (Gaussian sigma 50 ms) and delays are defined in ms downstream
  - recordings, cell groups and splits are those of the 30 Hz manifest (matched by file and trial)
Rates: 60, 120 and "native" (no resampling; only recordings with a native rate >= 57 Hz, i.e. those that support at
least 60 Hz). The EXC test split is written too (it is part of the same files) but nothing in this round reads it.

usage: python data/preprocess_rates.py --gt <Ground_truth> --proc30 <processed> --out <dir> --rate 60|120|native
       python data/preprocess_rates.py --gt ... --proc30 ... --check     (30 Hz re-run equals the reference)
"""
import argparse
import json
import os

import numpy as np
import scipy.io as sio
from scipy.signal import resample

MIN_NATIVE_FOR_FAST = 57.0


def to_rate(x, fs, R, allow_up=False):
    """(y, fs_out) or None if R needs upsampling (allowed only to reproduce the 30 Hz pipeline). R None = native."""
    if R is None or abs(R - fs) / fs <= 0.05:
        return x.copy(), fs
    if fs < 0.95 * R and not allow_up:
        return None
    pad = min(len(x) - 1, int(round(2.0 * fs)))
    xp = np.concatenate([x[pad:0:-1], x, x[-2:-pad - 2:-1]])
    y = resample(xp, int(round(len(xp) * R / fs)))
    a = int(round(pad * R / fs))
    n = int(round(len(x) * R / fs))
    return y[a:a + n], float(R)


def trials(path):
    """The raw trials exactly as data/preprocess.load_trials reads them (same filters), keyed by trial index."""
    out = {}
    for k, t in enumerate(sio.loadmat(path)["CAttached"][0]):
        t = t[0][0]
        names = t.dtype.names or ()
        if not {"fluo_time", "fluo_mean", "events_AP"} <= set(names):
            continue
        ft = np.asarray(t["fluo_time"], float).ravel()
        x = np.asarray(t["fluo_mean"], float).ravel()
        m = min(len(ft), len(x))
        ft, x = ft[:m], x[:m]
        ok = ~np.isnan(ft)
        ft, x = ft[ok], x[ok]
        bad = ~np.isfinite(x)
        if bad.any():
            x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
        ev = np.asarray(t["events_AP"], float).ravel()
        ev = ev[np.isfinite(ev)] / 1e4
        out[k] = (ft, x, ev)
    return out


def convert(ft, x, ev, R, allow_up=False):
    fs = 1.0 / np.mean(np.diff(ft))
    r = to_rate(x, fs, R, allow_up)
    if r is None:
        return None
    y, _ = r
    centres = np.linspace(ft[0], ft[-1], len(y))
    half = 0.5 * (centres[1] - centres[0])
    edges = np.append(centres - half, centres[-1] + half)
    counts, _ = np.histogram(ev, bins=edges)
    return y.astype(np.float32), counts.astype(np.float32), float(fs), float(1.0 / (centres[1] - centres[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--proc30", required=True)
    ap.add_argument("--out")
    ap.add_argument("--rate")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    man30 = json.load(open(os.path.join(a.proc30, "manifest.json")))
    dirs = {d.split("-")[0]: d for d in os.listdir(a.gt) if d.startswith("DS")}
    by_file = {}
    for r in man30["recordings"]:
        by_file.setdefault((r["dataset"], r["file"]), []).append(r)
    if a.check:
        z = np.load(os.path.join(a.proc30, "traces.npz"))
        worst, n = 0.0, 0
        for (d, f), rs in sorted(by_file.items())[::25]:
            tr = trials(os.path.join(a.gt, d, f))
            for r in rs:
                y, s, _, _ = convert(*tr[r["trial"]], 30.0, allow_up=True)
                worst = max(worst, float(np.abs(y - z["x%d" % r["i"]]).max()), float(np.abs(s - z["s%d" % r["i"]]).max()))
                n += 1
        print("30 Hz re-run vs reference on %d recordings: max |diff| %.3g" % (n, worst))
        return
    R = None if a.rate == "native" else float(a.rate)
    os.makedirs(a.out, exist_ok=True)
    recs, arrays, skipped = [], {}, {}
    for (d, f), rs in sorted(by_file.items()):
        if R is None and rs[0]["fs_native"] < MIN_NATIVE_FOR_FAST:
            skipped[rs[0]["ds"]] = skipped.get(rs[0]["ds"], 0) + len(rs)
            continue
        tr = trials(os.path.join(a.gt, d, f))
        for r in rs:
            c = convert(*tr[r["trial"]], R)
            if c is None:
                skipped[r["ds"]] = skipped.get(r["ds"], 0) + 1
                continue
            y, s, fs_nat, fs_out = c
            i = len(recs)
            arrays["x%d" % i], arrays["s%d" % i] = y, s
            recs.append(dict(i=i, i30=r["i"], ds=r["ds"], dataset=d, part=r["part"], file=f, trial=r["trial"], group=r["group"],
                             split=r["split"], n=int(len(y)), nu=r["nu"], fs_native=fs_nat, fs=fs_out,
                             n_spikes_total=int(len(tr[r["trial"]][2])), n_spikes_binned=int(s.sum())))
    np.savez_compressed(os.path.join(a.out, "traces.npz"), **arrays)
    fs_tag = "native" if R is None else R
    json.dump(dict(fs=fs_tag, per_record_fs=R is None, source="data/preprocess_rates.py", proc30=a.proc30, skipped=skipped,
                   recordings=recs), open(os.path.join(a.out, "manifest.json"), "w"), indent=0)
    per = {}
    for r in recs:
        p = per.setdefault(r["ds"], dict(recs=0, groups=set(), minutes=0.0, fs=set()))
        p["recs"] += 1
        p["groups"].add(r["group"])
        p["minutes"] += r["n"] / r["fs"] / 60
        p["fs"].add(round(r["fs"]))
    print("rate %s: %d recordings; skipped (native rate too low) %s" % (a.rate, len(recs), skipped))
    for ds in sorted(per):
        p = per[ds]
        print("  %s: %d recordings, %d groups, %.1f min, output rates %s" % (ds, p["recs"], len(p["groups"]), p["minutes"], sorted(p["fs"])))


if __name__ == "__main__":
    main()
