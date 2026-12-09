"""CASCADE ground truth -> 30 Hz traces, binned spikes, splits and a manifest.

Own implementation (CASCADE is GPL-3.0; nothing is copied from it). Conventions
follow its published definitions so numbers stay comparable:
  nu [%/sqrt(Hz)] = 100 * median(|diff dF/F|) / sqrt(frame rate), at the native rate
  resample only if the native rate differs from 30 Hz by more than 5 %
  spike times: events_AP / 1e4 seconds

usage: python preprocess.py --gt <Ground_truth> --out <processed dir> --splits splits.json
"""
import argparse
import glob
import hashlib
import json
import os
import re

import numpy as np
import scipy
import scipy.io as sio
from scipy.signal import resample

FS = 30.0
EXC = list(range(3, 21))                      # CASCADE "global EXC" list: DS03..DS20
EXTERNAL = [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 40, 41]  # evaluation only
# In these datasets names like cell1, cell1B, cell1C may be the same cell, so
# they are kept together (conservative).
GROUP_BY_CELL_NUMBER = {"DS09", "DS14", "DS17", "DS18"}
SEED = 20261124
MIN_SECONDS = 8.0   # 20 s would drop 7 of 8 DS03 neurons


def noise_level(x, fs):
    return float(np.nanmedian(np.abs(np.diff(x))) * 100.0 / np.sqrt(fs))


def cell_group(ds, fname):
    stem = os.path.basename(fname).replace("CAttached_", "").replace("_mini.mat", "")
    if ds in GROUP_BY_CELL_NUMBER:
        m = re.search(r"cell_?(\d+)", stem)
        if m:
            return "%s:cell%s" % (ds, m.group(1))
    return "%s:%s" % (ds, stem)


def to_30hz(x, fs):
    """FFT resampling with reflected padding (limits edge ringing)."""
    if abs(FS - fs) / fs <= 0.05:
        return x.copy(), fs
    pad = min(len(x) - 1, int(round(2.0 * fs)))
    xp = np.concatenate([x[pad:0:-1], x, x[-2:-pad - 2:-1]])
    n_out = int(round(len(xp) * FS / fs))
    y = resample(xp, n_out)
    a = int(round(pad * FS / fs))
    n = int(round(len(x) * FS / fs))
    return y[a:a + n], FS


def load_trials(path, log):
    out = []
    for k, t in enumerate(sio.loadmat(path)["CAttached"][0]):
        t = t[0][0]
        names = t.dtype.names or ()
        if not {"fluo_time", "fluo_mean", "events_AP"} <= set(names):
            log["no_fluorescence"] += 1
            continue
        ft = np.asarray(t["fluo_time"], float).ravel()
        x = np.asarray(t["fluo_mean"], float).ravel()
        m = min(len(ft), len(x))
        ft, x = ft[:m], x[:m]
        ok = ~np.isnan(ft)
        ft, x = ft[ok], x[ok]
        if len(ft) < 10 or ft[-1] - ft[0] < MIN_SECONDS:
            log["too_short"] += 1
            continue
        bad = ~np.isfinite(x)
        if bad.mean() > 0.10:
            log["too_many_nans"] += 1
            continue
        if bad.any():
            log["nan_interpolated"] += 1
            x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
        fs = 1.0 / np.mean(np.diff(ft))
        ev = np.asarray(t["events_AP"], float).ravel()
        ev = ev[np.isfinite(ev)] / 1e4
        nu = noise_level(x, fs)
        y, fs_out = to_30hz(x, fs)
        # sample centres on the native time span; bins of one frame around them
        centres = np.linspace(ft[0], ft[-1], len(y))
        half = 0.5 * (centres[1] - centres[0])
        edges = np.append(centres - half, centres[-1] + half)
        counts, _ = np.histogram(ev, bins=edges)
        out.append(dict(trial=k, x=y.astype(np.float32), s=counts.astype(np.float32), nu=nu,
                        fs_native=float(fs), fs=float(1.0 / (centres[1] - centres[0])),
                        n_spikes_total=int(len(ev)), n_spikes_binned=int(counts.sum())))
    return out


def make_splits(groups_by_ds, rng):
    """70/15/15 by cell group, per dataset. Rounding is randomised per dataset so
    that small datasets still reach val and test on average."""
    split = {}
    for ds in sorted(groups_by_ds):
        g = sorted(groups_by_ds[ds])
        rng.shuffle(g)
        n = len(g)
        nt = max(1, int(round(0.15 * n)))
        nv = max(1, int(round(0.15 * n)))
        for i, name in enumerate(g):
            split[name] = "test" if i < nt else "val" if i < nt + nv else "train"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = dict(no_fluorescence=0, too_short=0, too_many_nans=0, nan_interpolated=0)
    recs, arrays = [], {}
    for d in sorted(os.listdir(a.gt)):
        m = re.match(r"DS(\d+)-", d)
        if not m or int(m.group(1)) not in EXC + EXTERNAL:
            continue
        ds = "DS%02d" % int(m.group(1))
        part = "exc" if int(m.group(1)) in EXC else "external"
        for f in sorted(glob.glob(os.path.join(a.gt, d, "*.mat"))):
            for t in load_trials(f, log):
                i = len(recs)
                arrays["x%d" % i] = t.pop("x")
                arrays["s%d" % i] = t.pop("s")
                sha = hashlib.sha1(arrays["x%d" % i].tobytes() + arrays["s%d" % i].tobytes()).hexdigest()
                recs.append(dict(i=i, ds=ds, dataset=d, part=part, file=os.path.basename(f),
                                 group=cell_group(ds, f), n=int(len(arrays["x%d" % i])),
                                 sha1=sha, **t))
    groups = {}
    for r in recs:
        if r["part"] == "exc":
            groups.setdefault(r["ds"], set()).add(r["group"])
    split = make_splits({k: list(v) for k, v in groups.items()}, np.random.default_rng(SEED))
    for r in recs:
        r["split"] = split.get(r["group"], "external")
    np.savez_compressed(os.path.join(a.out, "traces.npz"), **arrays)
    manifest = dict(fs=FS, seed=SEED, numpy=np.__version__, scipy=scipy.__version__, log=log,
                    min_seconds=MIN_SECONDS, exc=EXC, external=EXTERNAL, recordings=recs)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=0)
    out = dict(seed=SEED, rule="by cell group, per dataset, 70/15/15", groups=split,
               leave_one_dataset_out=["DS04", "DS09", "DS13", "DS19"])
    json.dump(out, open(a.splits, "w"), indent=1)
    print("recordings", len(recs), "log", log)
    for s in ("train", "val", "test", "external"):
        rr = [r for r in recs if r["split"] == s]
        print("%-9s groups %4d  recordings %5d  minutes %7.1f  spikes %7d (binned) %7d (all)" % (
            s, len({r["group"] for r in rr}), len(rr), sum(r["n"] for r in rr) / FS / 60,
            sum(r["n_spikes_binned"] for r in rr), sum(r["n_spikes_total"] for r in rr)))


if __name__ == "__main__":
    main()
