"""R5 (PROMPT_PHYSICS.md): the signals outside dF/F, for the recordings that have them, on the project's 30 Hz time base.

    python data/preprocess_extras.py <Ground_truth folder> [<processed folder>]   -> <processed>/extras.npz, results/r5_f0.csv

For every recording of the processed manifest (same files, same trials, same NaN handling and the same resampling as
data/preprocess.py):
  DS28 to DS33   F0 per trial, recovered exactly from the published relation dF/F = (raw - 0.8 * neuropil - F0) / F0;
                 the neuropil trace as it enters the published dF/F, npil = 0.8 * (neuropil - median(neuropil)) / F0,
                 resampled to 30 Hz; and the uncorrected trace raw_dff = (raw - median-based baseline) / F0 is NOT stored
                 (it equals dF/F + npil up to a constant).
  DS04 to DS09, DS14, DS17, DS18, DS19   the stored scalar F0 (detector counts).
extras.npz: f0_<i> (scalar) for every recording that has one, npil_<i> (float32, the recording's length) where a
neuropil trace exists. results/r5_f0.csv: one row per cell group with its median F0, for the F0 against spike-size check.
A recording is checked against the processed trace: the resampled published dF/F must equal the stored one.
"""
import csv
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from preprocess import to_30hz  # noqa: E402

NPIL = ("DS28", "DS29", "DS30", "DS31", "DS32", "DS33")


def main():
    root = sys.argv[1]
    proc = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\areeb\sagru-work\processed"
    man = json.load(open(os.path.join(proc, "manifest.json")))
    z = np.load(os.path.join(proc, "traces.npz"))
    out, rows, cache = {}, {}, {}
    n_np = n_f0 = 0
    worst = 0.0
    for r in man["recordings"]:
        path = os.path.join(root, r["dataset"], r["file"])
        if path not in cache:
            cache.clear()
            cache[path] = sio.loadmat(path)["CAttached"][0]
        t = cache[path][r["trial"]][0][0]
        names = t.dtype.names or ()
        f0 = None
        if r["ds"] in NPIL and "fluo_raw" in names and np.asarray(t["fluo_raw"]).size:
            ft = np.asarray(t["fluo_time"], float).ravel()
            x = np.asarray(t["fluo_mean"], float).ravel()
            raw = np.asarray(t["fluo_raw"], float).ravel()
            npil = np.asarray(t["neuropil"], float).ravel()
            m = min(len(ft), len(x))
            ok = ~np.isnan(ft[:m])
            ft, x, raw, npil = ft[:m][ok], x[:m][ok], raw[:m][ok], npil[:m][ok]
            good = np.isfinite(x) & np.isfinite(raw) & np.isfinite(npil)
            f0 = float(np.median(((raw - 0.8 * npil) / (1.0 + x))[good & (np.abs(1.0 + x) > 0.2)]))
            tr = 0.8 * (npil - np.nanmedian(npil)) / f0
            bad = ~np.isfinite(tr)
            if bad.any():
                tr[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), tr[~bad])
            fs = 1.0 / np.mean(np.diff(ft))
            y, _ = to_30hz(tr, fs)
            xs = z["x%d" % r["i"]]
            if len(y) != len(xs):
                raise SystemExit("length mismatch for recording %d: %d vs %d" % (r["i"], len(y), len(xs)))
            xb = x.copy()
            b2 = ~np.isfinite(xb)
            if b2.any():
                xb[b2] = np.interp(np.flatnonzero(b2), np.flatnonzero(~b2), xb[~b2])
            worst = max(worst, float(np.abs(to_30hz(xb, fs)[0] - xs).max()))
            out["npil_%d" % r["i"]] = y.astype(np.float32)
            n_np += 1
        elif "F0" in names and np.asarray(t["F0"]).size == 1:
            f0 = float(np.asarray(t["F0"]).ravel()[0])
        if f0 is not None and np.isfinite(f0) and f0 > 0:
            out["f0_%d" % r["i"]] = np.float32(f0)
            n_f0 += 1
            rows.setdefault((r["ds"], r["group"], r["split"]), []).append(f0)
    np.savez_compressed(os.path.join(proc, "extras.npz"), **out)
    with open(os.path.join(HERE, "..", "results", "r5_f0.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ds", "group", "split", "recordings", "f0_median", "f0_min", "f0_max"])
        for (ds, g, sp), v in sorted(rows.items()):
            w.writerow([ds, g, sp, len(v), round(float(np.median(v)), 3), round(float(np.min(v)), 3), round(float(np.max(v)), 3)])
    print("recordings with F0: %d (cell groups %d); with a neuropil trace: %d; largest |resampled dF/F - stored trace| %.2e"
          % (n_f0, len(rows), n_np, worst))


if __name__ == "__main__":
    main()
