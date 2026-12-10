"""R0 audit (PROMPT_PHYSICS.md): which ground-truth files hold more than dF/F, spike times and a time axis?

    python data/audit_fields.py <Ground_truth folder> [out.json]

For every dataset folder: every top-level variable of every .mat file, every field of every trial struct in
`CAttached`, with the number of files (= neurons) and trials that have it, and for each field one example of its
shape, type and value range. Nothing is loaded into the project's data; this only reads and counts.
"""
import collections
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio

STANDARD = ("fluo_time", "fluo_mean", "events_AP")


def describe(v):
    a = np.asarray(v)
    d = dict(shape=list(a.shape), dtype=str(a.dtype))
    if a.dtype.kind in "fiu" and a.size:
        f = a.astype(float).ravel()
        f = f[np.isfinite(f)]
        if f.size:
            d.update(min=float(f.min()), max=float(f.max()), median=float(np.median(f)))
    elif a.dtype.kind in "US" and a.size:
        d["text"] = str(a.ravel()[0])[:80]
    return d


def main():
    root = sys.argv[1]
    out = {}
    for ds in sorted(os.listdir(root)):
        files = sorted(glob.glob(os.path.join(root, ds, "*.mat")))
        if not files:
            continue
        top = collections.Counter()
        f_files, f_trials, example = collections.Counter(), collections.Counter(), {}
        ne_files, ne_trials = collections.Counter(), collections.Counter()      # the field holds data (not an empty array)
        offs, rates, f0s, types = [], [], [], collections.Counter()
        n_trials = 0
        other_files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, ds, "*")) if not p.endswith(".mat"))
        for p in files:
            m = sio.loadmat(p)
            for k in m:
                if not k.startswith("__"):
                    top[k] += 1
            seen, seen_ne = set(), set()
            if "CAttached" not in m:
                continue
            for t in m["CAttached"][0]:
                t = t[0][0]
                if t.dtype.names is None:
                    continue
                n_trials += 1
                for name in t.dtype.names:
                    f_trials[name] += 1
                    seen.add(name)
                    if np.asarray(t[name]).size:
                        ne_trials[name] += 1
                        seen_ne.add(name)
                        if name not in example:
                            example[name] = describe(t[name])
                if "fluo_time" in t.dtype.names and np.asarray(t["fluo_time"]).size > 10:
                    ft = np.asarray(t["fluo_time"], float).ravel()
                    ft = ft[np.isfinite(ft)]
                    dt = float(np.median(np.diff(ft)))
                    if dt > 0:
                        rates.append(1.0 / dt)
                        offs.append(float(ft[0] / dt))                    # first sample time in frame periods
                if "F0" in t.dtype.names and np.asarray(t["F0"]).size == 1:
                    f0s.append(float(np.asarray(t["F0"]).ravel()[0]))
                if "cell_type" in t.dtype.names and np.asarray(t["cell_type"]).size:
                    types[str(np.asarray(t["cell_type"]).ravel()[0])] += 1
            for name in seen:
                f_files[name] += 1
            for name in seen_ne:
                ne_files[name] += 1
        out[ds] = dict(files=len(files), trials=n_trials, top_level=dict(top), other_files=other_files[:12],
                       fields={k: dict(files=f_files[k], trials=f_trials[k], files_with_data=ne_files[k], trials_with_data=ne_trials[k],
                                       example=example.get(k)) for k in sorted(f_trials)},
                       rate_hz=[float(np.min(rates)), float(np.median(rates)), float(np.max(rates))] if rates else None,
                       first_sample_frames=[float(np.percentile(offs, q)) for q in (0, 25, 50, 75, 100)] if offs else None,
                       first_sample_distinct=len(set(np.round(offs, 3))) if offs else 0,
                       F0=[float(np.min(f0s)), float(np.median(f0s)), float(np.max(f0s)), len(f0s)] if f0s else None, cell_types=dict(types))
        extra = [k for k in sorted(f_trials) if k not in STANDARD and ne_trials[k]]
        print("%-40s files %3d trials %4d rate %6.1f first sample (frames) %.2f..%.2f, %3d distinct | with data: %s"
              % (ds, len(files), n_trials, np.median(rates) if rates else 0, min(offs) if offs else 0, max(offs) if offs else 0,
                 len(set(np.round(offs, 3))) if offs else 0, ", ".join("%s %d/%d" % (k, ne_files[k], ne_trials[k]) for k in extra) or "none"), flush=True)
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
