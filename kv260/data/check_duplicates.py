"""Look for the same spike train appearing in more than one ground-truth file.

Hashes every trial separately (spike times relative to the first spike, rounded
to 1 ms), so shared trials are found even if files hold different trial sets.
Trials with fewer than 5 spikes are ignored: short trains collide by chance.

usage: python check_duplicates.py <Ground_truth dir>
"""
import collections
import glob
import os
import sys

import numpy as np
import scipy.io as sio

EXC = ["DS%02d" % k for k in range(3, 21)]


def main(root):
    seen = collections.defaultdict(set)
    n_trials = skipped = short = 0
    for d in sorted(os.listdir(root)):
        for f in sorted(glob.glob(os.path.join(root, d, "*.mat"))):
            for t in sio.loadmat(f)["CAttached"][0]:
                t = t[0][0]
                names = t.dtype.names or ()
                if not {"fluo_time", "fluo_mean", "events_AP"} <= set(names):
                    skipped += 1
                    continue
                n_trials += 1
                ev = np.ravel(t["events_AP"]).astype(float)
                ev = np.sort(ev[~np.isnan(ev)])
                if len(ev) < 5:
                    short += 1
                    continue
                key = tuple(np.round((ev - ev[0]) / 10.0).astype(int))
                seen[key].add(d + "/" + os.path.basename(f))
    groups = [sorted(v) for v in seen.values() if len(v) > 1]
    print("trials", n_trials, "skipped (no fluorescence)", skipped, "ignored (<5 spikes)", short)
    print("duplicate groups (any datasets):", len(groups))
    exc = [g for g in groups if sum(x.split("-")[0] in EXC for x in g) >= 2]
    print("groups with >= 2 files inside DS03-DS20:", len(exc))
    for g in exc:
        print("  ", g)
    pairs = collections.Counter()
    for g in groups:
        pairs[tuple(sorted({x.split("/")[0] for x in g}))] += 1
    for k, v in sorted(pairs.items()):
        print("%4d  %s" % (v, " + ".join(k)))


if __name__ == "__main__":
    main(sys.argv[1])
