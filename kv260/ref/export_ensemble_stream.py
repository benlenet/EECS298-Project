"""Overnight O0: a held-out reference stream for the delay ensemble on the board (binary files for sagru_host2).

Banks as in ref/export_delay_ensemble.py (0 = S0 d8, 1-3 = SEP d = 2 / 4 / 6, seed 0, deployed formats). R0 ROIs, each
a random T-frame snippet of a held-out (external) recording, noise native / nu 4 / nu 8 in turn; every ROI runs on
banks 1, 2, 3 (three slots, same input, zero state at frame 0, no resets). The bit-exact integer model gives the three
outputs per ROI and frame; the ensemble output is defined in integers (this is the definition the host, and later the
kernel, must reproduce):

    s[t]   = y_d2[t - 4] + y_d4[t - 2] + y_d6[t]          (the three estimates of target frame t - 6; uint32)
    avg[t] = (s[t] * 21845 + 32768) >> 16                 (rounded multiply by 1/3 in Q16; fits 32 bits)   for t >= 4

Files (little endian, frame-major): <out>_x.bin int16 [T][R0]; <out>_y.bin uint16 [T][R0][3] (d2, d4, d6);
<out>_avg.bin uint16 [T][R0] (frames 0-3 are 0 and not checked); <out>_meta.txt "T R0".
usage: python ref/export_ensemble_stream.py <out prefix> [--rois 256] [--frames 900]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from datasets import load  # noqa: E402
from estimator import make_noisy  # noqa: E402
from export_banks_n1 import SPEC  # noqa: E402
from export_delay_ensemble import state  # noqa: E402
from export_golden import run_multi  # noqa: E402
from fixed_gru import FixedGRU  # noqa: E402
from fxp import from_float  # noqa: E402
from n1_fixed import arrays as spec_arrays  # noqa: E402


def avg3(y2, y4, y6):
    s = y2.astype(np.uint64) + y4.astype(np.uint64) + y6.astype(np.uint64)
    return ((s * 21845 + 32768) >> 16).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rois", type=int, default=256)
    ap.add_argument("--frames", type=int, default=900)
    a = ap.parse_args()
    T, R0 = a.frames, a.rois
    banks = [FixedGRU(spec_arrays({k: v.cpu() for k, v in state(d).items()}), SPEC) for d in (8, 2, 4, 6)]
    rng = np.random.default_rng(1)
    ext = load(("external",), device="cpu", kinds=("gauss",))
    ok = [i for i, r in enumerate(ext.recs) if r.n >= T + 100]
    xs = []
    for roi in range(R0):
        i = ok[int(rng.integers(len(ok)))]
        r = ext.recs[i]
        a0 = int(ext.starts[i]) + int(rng.integers(0, r.n - T))
        x = ext.x[a0:a0 + T].numpy().astype(np.float64)
        target = [None, 4.0, 8.0][roi % 3]
        nu = np.full(T, r.nu if target is None else max(target, r.nu))
        xs.append(from_float(make_noisy(x, r.nu, nu, 900 + roi), SPEC.x))
    x = np.stack(xs, 1)                                              # [T][R0] raw int
    xraw = np.repeat(x, 3, axis=1)[..., None]                        # slots 3r + j
    sched = np.tile(np.array([1, 2, 3]), R0)[None].repeat(T, 0)
    reset = np.zeros((T, 3 * R0), bool)
    y, _ = run_multi(banks, xraw, sched, reset)
    y = np.asarray(y).reshape(T, R0, 3)
    avg = np.zeros((T, R0), np.uint16)
    avg[4:] = avg3(y[:-4, :, 0], y[2:-2, :, 1], y[4:, :, 2])
    x.astype("<i2").tofile(a.out + "_x.bin")
    y.astype("<u2").tofile(a.out + "_y.bin")
    avg.astype("<u2").tofile(a.out + "_avg.bin")
    open(a.out + "_meta.txt", "w").write("%d %d\n" % (T, R0))
    print("wrote %s_*: T %d, R0 %d, y max %d, avg max %d, nonzero avg %.1f%%" % (a.out, T, R0, y.max(), avg.max(), 100 * (avg > 0).mean()))


if __name__ == "__main__":
    main()
