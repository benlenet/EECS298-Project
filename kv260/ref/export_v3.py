"""Overnight O2: golden vectors for kernel v3 (eight bank slots, start offset, wide map port, ensemble modes).

Banks (deployed formats, weights <12,3>, no refit; the header constants must equal the deployed kernel's except
SG_NBANK = 8): 0 = generalist S0 (d 8), 1-3 = N2's SEP d = 2 / 4 / 6 (the delay ensemble), 4 = GCaMP8, 5 = interneurons,
6 = spinal, 7 = GCaMP8 d = 4 (all seed 0, the exported checkpoints of ref/golden/bank_library.json).

Main stream (24 neurons x 900 frames; files as for every earlier tag): neurons 0-11 from EXC validation, 12-23 from
held-out recordings, noise native / nu 4 / nu 8 in turn. Bank schedule: frames 0-299 bank n % 2 (the testbench
prefetches the other banks as shadow slots and requires them unused before frame 300), 300-599 bank n % 8, from 600
bank (n + 3) % 8; neuron 7 alone moves to bank 5 for frames 500-549 (a single-neuron map change). RESET_STATE on every
fifth neuron at frame 450 and on neurons 3, 11, 19 at frame 700.

Ensemble stream (8 ROIs x 3 slots x 900 frames) for the ensemble modes: slot 3r + j on bank 1 + j, one input per ROI;
RESET of whole ROIs (three slots and the history) for ROI 2 at frame 3 and ROIs 0 and 5 at frame 450. Outputs: the
three raw outputs per ROI and the kernel's combined output
    avg[t] = ((y_d2[t-4] + y_d4[t-2] + y_d6[t]) * 21845 + 32768) >> 16
with the terms from before the ROI's last reset (or the stream start) counted as zero. Files <tag>_ex.txt [T][8],
_ey.txt [T][24], _eavg.txt [T][8], _ereset.txt [T][8].
-> ref/golden/txt_<tag>/, ref/golden/<tag>.npz, hls/src/generated/banks_<tag>.h
usage: python ref/export_v3.py h16d8relu_w12h12_v3
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from datasets import load  # noqa: E402
from estimator import make_noisy  # noqa: E402
from export_banks_n1 import DEPLOYED_HEADER, SPEC, constants  # noqa: E402
from export_golden import dump_payload, dump_text, header, run_multi  # noqa: E402
from fixed_gru import FixedGRU  # noqa: E402
from fxp import from_float  # noqa: E402
from n1_fixed import arrays as spec_arrays  # noqa: E402

T, N, R = 900, 24, 8
CK = r"C:\Users\areeb\sagru-work\ckpt"
BANKS = [("generalist d8", "phase3/S0_s0.pt"), ("SEP d2", "n2/sep2_s0.pt"), ("SEP d4", "n2/sep4_s0.pt"), ("SEP d6", "n2/sep6_s0.pt"),
         ("gcamp8", "n1/gcamp8_all_a_s0.pt"), ("interneurons", "n1/interneurons_all_b_s0.pt"), ("spinal", "n1/spinal_all_b_s0.pt"),
         ("gcamp8 d4", "n1/gcamp8_d4_all_a_s0.pt")]


def state(rel):
    st = dict(torch.load(os.path.join(CK, rel), map_location="cpu", weights_only=False)["state"])
    if st["ro_w"].dim() == 2:                                        # N2's single-delay models keep a (H, 1) readout
        st["ro_w"], st["ro_b"] = st["ro_w"][:, 0].clone(), st["ro_b"][:1].clone()
    return {k: v.cpu() for k, v in st.items()}


def combine(y, reset):
    """The kernel's history process: y [T][R][3], reset [T][R] -> avg [T][R]."""
    h0 = np.zeros((y.shape[1], 4), np.int64)                         # y_j0 at t-1 .. t-4
    h1 = np.zeros((y.shape[1], 2), np.int64)                         # y_j1 at t-1, t-2
    avg = np.zeros(y.shape[:2], np.int64)
    for t in range(len(y)):
        h0[reset[t]] = 0
        h1[reset[t]] = 0
        s = h0[:, 3] + h1[:, 1] + y[t, :, 2]
        avg[t] = (s * 21845 + 32768) >> 16
        h0 = np.concatenate([y[t, :, 0:1], h0[:, :3]], 1)
        h1 = np.concatenate([y[t, :, 1:2], h1[:, :1]], 1)
    return avg


def main():
    tag = sys.argv[1]
    banks, clipped = [], []
    for _, rel in BANKS:
        sd = spec_arrays(state(rel))
        lim = (SPEC.w.hi + 0.5) / (1 << SPEC.w.f)
        clipped.append(int(sum((np.abs(sd[k]) > lim).sum() for k in ("W_ih", "W_hh", "w_o"))))
        banks.append(FixedGRU(sd, SPEC))
    rng = np.random.default_rng(3)
    val, ext = load(("val",), device="cpu", kinds=("gauss",)), load(("external",), device="cpu", kinds=("gauss",))

    def draw(store, k):
        while True:
            i = int(rng.integers(len(store.recs)))
            r = store.recs[i]
            if r.n >= T + 100:
                a = int(store.starts[i]) + int(rng.integers(0, r.n - T))
                x = store.x[a:a + T].numpy().astype(np.float64)
                target = [None, 4.0, 8.0][k % 3]
                nu = np.full(T, r.nu if target is None else max(target, r.nu))
                return from_float(make_noisy(x, r.nu, nu, 700 + k), SPEC.x)

    # ---- main stream
    xraw = np.stack([draw(val if n < 12 else ext, n) for n in range(N)], 1)[..., None]
    n_idx = np.arange(N)
    sched = np.zeros((T, N), int)
    sched[:300] = n_idx % 2
    sched[300:600] = n_idx % 8
    sched[600:] = (n_idx + 3) % 8
    sched[500:550, 7] = 5
    reset = np.zeros((T, N), bool)
    reset[450, ::5] = True
    reset[700, [3, 11, 19]] = True
    y, hs = run_multi(banks, xraw, sched, reset)
    # ---- ensemble stream
    ex = np.stack([draw(val if r < 4 else ext, 100 + r) for r in range(R)], 1)            # [T][R]
    er = np.zeros((T, R), bool)
    er[3, 2] = True
    er[450, [0, 5]] = True
    ey, _ = run_multi(banks, np.repeat(ex, 3, axis=1)[..., None], np.tile(np.array([1, 2, 3]), R)[None].repeat(T, 0), np.repeat(er, 3, axis=1))
    ey = np.asarray(ey)
    eavg = combine(ey.reshape(T, R, 3), er)
    # cross-check with the closed form of ref/export_ensemble_stream.py where no reset is within the last four frames
    y3 = ey.reshape(T, R, 3)
    ref = ((y3[:-4, :, 0] + y3[2:-2, :, 1] + y3[4:, :, 2]) * 21845 + 32768) >> 16
    recent = np.zeros((T, R), bool)
    for t in range(T):
        recent[t] = er[max(0, t - 3):t + 1].any(0)
    recent[:4] = True
    ok = ~recent[4:]
    assert (eavg[4:][ok] == ref[ok]).all()

    gen = os.path.join(HERE, "..", "hls", "src", "generated")
    hpath = os.path.join(gen, "banks_%s.h" % tag)
    header(hpath, tag, banks, SPEC, SPEC.f_acc)
    a, b = constants(DEPLOYED_HEADER), constants(hpath)
    diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == {"SG_NBANK": ("4", "8")}, "header constants differ from the deployed kernel beyond SG_NBANK: %s" % diff
    prefix = os.path.join(HERE, "golden", "txt_%s" % tag, tag)
    dump_text(prefix, xraw[..., 0], y, hs[:32], sched, reset)
    dump_payload(prefix, banks)
    np.savetxt(prefix + "_ex.txt", ex.astype(np.int64), fmt="%d")
    np.savetxt(prefix + "_ey.txt", ey.astype(np.int64), fmt="%d")
    np.savetxt(prefix + "_eavg.txt", eavg, fmt="%d")
    np.savetxt(prefix + "_ereset.txt", er.astype(np.int64), fmt="%d")
    np.savez_compressed(os.path.join(HERE, "golden", "%s.npz" % tag), x=xraw[..., 0].astype(np.int64), y=y, h_first=hs[:32], sched=sched,
                        reset=reset, ex=ex.astype(np.int64), ey=ey, eavg=eavg, ereset=er, spec=repr(SPEC),
                        banks=np.array(["%s: %s" % b for b in BANKS]))
    print("banks:", [b[0] for b in BANKS])
    print("clipped weights per bank:", clipped, " accumulator integer bits:", [bk.acc_report()["integer_bits"] for bk in banks], "(kernel: 21)")
    print("header constants identical to the deployed kernel's except SG_NBANK = 8 (%d constants)" % len(a))
    print("main stream: %d frames x %d neurons, banks used per frame range: %s / %s / %s, y in [%d, %d]" % (
        T, N, sorted(set(sched[:300].ravel())), sorted(set(sched[300:600].ravel())), sorted(set(sched[600:].ravel())), y.min(), y.max()))
    print("ensemble stream: %d ROIs x 3 slots, raw y in [%d, %d], avg in [%d, %d], nonzero avg %.1f%%, closed form checked on %d values" % (
        R, ey.min(), ey.max(), eavg.min(), eavg.max(), 100 * (eavg > 0).mean(), int(ok.sum())))


if __name__ == "__main__":
    main()
