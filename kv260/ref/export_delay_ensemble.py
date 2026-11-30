"""Phase E6 check (3): golden stream for the HE4 delay ensemble on the existing kernel (no kernel change).

Banks: 0 = the deployed generalist (S0 seed 0, d = 8), 1-3 = N2's SEP d = 2 / 4 / 6 (seed 0) in the deployed formats.
Stream (24 neurons x 900 frames, as the existing testbench expects): 6 ROIs x 4 slots; the 4 slots of a ROI receive the
same input and are bank-mapped to banks 0, 1, 2, 3 (so the d = 2 / 4 / 6 ensemble and the deployed model run side by
side on identical inputs); inputs from EXC validation, noise native / nu 4 / nu 8 in turn; RESET_STATE on every fifth
neuron at frame 450. Header constants must equal the deployed kernel's. -> ref/golden/txt_<tag>/, ref/golden/<tag>.npz
usage: python ref/export_delay_ensemble.py h16d8relu_w12h12_e6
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

N_FRAME, N_ROI, K = 900, 6, 4
CK = r"C:\Users\areeb\spikgru-work\ckpt"


def state(d):
    if d == 8:
        return torch.load(os.path.join(CK, "phase3", "S0_s0.pt"), map_location="cpu", weights_only=False)["state"]
    st = dict(torch.load(os.path.join(CK, "n2", "sep%d_s0.pt" % d), map_location="cpu", weights_only=False)["state"])
    st["ro_w"], st["ro_b"] = st["ro_w"][:, 0].clone(), st["ro_b"][:1].clone()
    return st


def main():
    tag = sys.argv[1]
    banks, clipped = [], []
    for d in (8, 2, 4, 6):
        sd = spec_arrays({k: v.cpu() for k, v in state(d).items()})
        lim = (SPEC.w.hi + 0.5) / (1 << SPEC.w.f)
        clipped.append(int(sum((np.abs(sd[k]) > lim).sum() for k in ("W_ih", "W_hh", "w_o"))))
        banks.append(FixedGRU(sd, SPEC))
    rng = np.random.default_rng(0)
    val = load(("val",), device="cpu")
    xs, meta = [], []
    for roi in range(N_ROI):
        while True:
            i = int(rng.integers(len(val.recs)))
            r = val.recs[i]
            if r.n >= N_FRAME + 100:
                break
        a = int(val.starts[i]) + int(rng.integers(0, r.n - N_FRAME))
        x = val.x[a:a + N_FRAME].numpy().astype(np.float64)
        target = [None, 4.0, 8.0][roi % 3]
        nu = np.full(N_FRAME, r.nu if target is None else max(target, r.nu))
        xn = make_noisy(x, r.nu, nu, 600 + roi)
        for _ in range(K):
            xs.append(xn)
        meta.append((r.ds, r.group, "native" if target is None else target))
    xraw = np.stack([from_float(x, SPEC.x) for x in xs], 1)[..., None]
    sched = np.tile(np.arange(K), N_ROI)[None].repeat(N_FRAME, 0)            # neuron n -> bank n % 4
    # the existing testbench loads banks 2 and 3 as shadow-slot prefetches at frames 200 / 250 and requires them
    # unused before frame 300: those slots run on bank 0 until then (as a session that prefetches its banks)
    sched[:300][sched[:300] >= 2] = 0
    reset = np.zeros((N_FRAME, N_ROI * K), bool)
    reset[450, ::5] = True
    y, hs = run_multi(banks, xraw, sched, reset)
    gen = os.path.join(HERE, "..", "hls", "src", "generated")
    hpath = os.path.join(gen, "banks_%s.h" % tag)
    header(hpath, tag, banks, SPEC, SPEC.f_acc)
    a, b = constants(DEPLOYED_HEADER), constants(hpath)
    diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert not diff, "header constants differ from the deployed kernel: %s" % diff
    dump_text(os.path.join(HERE, "golden", "txt_%s" % tag, tag), xraw[..., 0], y, hs[:32], sched, reset)
    dump_payload(os.path.join(HERE, "golden", "txt_%s" % tag, tag), banks)
    np.savez_compressed(os.path.join(HERE, "golden", "%s.npz" % tag), x=xraw[..., 0].astype(np.int64), y=y, h_first=hs[:32], sched=sched,
                        reset=reset, spec=repr(SPEC), roi_meta=np.array([str(m) for m in meta]))
    print("banks: S0 (d8), SEP d2 / d4 / d6; clipped weights per bank:", clipped, " accumulator integer bits:",
          [bk.acc_report()["integer_bits"] for bk in banks], "(kernel: 21)")
    print("header constants identical to the deployed kernel's (%d constants)" % len(a))
    print("wrote golden %s: %d frames x %d neurons (%d ROIs x %d slots), y in [%d, %d]" % (tag, N_FRAME, N_ROI * K, N_ROI, K, y.min(), y.max()))


if __name__ == "__main__":
    main()
