"""Phase N1 step 6: export the kept indicator / cell-type banks and a mixed-bank golden stream for the existing kernel.

Banks: bank 0 = the deployed generalist (S0 seed 0); banks 1-3 = kept N1 banks (final versions trained on all datasets
of their group, `ml/n1_banks.py --final`). Formats: exactly the deployed kernel's (weights <12,3>, no refit), so the
generated header must equal hls/src/generated/banks_h16d8relu_w12h12.h in every format and shift constant (checked
here): the existing kernel and bitstream run these banks unchanged.

Mixed stream (24 neurons x 900 frames, as the existing testbench expects): neurons 0-5 on bank 0 (inputs from EXC
validation), 6-11 on bank 1 from frame 0, 12-17 and 18-23 on bank 0 until frame 300, then on banks 2 and 3 (the
testbench loads banks 2 and 3 as shadow-bank prefetches at frames 200 and 250 and requires them unused before 300).
Each neuron's input comes from its bank's datasets; noise native / nu 4 / nu 8 in turn; RESET_STATE on every fifth
neuron at frame 450. From frame 300 all four banks are used by different neurons in the same frame.

usage: python ref/export_banks_n1.py <tag> <bank1.pt>:<group> <bank2.pt>:<group> <bank3.pt>:<group>
"""
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from datasets import load  # noqa: E402
from estimator import make_noisy  # noqa: E402
from export_golden import dump_payload, dump_text, header, run_multi  # noqa: E402
from fixed_gru import FixedGRU, Spec  # noqa: E402
from fxp import Fmt, from_float  # noqa: E402
from n1_banks import GROUPS  # noqa: E402

N_FRAME, N_NEURON = 900, 24
SPEC = Spec(x=Fmt(16, 6), w=Fmt(12, 3), h=Fmt(12, 2), g=Fmt(12, 1, False), p=Fmt(14, 4), u=Fmt(16, 6), y=Fmt(16, 4, False),
            n_half=512, out="relu")
DEPLOYED_HEADER = os.path.join(HERE, "..", "hls", "src", "generated", "banks_h16d8relu_w12h12.h")


def arrays(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = {k: v.double().numpy() for k, v in ck["state"].items()}
    g, o = float(s["in_gain"][0]), float(s["in_off"][0])
    return dict(W_ih=s["w_ih"] * g, W_hh=s["w_hh"], b_ih=s["b_ih"] + s["w_ih"][:, 0] * o, b_hh=s["b_hh"], w_o=s["ro_w"], b_o=s["ro_b"])


def constants(path):
    return {m.group(1): m.group(2) for m in re.finditer(r"#define\s+(SG_\w+)\s+(\S+)", open(path).read())}


def main():
    tag = sys.argv[1]
    specs = [(os.path.join(r"C:\Users\areeb\spikgru-work\ckpt\phase3", "S0_s0.pt"), None)] + [tuple(a.rsplit(":", 1)) for a in sys.argv[2:5]]
    banks, clipped = [], []
    for p, _ in specs:
        sd = arrays(p)
        lim = (SPEC.w.hi + 0.5) / (1 << SPEC.w.f)
        clipped.append(int(sum((np.abs(sd[k]) > lim).sum() for k in ("W_ih", "W_hh", "w_o"))))
        banks.append(FixedGRU(sd, SPEC))
    rep = [b.acc_report() for b in banks]
    rng = np.random.default_rng(0)
    val = load(("val",), device="cpu")
    ext = load(("external",), device="cpu")

    def draw(store, dss, k):
        while True:
            i = int(rng.integers(len(store.recs)))
            r = store.recs[i]
            if (dss is None or r.ds in dss) and r.n >= N_FRAME + 100:
                a = int(store.starts[i]) + int(rng.integers(0, r.n - N_FRAME))
                x = store.x[a:a + N_FRAME].numpy().astype(np.float64)
                target = [None, 4.0, 8.0][k % 3]
                nu = np.full(N_FRAME, r.nu if target is None else max(target, r.nu))
                return make_noisy(x, r.nu, nu, 500 + k), (r.ds, r.group, "native" if target is None else target)

    xs, meta = [], []
    sched = np.zeros((N_FRAME, N_NEURON), int)
    for n in range(N_NEURON):
        b = n // 6                                            # 0,0,..,1,..,2,..,3
        grp = specs[b][1]
        x, m = draw(val, None, n) if grp is None else draw(ext, set(GROUPS[grp]), n)
        xs.append(x)
        meta.append((b, grp or "EXC val") + m)
        if b == 1:
            sched[:, n] = 1
        elif b >= 2:
            sched[300:, n] = b
    xraw = np.stack([from_float(x, SPEC.x) for x in xs], 1)[..., None]
    reset = np.zeros((N_FRAME, N_NEURON), bool)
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
                        reset=reset, bank_files=np.array([os.path.basename(p) for p, _ in specs]), spec=repr(SPEC),
                        neuron_meta=np.array([str(m) for m in meta]))
    print("banks:", [(os.path.basename(p), g) for p, g in specs])
    print("clipped weights per bank:", clipped, " accumulator integer bits:", [r["integer_bits"] for r in rep], "(kernel: 21)")
    print("header constants identical to the deployed kernel's (%d constants)" % len(a))
    print("wrote golden %s: %d frames x %d neurons, y in [%d, %d]; neuron meta: %s" % (tag, N_FRAME, N_NEURON, y.min(), y.max(), meta[::6]))


if __name__ == "__main__":
    main()
