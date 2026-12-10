"""Data for the live demo (sagru_demo.cpp on the board, demo_plot.py on the laptop).

Every one of the N neuron slots replays a real held-out CASCADE recording at 30 Hz:
  - slots 0..3     EXC test recordings on bank 0 (the deployed generalist)       [showcase]
  - slots 4, 5     two GCaMP8 recordings (DS30-32, two different cells) on bank 0 [showcase]
  - slots 6, 7     the same two GCaMP8 recordings on bank 1 (the GCaMP8 bank)    [showcase]
The GCaMP8 recordings were never seen by the generalist, but the deployed GCaMP8 bank (gcamp8_all_a_s0.pt, the
`--final` version) was trained on all GCaMP8 datasets, these cells included. The demo shows what the bank does; its
held-out accuracy is the leave-one-dataset-out result in the paper (median r 0.912), not what the demo shows.
  - slots 8..N-1   all EXC test recordings and the GCaMP8 recordings in turn, on bank 0 / bank 1 respectively
Inputs are quantized exactly as the golden vectors are, and every slot's expected output comes from the bit-exact
integer model (ref/fixed_gru.py), so the board can check all N outputs of every frame.

Writes to --out:
  demo_meta.txt      T M N K, then the K showcase slots
  demo_x.bin         int16  [M][T]   quantized dF/F of each source recording
  demo_y.bin         uint16 [2][M][T] expected outputs on bank 0 and bank 1
  demo_slots.bin     int32 src[N], then uint8 bank[N]
  demo_payload.txt   the two LOAD_BANK payloads (rows 0, 1 of the N1 bank library)
  demo_view.npz      laptop side: float dF/F, ground-truth rate and spikes of the showcase slots, labels

usage: python sw/board/demo/export_demo.py --out <dir> [--frames 1800] [--neurons 57344]
       (SAGRU_DATA must point at the processed 30 Hz data, see REPRODUCE.md step 1)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KV = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(KV, "ref"))
sys.path.insert(0, os.path.join(KV, "ml"))
from datasets import load  # noqa: E402
from export_banks_n1 import SPEC, arrays  # noqa: E402
from export_golden import payload, run_multi  # noqa: E402
from fixed_gru import FixedGRU  # noqa: E402
from fxp import from_float  # noqa: E402

BANKS = [os.path.join(KV, "ckpt", "phase3", "S0_s0.pt"), os.path.join(KV, "ckpt", "n1", "gcamp8_all_a_s0.pt")]
PAYLOADS = os.path.join(KV, "ref", "golden", "txt_h16d8relu_w12h12_n1", "h16d8relu_w12h12_n1_payload.txt")
GCAMP8 = {"DS30", "DS31", "DS32"}
K = 8


def window(store, i, T):
    """The T-frame window of recording i with the most spikes (a demo should show activity)."""
    r = store.recs[i]
    a0 = int(store.starts[i])
    s = store.s[a0:a0 + r.n].numpy()
    c = np.concatenate([[0], np.cumsum(s)])
    best = int(np.argmax(c[T:] - c[:-T])) if r.n > T else 0
    a = a0 + best
    return (store.x[a:a + T].numpy().astype(np.float64), store.targets["gauss"][a:a + T].numpy(), s[best:best + T],
            "%s %s" % (r.ds, r.group))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=1800)
    ap.add_argument("--neurons", type=int, default=57344)
    a = ap.parse_args()
    T, N = a.frames, a.neurons
    os.makedirs(a.out, exist_ok=True)

    test = load(("test",), device="cpu")
    ext = load(("external",), device="cpu")
    exc = [i for i, r in enumerate(test.recs) if r.n >= T]
    g8 = [i for i, r in enumerate(ext.recs) if r.ds in GCAMP8 and r.n >= T]
    exc.sort(key=lambda i: -test.recs[i].n_spikes)
    g8.sort(key=lambda i: -ext.recs[i].n_spikes)

    def distinct(store, idx):                             # one recording per cell group first, so showcases differ
        seen, first, rest = set(), [], []
        for i in idx:
            (rest if store.recs[i].group in seen else first).append(i)
            seen.add(store.recs[i].group)
        return first + rest

    exc, g8 = distinct(test, exc), distinct(ext, g8)
    if len(exc) < 4 or len(g8) < 2:
        raise SystemExit("not enough recordings of %d frames: %d EXC test, %d GCaMP8" % (T, len(exc), len(g8)))
    srcs = [window(test, i, T) for i in exc] + [window(ext, i, T) for i in g8]
    n_exc = len(exc)
    M = len(srcs)
    print("sources: %d EXC test + %d GCaMP8 recordings of at least %d frames" % (n_exc, len(g8), T))

    banks = [FixedGRU(arrays(p), SPEC) for p in BANKS]
    lib = np.loadtxt(PAYLOADS, dtype=np.int64)
    for b, m in enumerate(banks):
        assert np.array_equal(payload(m), lib[b]), "bank %d differs from the bank library payload" % b

    xraw = np.stack([from_float(s[0], SPEC.x) for s in srcs], 1)              # [T][M]
    y = np.stack([run_multi(banks, xraw[..., None], np.full((T, M), b), np.zeros((T, M), bool))[0] for b in (0, 1)])
    assert y.min() >= 0 and y.max() < 65536

    show_src = [0, 1, 2, 3, n_exc, n_exc + 1, n_exc, n_exc + 1]
    show_bank = [0, 0, 0, 0, 0, 0, 1, 1]
    src = np.empty(N, np.int32)
    bank = np.empty(N, np.uint8)
    src[:K], bank[:K] = show_src, show_bank
    for s in range(K, N):
        j = (s - K) % M
        src[s], bank[s] = j, 0 if j < n_exc else 1

    with open(os.path.join(a.out, "demo_meta.txt"), "w", newline="\n") as f:
        f.write("%d %d %d %d\n%s\n" % (T, M, N, K, " ".join(str(i) for i in range(K))))
    xraw.T.astype(np.int16).tofile(os.path.join(a.out, "demo_x.bin"))
    np.ascontiguousarray(y.transpose(0, 2, 1)).astype(np.uint16).tofile(os.path.join(a.out, "demo_y.bin"))
    with open(os.path.join(a.out, "demo_slots.bin"), "wb") as f:
        f.write(src.tobytes())
        f.write(bank.tobytes())
    np.savetxt(os.path.join(a.out, "demo_payload.txt"), lib[:2], fmt="%d")
    labels = ["%s, %s" % (srcs[s][3], "GCaMP8 bank (trained on GCaMP8 incl. this cell)" if b else
                          "generalist (never saw this cell)") for s, b in zip(show_src, show_bank)]
    np.savez_compressed(os.path.join(a.out, "demo_view.npz"),
                        dff=np.stack([srcs[s][0] for s in show_src]), rate=np.stack([srcs[s][1] for s in show_src]),
                        spikes=np.stack([srcs[s][2] for s in show_src]), labels=np.array(labels),
                        y_expect=np.stack([y[b, :, s] for s, b in zip(show_src, show_bank)]),
                        y_other=np.stack([y[1 - b, :, s] for s, b in zip(show_src, show_bank)]),
                        y_scale=float(2 ** -SPEC.y.f), delay=8, fs=30.0, n_slots=N)
    print("wrote %s: T %d, M %d sources, N %d slots; outputs y in [%d, %d]; showcase: %s"
          % (a.out, T, M, N, y.min(), y.max(), labels))


if __name__ == "__main__":
    main()
