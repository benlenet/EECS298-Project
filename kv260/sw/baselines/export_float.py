"""Export the float model and the benchmark traces used by every CPU baseline (desktop and A53).

The model is bank 0 of the golden set (S0 generalist, GRU H=16, delay 8, relu), with the input scaling folded
into the input weights exactly as for the fixed-point kernel. The traces are the golden validation inputs
(24 neurons x 900 frames, already on the kernel's input grid); benchmarks tile them to N neurons.
A float64 reference output for the first 24 neurons is stored so each baseline can check its own arithmetic.

usage: python sw/baselines/export_float.py [<ckpt> [<golden tag>]]  ->  sw/baselines/bench_model.npz
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "ref"))
from export_golden import spec_arrays  # noqa: E402


def gru_ref(sd, x):
    """float64 numpy GRU (PyTorch equations) over x (T, N) -> y (T, N)."""
    H = sd["W_hh"].shape[1]
    h = np.zeros((x.shape[1], H))
    ys = []
    for t in range(x.shape[0]):
        gi = x[t][:, None] * sd["W_ih"][:, 0] + sd["b_ih"]
        gh = h @ sd["W_hh"].T + sd["b_hh"]
        r = 1 / (1 + np.exp(-(gi[:, :H] + gh[:, :H])))
        z = 1 / (1 + np.exp(-(gi[:, H:2 * H] + gh[:, H:2 * H])))
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * n + z * h
        ys.append(np.maximum(h @ sd["w_o"] + sd["b_o"][0], 0))
    return np.stack(ys)


def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\areeb\spikgru-work\ckpt\phase3\S0_s0.pt"
    tag = sys.argv[2] if len(sys.argv) > 2 else "h16d8relu_w12h12"
    sd, arch = spec_arrays(ck)
    assert arch["out"] == "relu"
    g = np.load(os.path.join(ROOT, "ref", "golden", tag + ".npz"))
    x = g["x"].astype(np.float64) / 2 ** 6                        # raw <16,6> -> float, (T, 24)
    y = gru_ref(sd, x)
    # cross-check against the PyTorch model on the same inputs
    from spec import SpecGRU  # noqa: E402
    st = torch.load(ck, map_location="cpu", weights_only=False)
    m = SpecGRU(arch["H"], out=arch["out"])
    m.load_state_dict(st["state"], strict=False)
    with torch.no_grad():
        yt = m(torch.tensor(x.T, dtype=torch.float64).float()).double().numpy().T
    err = float(np.abs(yt - y).max())
    assert err < 1e-3, "numpy reference differs from torch by %g" % err
    out = os.path.join(HERE, "bench_model.npz")
    np.savez_compressed(out, W_ih=sd["W_ih"], W_hh=sd["W_hh"], b_ih=sd["b_ih"], b_hh=sd["b_hh"], w_o=sd["w_o"],
                        b_o=np.asarray(sd["b_o"]).reshape(1), x=x, y_ref=y, source=os.path.basename(ck), tag=tag)
    print("wrote %s: H %d, x %s, numpy vs torch max |dy| %.2e" % (out, arch["H"], x.shape, err))


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    main()
