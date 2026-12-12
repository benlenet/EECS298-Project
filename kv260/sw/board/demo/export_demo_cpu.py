"""Extra files for the CPU version of the live demo (sagru_demo_cpu.cpp), written next to export_demo.py's output.

The CPU runs the paper's CPU baseline arithmetic (sw/baselines/gru_cpu.cpp: float32, PyTorch GRU equations, ReLU
readout) on the same quantized inputs the FPGA gets (demo_x.bin), with the same two banks (the generalist and the
GCaMP8 bank, float weights with the input affine folded in, as for the fixed-point kernel). The FPGA is checked
against the bit-exact integer model; the CPU is checked against a float64 reference of the same float model.

Writes to <demo dir>:
  demo_cpu_model.txt   the input scale (demo_x.bin raw value -> dF/F), then per bank: H, then W_ih[3H], W_hh[3H*H] row-major, b_ih[3H], b_hh[3H], w_o[H], b_o
  demo_yf.bin          float32 [2][M][T] float64-reference outputs (spikes per frame) on bank 0 and bank 1

usage: python sw/board/demo/export_demo_cpu.py <demo dir>
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KV = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(KV, "ref"))
sys.path.insert(0, os.path.join(KV, "ml"))
sys.path.insert(0, os.path.join(KV, "sw", "baselines"))
from export_banks_n1 import SPEC, arrays  # noqa: E402
from export_demo import BANKS  # noqa: E402
from export_float import gru_ref  # noqa: E402


def main():
    d = sys.argv[1]
    T, M, N, K = (int(v) for v in open(os.path.join(d, "demo_meta.txt")).readline().split())
    x = np.fromfile(os.path.join(d, "demo_x.bin"), np.int16).reshape(M, T).astype(np.float64) * 2.0 ** -SPEC.x.f
    banks = [arrays(p) for p in BANKS]

    # bank 0 must be the model behind the paper's CPU baselines (sw/baselines/bench_model.npz)
    ref = np.load(os.path.join(KV, "sw", "baselines", "bench_model.npz"))
    for k in ("W_ih", "W_hh", "b_ih", "b_hh", "w_o"):
        assert np.allclose(banks[0][k], ref[k], atol=1e-12), "bank 0 %s differs from bench_model.npz" % k

    with open(os.path.join(d, "demo_cpu_model.txt"), "w", newline="\n") as f:
        f.write("%.17g\n" % 2.0 ** -SPEC.x.f)                          # input scale: demo_x.bin raw -> dF/F
        for sd in banks:
            H = sd["W_hh"].shape[1]
            f.write("%d\n" % H)
            for v in (sd["W_ih"][:, 0], sd["W_hh"].ravel(), sd["b_ih"], sd["b_hh"], np.ravel(sd["w_o"]), np.ravel(sd["b_o"])[:1]):
                f.write(" ".join("%.9g" % float(e) for e in v) + "\n")

    yf = np.stack([gru_ref(sd, x.T).T for sd in banks])                  # [2][M][T]
    yf.astype(np.float32).tofile(os.path.join(d, "demo_yf.bin"))
    yq = np.fromfile(os.path.join(d, "demo_y.bin"), np.uint16).reshape(2, M, T) * 2.0 ** -SPEC.y.f
    r = np.corrcoef(yf.ravel(), yq.ravel())[0, 1]
    print("wrote demo_cpu_model.txt (2 banks, H %d) and demo_yf.bin %s; float vs 12-bit FPGA outputs: r %.4f, "
          "median |diff| %.4f spikes/frame" % (banks[0]["W_hh"].shape[1], yf.shape, r, float(np.median(np.abs(yf - yq)))))


if __name__ == "__main__":
    main()
