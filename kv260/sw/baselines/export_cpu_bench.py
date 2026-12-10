"""Write sw/baselines/bench_model.npz as plain text for gru_cpu.cpp: model.txt, x.txt, yref.txt in <out dir>.

usage: python sw/baselines/export_cpu_bench.py <out dir>
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    m = np.load(os.path.join(HERE, "bench_model.npz"))
    H = m["W_hh"].shape[1]
    vals = [m["W_ih"][:, 0], m["W_hh"].ravel(), m["b_ih"], m["b_hh"], m["w_o"], m["b_o"].ravel()[:1]]
    with open(os.path.join(out, "model.txt"), "w", newline="\n") as f:
        f.write("%d\n" % H)
        for v in vals:
            f.write(" ".join("%.9g" % float(e) for e in v) + "\n")
    np.savetxt(os.path.join(out, "x.txt"), m["x"], fmt="%.9g")
    np.savetxt(os.path.join(out, "yref.txt"), m["y_ref"], fmt="%.12g")
    print("wrote model (H %d), x %s, yref %s to %s" % (H, m["x"].shape, m["y_ref"].shape, out))


if __name__ == "__main__":
    main()
