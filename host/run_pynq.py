"""KR260 host: load weights, replay test traces frame by frame, verify and time (research guide, Step 7).

Runs on the board's Arm cores under PYNQ, next to gru.bit + gru.hwh from hw/:

    python3 host/run_pynq.py --overlay gru.bit --vectors hls/generated

Skeleton: the IP names (axi_dma_0, gru_kernel_0) and register names must
match the Vivado block design; check ol.ip_dict and ip.register_map once the
first bitstream exists.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CTRL_LOAD_WEIGHTS, CTRL_RESET_STATE = 0x1, 0x2


def read_matrix(path):
    with open(path) as f:
        n, t = (int(v) for v in f.readline().split())
        return np.loadtxt(f, dtype=np.float64).reshape(t, n)


def parse_config(path):
    """#define values from the generated gru_config.h (formats, sizes)."""
    cfg = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "#define":
            cfg[parts[1]] = parts[2].rstrip("f")
    return cfg


def to_raw(x, w, i):
    q = np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** (w - i) + 0.5)
    return np.clip(q, -(2 ** (w - 1)), 2 ** (w - 1) - 1).astype(np.int32)


def from_raw(raw, w, i):
    raw = np.asarray(raw, dtype=np.int64) & ((1 << w) - 1)
    raw = np.where(raw >= 2 ** (w - 1), raw - 2 ** w, raw)
    return raw / 2.0 ** (w - i)


def run_kernel(ip, n, ctrl):
    ip.register_map.n_neurons = n
    ip.register_map.ctrl = ctrl
    ip.register_map.CTRL.AP_START = 1


def main():
    from pynq import Overlay, allocate

    p = argparse.ArgumentParser()
    p.add_argument("--overlay", default="gru.bit")
    p.add_argument("--vectors", default="hls/generated", help="folder with gru_config.h, weights_q.txt, test_vectors.txt")
    p.add_argument("--hw-outputs", default="", help="hw_outputs.txt from C-sim, for a bit-exact check")
    a = p.parse_args()

    vec = Path(a.vectors)
    cfg = parse_config(vec / "gru_config.h")
    dfmt = int(cfg["GRU_DATA_W"]), int(cfg["GRU_DATA_I"])
    ofmt = int(cfg["GRU_OUT_W"]), int(cfg["GRU_OUT_I"])
    x = read_matrix(vec / "test_vectors.txt")      # (T, N), already divided by GRU_INPUT_SCALE
    T, N = x.shape

    ol = Overlay(a.overlay)
    dma, ip = ol.axi_dma_0, ol.gru_kernel_0

    weights = allocate(shape=(int(cfg["GRU_N_WEIGHTS"]),), dtype=np.int32)
    weights[:] = np.loadtxt(vec / "weights_q.txt", dtype=np.int64).astype(np.int32)
    weights.flush()
    ip.register_map.weights = weights.device_address
    run_kernel(ip, 0, CTRL_LOAD_WEIGHTS | CTRL_RESET_STATE)
    while not ip.register_map.CTRL.AP_DONE:
        pass

    in_buf = allocate(shape=(N,), dtype=np.int32)
    out_buf = allocate(shape=(N,), dtype=np.int32)
    rates = np.empty((T, N))
    frame_ms = np.empty(T)
    for t in range(T):
        t0 = time.monotonic_ns()
        in_buf[:] = to_raw(x[t], *dfmt)
        dma.recvchannel.transfer(out_buf)
        dma.sendchannel.transfer(in_buf)
        run_kernel(ip, N, 0)
        dma.sendchannel.wait()
        dma.recvchannel.wait()
        rates[t] = from_raw(out_buf, *ofmt)
        frame_ms[t] = (time.monotonic_ns() - t0) / 1e6

    print(f"{N} neurons x {T} frames: median {np.median(frame_ms):.3f} ms, p99 {np.quantile(frame_ms, 0.99):.3f} ms per frame")
    if a.hw_outputs:
        ref = read_matrix(a.hw_outputs)
        bad = int(np.sum(ref != rates))
        print(f"bit-exact check vs C-sim: {bad} mismatches")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
