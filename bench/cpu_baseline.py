"""Software baseline: the same GRU streamed frame by frame on a CPU (research guide, Step 8).

Runs on the desktop and on the KR260's Arm cores (wherever PyTorch is installed):

    python -m bench.cpu_baseline --weights runs/H32_all_s0/weights.npz --neurons 100 1000 10000
    python -m bench.cpu_baseline --random-hidden 32 --threads 1

Each frame feeds one sample per neuron (batch = N) and carries the hidden
state forward, exactly like the accelerator. Appends one row per N to
bench/results/cpu_baseline.csv with median and 99th-percentile frame time.
"""

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch

from quant.gru_numpy import load_weights, random_weights
from train.model import SpikeGRU

FRAME_BUDGET_MS = 1000.0 / 30.0


def build_model(w):
    model = SpikeGRU(int(w["hidden"]), str(w["out_act"]))
    model.load_state_dict({k: torch.from_numpy(np.asarray(w[k])) for k in model.state_dict()})
    return model.eval()


@torch.no_grad()
def time_frames(model, n_neurons, frames, warmup=20):
    x = torch.randn(frames + warmup, n_neurons, 1)
    h = torch.zeros(1, n_neurons, model.hidden)
    times = []
    for t in range(frames + warmup):
        t0 = time.perf_counter_ns()
        _, h = model(x[t], h)
        if t >= warmup:
            times.append((time.perf_counter_ns() - t0) / 1e6)
    return np.array(times)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights")
    src.add_argument("--random-hidden", type=int)
    p.add_argument("--neurons", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    p.add_argument("--frames", type=int, default=1000)
    p.add_argument("--threads", type=int, default=0, help="torch threads (0 = PyTorch default)")
    p.add_argument("--out", default="bench/results/cpu_baseline.csv")
    a = p.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    model = build_model(load_weights(a.weights) if a.weights else random_weights(a.random_hidden))
    info = {
        "host": platform.node(), "cpu": platform.processor() or platform.machine(),
        "threads": torch.get_num_threads(), "torch": torch.__version__, "hidden": model.hidden,
    }
    print(info)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*info, "neurons", "frames", "median_ms", "p99_ms", "real_time"])
        if new:
            w.writeheader()
        for n in a.neurons:
            ms = time_frames(model, n, a.frames)
            row = info | {
                "neurons": n, "frames": a.frames,
                "median_ms": f"{np.median(ms):.4f}", "p99_ms": f"{np.quantile(ms, 0.99):.4f}",
                "real_time": bool(np.quantile(ms, 0.99) < FRAME_BUDGET_MS),
            }
            w.writerow(row)
            print(f"N={n:7d}  median {row['median_ms']} ms  p99 {row['p99_ms']} ms  real-time: {row['real_time']}")


if __name__ == "__main__":
    main()
