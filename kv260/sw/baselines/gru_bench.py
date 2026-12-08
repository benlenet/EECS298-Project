"""CPU baselines for the streaming GRU: per-frame latency for N neurons, on the desktop and on the KV260's A53.

Modes
  numpy-stream   numpy float32, one frame at a time across N neurons (what a live system must do)
  torch-stream   PyTorch float32, one GRUCell step per frame across N neurons (desktop only)
  torch-seq      PyTorch float32, whole sequence in one call (not causal-live; throughput bound, desktop only)
  torch-cuda     as torch-stream on the GPU, inputs already on the GPU, timed until the GPU has finished (compute only)
  torch-cuda-io  as torch-cuda, but each frame starts in host memory and its rates are copied back to host memory
Every mode first checks its outputs on the 24 golden neurons against the float64 reference (bench_model.npz).
Frame latency = wall time of one frame's step for all N neurons (inputs already in memory), p50 / p99 over frames.

usage: python gru_bench.py --modes numpy-stream torch-stream torch-seq --n 100 1000 10000 --frames 600
           [--threads K] [--label laptop] [--out results.csv]
"""
import argparse
import csv
import os
import platform
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def tile(x, n):
    reps = -(-n // x.shape[1])
    return np.tile(x, (1, reps))[:, :n]


class NumpyGRU:
    def __init__(self, m, dtype=np.float32):
        c = lambda a: np.ascontiguousarray(a, dtype=dtype)  # noqa: E731
        self.H = m["W_hh"].shape[1]
        self.wi, self.bi = c(m["W_ih"][:, 0]), c(m["b_ih"])
        self.whT, self.bh = c(m["W_hh"].T), c(m["b_hh"])
        self.wo, self.bo = c(m["w_o"]), dtype(m["b_o"][0])
        self.dtype = dtype

    def reset(self, n):
        self.h = np.zeros((n, self.H), self.dtype)

    def step(self, x):
        H, h = self.H, self.h
        gi = np.multiply.outer(x, self.wi)
        gi += self.bi
        gh = h @ self.whT
        gh += self.bh
        with np.errstate(over="ignore"):
            rz = 1.0 / (1.0 + np.exp(-(gi[:, :2 * H] + gh[:, :2 * H])))
        r, z = rz[:, :H], rz[:, H:]
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        self.h = n + z * (h - n)
        return np.maximum(self.h @ self.wo + self.bo, 0)


def run_numpy(m, x, n, frames):
    g = NumpyGRU(m)
    g.reset(x.shape[1])
    ys = np.stack([g.step(x[t].astype(np.float32)) for t in range(x.shape[0])])
    err = float(np.abs(ys - m["y_ref"]).max())
    xn = tile(x, n).astype(np.float32)
    g.reset(n)
    lat = []
    for t in range(frames):
        xt = xn[t % xn.shape[0]]
        t0 = time.perf_counter()
        g.step(xt)
        lat.append(time.perf_counter() - t0)
    return np.array(lat), err


def torch_model(m, torch):
    H = m["W_hh"].shape[1]
    cell = torch.nn.GRUCell(1, H)
    seq = torch.nn.GRU(1, H)
    with torch.no_grad():
        for mod, sfx in ((cell, ""), (seq, "_l0")):
            getattr(mod, "weight_ih" + sfx).copy_(torch.tensor(m["W_ih"]))
            getattr(mod, "weight_hh" + sfx).copy_(torch.tensor(m["W_hh"]))
            getattr(mod, "bias_ih" + sfx).copy_(torch.tensor(m["b_ih"]))
            getattr(mod, "bias_hh" + sfx).copy_(torch.tensor(m["b_hh"]))
    wo, bo = torch.tensor(m["w_o"], dtype=torch.float32), float(m["b_o"][0])
    return cell.eval(), seq.eval(), wo, bo


def run_torch_stream(m, x, n, frames, torch):
    cell, _, wo, bo = torch_model(m, torch)
    with torch.inference_mode():
        xs = torch.tensor(x, dtype=torch.float32)
        h = torch.zeros(x.shape[1], cell.hidden_size)
        ys = []
        for t in range(x.shape[0]):
            h = cell(xs[t][:, None], h)
            ys.append(torch.relu(h @ wo + bo))
        err = float(np.abs(torch.stack(ys).numpy() - m["y_ref"]).max())
        xn = torch.tensor(tile(x, n), dtype=torch.float32)
        h = torch.zeros(n, cell.hidden_size)
        lat = []
        for t in range(frames):
            xt = xn[t % xn.shape[0]][:, None]
            t0 = time.perf_counter()
            h = cell(xt, h)
            torch.relu(h @ wo + bo)
            lat.append(time.perf_counter() - t0)
    return np.array(lat), err


def run_torch_cuda(m, x, n, frames, torch, io):
    cell, _, wo, bo = torch_model(m, torch)
    dev = torch.device("cuda")
    cell, wo = cell.to(dev), wo.to(dev)
    with torch.inference_mode():
        xs = torch.tensor(x, dtype=torch.float32, device=dev)
        h = torch.zeros(x.shape[1], cell.hidden_size, device=dev)
        ys = []
        for t in range(x.shape[0]):
            h = cell(xs[t][:, None], h)
            ys.append(torch.relu(h @ wo + bo))
        err = float(np.abs(torch.stack(ys).cpu().numpy() - m["y_ref"]).max())
        xn = torch.tensor(tile(x, n), dtype=torch.float32)
        xn = xn.pin_memory() if io else xn.to(dev)
        h = torch.zeros(n, cell.hidden_size, device=dev)
        torch.cuda.synchronize()
        lat = []
        for t in range(frames):
            xt = xn[t % xn.shape[0]]
            t0 = time.perf_counter()
            if io:
                xt = xt.to(dev)
            h = cell(xt[:, None], h)
            y = torch.relu(h @ wo + bo)
            if io:
                y = y.cpu()                                     # waits for the GPU and copies the rates back
            else:
                torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
    return np.array(lat), err


def run_torch_seq(m, x, n, frames, torch):
    _, seq, wo, bo = torch_model(m, torch)
    with torch.inference_mode():
        out, _ = seq(torch.tensor(x, dtype=torch.float32)[:, :, None])
        err = float(np.abs(torch.relu(out @ wo + bo).numpy() - m["y_ref"]).max())
        T = min(frames, x.shape[0])
        xn = torch.tensor(tile(x, n)[:T], dtype=torch.float32)[:, :, None]
        lat = []
        for _ in range(3):                                        # 3 repeats of the whole sequence
            t0 = time.perf_counter()
            out, _ = seq(xn)
            torch.relu(out @ wo + bo)
            lat.append((time.perf_counter() - t0) / T)             # amortized time per frame
    return np.array(lat), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "bench_model.npz"))
    ap.add_argument("--modes", nargs="+", default=["numpy-stream"])
    ap.add_argument("--n", nargs="+", type=int, default=[100, 1000, 10000])
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--out", default="gru_bench.csv")
    a = ap.parse_args()
    m = load(a.model)
    x = m["x"]
    torch = None
    if any(md.startswith("torch") for md in a.modes):
        import torch as _t
        torch = _t
        if a.threads:
            torch.set_num_threads(a.threads)
    rows = []
    for mode in a.modes:
        for n in a.n:
            if mode == "numpy-stream":
                lat, err = run_numpy(m, x, n, a.frames + a.warmup)
            elif mode == "torch-stream":
                lat, err = run_torch_stream(m, x, n, a.frames + a.warmup, torch)
            elif mode in ("torch-cuda", "torch-cuda-io"):
                lat, err = run_torch_cuda(m, x, n, a.frames + a.warmup, torch, mode.endswith("io"))
            elif mode == "torch-seq":
                lat, err = run_torch_seq(m, x, n, a.frames, torch)
            else:
                raise SystemExit("unknown mode " + mode)
            body = lat[a.warmup:] if mode != "torch-seq" else lat
            row = dict(label=a.label, machine=platform.machine(), processor=platform.processor() or platform.machine(),
                       mode=mode, n=n, frames=len(body), threads=(torch.get_num_threads() if torch and mode.startswith("torch") else
                                                                     os.environ.get("OMP_NUM_THREADS", "default")),
                       p50_ms=1e3 * float(np.percentile(body, 50)), p99_ms=1e3 * float(np.percentile(body, 99)),
                       max_ms=1e3 * float(body.max()), check_max_abs_err=err,
                       numpy=np.__version__, torch=(torch.__version__ if torch else ""))
            rows.append(row)
            print("%-13s N=%6d  p50 %8.3f ms  p99 %8.3f ms  (check |dy| %.1e)" % (mode, n, row["p50_ms"], row["p99_ms"], err), flush=True)
            if err > 1e-3:
                raise SystemExit("output check failed for %s" % mode)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
