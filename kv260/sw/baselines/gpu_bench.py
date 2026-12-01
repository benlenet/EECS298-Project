"""Tuned GPU baseline for the streaming GRU (GPU run, milestones G0 and G5).

The model is the float32 GRU of gru_bench.py (H = 16, one input, ReLU readout); the state stays on the device.
Metrics as pre-registered in EXPERIMENTS.md (2026-11-30, "GPU run: pre-registration"):
  M1  batch latency: the frame is in an ordinary host array, the clock stops when all outputs are in an ordinary
      host array. Back to back, or paced at 30 Hz.
  M2  streaming latency: inputs released in K_eff chunks spread evenly over 33.3 ms (chunk = 8 * ceil(N / 8K));
      latency from the release of the last chunk until its outputs are in host memory. Chunks that were released
      while the GPU was busy are merged into one call.
  M5  frame to decision: a 4-channel int8 readout of all outputs, fused into the step kernel; only the 4 sums
      come back to the host (float64), which thresholds them.
  ens the delay ensemble: three models per ROI (d = 2, 4, 6), delay-aligned average on the device, one value per ROI.

Tuning ladder (--what ladder, M1 back to back):
  naive        gru_bench.py torch-cuda-io: torch.nn.GRUCell, pageable copies in and out
  pinned       + pinned host buffers, preallocated device buffers, non-blocking copies
  graph        + the GRUCell step replayed as one CUDA graph (copies outside the graph)
  tf32         graph with TF32 matmul allowed (timing only; kept only if faster and accurate)
  half         graph in float16 (timing only; kept only if faster and accurate)
  compile      torch.compile of the step (reported as failed if the back end is not available on this machine)
  fused        one hand-written CUDA kernel for the whole step (CuPy RawKernel), blocking pageable copies
  fused-pin    fused kernel, blocking copies staged through page-locked buffers
  fused-graph  copy-in, fused kernel and copy-out captured as one CUDA graph
  fused-zc     zero-copy: the kernel reads its inputs from, and writes its outputs to, mapped page-locked host
               memory; one launch and one synchronize per call. This is the tuned path used for M1, M2, M5 and
               the ensemble.
  fused-zc-dev (secondary definition) fused-zc without the two host-side copies: the frame is already in the
               mapped buffer and the outputs stay in it
  compute      fused kernel only, inputs and outputs on the device (the "compute only" time)
Paced and streaming runs use pre-wake pings by default (a one-thread kernel every 0.25 ms during the last 3 ms
before work is due); without them the idle GPU answers a 30 Hz frame in about 0.57 ms instead of 0.16 ms. --no-ping
turns them off.

usage: python gpu_bench.py --what check|ladder|m1|m2|m5|ens|m3 [--n ...] [--k ...] [--runs 3] [--frames 3000]
                           [--paced-frames 1000] [--out results/gpu/x.csv] [--label g0]
"""
import argparse
import csv
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T_FRAME = 1.0 / 30.0
H = 16
NP = 897

SRC = r'''
#define H 16
__device__ __forceinline__ float gru_cell(const float* __restrict__ P, const float xv, float* __restrict__ hv) {
    const float* Wi = P; const float* Wh = P + 48; const float* b = P + 816; const float* bhn = P + 864;
    const float* wo = P + 880;
    float hn[H];
    float o = P[896];
    for (int j = 0; j < H; ++j) {
        float ar = Wi[j] * xv + b[j], az = Wi[H + j] * xv + b[H + j], u = bhn[j];
        const float* wr = Wh + j * H; const float* wz = Wh + (H + j) * H; const float* wn = Wh + (2 * H + j) * H;
        for (int k = 0; k < H; ++k) { ar += wr[k] * hv[k]; az += wz[k] * hv[k]; u += wn[k] * hv[k]; }
        const float r = 1.0f / (1.0f + expf(-ar)), z = 1.0f / (1.0f + expf(-az));
        const float nn = tanhf(Wi[2 * H + j] * xv + b[2 * H + j] + r * u);
        hn[j] = nn + z * (hv[j] - nn);
        o += wo[j] * hn[j];
    }
    for (int j = 0; j < H; ++j) hv[j] = hn[j];
    return o > 0.0f ? o : 0.0f;
}

extern "C" __global__ void gru_step(const float* __restrict__ x, float* __restrict__ h, float* __restrict__ y,
                                    const float* __restrict__ P, int start, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = start + i;
    float hv[H];
    for (int k = 0; k < H; ++k) hv[k] = h[g * H + k];
    y[g] = gru_cell(P, x[g], hv);
    for (int k = 0; k < H; ++k) h[g * H + k] = hv[k];
}

// The same step with a 4-channel readout: every block reduces its products and adds them to acc[0..3].
extern "C" __global__ void gru_step_ro(const float* __restrict__ x, float* __restrict__ h, float* __restrict__ y,
                                       const float* __restrict__ P, const signed char* __restrict__ W,
                                       double* acc, int start, int n) {
    __shared__ double s[4][256];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    if (i < n) {
        const int g = start + i;
        float hv[H];
        for (int k = 0; k < H; ++k) hv[k] = h[g * H + k];
        const float yv = gru_cell(P, x[g], hv);
        y[g] = yv;
        for (int k = 0; k < H; ++k) h[g * H + k] = hv[k];
        for (int r = 0; r < 4; ++r) v[r] = (double)W[g * 4 + r] * (double)yv;
    }
    for (int r = 0; r < 4; ++r) s[r][tid] = v[r];
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) for (int r = 0; r < 4; ++r) s[r][tid] += s[r][tid + off];
        __syncthreads();
    }
    if (tid == 0) for (int r = 0; r < 4; ++r) atomicAdd(&acc[r], s[r][0]);
}

extern "C" __global__ void ro_finish(double* acc, double* out) {
    for (int r = 0; r < 4; ++r) { out[r] = acc[r]; acc[r] = 0.0; }
}

// Delay ensemble: ROI r owns slots 3r .. 3r+2 (banks d = 2, 4, 6). out = (y0[t-4] + y1[t-2] + y2[t]) / 3.
extern "C" __global__ void ens_step(const float* __restrict__ x, float* __restrict__ h, float* __restrict__ out,
                                    float* __restrict__ hist0, float* __restrict__ hist1,
                                    const float* __restrict__ P3, int start, int n, int t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = start + i;
    const float xv = x[r];
    float yv[3];
    for (int j = 0; j < 3; ++j) {
        float hv[H];
        float* hp = h + (3 * r + j) * H;
        for (int k = 0; k < H; ++k) hv[k] = hp[k];
        yv[j] = gru_cell(P3 + j * 897, xv, hv);
        for (int k = 0; k < H; ++k) hp[k] = hv[k];
    }
    float* h0 = hist0 + r * 4 + (t & 3);
    float* h1 = hist1 + r * 2 + (t & 1);
    out[r] = (*h0 + *h1 + yv[2]) * (1.0f / 3.0f);
    *h0 = yv[0];
    *h1 = yv[1];
}
'''


# ---------------------------------------------------------------------------------------------------------
def pack(m, pre=""):
    """Parameters in the kernel's order: Wi[48], Wh[48*16], b[48] (r, z: b_ih + b_hh; n: b_ih), bhn[16], wo[16], bo."""
    wi, wh = m[pre + "W_ih"][:, 0], m[pre + "W_hh"]
    bi, bh = m[pre + "b_ih"], m[pre + "b_hh"]
    b = np.concatenate([(bi + bh)[:2 * H], bi[2 * H:]])
    return np.concatenate([wi, wh.ravel(), b, bh[2 * H:], m[pre + "w_o"], m[pre + "b_o"]]).astype(np.float64)


def ref_cell(P, x, h):
    """float64 reference of gru_cell for a batch: x (n,), h (n, 16) -> y (n,), h' (n, 16)."""
    wi, wh, b, bhn, wo, bo = P[:48], P[48:816].reshape(48, H), P[816:864], P[864:880], P[880:896], P[896]
    gh = h @ wh.T
    np.seterr(over="ignore")
    ar = np.outer(x, wi[:H]) + b[:H] + gh[:, :H]
    az = np.outer(x, wi[H:2 * H]) + b[H:2 * H] + gh[:, H:2 * H]
    r, z = 1 / (1 + np.exp(-ar)), 1 / (1 + np.exp(-az))
    n = np.tanh(np.outer(x, wi[2 * H:]) + b[2 * H:] + r * (gh[:, 2 * H:] + bhn))
    h2 = n + z * (h - n)
    return np.maximum(h2 @ wo + bo, 0), h2


def tile(x, n):
    return np.ascontiguousarray(np.tile(x, (1, -(-n // x.shape[1])))[:, :n], dtype=np.float32)


def chunking(n, k):
    c = 8 * -(-n // (8 * k))
    return c, -(-n // c)


def setup_process():
    """Per-process settings that revert on exit: high priority class and a 1 ms timer resolution."""
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)
        ctypes.windll.winmm.timeBeginPeriod(1)


def wait_until(t):
    """Sleep until about 2 ms before t (perf_counter seconds), then spin."""
    while True:
        d = t - time.perf_counter()
        if d <= 0:
            return
        if d > 0.003:
            time.sleep(d - 0.002)


PING_LEAD, PING_PERIOD = 0.003, 0.00025


class Pinger:
    """Keeps the GPU out of its idle state before work that is due at a known time: a one-thread kernel every
    0.25 ms during the last 3 ms before the deadline (chosen in G0: lowest paced p99 of the windows tried)."""

    def __init__(self, cp):
        self.k = cp.RawKernel(r'extern "C" __global__ void ping(float* a) { a[0] += 1.0f; }', "ping")
        self.a = cp.zeros(4, cp.float32)
        self.null = cp.cuda.Stream.null
        self.count = 0

    def wait(self, t):
        wait_until(t - PING_LEAD)
        while True:
            now = time.perf_counter()
            if now >= t - 5e-5:
                break
            self.k((1,), (1,), (self.a,))
            self.null.synchronize()
            self.count += 1
            nxt = now + PING_PERIOD
            if nxt >= t - 5e-5:
                break
            wait_until(nxt)
        wait_until(t)


class Mapped:
    """Page-locked host memory that the GPU can address directly (cudaHostAllocMapped): `host` is a numpy view,
    `dev` a CuPy array over the same bytes, so a kernel reads inputs from and writes outputs to host memory."""

    def __init__(self, cp, n, dtype):
        size = max(n, 1) * np.dtype(dtype).itemsize
        self.mem = cp.cuda.pinned_memory.PinnedMemory(size, 2)
        self.host = np.ctypeslib.as_array((ctypes.c_byte * size).from_address(self.mem.ptr)).view(dtype)[:n]
        self.host[:] = 0
        self.ptr = self.mem.ptr
        self.dev = cp.ndarray((n,), dtype, cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(self.mem.ptr, size, self.mem), 0))


class Fused:
    """The fused step kernel with its buffers. kind: 'gru' (y per neuron), 'ro' (4 sums), 'ens' (one value per ROI).
    The tuned path (step, step_ro) is zero-copy: the kernel works on mapped host buffers, one launch, one synchronize."""

    def __init__(self, cp, mod, n, P, kind="gru", W=None):
        self.cp, self.n, self.kind = cp, n, kind
        self.rt = cp.cuda.runtime
        self.null = cp.cuda.Stream.null
        slots = 3 * n if kind == "ens" else n
        self.xm, self.ym = Mapped(cp, n, np.float32), Mapped(cp, n, np.float32)
        self.x_d, self.y_d = cp.zeros(n, cp.float32), cp.zeros(n, cp.float32)      # device copies (ladder steps, readout)
        self.h_d = cp.zeros((slots, H), cp.float32)
        self.P_d = cp.asarray(P.astype(np.float32))
        self.k = mod.get_function({"gru": "gru_step", "ro": "gru_step_ro", "ens": "ens_step"}[kind])
        if kind == "ro":
            self.W_d = cp.asarray(W.astype(np.int8))
            self.acc_d = cp.zeros(4, cp.float64)
            self.accm = Mapped(cp, 4, np.float64)
            self.kfin = mod.get_function("ro_finish")
        if kind == "ens":
            self.h0_d, self.h1_d = cp.zeros((n, 4), cp.float32), cp.zeros((n, 2), cp.float32)
        self.t = 0
        self.xd, self.yd = self.x_d.data.ptr, self.y_d.data.ptr
        self.graph = None

    def reset(self):
        self.h_d.fill(0)
        if self.kind == "ens":
            self.h0_d.fill(0)
            self.h1_d.fill(0)
        if self.kind == "ro":
            self.acc_d.fill(0)
        self.t = 0
        self.null.synchronize()

    def _launch(self, start, n, x=None, y=None, stream=None):
        i32 = np.int32
        x = self.xm.dev if x is None else x
        y = self.ym.dev if y is None else y
        grid = ((n + 255) // 256,)
        kw = {} if stream is None else {"stream": stream}
        if self.kind == "gru":
            self.k(grid, (256,), (x, self.h_d, y, self.P_d, i32(start), i32(n)), **kw)
        elif self.kind == "ro":
            self.k(grid, (256,), (x, self.h_d, self.y_d, self.P_d, self.W_d, self.acc_d, i32(start), i32(n)), **kw)
        else:
            self.k(grid, (256,), (x, self.h_d, y, self.h0_d, self.h1_d, self.P_d, i32(start), i32(n), i32(self.t)), **kw)

    # --- tuned path, M1 / M2: ordinary host array in, ordinary host array out ---
    def step(self, xin, yout, start=0, n=None, last=True):
        n = self.n if n is None else n
        self.xm.host[start:start + n] = xin[start:start + n]
        self._launch(start, n)
        self.null.synchronize()
        yout[start:start + n] = self.ym.host[start:start + n]
        if last:
            self.t += 1

    def step_dev(self):
        """Secondary definition: the frame is already in the mapped buffer and the outputs stay in it."""
        self._launch(0, self.n)
        self.null.synchronize()
        self.t += 1

    def step_compute(self):
        """Inputs and outputs on the device."""
        self._launch(0, self.n, self.x_d, self.y_d)
        self.null.synchronize()
        self.t += 1

    # --- tuned path, M5: only the four sums come back (written into a mapped host buffer by a one-thread kernel) ---
    def step_ro(self, xin, start=0, n=None, first=True, last=True):
        n = self.n if n is None else n
        self.xm.host[start:start + n] = xin[start:start + n]
        self._launch(start, n)
        if last:
            self.kfin((1,), (1,), (self.acc_d, self.accm.dev))
        self.null.synchronize()
        if last:
            self.t += 1
            return self.accm.host > 0.0
        return None

    # --- earlier ladder steps with explicit copies ---
    def step_blocking(self, xin, yout):
        """Pageable host arrays, blocking copies."""
        self.rt.memcpy(self.xd, xin.ctypes.data, 4 * self.n, 1)
        self._launch(0, self.n, self.x_d, self.y_d)
        self.rt.memcpy(yout.ctypes.data, self.yd, 4 * self.n, 2)
        self.t += 1

    def step_pinned(self, xin, yout):
        """Copies staged through page-locked buffers, blocking."""
        self.xm.host[:] = xin
        self.rt.memcpy(self.xd, self.xm.ptr, 4 * self.n, 1)
        self._launch(0, self.n, self.x_d, self.y_d)
        self.rt.memcpy(self.ym.ptr, self.yd, 4 * self.n, 2)
        yout[:] = self.ym.host
        self.t += 1

    def step_graph(self, xin, yout):
        """Copy-in, kernel and copy-out captured as one CUDA graph on its own stream."""
        if self.graph is None:
            self.gs = self.cp.cuda.Stream(non_blocking=True)
            self.gs.begin_capture()
            self.rt.memcpyAsync(self.xd, self.xm.ptr, 4 * self.n, 1, self.gs.ptr)
            self._launch(0, self.n, self.x_d, self.y_d, self.gs)
            self.rt.memcpyAsync(self.ym.ptr, self.yd, 4 * self.n, 2, self.gs.ptr)
            self.graph = self.gs.end_capture()
        self.xm.host[:] = xin
        self.graph.launch(self.gs)
        self.gs.synchronize()
        yout[:] = self.ym.host
        self.t += 1


def load_cupy():
    import torch
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.add_dll_directory(lib)
    import cupy as cp
    mod = cp.RawModule(code=SRC, options=("--std=c++14",))
    mod.get_function("gru_step")
    return cp, mod


def readout_weights(n):
    return np.random.default_rng(20261130).integers(-127, 128, (n, 4)).astype(np.int8)


# ---------------------------------------------------------------------------------------------------------
# correctness
def check(cp, mod, m, me):
    x = m["x"]                                    # (900, 24) float64
    T, n = x.shape
    P = pack(m)
    out = {}
    # single bank: whole frames, and chunked (3 chunks of 8)
    for name, chunks in (("gru_batch", [(0, n)]), ("gru_chunks", [(0, 8), (8, 8), (16, 8)])):
        f = Fused(cp, mod, n, P)
        f.reset()
        ys = np.zeros((T, n), np.float32)
        xs = x.astype(np.float32)
        for t in range(T):
            for j, (a, c) in enumerate(chunks):
                f.step(xs[t], ys[t], a, c, last=(j == len(chunks) - 1))
        out[name] = float(np.abs(ys - m["y_ref"]).max())
    # readout: decisions and sums against float64 on the reference outputs of this model
    W = readout_weights(n)
    f = Fused(cp, mod, n, P, "ro", W)
    f.reset()
    h = np.zeros((n, H))
    bad, worst, worst_model = 0, 0.0, 0.0
    for t in range(T):
        dec = f.step_ro(xs[t])
        got = f.accm.host.copy()
        # the readout arithmetic: float64 sums of the outputs the GPU itself produced
        ref = W.astype(np.float64).T @ cp.asnumpy(f.y_d).astype(np.float64)
        worst = max(worst, float(np.abs(got - ref).max() / max(1e-12, np.abs(ref).max())))
        bad += int((dec != (ref > 0)).sum())
        # for information: the same sums from the float64 model
        y, h = ref_cell(P, x[t], h)
        ref64 = W.astype(np.float64).T @ y
        worst_model = max(worst_model, float(np.abs(got - ref64).max() / max(1e-12, np.abs(ref64).max())))
    out["ro_rel_err"], out["ro_decision_mismatches"], out["ro_rel_err_vs_float64_model"] = worst, bad, worst_model
    # ensemble: 8 ROIs (the first 8 input columns), three banks, against the float64 reference
    R = 8
    P3 = np.concatenate([pack(me, "d%d_" % d) for d in (2, 4, 6)])
    for name, chunks in (("ens_batch", [(0, R)]), ("ens_chunks", [(0, 4), (4, 4)])):
        f = Fused(cp, mod, R, P3, "ens")
        f.reset()
        hs = [np.zeros((R, H)) for _ in range(3)]
        y0, y1 = np.zeros((T + 4, R)), np.zeros((T + 4, R))
        worst = 0.0
        yo = np.zeros(R, np.float32)
        for t in range(T):
            xr = x[t, :R]
            ys3 = []
            for j in range(3):
                yj, hs[j] = ref_cell(P3[j * NP:(j + 1) * NP], xr, hs[j])
                ys3.append(yj)
            y0[t + 4], y1[t + 4] = ys3[0], ys3[1]
            ref = (y0[t] + y1[t + 2] + ys3[2]) / 3.0
            for j, (a, c) in enumerate(chunks):
                f.step(xr.astype(np.float32), yo, a, c, last=(j == len(chunks) - 1))
            worst = max(worst, float(np.abs(yo - ref).max()))
        out[name] = worst
    return out


# ---------------------------------------------------------------------------------------------------------
# timing loops; every function returns latencies in seconds
def loop_b2b(fn, frames, warm=100):
    lat = np.empty(frames + warm)
    for t in range(frames + warm):
        t0 = time.perf_counter()
        fn(t)
        lat[t] = time.perf_counter() - t0
    return lat[warm:]


def loop_paced(fn, frames, warm=30, ping=None):
    wait = wait_until if ping is None else ping.wait
    lat = np.empty(frames + warm)
    t_next = time.perf_counter() + 0.05
    for t in range(frames + warm):
        wait(t_next)
        t0 = time.perf_counter()
        fn(t)
        lat[t] = time.perf_counter() - t0
        t_next += T_FRAME
    return lat[warm:]


def loop_stream(fn, n, k, frames, warm=30, ping=None):
    """fn(t, start, count, first, last) processes a contiguous range and blocks until its outputs are in host memory."""
    c, ke = chunking(n, k)
    dt = T_FRAME / ke
    wait = wait_until if ping is None else ping.wait
    lat = np.empty(frames + warm)
    merged = 0
    t_frame = time.perf_counter() + 0.05
    for t in range(frames + warm):
        done = 0
        while done < ke:
            wait(t_frame + done * dt)
            rel = min(ke, int((time.perf_counter() - t_frame) / dt) + 1)       # chunks released by now
            merged += rel - done - 1
            a = done * c
            cnt = min(n, rel * c) - a
            fn(t, a, cnt, done == 0, rel == ke)
            done = rel
        lat[t] = time.perf_counter() - (t_frame + (ke - 1) * dt)
        t_frame += T_FRAME
    return lat[warm:], ke, c, merged / float(frames + warm)


def stats(lat):
    us = lat * 1e6
    return dict(p50_us=float(np.percentile(us, 50)), p99_us=float(np.percentile(us, 99)), max_us=float(us.max()), mean_us=float(us.mean()))


class Out:
    def __init__(self, path, label):
        self.path, self.label, self.rows = path, label, []

    def add(self, **kw):
        row = dict(label=self.label, platform="gpu", time=time.strftime("%H:%M:%S"))
        row.update(kw)
        self.rows.append(row)
        print("  ".join("%s=%s" % (k, ("%.1f" % v) if isinstance(v, float) else v) for k, v in row.items() if k not in ("label", "platform")), flush=True)

    def save(self):
        if not self.rows:
            return
        fields = ["label", "platform", "time", "what", "step", "n", "k", "k_eff", "chunk", "paced", "frames", "run", "p50_us", "p99_us",
                  "max_us", "mean_us", "cpu_us_per_frame", "merged_per_frame", "power_w", "idle_w", "samples", "note"]
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(self.rows)
        self.rows = []


def timed(out, lat, cpu0, frames, **kw):
    s = stats(lat)
    s["cpu_us_per_frame"] = (time.process_time() - cpu0) * 1e6 / frames
    out.add(frames=frames, **kw, **s)


# ---------------------------------------------------------------------------------------------------------
def ladder(cp, mod, m, out, sizes, runs, frames):
    import torch
    sys.path.insert(0, HERE)
    import gru_bench as gb
    dev = torch.device("cuda")
    P = pack(m)
    for n in sizes:
        X = tile(m["x"], n)
        yo = np.zeros(n, np.float32)

        def rec(step, fn, note=""):
            for r in range(runs):
                c0 = time.process_time()
                lat = loop_b2b(fn, frames)
                timed(out, lat, c0, frames, what="m1", step=step, n=n, paced=0, run=r, note=note)

        # naive: the user's mode
        for r in range(runs):
            lat, err = gb.run_torch_cuda(m, m["x"], n, frames + 30, torch, True)
            out.add(what="m1", step="naive", n=n, paced=0, run=r, frames=frames, note="check %.1e" % err, **stats(lat[30:]))
        cell, _, wo, bo = gb.torch_model(m, torch)
        cell, wo = cell.to(dev), wo.to(dev)
        with torch.inference_mode():
            xp = torch.zeros(n, 1).pin_memory()
            yp = torch.zeros(n).pin_memory()
            xd = torch.zeros(n, 1, device=dev)
            yd = torch.zeros(n, device=dev)
            h = torch.zeros(n, H, device=dev)
            xpn, ypn = xp.numpy(), yp.numpy()

            def f_pinned(t):
                nonlocal h
                xpn[:, 0] = X[t % 900]
                xd.copy_(xp, non_blocking=True)
                h = cell(xd, h)
                yd.copy_(torch.relu(h @ wo + bo))
                yp.copy_(yd, non_blocking=True)
                torch.cuda.synchronize()
                yo[:] = ypn
            rec("pinned", f_pinned)

            def make_graph(dtype=torch.float32):
                c2 = cell.to(dtype)
                w2 = wo.to(dtype)
                xs, hs, ys = torch.zeros(n, 1, device=dev, dtype=dtype), torch.zeros(n, H, device=dev, dtype=dtype), torch.zeros(n, device=dev, dtype=dtype)
                for _ in range(3):
                    hn = c2(xs, hs)
                    ys.copy_(torch.relu(hn @ w2 + bo))
                    hs.copy_(hn)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    hn = c2(xs, hs)
                    ys.copy_(torch.relu(hn @ w2 + bo))
                    hs.copy_(hn)
                hs.zero_()
                return g, xs, ys

            def graph_fn(g, xs, ys, half=False):
                def f(t):
                    xpn[:, 0] = X[t % 900]
                    if half:
                        xd.copy_(xp, non_blocking=True)
                        xs.copy_(xd)
                    else:
                        xs.copy_(xp, non_blocking=True)
                    g.replay()
                    if half:
                        yd.copy_(ys)
                        yp.copy_(yd, non_blocking=True)
                    else:
                        yp.copy_(ys, non_blocking=True)
                    torch.cuda.synchronize()
                    yo[:] = ypn
                return f
            try:
                g, xs, ys = make_graph()
                rec("graph", graph_fn(g, xs, ys))
                torch.backends.cuda.matmul.allow_tf32 = True
                g, xs, ys = make_graph()
                rec("tf32", graph_fn(g, xs, ys), "timing only")
                torch.backends.cuda.matmul.allow_tf32 = False
                g, xs, ys = make_graph(torch.float16)
                rec("half", graph_fn(g, xs, ys, True), "timing only")
                cell.to(torch.float32)
            except Exception as e:                                   # noqa: BLE001
                out.add(what="m1", step="graph", n=n, note="failed: %s" % str(e)[:120])
            try:
                cc = torch.compile(lambda a, b: cell(a, b))
                hh = torch.zeros(n, H, device=dev)
                cc(xd, hh)

                def f_comp(t):
                    nonlocal hh
                    xpn[:, 0] = X[t % 900]
                    xd.copy_(xp, non_blocking=True)
                    hh = cc(xd, hh)
                    yd.copy_(torch.relu(hh @ wo + bo))
                    yp.copy_(yd, non_blocking=True)
                    torch.cuda.synchronize()
                    yo[:] = ypn
                rec("compile", f_comp)
            except Exception as e:                                   # noqa: BLE001
                out.add(what="m1", step="compile", n=n, note="failed: %s" % (str(e).strip().splitlines() or ["?"])[-1][:140])
        f = Fused(cp, mod, n, P)
        f.reset()
        rec("fused", lambda t: f.step_blocking(X[t % 900], yo))
        f.reset()
        rec("fused-pin", lambda t: f.step_pinned(X[t % 900], yo))
        f.reset()
        rec("fused-graph", lambda t: f.step_graph(X[t % 900], yo))
        f.reset()
        rec("fused-zc", lambda t: f.step(X[t % 900], yo), "tuned path")
        f.reset()
        f.xm.host[:] = X[0]
        rec("fused-zc-dev", lambda t: f.step_dev(), "secondary definition")
        f.reset()
        rec("compute", lambda t: f.step_compute(), "compute only")
        out.save()


def run_m1(cp, mod, m, out, sizes, runs, frames, pframes, ping):
    P = pack(m)
    for n in sizes:
        X = tile(m["x"], n)
        yo = np.zeros(n, np.float32)
        f = Fused(cp, mod, n, P)
        for paced, fr in ((0, frames), (1, pframes)):
            if fr <= 0:
                continue
            for r in range(runs):
                f.reset()
                c0 = time.process_time()
                lat = loop_paced(lambda t: f.step(X[t % 900], yo), fr, ping=ping) if paced else loop_b2b(lambda t: f.step(X[t % 900], yo), fr)
                timed(out, lat, c0, fr, what="m1", step="fused-zc", n=n, paced=paced, run=r)
        out.save()


def run_m2(cp, mod, m, out, sizes, ks, runs, pframes, ping):
    P = pack(m)
    for n in sizes:
        X = tile(m["x"], n)
        yo = np.zeros(n, np.float32)
        f = Fused(cp, mod, n, P)
        for k in ks:
            for r in range(runs):
                f.reset()
                c0 = time.process_time()
                lat, ke, c, mg = loop_stream(lambda t, a, cnt, first, last: f.step(X[t % 900], yo, a, cnt, last), n, k, pframes, ping=ping)
                timed(out, lat, c0, pframes, what="m2", step="fused-zc", n=n, k=k, k_eff=ke, chunk=c, paced=1, run=r, merged_per_frame=mg)
            out.save()


def run_m5(cp, mod, m, out, sizes, runs, frames, pframes, ping, k=64):
    P = pack(m)
    for n in sizes:
        X = tile(m["x"], n)
        f = Fused(cp, mod, n, P, "ro", readout_weights(n))
        for paced, fr in ((0, frames), (1, pframes)):
            if fr <= 0:
                continue
            for r in range(runs):
                f.reset()
                c0 = time.process_time()
                lat = loop_paced(lambda t: f.step_ro(X[t % 900]), fr, ping=ping) if paced else loop_b2b(lambda t: f.step_ro(X[t % 900]), fr)
                timed(out, lat, c0, fr, what="m5", step="fused-ro", n=n, paced=paced, run=r)
        if pframes > 0:
            for r in range(runs):
                f.reset()
                c0 = time.process_time()
                lat, ke, c, mg = loop_stream(lambda t, a, cnt, first, last: f.step_ro(X[t % 900], a, cnt, first, last), n, k, pframes, ping=ping)
                timed(out, lat, c0, pframes, what="m5s", step="fused-ro", n=n, k=k, k_eff=ke, chunk=c, paced=1, run=r, merged_per_frame=mg)
        out.save()


def run_ens(cp, mod, m, me, out, rois, ks, runs, frames, pframes, ping):
    P3 = np.concatenate([pack(me, "d%d_" % d) for d in (2, 4, 6)])
    X = tile(m["x"], rois)
    yo = np.zeros(rois, np.float32)
    f = Fused(cp, mod, rois, P3, "ens")
    for paced, fr in ((0, frames), (1, pframes)):
        if fr <= 0:
            continue
        for r in range(runs):
            f.reset()
            c0 = time.process_time()
            lat = loop_paced(lambda t: f.step(X[t % 900], yo), fr, ping=ping) if paced else loop_b2b(lambda t: f.step(X[t % 900], yo), fr)
            timed(out, lat, c0, fr, what="ens_m1", step="fused-ens", n=rois, paced=paced, run=r)
    for k in ks:
        if pframes <= 0:
            break
        for r in range(runs):
            f.reset()
            c0 = time.process_time()
            lat, ke, c, mg = loop_stream(lambda t, a, cnt, first, last: f.step(X[t % 900], yo, a, cnt, last), rois, k, pframes, ping=ping)
            timed(out, lat, c0, pframes, what="ens_m2", step="fused-ens", n=rois, k=k, k_eff=ke, chunk=c, paced=1, run=r, merged_per_frame=mg)
    out.save()


def smi_power(seconds, fn=None):
    """Mean GPU board power from nvidia-smi (100 ms samples) while fn runs, or for `seconds` of idling."""
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    t0 = time.perf_counter()
    try:
        if fn is None:
            time.sleep(seconds)
            res = None
        else:
            res = fn()
        dur = time.perf_counter() - t0
    finally:
        p.terminate()
    vals = []
    for line in p.stdout.read().splitlines():
        try:
            vals.append(float(line.strip()))
        except ValueError:
            pass
    skip = min(len(vals) // 4, 30)                 # drop the first 3 s (the GPU is still settling)
    v = np.array(vals[skip:]) if len(vals) > skip else np.array([np.nan])
    return float(v.mean()), len(v), dur, res


def run_m3(cp, mod, m, me, out, sizes, pframes, rois, ping):
    P = pack(m)
    P3 = np.concatenate([pack(me, "d%d_" % d) for d in (2, 4, 6)])
    idle, ns, _, _ = smi_power(15.0)
    out.add(what="m3", step="idle", n=0, paced=1, power_w=idle, samples=ns, note="context open, no work, 15 s")
    for n in list(sizes) + ([("ens", rois)] if rois else []):
        ens = isinstance(n, tuple)
        nn = n[1] if ens else n
        X = tile(m["x"], nn)
        yo = np.zeros(nn, np.float32)
        f = Fused(cp, mod, nn, P3 if ens else P, "ens" if ens else "gru")
        f.reset()
        c0 = time.process_time()
        pw, ns, dur, lat = smi_power(0, lambda: loop_paced(lambda t: f.step(X[t % 900], yo), pframes, ping=ping))
        s = stats(lat)
        out.add(what="ens_m3" if ens else "m3", step="fused-ens" if ens else "fused-zc", n=nn, paced=1, frames=pframes, power_w=pw, idle_w=idle,
                samples=ns, cpu_us_per_frame=(time.process_time() - c0) * 1e6 / pframes, **s)
    idle2, ns, _, _ = smi_power(15.0)
    out.add(what="m3", step="idle", n=0, paced=1, power_w=idle2, samples=ns, note="after the runs")
    out.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["check"])
    ap.add_argument("--n", nargs="+", type=int, default=[100, 1000, 10000, 30000, 57344])
    ap.add_argument("--k", nargs="+", type=int, default=[16, 64, 512])
    ap.add_argument("--rois", type=int, default=19114)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--paced-frames", type=int, default=1000)
    ap.add_argument("--label", default="g0")
    ap.add_argument("--no-ping", action="store_true", help="paced and streaming runs without the pre-wake pings")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "gpu", "gpu_bench.csv"))
    a = ap.parse_args()
    setup_process()
    m = dict(np.load(os.path.join(HERE, "bench_model.npz")))
    me = dict(np.load(os.path.join(HERE, "bench_ens.npz")))
    cp, mod = load_cupy()
    out = Out(a.out, a.label)
    global PING_NOTE
    ping = None if a.no_ping else Pinger(cp)
    PING_NOTE = "no ping" if a.no_ping else "pre-wake pings: last 3 ms, every 0.25 ms"
    c = check(cp, mod, m, me)
    print("check:", {k: ("%.2e" % v if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    ok = (c["gru_batch"] < 1e-4 and c["gru_chunks"] < 1e-4 and c["ens_batch"] < 1e-4 and c["ens_chunks"] < 1e-4
          and c["ro_rel_err"] < 1e-9 and c["ro_decision_mismatches"] == 0)
    if not ok:
        raise SystemExit("correctness check failed")
    for w in a.what:
        if w == "ladder":
            ladder(cp, mod, m, out, a.n, a.runs, a.frames)
        elif w == "m1":
            run_m1(cp, mod, m, out, a.n, a.runs, a.frames, a.paced_frames, ping)
        elif w == "m2":
            run_m2(cp, mod, m, out, a.n, a.k, a.runs, a.paced_frames, ping)
        elif w == "m5":
            run_m5(cp, mod, m, out, a.n, a.runs, a.frames, a.paced_frames, ping)
        elif w == "ens":
            run_ens(cp, mod, m, me, out, a.rois, a.k, a.runs, a.frames, a.paced_frames, ping)
        elif w == "m3":
            run_m3(cp, mod, m, me, out, a.n, a.paced_frames, a.rois, ping)
        elif w != "check":
            raise SystemExit("unknown --what " + w)
    out.save()


if __name__ == "__main__":
    main()
