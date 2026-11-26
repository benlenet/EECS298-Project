"""OASIS CPU throughput with the official compiled package (ROADMAP Step 8; friedrich2017oasis).

    python -m bench.oasis_throughput                    # all recordings, 5 repeats
    python -m bench.oasis_throughput --repeats 3 --splits test

Needs `pip install oasis-deconv` (built from source: a C++ compiler, MSVC on Windows).

The package deconvolves a whole trace per call; it has no frame-by-frame interface. Its
algorithm is still online inside: each new frame becomes a pool and merges backwards, at
amortized O(1) per frame. So the whole-trace time over the frame count is OASIS's amortized
cost per neuron-frame, the basis of its "real time on a laptop" claim. It leaves out what a
real stream adds (one call per neuron per frame, reading the output window), so the neuron
count it implies is an upper bound for OASIS on one core.

Same AR(1) model and settings as bench.oasis_baseline (tau and s_min read from its
metrics.json when present), on the processed real traces. Appends to
bench/results/oasis_throughput.csv.
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from bench.oasis_baseline import noise_sd
from data.pipeline import FS_TARGET, load_processed

FRAME_BUDGET_US = 1e6 / FS_TARGET


def amortized_us(fn, traces, s_mins, g, repeats):
    """Per-repeat microseconds per neuron-frame for fn(y, g, lam=0, s_min) over every trace."""
    frames = sum(len(y) for y in traces)
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        for y, s_min in zip(traces, s_mins):
            fn(y, g, 0.0, s_min)
        out.append((time.perf_counter_ns() - t0) / 1e3 / frames)
    return np.array(out)


def main(argv=None):
    from oasis.oasis_methods import oasisAR1, oasisAR1_f32

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed/cascade_30hz.npz")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--baseline", default="runs/oasis_D3/metrics.json", help="bench.oasis_baseline result for tau, s_min")
    p.add_argument("--tau", type=float, default=2.0, help="decay time (s) if --baseline is missing")
    p.add_argument("--kmin", type=float, default=0.0, help="s_min in noise SDs if --baseline is missing")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="bench/results/oasis_throughput.csv")
    a = p.parse_args(argv)

    if Path(a.baseline).exists():
        cfg = json.loads(Path(a.baseline).read_text())["config"]
        a.tau, a.kmin = cfg["tau"], cfg["kmin"]
    recs, meta = load_processed(a.data)
    traces = [r["dff"].astype(np.float64) for r in recs if r["split"] in a.splits]
    s_mins = [a.kmin * noise_sd(y) for y in traces]
    g = float(np.exp(-1.0 / (a.tau * meta.get("fs", FS_TARGET))))
    frames = sum(len(y) for y in traces)
    info = {"host": platform.node(), "cpu": platform.processor() or platform.machine(), "threads": 1,
            "package": "oasis-deconv " + __import__("importlib.metadata").metadata.version("oasis-deconv"),
            "mode": "whole-trace call, amortized", "tau_s": a.tau, "kmin": a.kmin,
            "traces": len(traces), "frames": frames}
    print(info)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*info, "precision", "us_per_neuron_frame", "us_min", "us_max",
                                          "neurons_per_frame_30hz"])
        if new:
            w.writeheader()
        for precision, fn, cast in (("f64", oasisAR1, np.float64), ("f32", oasisAR1_f32, np.float32)):
            us = amortized_us(fn, [y.astype(cast) for y in traces], [cast(s) for s in s_mins], cast(g), a.repeats)
            row = info | {"precision": precision, "us_per_neuron_frame": f"{np.median(us):.4f}",
                          "us_min": f"{us.min():.4f}", "us_max": f"{us.max():.4f}",
                          "neurons_per_frame_30hz": int(FRAME_BUDGET_US / np.median(us))}
            w.writerow(row)
            print(f"{precision}: {row['us_per_neuron_frame']} us per neuron-frame "
                  f"-> at most {row['neurons_per_frame_30hz']:,} neurons per 33.3 ms frame on one core")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
