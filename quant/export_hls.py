"""Export a trained (or random) GRU for HLS: config header, tables and test vectors.

Research guide, Steps 4-5. From the repo root:

    python -m quant.export_hls --random-hidden 32            # start HLS before training finishes
    python -m quant.export_hls --weights runs/H32_all_s0/weights.npz --data data/processed/cascade_30hz.npz

Writes into hls/generated/:
    gru_config.h        H, N_MAX, fixed-point formats, activation LUT geometry
    gru_tables.h        float weights and the sigmoid/tanh lookup tables
    weights_q.txt       quantized weights as raw integers, in kernel load order (host loads this)
    test_vectors.txt    "N T" then T rows of N normalized dF/F samples
    expected_float.txt  float-model rates for the same inputs (accuracy check only)

The fixed-point formats are command-line flags so the Step 6 sweep can vary them.
"""

import argparse
from pathlib import Path

import numpy as np

from quant.cells_numpy import cell_of
from quant.fixed import parse_fmt, to_raw
from quant.gru_numpy import forward, load_weights, random_weights

FORMATS = {   # name -> default (W, I); every type is ap_fixed<W, I, AP_RND, AP_SAT> except acc
    "data": "16,6", "weight": "16,4", "state": "16,2", "act": "16,2", "out": "16,8", "acc": "32,12",
    "feat": "16,8",   # conv front end output only (ReLU, profiled up to about 100)
}


def flat_weights(w):
    """Kernel load order: [front.weight, front.bias,] W_ih, W_hh, b_ih, b_hh, W_out, b_out
    (PyTorch layouts, row-major; the front-end pair only with the conv front end)."""
    front = [w["front.weight"][:, 0, :].ravel(), w["front.bias"].ravel()] if "front.weight" in w else []
    return np.concatenate(front + [
        w["gru.weight_ih_l0"].ravel(), w["gru.weight_hh_l0"].ravel(),
        w["gru.bias_ih_l0"].ravel(), w["gru.bias_hh_l0"].ravel(),
        w["out.weight"].ravel(), w["out.bias"].ravel(),
    ]).astype(np.float32)


def c_floats(v, per_line=8):
    items = [f"{x:.9g}f" for x in np.asarray(v, dtype=np.float32)]
    return ",\n".join("    " + ", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line))


def test_inputs(args, scale):
    """(T, N) normalized inputs: real test-split traces if --data is given, else synthetic."""
    rng = np.random.default_rng(args.seed)
    T, N = args.frames, args.neurons
    if args.data:
        from data.pipeline import NOISE_BINS, load_processed
        recs, _ = load_processed(args.data)
        test = [r for r in recs if r["split"] == "test" and len(r["dff"]) >= T]
        picked = []
        for i in range(N):   # cycle through noise bins so all of them are covered
            pool = [r for r in test if r["noise_bin"] == NOISE_BINS[i % 3]] or test
            picked.append(pool[rng.integers(len(pool))]["dff"][:T])
        return (np.stack(picked, axis=1) / scale).astype(np.float32)
    # Synthetic calcium-like traces: random spikes convolved with a decaying kernel, plus noise.
    spikes = rng.random((T, N)) < 0.02
    kernel = np.exp(-np.arange(60) / 15.0)
    x = np.stack([np.convolve(spikes[:, n], kernel)[:T] for n in range(N)], axis=1)
    return (x + 0.1 * rng.standard_normal((T, N))).astype(np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights", help="weights.npz written by train/train.py")
    src.add_argument("--random-hidden", type=int, help="export random weights with this hidden size")
    p.add_argument("--data", default="", help="processed npz; test vectors come from its test split")
    p.add_argument("--out", default="hls/generated")
    p.add_argument("--n-max", type=int, default=1024, help="neurons whose state the kernel stores")
    p.add_argument("--neurons", type=int, default=8, help="neurons in the test vectors")
    p.add_argument("--frames", type=int, default=200, help="frames in the test vectors")
    p.add_argument("--lut-size", type=int, default=1024)
    p.add_argument("--lut-range", type=int, default=8, help="LUTs cover [-range, range)")
    p.add_argument("--seed", type=int, default=0)
    for name, default in FORMATS.items():
        p.add_argument(f"--{name}-fmt", default=default, help=f"W,I of {name}_t (default {default})")
    a = p.parse_args(argv)

    w = load_weights(a.weights) if a.weights else random_weights(a.random_hidden, a.seed)
    if cell_of(w) != "gru":
        raise SystemExit(f"{a.weights}: cell {cell_of(w)!r} has no HLS kernel yet; the kernel implements the GRU "
                         "(RGRU runs export as GRU). Step 2.5 adds the chosen cell behind a CELL macro.")
    H = int(w["hidden"])
    scale = float(w.get("input_scale", 1.0))
    fmts = {k: parse_fmt(getattr(a, f"{k}_fmt")) for k in FORMATS}
    if str(w["out_act"]) != "relu":
        print("warning: the kernel applies ReLU; this model was trained with", w["out_act"])

    flat = flat_weights(w)
    taps, ch = (int(w["front.weight"].shape[2]), int(w["front.weight"].shape[0])) if "front.weight" in w else (0, 0)
    assert flat.size == ch * taps + ch + 3 * H * max(ch, 1) + 3 * H * H + 7 * H + 1
    w_max = 2.0 ** (fmts["weight"][1] - 1)
    if np.abs(flat).max() >= w_max:
        print(f"warning: {np.sum(np.abs(flat) >= w_max)} weights saturate weight_t (|w| max {np.abs(flat).max():.3f})")

    lut_scale = a.lut_size // (2 * a.lut_range)
    assert lut_scale * 2 * a.lut_range == a.lut_size and lut_scale & (lut_scale - 1) == 0, \
        "lut-size / (2 * lut-range) must be a power of two"
    centers = -a.lut_range + (np.arange(a.lut_size) + 0.5) / lut_scale   # each entry samples its bin's midpoint

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    source = a.weights or f"random weights, H={H}, seed={a.seed}"

    fmt_lines = "\n".join(f"#define GRU_{k.upper()}_W {v[0]}\n#define GRU_{k.upper()}_I {v[1]}" for k, v in fmts.items())
    (out / "gru_config.h").write_text(f"""// Generated by quant/export_hls.py from {source}. Do not edit.
#pragma once

#define GRU_H {H}
#define GRU_N_MAX {a.n_max}
#define GRU_N_WEIGHTS {flat.size}
// Causal conv front end (taps, channels); 0 = none. Only the reference implements it.
#define GRU_CONV_TAPS {taps}
#define GRU_CONV_CH {ch}
// The host divides dF/F by this before sending it to the kernel.
#define GRU_INPUT_SCALE {scale:.9g}f

{fmt_lines}

#define ACT_LUT_SIZE {a.lut_size}
#define ACT_LUT_RANGE {a.lut_range}
#define ACT_LUT_SCALE {lut_scale}
""")

    (out / "gru_tables.h").write_text(f"""// Generated by quant/export_hls.py from {source}. Do not edit.
#pragma once
#include "gru_types.h"

// Float weights in kernel load order; quantized to weight_t by the testbench / host.
static const float GRU_WEIGHTS_FLOAT[GRU_N_WEIGHTS] = {{
{c_floats(flat)}
}};

// Entry i holds f(-ACT_LUT_RANGE + (i + 0.5) / ACT_LUT_SCALE).
static const act_t SIGMOID_LUT[ACT_LUT_SIZE] = {{
{c_floats(1.0 / (1.0 + np.exp(-centers)))}
}};

static const act_t TANH_LUT[ACT_LUT_SIZE] = {{
{c_floats(np.tanh(centers))}
}};
""")

    np.savetxt(out / "weights_q.txt", to_raw(flat, fmts["weight"]), fmt="%d")

    x = test_inputs(a, scale)
    y = forward(w, x.astype(np.float64))
    for name, arr in (("test_vectors.txt", x), ("expected_float.txt", y)):
        with open(out / name, "w") as f:
            f.write(f"{x.shape[1]} {x.shape[0]}\n")
            np.savetxt(f, arr, fmt="%.9g")
    print(f"exported H={H} ({flat.size} weights), {x.shape[1]} neurons x {x.shape[0]} frames -> {out}")


if __name__ == "__main__":
    main()
