"""Float -> 16-bit fixed point on the bit-exact reference, for a native-rate grid checkpoint.

The native CNN-GRU (train/native_model.py) is the same network as the 30 Hz SpikeRNN with a conv
front end (conv -> ReLU -> GRU -> Linear -> ReLU); only the parameter names differ. This renames a
grid checkpoint into the weights.npz layout quant/export_hls.py reads, runs every held-out
recording through hls/include/gru_ref.h compiled for the given formats, and scores float and
fixed outputs the same way as bench.native_grid (median Pearson per noise bin at each budget).

    python -m quant.native_fixed --config cnn-gru_k5c8_H32_wnmse_s10000_d100 --part cv1
    python -m quant.native_fixed --config ... --part test --ladder

--part cv1..cv4 scores that CV checkpoint on its held-out selection fold (the pass rule's
validation); --part test scores the final checkpoint on the test fold (reported only).
Input samples are unscaled dF/F (input_scale 1), so the data format's integer bits must cover
the recordings' range: the script reports the share of samples and rates that saturate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bench.native_grid import (BUDGETS_MS, DEFAULT_DATA, DEFAULT_OUT, TEST_FOLD, Config, _load, fold_split,
                               score_pairs)
from data.native import NOISE_GROUPS
from quant.accuracy import find_include, fixed_predict, ladder
from quant.export_hls import FORMATS
from quant.fixed import parse_fmt
from train.model import CONV_CHANNELS
from train.native import predict_recordings
from train.native_model import NativeSpikeRNN

TOL = 0.01
RENAME = {"frontend.": "front.", "recurrent.": "gru.", "readout.": "out."}


def export_weights(state_dict, config, path):
    if config.cell == "cnn-gru" and config.channels != CONV_CHANNELS:
        raise SystemExit(f"the reference's conv front end has {CONV_CHANNELS} channels, not {config.channels}")
    arrays = {}
    for name, tensor in state_dict.items():
        for old, new in RENAME.items():
            if name.startswith(old):
                name = new + name[len(old):]
        arrays[name] = tensor.detach().cpu().numpy().astype(np.float32)
    meta = {"hidden": np.array(config.hidden), "out_act": np.array("relu"), "cell": np.array("gru"),
            "clip": np.float32(1.0), "input_scale": np.float32(1.0)}
    if config.cell == "cnn-gru":
        meta["conv_taps"] = np.array(config.taps)
    np.savez(path, **meta, **arrays)


def medians(scores, budget_ms=100):
    b = BUDGETS_MS.index(budget_ms)
    out = {}
    for group in ("all", *NOISE_GROUPS):
        values = [v["model"][b] for v in scores.values() if group == "all" or v["noise_bin"] == group]
        out[group] = float(np.median(values))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--part", default="cv1", help="cv1..cv4 or test")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--ladder", action="store_true")
    p.add_argument("--cxx", default="g++")
    p.add_argument("--vitis-include", default="")
    for name, default in FORMATS.items():
        p.add_argument(f"--{name}-fmt", default=default)
    a = p.parse_args(argv)

    config = Config.parse(a.config, a.seed)
    folder = a.out / a.config / f"seed{a.seed}" / a.part
    checkpoint = torch.load(folder / "run/model.pt", map_location="cpu", weights_only=True)
    held_out = TEST_FOLD if a.part == "test" else int(a.part[2:])
    groups, _, folds = _load(a.data)
    _, test_ids = fold_split(folds, held_out)
    trials = [t for n in test_ids for t in groups[n]]
    warmup = checkpoint["warmup"]

    model = NativeSpikeRNN(config.cell, config.hidden, config.taps, config.channels)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    float_pairs = list(predict_recordings(model, trials, warmup, torch.device("cpu")))
    float_scores = score_pairs(float_pairs, warmup)
    float_med = medians(float_scores)
    dff = np.concatenate([t.dff for t, _ in float_pairs])
    rates = np.concatenate([r for _, r in float_pairs])

    work = folder / "fixed"
    work.mkdir(exist_ok=True)
    weights = work / "weights.npz"
    export_weights(checkpoint["state_dict"], config, weights)
    include = find_include(a.vitis_include)
    base = {k: parse_fmt(getattr(a, f"{k}_fmt")) for k in FORMATS}
    steps = ladder(base) if a.ladder else [("given", base)]
    recs = [{"dff": t.dff.astype(np.float64)} for t, _ in float_pairs]
    report = {"config": a.config, "seed": a.seed, "part": a.part, "neurons": len(float_scores),
              "float_median_100": float_med, "steps": []}
    for label, fmts in steps:
        d_w, d_i = fmts["data"]
        o_w, o_i = fmts["out"]
        saturated = {"data": float(np.mean(np.abs(dff) >= 2.0 ** (d_i - 1))),
                     "out": float(np.mean(rates >= 2.0 ** (o_i - 1)))}
        fixed = fixed_predict(weights, fmts, recs, 1.0, work / label, a.cxx, include)
        fixed_scores = score_pairs(zip((t for t, _ in float_pairs), fixed, strict=True), warmup)
        fixed_med = medians(fixed_scores)
        drop = {g: float_med[g] - fixed_med[g] for g in float_med}
        ok = all(drop[g] < TOL for g in NOISE_GROUPS)
        largest = float(max(np.max(np.abs(f - r)) for f, (_, r) in zip(fixed, float_pairs, strict=True)))
        fmt_text = " ".join(f"{k}={v[0]},{v[1]}" for k, v in fmts.items())
        print(f"{label:15s} {fmt_text}\n  drop at 100 ms: " + ", ".join(f"{g} {d:+.4f}" for g, d in drop.items())
              + f"  largest |fixed - float| {largest:.4f} Hz  saturated {saturated}  -> {'PASS' if ok else 'miss'}")
        report["steps"].append({"step": label, "formats": fmt_text, "fixed_median_100": fixed_med, "drop": drop,
                                "largest_abs_error_hz": largest, "saturated_share": saturated, "passes": ok})
        if ok:
            break
    (folder / "fixed_accuracy.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {folder / 'fixed_accuracy.json'}")
    return report


if __name__ == "__main__":
    main()
