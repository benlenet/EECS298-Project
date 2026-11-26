"""Float -> fixed-point accuracy drop, measured on the bit-exact reference (ROADMAP Step 4).

    python -m quant.accuracy --run runs/H32_all_s0                 # default 16-bit formats
    python -m quant.accuracy --run runs/H32_all_s0 --ladder        # widen until the rule passes
    python -m quant.accuracy --run runs/H32_all_s0 --weight-fmt 10,3

The fixed-point outputs come from hls/include/gru_ref.h, the C++ reference every kernel
output must equal, compiled against the headers quant/export_hls.py generates for the
formats given. So the numbers are exactly what the board will compute. The float side is
the same trained model in PyTorch. Both are scored with train.metrics.score on the run's
own val and test recordings, target delay and warmup (read from the run's metrics.json).

Pass rule (decided Nov 23): a format passes if the float -> fixed drop in median correlation
is under 0.01 in every noise bin, on validation. Test is reported, never used to choose.

--ladder follows the rule's order for a miss, stopping at the first step that passes:
  1. the given formats (default 16-bit)
  2. weights to 18 bits            free: the DSP48E2 multiplier is 18 x 27
  3. data, activations, output +2   free up to 27 bits (and the conv front end's output, if any)
  4. hidden state +2                costs state memory, so it lowers N: report N at both widths
  5. hidden state +4
Extra bits are fractional; set integer bits from quant.profile_ranges first, since this
ladder cannot fix saturation. If every step misses, the activation tables are the next knob
(--lut-size on export): at 1024 entries they alone leave about 1e-3 of output error.

Needs g++ and the Vitis HLS headers (ap_fixed.h): --cxx, --vitis-include or $XILINX_HLS.
Appends to <run>/fixed_accuracy.csv; per-format build files go to <run>/fixed/<step>/.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from data.pipeline import NOISE_BINS
from quant.export_hls import FORMATS
from quant.export_hls import main as export_main
from quant.fixed import from_raw, parse_fmt, to_raw
from quant.gru_numpy import load_weights
from train.metrics import score
from train.model import SpikeRNN
from train.train import load_scored, predict

TOL = 0.01
REPO = Path(__file__).resolve().parent.parent
DSP_WEIGHT_BITS, DSP_OTHER_BITS = 18, 27


def ladder(base):
    """(label, formats) steps in the order the pass rule widens them; repeats dropped."""
    def widen(f, keys, bits, cap=None):
        return f | {k: (min(cap, f[k][0] + bits) if cap else f[k][0] + bits, f[k][1]) for k in keys}
    s1 = base | {"weight": (max(DSP_WEIGHT_BITS, base["weight"][0]), base["weight"][1])}
    s2 = widen(s1, ("data", "act", "out", "feat"), 2, DSP_OTHER_BITS)
    steps = [("given", base), ("weights-18", s1), ("data-act-out+2", s2),
             ("state+2", widen(s2, ("state",), 2)), ("state+4", widen(s2, ("state",), 4))]
    out = []
    for label, f in steps:
        if not out or f != out[-1][1]:
            out.append((label, f))
    return out


def drops(float_score, fixed_score):
    return {b: float_score[b]["median"] - fixed_score[b]["median"] for b in ("all", *NOISE_BINS)}


def passes(float_score, fixed_score, tol=TOL):
    d = drops(float_score, fixed_score)
    return all(d[b] < tol for b in NOISE_BINS)


def find_include(given=""):
    candidates = [given] if given else []
    if os.environ.get("XILINX_HLS"):
        candidates.append(os.path.join(os.environ["XILINX_HLS"], "include"))
    for pattern in ("C:/AMDDesignTools/*/Vitis/include", "C:/Xilinx/*/Vitis/include",
                    "/tools/Xilinx/*/Vitis/include", "/opt/Xilinx/*/Vitis/include"):
        candidates += sorted(glob.glob(pattern), reverse=True)   # newest release first
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "ap_fixed.h")):
            return c
    raise SystemExit("ap_fixed.h not found: pass --vitis-include <Vitis>/include or set XILINX_HLS")


def fixed_predict(weights, fmts, recs, scale, workdir, cxx, include):
    """Rates from the bit-exact C++ reference built with `fmts`, one array per recording."""
    workdir.mkdir(parents=True, exist_ok=True)
    flags = [x for k, (w, i) in fmts.items() for x in (f"--{k}-fmt", f"{w},{i}")]
    export_main(["--weights", str(weights), "--out", str(workdir), "--neurons", "1", "--frames", "8", *flags])
    with open(workdir / "traces.bin", "wb") as f:
        np.array([len(recs)], np.int32).tofile(f)
        for r in recs:
            np.array([len(r["dff"])], np.int32).tofile(f)
            to_raw(r["dff"] / scale, fmts["data"]).astype(np.int32).tofile(f)
    exe = workdir / "ref_runner.exe"
    subprocess.run([cxx, "-std=c++14", "-O2", "-Wno-unknown-pragmas", "-I", include, "-I", str(REPO / "hls/include"),
                    "-I", str(workdir), str(REPO / "quant/ref_runner.cpp"), "-o", str(exe)], check=True)
    subprocess.run([str(exe), str(workdir)], check=True)
    raw = np.fromfile(workdir / "rates.bin", dtype=np.int32)
    out, pos = [], 0
    for r in recs:
        out.append(from_raw(raw[pos:pos + len(r["dff"])], fmts["out"]))
        pos += len(r["dff"])
    assert pos == raw.size
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training run folder with weights.npz and metrics.json")
    p.add_argument("--ladder", action="store_true", help="widen formats in the rule's order until one passes")
    p.add_argument("--cxx", default="g++")
    p.add_argument("--vitis-include", default="", help="folder holding ap_fixed.h")
    for name, default in FORMATS.items():
        p.add_argument(f"--{name}-fmt", default=default, help=f"W,I of {name}_t (default {default})")
    a = p.parse_args(argv)

    run = Path(a.run)
    cfg = json.loads((run / "metrics.json").read_text())["config"]
    split, _ = load_scored(cfg["data"], cfg.get("target_delay", 0), cfg["warmup"] + cfg["length"])
    w = load_weights(run / "weights.npz")
    scale = float(w["input_scale"])
    model = SpikeRNN.from_weights(w).eval()
    cpu = torch.device("cpu")
    floats = {s: score([predict(model, r["dff"], scale, cpu) for r in split[s]], split[s], cfg["warmup"])
              for s in ("val", "test")}

    include = find_include(a.vitis_include)
    base = {k: parse_fmt(getattr(a, f"{k}_fmt")) for k in FORMATS}
    steps = ladder(base) if a.ladder else [("given", base)]
    csv_path = run / "fixed_accuracy.csv"
    new = not csv_path.exists()
    results = []
    with open(csv_path, "a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["step", "formats", "split", "eval_on", "float_median", "fixed_median", "drop", "passes"])
        for label, fmts in steps:
            fixed = {s: score(fixed_predict(run / "weights.npz", fmts, split[s], scale, run / "fixed" / label,
                                            a.cxx, include), split[s], cfg["warmup"]) for s in ("val", "test")}
            ok = passes(floats["val"], fixed["val"])
            fmt_text = " ".join(f"{k}={v[0]},{v[1]}" for k, v in fmts.items())
            for s in ("val", "test"):
                for b, d in drops(floats[s], fixed[s]).items():
                    out.writerow([label, fmt_text, s, b, f"{floats[s][b]['median']:.4f}",
                                  f"{fixed[s][b]['median']:.4f}", f"{d:.4f}", ok])
            print(f"{label:15s} {fmt_text}\n  val drop " + ", ".join(
                f"{b} {d:+.4f}" for b, d in drops(floats["val"], fixed["val"]).items()) + f"  -> {'PASS' if ok else 'miss'}")
            results.append({"step": label, "formats": fmts, "passes": ok, "val": fixed["val"], "test": fixed["test"]})
            if ok:
                break
    print(f"wrote {csv_path}")
    return {"float": floats, "steps": results}


if __name__ == "__main__":
    main()
