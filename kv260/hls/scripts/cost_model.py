"""Analytic resource and throughput model of the GRU kernel [analytic].

Uncalibrated: no synthesis has been run (no license, see env/TOOLCHAIN_REPORT.md). Every number
is a formula with the assumptions listed here, to be replaced by HLS reports in Phase 5.

Device (from the brief, K26; check with get_parts when a license exists):
    117,120 LUT, 234,240 FF, 1,248 DSP, 144 BRAM36, 64 URAM (288 Kb each), target <= 70% each.
Assumptions
    * one neuron step = H recurrent columns, C per cycle -> cyc = ceil(H/C) cycles per neuron (input in the update stage)
    * G = 3H gate rows in parallel -> G*C weight multipliers; 1 DSP each while widths <= 27x18
    * update stage (z*(h-n)), reset product (r*u) and readout: ceil(3H/cyc) DSPs per lane
    * fixed overhead 300 cycles per frame (pipeline depth, AXI, I/O start-up); N padded to >= 64
    * hidden state in URAM: ceil(H*Wh/72) URAMs per 4096 neurons (4096x72 each)
    * weights: ceil(G*C*Ww/72) x banks of read width in BRAM36 (72 b port), or their bits if more;
      biases and tables (3 x 512 entries x 16 b) in BRAM
    * LUT/FF not modelled
"""
import argparse
import csv
import math
import os

FPS = 30.0
DSP, BRAM, URAM = 1248, 144, 64
CAP = 0.70
OVERHEAD = 300
HERE = os.path.dirname(os.path.abspath(__file__))


def model(H, C, lanes=1, Ww=12, Wh=16, D=1, nbank=2, mhz=250, N=None, margin=0.9):
    cyc = math.ceil(H / C)                  # as in hls/src/spikgru_top.cpp: the input term is in the update stage
    G = 3 * H
    dsp = lanes * (G * C + math.ceil(3 * H / cyc))
    uram_per_4096 = math.ceil(H * Wh / 72)
    n_state_max = int(URAM * CAP) // uram_per_4096 * 4096 if uram_per_4096 <= URAM * CAP else 0
    n_compute_max = int((mhz * 1e6 / FPS * margin - OVERHEAD) * lanes / cyc)
    n_max = min(n_state_max, n_compute_max)
    N = N if N is not None else n_max
    n_eff = max(N, 64)
    frame_cycles = math.ceil(n_eff / lanes) * cyc + OVERHEAD
    latency_ms = frame_cycles / (mhz * 1e6) * 1e3
    wbits = nbank * ((G * (H + D) + G * 2 + H + 1) * Ww)
    bram_weights = lanes * nbank * max(math.ceil(G * C * Ww / 72), math.ceil(G * (H + D) * Ww / 36864))
    uram = uram_per_4096 * math.ceil(N / 4096) if N else 0
    bram = bram_weights + 3 + 1
    return dict(H=H, C=C, lanes=lanes, Ww=Ww, Wh=Wh, nbank=nbank, mhz=mhz, cyc_per_neuron=cyc, dsp=dsp, dsp_pct=round(100 * dsp / DSP, 1),
                n_max_compute=n_compute_max, n_max_state=n_state_max, n_max=n_max, limit="state" if n_state_max < n_compute_max else "compute",
                N=N, uram=uram, uram_pct=round(100 * uram / URAM, 1), bram=bram, bram_pct=round(100 * bram / BRAM, 1),
                weight_kbit=round(wbits / 1024, 1), frame_ms=round(latency_ms, 3), duty_pct=round(100 * latency_ms * FPS / 1000, 1),
                ok_dsp=dsp <= CAP * DSP, ok_bram=bram <= CAP * BRAM, ok_uram=uram <= CAP * URAM)


def sweep():
    rows = []
    for H in (8, 12, 16, 24, 32):
        for Wh in (16, 12, 10, 8):
            for lanes in (1, 2, 4):
                for C in (1, 2, 4, 8, 16):
                    for mhz in (250, 300):
                        if C > H:
                            continue
                        rows.append(model(H, C, lanes, Wh=Wh, mhz=mhz))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "hls_analytic.csv"))
    a = ap.parse_args()
    rows = sweep()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("%d rows -> %s" % (len(rows), os.path.relpath(a.out)))
    for H in (16, 32):
        for Wh in (16, 12):
            for C in (1, 2, 4):
                r = model(H, C, 1, Wh=Wh)
                print("H%-2d Wh%-2d C%-2d: %2d cyc/neuron, DSP %4d (%.0f%%), N max %6d (%s; compute %d, state %d), "
                      "at N max: frame %.2f ms (duty %.0f%%)" % (H, Wh, C, r["cyc_per_neuron"], r["dsp"], r["dsp_pct"],
                      r["n_max"], r["limit"], r["n_max_compute"], r["n_max_state"], r["frame_ms"], r["duty_pct"]))


if __name__ == "__main__":
    main()
