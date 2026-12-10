"""d = 5 run (PROMPT_D5.md), Q0: cost calculator for the candidate models, and the full-FPGA budget [analytic].

    python ml/q_cost.py            -> results/q_cost.csv and a printed table

Scaled from the kernel as built (hls/src/sagru_kernel.h, v3, 8 weight banks), calibrated on its two implemented
builds at H = 16 [post-impl]: C = 4 (288 DSP, 26,928 LUT) and C = 8 (480 DSP, 31,377 LUT), 250 MHz.
Rules (fixed before any d = 5 model was trained):
  * multiplies per neuron per frame, per GRU layer l with H_l units and D_l inputs: 3 H_l (H_l + D_l) matrix terms,
    2 H_l in the gates (r * u, z * (h - n)), plus H_last for the readout. One layer, one input: 3H^2 + 6H (864 at H = 16).
  * kernel: per layer a matrix array of 3 H_l x C_l multipliers, one column block per cycle; cycles per neuron
    cyc = max over layers of ceil(columns_l / C_l) (columns: H_l, plus the previous layer's H for layer 2).
    The other multiplies (input terms of layer 1, gates, readout) are fully parallel, as built (96 DSPs at H = 16 for
    both C = 4 and C = 8). One DSP per multiplier (12-bit operands).
  * C_l is the smallest integer that meets the time limit: kernel time = (N x slots x cyc + 300) / 250 MHz <= 3.3 ms
    at N = 57,344 (300 cycles of per-call overhead as in hls/scripts/cost_model.py). An average of k models needs k
    slots per neuron (the existing ensemble mode).
  * state: 12 bits per hidden unit per slot. URAM blocks = ceil(bits / 72) x ceil(N x slots / 4096) (42 at H = 16, as
    built). It fits on chip if <= 70% of the 64 URAM. Otherwise DDR streaming: each frame reads and writes the state
    once; it is counted feasible if bytes per direction / kernel time <= 4.0 GB/s (one 128-bit AXI port at 250 MHz).
    DDR streaming needs a kernel change (the G3c state cache was built but never ran on the board): estimate only.
  * LUT: 26,928 + 23.2 per matrix multiplier beyond the C = 4 build's 192 (the C = 4 -> 8 slope), plus 6 LUT per
    multiplier for every further 64 entries of weight-bank depth (8 banks x cyc > 64). A rough extrapolation.
  * budget (PROMPT_D5.md): DSP <= 80% of 1,248, LUT <= 70% of 117,120, state on chip within 70% of URAM or by DDR
    streaming, kernel time <= 3.3 ms at 57,344 neurons and 250 MHz. A second line gives the DSP count if the non-matrix
    multiplies were time-shared over the cycles of a neuron (a kernel change); the verdict uses the as-built rule.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "q_cost.csv")
N, MHZ, T_MAX, OVH = 57344, 250e6, 3.3e-3, 300
DSP, LUT, URAM = 1248, 117120, 64
WH, NBANK = 12, 8
LUT_C4, MAT_C4, LUT_PER_MULT, LUT_PER_DEPTH = 26928, 192, 23.2, 6.0
DDR_GBS = 4.0


def gru_mults(layers, n_in=1):
    """layers: hidden sizes. -> (matrix multiplies, other multiplies, columns per layer, rows per layer)."""
    mat, other, cols, rows = 0, 0, [], []
    prev = None
    for i, H in enumerate(layers):
        c = H + (prev if prev is not None else 0)          # recurrent columns (+ previous layer's state for layer 2)
        mat += 3 * H * c
        other += 2 * H + (3 * H * n_in if prev is None else 0)
        cols.append(c)
        rows.append(3 * H)
        prev = H
    other += layers[-1]                                      # readout
    return mat, other, cols, rows


def gru(name, layers, slots=1, n_in=1):
    mat, other, cols, rows = gru_mults(layers, n_in)
    cyc_max = int((T_MAX * MHZ - OVH) // (N * slots))
    if cyc_max < 1:
        return dict(model=name, fits=False, why="time")
    C = [math.ceil(c / cyc_max) for c in cols]
    cyc = max(math.ceil(c / k) for c, k in zip(cols, C))
    m_arr = sum(r * k for r, k in zip(rows, C))
    dsp = m_arr + other
    dsp_shared = m_arr + math.ceil(other / cyc)
    t = (N * slots * cyc + OVH) / MHZ
    bits = WH * sum(layers)
    uram = math.ceil(bits / 72) * math.ceil(N * slots / 4096)
    on_chip = uram <= 0.7 * URAM
    gbs = N * slots * bits / 8 / t / 1e9                    # per direction
    lut = LUT_C4 + LUT_PER_MULT * (m_arr - MAT_C4) + LUT_PER_DEPTH * m_arr * (math.ceil(NBANK * cyc / 64) - 1)
    ok = dict(dsp=dsp <= 0.8 * DSP, lut=lut <= 0.7 * LUT, state=on_chip or gbs <= DDR_GBS, time=t <= T_MAX)
    return dict(model=name, layers="+".join(map(str, layers)), slots=slots, mults_per_neuron=slots * (mat + other),
                state_bits_per_neuron=slots * bits, C="/".join(map(str, C)), cyc_per_slot=cyc, kernel_ms=round(t * 1e3, 3),
                dsp=dsp, dsp_pct=round(100 * dsp / DSP, 1), dsp_shared=dsp_shared, dsp_shared_pct=round(100 * dsp_shared / DSP, 1),
                lut=int(round(lut)), lut_pct=round(100 * lut / LUT, 1), uram=uram, uram_pct=round(100 * uram / URAM, 1),
                state_where="URAM" if on_chip else "DDR (estimate)", ddr_gbs_per_dir=round(gbs, 2) if not on_chip else "",
                n_max_on_chip=int(0.7 * URAM) // math.ceil(bits / 72) * 4096 // slots,
                fits=all(ok.values()), why=",".join(k for k, v in ok.items() if not v))


def tcn(name, ch, n_layers, k=3):
    """Dilated causal CNN (ml/q_models.TCN): per frame 1 x ch in, per block k ch^2 (dilated) + ch^2 (1 x 1), readout ch.
    State per neuron: (k - 1) x dilation past values of ch channels per block, plus the input's."""
    mults = ch + n_layers * (k * ch * ch + ch * ch) + ch
    hist = sum((k - 1) * 2 ** l for l in range(n_layers))
    bits = WH * (hist * ch + hist)
    return dict(model=name, layers="tcn%dx%d" % (ch, n_layers), slots=1, mults_per_neuron=mults, state_bits_per_neuron=bits,
                fits=False, why="not a kernel architecture; %d x the deployed multiplies" % round(mults / 864))


def table():
    rows = [gru("GRU 16 (deployed size)", [16]), gru("GRU 32", [32]), gru("GRU 48", [48]), gru("GRU 64", [64]),
            gru("GRU 32+32 (2 layers)", [32, 32]),
            gru("average of 3 x GRU 16", [16], 3), gru("average of 3 x GRU 32", [32], 3), gru("average of 3 x GRU 48", [48], 3),
            gru("average of 3 x GRU 64", [64], 3), gru("average of 3 x GRU 32+32", [32, 32], 3),
            gru("GRU 128", [128]), gru("GRU 256", [256]), gru("GRU 128+128 (2 layers)", [128, 128]),
            tcn("TCN 64 channels, 7 blocks", 64, 7), tcn("TCN 128 channels, 7 blocks", 128, 7)]
    return rows


def main():
    rows = table()
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if "dsp" in r:
            print("%-26s mult %7d  state %5d b  C %-5s cyc %2d  %.2f ms  DSP %4d (%4.1f%%; shared %4.1f%%)  LUT %5.1f%%  URAM %3d -> %-14s %s  %s"
                  % (r["model"], r["mults_per_neuron"], r["state_bits_per_neuron"], r["C"], r["cyc_per_slot"], r["kernel_ms"], r["dsp"],
                     r["dsp_pct"], r["dsp_shared_pct"], r["lut_pct"], r["uram"], r["state_where"] + (" %.2f GB/s" % r["ddr_gbs_per_dir"] if r["ddr_gbs_per_dir"] != "" else ""),
                     "FITS" if r["fits"] else "does not fit", r["why"]))
        else:
            print("%-26s mult %7d  state %7d b  %s" % (r["model"], r["mults_per_neuron"], r["state_bits_per_neuron"], r["why"]))
    print("-> %s" % os.path.relpath(OUT))


if __name__ == "__main__":
    main()
