"""Provisional Pareto front until synthesis can run: fixed-point accuracy [fixed-sim] against the neurons the
kernel can hold in real time at 30 Hz [analytic, hls/scripts/cost_model.py, C = 4, 4 banks, 250 MHz].

Accuracy: mean over native, nu 4, nu 8 of the median r (validation), mean over seeds, from ref/ptq.py results:
  H=8  softplus (the only H=8 finalist), seeds 0-2: results/phase4_ptq_h8d8sp_s*.csv
  H=16 relu, seeds 0, 1, 3:                         results/phase4_ptq_h16d8relu_s*.csv
  H=32 relu, seeds 0-2:                             results/phase4_ptq_h32d8relu_s*.csv
Formats: weights 12 / state <12,2> and weights 10 / state <10,1>.
Capacity: the analytic state-memory bound (URAM, 72-bit words, 70% cap); compute is never the limit here.
BRAM is not plotted: the analytic BRAM term assumes block RAM for the weight partitions, which this kernel
keeps in small memories that HLS usually maps to LUTRAM. Replace both axes with HLS reports when available.
Outputs: results/phase5_pareto_provisional.csv, results/plots/phase5_pareto_provisional.png
"""
import csv
import glob
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cost_model as cm  # noqa: E402

RES = os.path.join(HERE, "..", "..", "results")
MODELS = [(8, "softplus", "h8d8sp"), (16, "relu", "h16d8relu"), (32, "relu", "h32d8relu")]
FORMATS = [(12, 12, 2, "12-bit weights, <12,2> state"), (10, 10, 1, "10-bit weights, <10,1> state")]
COL = {8: "#2a78d6", 16: "#eb6834", 32: "#1baf7a"}
TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main():
    rows = []
    for H, out, tag in MODELS:
        files = sorted(glob.glob(os.path.join(RES, "phase4_ptq_%s_s*.csv" % tag)))
        for w, h, hI, fname in FORMATS:
            scores, seeds = [], []
            for f in files:
                for r in csv.DictReader(open(f)):
                    if int(r["w"]) == w and int(r["h"]) == h and int(r["hI"]) == hI and r.get("r_native"):
                        scores.append((float(r["r_native"]) + float(r["r_nu4"]) + float(r["r_nu8"])) / 3)
                        seeds.append(os.path.basename(f))
            if not scores:
                continue
            m = cm.model(H, 4, Wh=h, Ww=w, nbank=4, mhz=250)
            rows.append(dict(H=H, out=out, w=w, h=h, hI=hI, seeds=len(scores), r_mean=round(st.mean(scores), 4),
                             r_sd=round(st.stdev(scores), 4) if len(scores) > 1 else "", n_max=m["n_max"], limit=m["limit"],
                             dsp=m["dsp"], cyc_per_neuron=m["cyc_per_neuron"], files=" ".join(seeds)))
    pts = [(r["n_max"], r["r_mean"]) for r in rows]
    for r in rows:
        r["pareto"] = int(not any(n >= r["n_max"] and s >= r["r_mean"] and (n, s) != (r["n_max"], r["r_mean"]) for n, s in pts))
    with open(os.path.join(RES, "phase5_pareto_provisional.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r)

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    front = sorted([r for r in rows if r["pareto"]], key=lambda r: r["n_max"])
    ax.plot([r["n_max"] for r in front], [r["r_mean"] for r in front], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    for r in rows:
        mk = "o" if r["w"] == 12 else "s"
        ax.errorbar(r["n_max"], r["r_mean"], yerr=r["r_sd"] or 0, fmt=mk, color=COL[r["H"]], markersize=8, capsize=3,
                    markeredgecolor=SURF, markeredgewidth=1.5, elinewidth=1, zorder=3)
    for H, _, _ in MODELS:                       # one label per hidden size, right of its rightmost point
        grp = [r for r in rows if r["H"] == H]
        if not grp:
            continue
        r = max(grp, key=lambda r: r["n_max"])
        ax.annotate("H = %d: %d DSP, %d cycles per neuron" % (H, r["dsp"], r["cyc_per_neuron"]),
                    (r["n_max"], st.mean(g["r_mean"] for g in grp)), xytext=(12, 0), textcoords="offset points",
                    fontsize=8, color=TEXT, va="center")
    ax.set_xlabel("neurons in real time at 30 Hz (state-memory bound) [analytic]", fontsize=9, color=TEXT2)
    ax.set_ylabel("mean median r, native / nu 4 / nu 8 [fixed-sim]", fontsize=9, color=TEXT2)
    ax.set_xlim(0, 125000)
    ax.set_title("Provisional Pareto front: accuracy against neuron capacity", loc="left", fontsize=11, color=TEXT, pad=10)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COL[H], markersize=7, label="H = %d (%s)" % (H, o)) for H, o, _ in MODELS]
    handles += [plt.Line2D([], [], marker=m, linestyle="", color=TEXT2, markersize=7, label=l) for m, l in (("o", "12-bit format"), ("s", "10-bit format"))]
    ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=False, labelcolor=TEXT2)
    fig.text(0.01, 0.01, "Validation, mean over seeds (bars: seed sd). Capacity from cost_model.py (URAM, C = 4, 4 banks); "
             "to be replaced by synthesis reports.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.join(RES, "plots"), exist_ok=True)
    fig.savefig(os.path.join(RES, "plots", "phase5_pareto_provisional.png"), facecolor=SURF)


if __name__ == "__main__":
    main()
