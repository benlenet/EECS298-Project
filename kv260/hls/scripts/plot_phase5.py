"""Phase 5 figure from results/hls_sweep.csv and the post-implementation report of the board design.

results/plots/phase5_hls_sweep.png: frame latency at N = 57,344 neurons (250 MHz, II = 1, N x ceil(16/C) + depth cycles)
against LUTs, for C = 1, 2, 4, 8 [HLS-est], with the implemented C = 4 board design [post-impl] and the 70% budget.
Every point keeps all 57,344 neurons in real time (the state memory, 42 URAM, sets that number), and all share the
same accuracy (same model and formats), so the trade-off is latency against logic.
"""
import csv
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
N, MHZ, LUT_TOTAL = 57344, 250.0, 117120
TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def frame_ms(c, depth):
    return (N * math.ceil(16 / c) + depth) / (MHZ * 1e3)


def main():
    rows = {r["name"]: r for r in csv.DictReader(open(os.path.join(RES, "hls_sweep.csv")))}
    pts = []
    for c in (1, 2, 4, 8):
        r = rows["k1_c%d_n57344" % c]
        pts.append((c, int(r["LUT"]), int(r["DSP"]), frame_ms(c, int(r["loop_nc_depth"]))))
    rep = open(os.path.join(RES, "postimpl_k1_c4_n57344_closed_utilization.rpt")).read()
    lut_impl = int(re.search(r"\|\s*CLB LUTs\s*\|\s*(\d+)", rep).group(1))
    dsp_impl = int(re.search(r"\|\s*DSPs\s*\|\s*(\d+)", rep).group(1))
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    xs = [100 * p[1] / LUT_TOTAL for p in pts]
    ys = [p[3] for p in pts]
    ax.plot(xs, ys, color=BLUE, linewidth=2, zorder=2)
    ax.plot(xs, ys, "o", color=BLUE, markersize=8, markeredgecolor=SURF, markeredgewidth=1.5, zorder=3, label="C-synthesis estimate [HLS-est]")
    for (c, lut, dsp, ms), x, y in zip(pts, xs, ys):
        ax.annotate("C = %d: %d DSP, %.2f ms" % (c, dsp, ms), (x, y), xytext=(8, 4), textcoords="offset points", fontsize=8, color=TEXT)
    x4 = 100 * lut_impl / LUT_TOTAL
    ax.plot([x4], [pts[2][3]], "D", color=ORANGE, markersize=8, markeredgecolor=SURF, markeredgewidth=1.5, zorder=4,
            label="C = 4 as implemented on the KV260 [post-impl]")
    ax.annotate("board design: %s LUT (%.0f%%), %d DSP" % (format(lut_impl, ","), x4, dsp_impl), (x4, pts[2][3]), xytext=(8, -20),
                textcoords="offset points", fontsize=8, color=TEXT)
    # measured kernel time (ap_start to ap_done, p50) at 57,344 neurons on the KV260 [board], placed at each design's
    # post-implementation LUT count: first bitstream (single-beat x/y accesses) and second (burst interface)
    meas = []
    for rpt, bench, what in (("postimpl_k1_c4_n57344_closed_utilization.rpt", "board_bench_250mhz_busy.csv", "first interface"),
                             ("postimpl_k1_c4_n57344_burst_utilization.rpt", "board_bench_250mhz_burst.csv", "burst interface")):
        rp, bp = os.path.join(RES, rpt), os.path.join(RES, bench)
        if os.path.exists(rp) and os.path.exists(bp):
            lut = int(re.search(r"\|\s*CLB LUTs\s*\|\s*(\d+)", open(rp).read()).group(1))
            kr = [r for r in csv.DictReader(open(bp)) if r["n"] == str(N) and r["paced"] == "0"]
            if kr:
                meas.append((100 * lut / LUT_TOTAL, float(kr[0]["kernel_p50_us"]) / 1e3, what))
    if meas:
        ax.plot([m[0] for m in meas], [m[1] for m in meas], "s", color=AQUA, markersize=8, markeredgecolor=SURF,
                markeredgewidth=1.5, zorder=4, label="C = 4 measured on the KV260, kernel time p50 [board]")
        for x, y, what in meas:
            ax.annotate("%s: %.2f ms" % (what, y), (x, y), xytext=(8, 2), textcoords="offset points", fontsize=8, color=TEXT)
    ax.axvline(70, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(70.8, max(ys) * 0.92, "70% budget", fontsize=8, color=TEXT2)
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xlabel("LUTs (% of the XCK26)", fontsize=9, color=TEXT2)
    ax.set_ylabel("frame time at 57,344 neurons (ms)", fontsize=9, color=TEXT2)
    ax.set_title("Kernel design space: frame time against logic (all points hold 57,344 neurons)", loc="left", fontsize=11,
                 color=TEXT, pad=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=TEXT2)
    ax.set_yticks([0.5, 1, 2, 4, 8])
    ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.text(0.01, 0.01, "Frame time [analytic] from II = 1 at 250 MHz: N x ceil(16/C) + pipeline depth cycles. "
             "Frame budget at 30 Hz: 33.3 ms. Every point uses 42 URAM for the state.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RES, "plots", "phase5_hls_sweep.png"), facecolor=SURF)
    print("wrote results/plots/phase5_hls_sweep.png; post-impl C=4: %d LUT, %d DSP" % (lut_impl, dsp_impl))


if __name__ == "__main__":
    main()
