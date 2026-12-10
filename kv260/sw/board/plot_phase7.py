"""Phase 7 figures from the board and baseline CSVs.

1. results/plots/phase7_latency_vs_n.png: p99 frame latency against the number of neurons N, for the FPGA kernel on
   the KV260 [board] (burst interface, and the first single-beat interface), the A53 baselines [board] and the laptop
   [desktop], with the 33.3 ms frame budget. Same model, same traces; every run's outputs were checked.
2. results/plots/phase7_latency_hist.png: per-frame end-to-end latency histograms of the FPGA kernel, paced at 30 Hz,
   at N = 1,000 and N = 57,344 (small multiples), from results/board_frames_<label>.csv.

usage: python sw/board/plot_phase7.py [--label 250mhz_burst] [--first 250mhz_busy]
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # reference categorical slots 1-6
BUDGET = 1000 / 30


def rows(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fpga_series(label):
    """N -> p99 end-to-end ms, back-to-back runs (paced runs exist only at two N)."""
    out = {}
    for r in rows("board_bench_%s.csv" % label):
        if r["paced"] == "0":
            out[int(r["n"])] = float(r["e2e_p99_us"]) / 1e3
    return sorted(out.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="250mhz_burst")
    ap.add_argument("--first", default="250mhz_busy")
    a = ap.parse_args()
    series = [("FPGA kernel, burst interface [board]", fpga_series(a.label), S[0], "-"),
              ("FPGA kernel, first single-beat interface [board]", fpga_series(a.first), S[1], (0, (4, 2))),
              ("A53 C++ float32, 4 cores [board]",
               [(int(r["n"]), float(r["p99_ms"])) for r in rows("baselines_a53_cpp.csv") if r["threads"] == "4"], S[2], "-"),
              ("A53 C++ float32, 1 core [board]",
               [(int(r["n"]), float(r["p99_ms"])) for r in rows("baselines_a53_cpp.csv") if r["threads"] == "1"], S[3], "-"),
              ("A53 numpy float32 [board]",
               [(int(r["n"]), float(r["p99_ms"])) for r in rows("baselines_a53_numpy.csv") if r["mode"] == "numpy-stream"], S[4], "-"),
              ("laptop PyTorch, 12 threads, streaming [desktop]",
               [(int(r["n"]), float(r["p99_ms"])) for r in rows("baselines_desktop.csv")
                if r["label"] == "laptop-default-threads" and r["mode"] == "torch-stream"], S[5], "-")]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    for name, pts, c, ls in series:
        if not pts:
            continue
        xs, ys = zip(*sorted(pts))
        ax.plot(xs, ys, color=c, linewidth=2, linestyle=ls, zorder=2)
        ax.plot(xs, ys, "o", color=c, markersize=6, markeredgecolor=SURF, markeredgewidth=1.5, zorder=3, label=name)
    fp, f1 = series[0][1], series[1][1]
    at = ("At %s neurons, p99: %.2f ms (burst interface)%s. " % (format(fp[-1][0], ","), fp[-1][1],
                                                               ", %.2f ms (first interface)" % f1[-1][1] if f1 else "")) if fp else ""
    ax.axhline(BUDGET, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(110, BUDGET * 1.12, "30 Hz frame budget, 33.3 ms", fontsize=8, color=TEXT2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(80, 1.3e5)
    ax.set_xlabel("neurons per frame, N", fontsize=9, color=TEXT2)
    ax.set_ylabel("p99 frame latency (ms)", fontsize=9, color=TEXT2)
    ax.set_title("Frame latency against neuron count: FPGA kernel and CPU baselines", loc="left", fontsize=11, color=TEXT, pad=10)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=TEXT2)
    fig.text(0.01, 0.035, at + "The kernel holds at most 57,344 neurons (state memory).", fontsize=6.8, color=TEXT2)
    fig.text(0.01, 0.01, "FPGA: write x, run, read y, back to back, 250 MHz. CPU: same GRU H=16, float32, streaming one step at a time.",
             fontsize=6.8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out1 = os.path.join(RES, "plots", "phase7_latency_vs_n.png")
    fig.savefig(out1, facecolor=SURF)

    fr = rows("board_frames_%s.csv" % a.label)
    panels = [n for n in (1000, 57344) if any(int(r["n"]) == n and r["paced"] == "1" for r in fr)]
    if panels:
        fig, axs = plt.subplots(1, len(panels), figsize=(8.4, 3.4), dpi=150)
        fig.patch.set_facecolor(SURF)
        axs = axs if len(panels) > 1 else [axs]
        for ax, n in zip(axs, panels):
            style(ax)
            ax.grid(axis="x", visible=False)
            v = sorted(float(r["e2e_us"]) / 1e3 for r in fr if int(r["n"]) == n and r["paced"] == "1")
            p50, p99 = v[len(v) // 2], v[min(len(v) - 1, int(0.99 * (len(v) - 1) + 0.5))]
            ax.hist(v, bins=40, color=S[0], edgecolor=SURF, linewidth=0.6)
            for x, lab in ((p50, "p50 %.3f ms" % p50), (p99, "p99 %.3f ms" % p99)):
                ax.axvline(x, color=TEXT2, linewidth=1, linestyle=(0, (3, 2)))
                ax.text(x, ax.get_ylim()[1] * (0.92 if lab.startswith("p50") else 0.78), " " + lab, fontsize=7.5, color=TEXT,
                        bbox=dict(facecolor=SURF, edgecolor="none", pad=1.0))
            ax.set_title("N = %s, %d frames at 30 Hz (max %.3f ms)" % (format(n, ","), len(v), v[-1]), loc="left", fontsize=9.5,
                         color=TEXT)
            ax.set_xlabel("end-to-end frame latency (ms)", fontsize=9, color=TEXT2)
        axs[0].set_ylabel("frames", fontsize=9, color=TEXT2)
        fig.text(0.01, 0.01, "FPGA kernel on the KV260 [board], burst interface, 250 MHz; host on core 3 at real-time priority. "
                 "Budget per frame 33.3 ms.", fontsize=7, color=TEXT2)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(os.path.join(RES, "plots", "phase7_latency_hist.png"), facecolor=SURF)
    print("wrote", out1, "and the histogram" if panels else "(no per-frame data for the histogram)")


if __name__ == "__main__":
    main()
