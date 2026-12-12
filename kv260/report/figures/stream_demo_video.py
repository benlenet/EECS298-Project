"""Side-by-side demo video in the style of the live demo window (kv260/sw/board/demo/demo_plot.py in the team
repository): the same six showcase cells, the same live bank switch, and two stats panels, the KV260 FPGA and the
RTX 5080 Laptop GPU, in the streaming case where the FPGA is faster.

    python report/figures/stream_demo_video.py --demo <work>/demo [--out <work>/video/sagru_fpga_vs_rtx5080_demo.mp4]

Inputs: demo_view.npz written by the demo's export_demo.py (showcase dF/F, ground-truth rate, and the bit-exact
integer-model outputs of both banks, i.e. what the FPGA outputs).
Timing: a SIMULATION from measured statistics, as in stream_video.py (the board is under repair): per-frame "last
chunk to all 57,344 outputs" times drawn by stratified sampling from distributions that match each platform's
measured median, 99th percentile and maximum (3 runs x 3,000 paced frames each, 2026-11-30; GPU_REPORT.md, M2).
The screen says so.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stream_video import FPS, MEAS, frame_times  # noqa: E402

WIN = 300                                    # frames on screen (10 s), as in the demo window
COL = dict(dff="#b8bec6", truth="black", gen="#2a78d6", g8="#eb6834", fpga="#1baf7a", gpu="#4a5360", note="#555555")
SWITCH = (450, 750, 1050)                    # frames where the GCaMP8 slots move bank (the demo's key b)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13})
    return plt


def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def live(fig, writer, v, lat, n, stills):
    scale, D = float(v["y_scale"]), int(v["delay"])
    labels = [str(s) for s in v["labels"]]
    gs = fig.add_gridspec(5, 4, width_ratios=[1, 1, 0.64, 0.64], height_ratios=[1, 1, 1, 1, 1.25], hspace=0.62, wspace=0.16,
                          left=0.04, right=0.995, top=0.885, bottom=0.085)
    axes = [fig.add_subplot(gs[r, c]) for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    axes += [fig.add_subplot(gs[2:4, 0]), fig.add_subplot(gs[2:4, 1])]
    sides = [fig.add_subplot(gs[0:4, 2]), fig.add_subplot(gs[0:4, 3])]
    for s in sides:
        s.axis("off")
    axl = fig.add_subplot(gs[4, :])
    rate_max = max(1e-6, float(np.percentile(v["rate"], 99.5)), float(v["y_expect"].max() * scale))
    lines = []
    for i, ax in enumerate(axes):
        ax.set_ylim(-0.05 * rate_max, 1.15 * rate_max)
        ax.set_xlim(0, WIN / FPS)
        ax.set_xticks([])
        dff = ax.plot([], [], color=COL["dff"], lw=1.0)[0]
        truth = ax.plot([], [], color=COL["truth"], lw=1.4)[0]
        gen = ax.plot([], [], color=COL["gen"], lw=1.8)[0]
        g8 = ax.plot([], [], color=COL["g8"], lw=1.8)[0] if i >= 4 else None
        title = labels[i].split(",")[0].split(" ", 1)[-1]
        ax.set_title(title + (" (GCaMP8)" if i >= 4 else ""), fontsize=12, loc="left")
        lines.append((dff, truth, gen, g8))
    axes[0].legend([lines[0][0], lines[0][1], lines[0][2]], ["\u0394F/F (scaled)", "ground truth rate", "network output, generalist bank"],
                   fontsize=10, loc="upper right")
    axes[4].legend([lines[4][2], lines[4][3]], ["network output, generalist", "network output, GCaMP8 bank*"], fontsize=10, loc="upper right")
    fig.suptitle("SA-GRU spike inference, 57,344 neurons per 30 Hz frame:  Kria KV260 FPGA  vs  RTX 5080 Laptop GPU  (streaming, 64 chunks per frame)",
                 fontsize=17, x=0.04, ha="left", y=0.975)
    fig.text(0.04, 0.925, "Same model and the same outputs on both. Timer: from the last chunk of a frame until all 57,344 outputs are ready.  "
             "Timing is SIMULATED from measured statistics (the board is under repair).", fontsize=12, color=COL["note"])
    fig.text(0.04, 0.012, "*the GCaMP8 bank was trained on all GCaMP8 datasets, these cells included; its held-out accuracy (leave one dataset out) "
             "is median r 0.912. The generalist never saw any of the six cells. Outputs are shifted back by the 267 ms output delay.\n"
             "Per-frame times drawn from the measured distributions: FPGA on the board, GPU on the laptop, 3 x 3,000 paced frames each "
             "(2026-11-30). Outputs: the bit-exact integer model (what the FPGA computes); the GPU's float32 outputs match within 0.001.",
             fontsize=10, color=COL["note"])
    hdr = [sides[0].text(0.0, 1.0, "FPGA \u2022 Kria KV260", va="top", fontsize=16, weight="bold", color=COL["fpga"]),
           sides[1].text(0.0, 1.0, "GPU \u2022 RTX 5080 Laptop", va="top", fontsize=16, weight="bold", color=COL["gpu"])]
    sub = [sides[0].text(0.0, 0.955, "SA-GRU kernel v3, 250 MHz", va="top", fontsize=12, color=COL["note"]),
           sides[1].text(0.0, 0.955, "tuned fused CUDA kernel, float32", va="top", fontsize=12, color=COL["note"])]
    info = [s.text(0.0, 0.89, "", va="top", family="monospace", fontsize=12) for s in sides]
    common = sides[0].text(0.0, 0.02, "", va="bottom", family="monospace", fontsize=12)
    ratio = fig.text(0.80, 0.475, "", ha="center", va="top", fontsize=17, weight="bold")
    # latency strip
    axl.set_xlim(0, WIN / FPS)
    axl.set_ylim(0, 400)
    axl.set_yticks([0, 100, 200, 300, 400])
    axl.set_ylabel("\u00b5s per frame")
    axl.set_title("time from the last chunk to all 57,344 outputs, every frame (last 10 s)", fontsize=12, loc="left")
    axl.grid(axis="y", color="#e3e7ec")
    axl.set_xticks([])
    lf = axl.plot([], [], color=COL["fpga"], lw=2.0, label="FPGA (Kria KV260)")[0]
    lg = axl.plot([], [], color=COL["gpu"], lw=1.4, label="GPU (RTX 5080 Laptop)")[0]
    cg = axl.plot([], [], ls="none", marker="^", color=COL["gpu"], ms=7)[0]
    axl.legend(loc="upper left", fontsize=11, ncol=2)
    dff_scale = []
    for i in range(6):
        d = v["dff"][i]
        lo, hi = np.percentile(d, 1), np.percentile(d, 99.5)
        dff_scale.append((lo, max(hi - lo, 1e-6)))
    T = v["y_expect"].shape[1]
    bank45, flash = 0, -999
    for f in range(n):
        if f in SWITCH:
            bank45 ^= 1
            flash = f
        lo_f = max(0, f - WIN + 1)
        idx = np.arange(lo_f, f + 1)
        ts = idx % T
        x = (idx - lo_f) / FPS
        b45 = np.array([sum(f2 >= s for s in SWITCH) % 2 for f2 in idx])
        for i in range(6):
            dff, truth, gen, g8 = lines[i]
            tt = np.clip(ts - D, 0, None)
            lo, sp = dff_scale[i]
            dff.set_data(x, (v["dff"][i][ts] - lo) / sp * rate_max * 0.9)
            truth.set_data(x, v["rate"][i][tt])
            if i < 4:
                gen.set_data(x, scale * v["y_expect"][i][ts])
            else:
                gen.set_data(x, np.where(b45 == 0, scale * v["y_expect"][i][ts], np.nan))
                g8.set_data(x, np.where(b45 == 1, scale * v["y_other"][i][ts], scale * v["y_expect"][i + 2][ts]))
        rows = {}
        for k in ("fpga", "gpu"):
            w = lat[k][lo_f:f + 1]
            allv = lat[k][:f + 1]
            rows[k] = (w, allv)
            info[0 if k == "fpga" else 1].set_text("\n".join([
                "frame       %d" % f,
                "neurons     57,344 per frame",
                "frame rate  30 Hz (33.3 ms)",
                "chunks      64 per frame",
                "",
                "last chunk to all outputs",
                "  this frame    %6.1f \u00b5s" % allv[-1],
                "  p50 (10 s)    %6.1f \u00b5s" % np.percentile(w, 50),
                "  p99 (10 s)    %6.1f \u00b5s" % np.percentile(w, 99),
                "  worst so far  %6.1f \u00b5s" % allv.max(),
                "  over 100 \u00b5s   %6d frames" % int((allv > 100).sum()),
                "",
                ("measured on the board:" if k == "fpga" else "measured on the laptop:"),
                ("  0 mismatches against the" if k == "fpga" else "  max |error| 2.8e-6 against"),
                ("  bit-exact integer model" if k == "fpga" else "  the float64 reference"),
                ("  whole module 3.7 to 3.9 W" if k == "fpga" else "  GPU board 13.5 to 27.5 W"),
            ]))
        common.set_text("GCaMP8 cells on: %s%s" % ("GCaMP8 bank" if bank45 else "generalist",
                        "\n  bank switch between two frames:\n  no frame lost, hidden states kept" if f - flash < 75 else "\n\n"))
        mf, mg = np.median(lat["fpga"][:f + 1]), np.median(lat["gpu"][:f + 1])
        qf, qg = np.percentile(lat["fpga"][:f + 1], 99), np.percentile(lat["gpu"][:f + 1], 99)
        ratio.set_text("FPGA answers %.1f\u00d7 sooner at the median,\n%.0f\u00d7 sooner at the 99th percentile" % (mg / mf, qg / qf))
        wf, wg = rows["fpga"][0], rows["gpu"][0]
        lf.set_data(x, np.minimum(wf, 400))
        lg.set_data(x, np.minimum(wg, 400))
        over = wg > 400
        cg.set_data(x[over], np.full(over.sum(), 392))
        writer.append_data(grab(fig))
        if stills is not None and f in (SWITCH[0] + 30, n - 1):
            stills.append(("live_%d" % f, grab(fig)))


def race(fig, writer, title, sub, t_f, t_g, xmax, seconds, hold, stills, tag):
    fig.clf()
    fig.text(0.5, 0.90, title, ha="center", fontsize=28, weight="bold")
    fig.text(0.5, 0.845, sub, ha="center", fontsize=16, color=COL["note"])
    ax = fig.add_axes([0.17, 0.25, 0.75, 0.5])
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["FPGA\nKria KV260", "GPU\nRTX 5080 Laptop"], fontsize=17)
    ax.set_xlabel("microseconds after the last chunk of the frame arrives", fontsize=15)
    ax.grid(axis="x", color="#e3e7ec")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    bf = ax.barh(1, 0, height=0.42, color=COL["fpga"])[0]
    bg = ax.barh(0, 0, height=0.42, color=COL["gpu"])[0]
    clock = ax.axvline(0, color="#76808d", lw=1.2, ls=":")
    tf = ax.text(0, 1, "", va="center", fontsize=19, weight="bold")
    tg = ax.text(0, 0, "", va="center", fontsize=19, weight="bold")
    note = fig.text(0.5, 0.12, "", ha="center", fontsize=22, weight="bold")
    fig.text(0.5, 0.05, "One frame shown, slowed down. Times from the measurements (3 runs x 3,000 frames per platform, 2026-11-30).",
             ha="center", fontsize=13, color=COL["note"])
    n = int(seconds * FPS)
    for i in range(n + int(hold * FPS)):
        t = min(xmax, xmax * i / n)
        for bar, txt, tt, y in ((bf, tf, t_f, 1), (bg, tg, t_g, 0)):
            w = min(t, tt)
            bar.set_width(w)
            txt.set_position((w + xmax * 0.012, y))
            txt.set_text(("done  %.1f \u00b5s" % tt) if t >= tt else "%.1f \u00b5s" % w)
        clock.set_xdata([t, t])
        if t >= t_g:
            note.set_text("FPGA finished %.1f\u00d7 sooner" % (t_g / t_f))
        writer.append_data(grab(fig))
        if stills is not None and i == n + 5:
            stills.append((tag, grab(fig)))


def closing(fig, writer, seconds, stills):
    fig.clf()
    rows = [("Measured: 57,344 neurons, 64 chunks per frame, 3 x 3,000 paced frames per platform", 22, "black", "bold"),
            ("FPGA (Kria KV260):   median 12.1 \u00b5s    99th percentile 13.4 \u00b5s    worst 164 \u00b5s", 21, COL["fpga"], "bold"),
            ("GPU (RTX 5080 Laptop):   median 44.7 \u00b5s    99th percentile 351 \u00b5s    worst 625 \u00b5s", 21, COL["gpu"], "bold"),
            ("The FPGA answers 3.7\u00d7 sooner at the median and 26\u00d7 sooner at the 99th percentile, at under 4 W.", 18, "black", "normal"),
            ("For whole frames delivered at once the GPU is faster (72 \u00b5s against 488 \u00b5s back to back).", 15, COL["note"], "normal"),
            ("The FPGA's advantage is latency and predictability while the frame streams in.", 15, COL["note"], "normal")]
    y = 0.70
    for text, size, col, weight in rows:
        fig.text(0.5, y, text, ha="center", fontsize=size, color=col, weight=weight)
        y -= 0.06 + size / 1500
    fig.text(0.5, 0.07, "The live part's per-frame times are simulated from these statistics. Sources: GPU_REPORT.md; results/gpu/g1_c8v.csv, g5_m2.csv.",
             ha="center", fontsize=12, color=COL["note"])
    img = grab(fig)
    for _ in range(int(seconds * FPS)):
        writer.append_data(img)
    if stills is not None:
        stills.append(("closing", img))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=r"C:\Users\areeb\sagru-work\demo")
    ap.add_argument("--out", default=r"C:\Users\areeb\sagru-work\video\sagru_fpga_vs_rtx5080_demo.mp4")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    import imageio
    v = np.load(os.path.join(a.demo, "demo_view.npz"))
    n = int(a.seconds * FPS)
    lat = frame_times(n)
    plt = setup()
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    stills = [] if a.stills else None
    w = imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8, pixelformat="yuv420p")
    live(fig, w, v, lat, n, stills)
    race(fig, w, "One typical frame, slowed down 50,000\u00d7", "the median frame of each platform", MEAS["fpga"]["p50"], MEAS["gpu"]["p50"],
         60, 3.0, 1.5, stills, "race_typical")
    race(fig, w, "One frame in the slowest 1%, slowed down 10,000\u00d7", "the 99th-percentile frame of each platform", MEAS["fpga"]["p99"],
         MEAS["gpu"]["p99"], 400, 4.0, 1.5, stills, "race_p99")
    closing(fig, w, 6.0, stills)
    w.close()
    if stills:
        import imageio.v3 as iio
        for tag, img in stills:
            iio.imwrite(a.out.replace(".mp4", "_%s.png" % tag), img)
    print("wrote %s: %d live frames; simulated p50 fpga %.2f gpu %.2f, p99 fpga %.2f gpu %.2f"
          % (a.out, n, np.median(lat["fpga"]), np.median(lat["gpu"]), np.percentile(lat["fpga"], 99), np.percentile(lat["gpu"], 99)))


if __name__ == "__main__":
    main()
