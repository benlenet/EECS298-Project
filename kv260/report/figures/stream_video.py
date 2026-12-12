"""Side-by-side video: the SA-GRU kernel on the KV260 against the tuned RTX 5080 Laptop GPU, streaming case.

    python report/figures/stream_video.py [--out <work>/video/sagru_vs_rtx5080_streaming.mp4] [--stills]

What it shows (and what it does not):
  * The streaming case of the GPU run (GPU_REPORT.md, M2): every 33.3 ms frame of 57,344 neurons arrives in 64
    chunks; each platform processes chunks as they arrive; the clock runs from the last chunk to the moment all
    57,344 outputs are in host memory. This is the case where the FPGA is faster. For whole frames delivered at
    once the GPU is faster; the closing card says so.
  * The per-frame times are a SIMULATION driven by measured statistics, not a live run (the board is under
    repair): each platform's times are drawn by stratified sampling from a distribution that matches its
    measured median, 99th percentile and maximum (3 runs x 3,000 paced frames each, 2026-11-30):
      FPGA [board]   results/gpu/g1_c8v.csv  rows c8v_v_m2_r0..2, k = 64:  p50 12.1, p99 13.3 / 13.4 / 13.8 us
      GPU  [desktop] results/gpu/g5_m2.csv   fused-zc, n = 57,344, k = 64: p50 44.6 to 44.8, p99 334 to 360 us
    The GPU's middle quantile is set so the simulated mean equals the measured mean (61.8 us); the FPGA's shape
    between its median and p99 is assumed (its spread is 1.3 us).
  * The traces are real: three EXC validation recordings (not the test split), the deployed generalist (bank 0,
    16-unit GRU, 267 ms output delay, float), and the ground-truth spike rate. Both platforms compute this model.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))

FPS = 30
W, H = 1920, 1080
# dark presentation palette of build_figures.py (validated: s1 / s2 / s3 on the dark surface, all pairs pass)
C = dict(plane="#161920", ink="#f5f4f0", ink2="#b9bbc1", muted="#8d9097", grid="#2c2f38", axis="#474a4e",
         box="#20242d", fpga="#7f89f0", gpu="#d95926", true="#199e70")
MEAS = dict(fpga=dict(p50=12.1, p99=13.4, max=23.4, worst=163.5, mean=None),
            gpu=dict(p50=44.74, p99=351.0, max=575.7, worst=624.9, mean=61.84))


# ------------------------------------------------------------------------------------------------------------------
# simulated per-frame times
def inv_cdf(points):
    us, vs = np.array([p[0] for p in points]), np.log(np.array([p[1] for p in points]))
    return lambda u: np.exp(np.interp(u, us, vs))


def model(m, kind):
    top = 1.0 - 1.0 / 3000                    # 3,000 frames per run: the maximum sits at this quantile
    if kind == "fpga":
        pts = [(0.0, 0.95 * m["p50"]), (0.5, m["p50"]), (0.9, m["p50"] + 0.5 * (m["p99"] - m["p50"])), (0.99, m["p99"]),
               (top, m["max"]), (1.0, m["max"])]
        return inv_cdf(pts)
    u = np.linspace(0, 1, 200001)
    lo, hi = m["p50"], m["p99"]
    for _ in range(60):                        # bisection on the 90th percentile to match the measured mean
        v90 = 0.5 * (lo + hi)
        f = inv_cdf([(0.0, 0.8 * m["p50"]), (0.5, m["p50"]), (0.9, v90), (0.99, m["p99"]), (top, m["max"]), (1.0, m["max"])])
        if f(u).mean() > m["mean"]:
            hi = v90
        else:
            lo = v90
    return f


def frame_times(n, seed=20261211):
    rng = np.random.default_rng(seed)
    u = (np.arange(n) + 0.5) / n
    out = {}
    for k in ("fpga", "gpu"):
        v = model(MEAS[k], k)(u)
        out[k] = v[rng.permutation(n)]
    return out


# ------------------------------------------------------------------------------------------------------------------
# real traces: three active EXC validation recordings through the deployed model
def traces(n_frames, d=8):
    import torch
    import r_lib as R
    from datasets import load
    store = load(("val",), device="cpu")
    core = R.load_core(os.path.join(R.CKROOT, "phase3", "S0_s0.pt")).eval()
    need = n_frames + 200 + d
    cand = []
    for k, rec in enumerate(store.recs):
        if rec.n < need:
            continue
        a = int(store.starts[k])
        y = store.targets[R.KIND][a:a + rec.n].numpy()
        best = max(range(0, rec.n - need, 30), key=lambda s: y[s:s + need].sum())
        cand.append((y[best:best + need].sum(), k, best, rec.ds))
    cand.sort(reverse=True)
    picked, seen = [], set()
    for score, k, s, ds in cand:              # most active window per recording, three different datasets
        if ds in seen:
            continue
        picked.append((k, s, ds))
        seen.add(ds)
        if len(picked) == 3:
            break
    out = []
    for k, s, ds in picked:
        a = int(store.starts[k])
        x = store.x[a + s:a + s + need].numpy()
        y = store.targets[R.KIND][a + s:a + s + need].numpy()
        with torch.no_grad():
            p = core(torch.from_numpy(x)[None].float())[0].numpy()
        p_al = np.zeros_like(p)
        p_al[:-d] = p[d:]                      # output at t estimates t - d: shift it back onto the moment it describes
        sl = slice(200, 200 + n_frames)        # 200 frames of warm-up before the window
        out.append(dict(x=x[sl], y=y[sl], p=p_al[sl], ds=ds))
    return out


# ------------------------------------------------------------------------------------------------------------------
# drawing
def setup_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": C["ink"], "axes.edgecolor": C["axis"],
                         "axes.labelcolor": C["ink2"], "xtick.color": C["muted"], "ytick.color": C["muted"],
                         "axes.facecolor": C["plane"], "figure.facecolor": C["plane"]})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    return fig, plt


def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def card(fig, lines, foot=None):
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    y = 0.70
    for text, size, col, weight in lines:
        ax.text(0.5, y, text, ha="center", va="center", fontsize=size, color=col, weight=weight, transform=ax.transAxes)
        y -= 0.055 + size / 1400
    if foot:
        ax.text(0.5, 0.07, foot, ha="center", va="center", fontsize=13, color=C["muted"], transform=ax.transAxes)
    return ax


def race_scene(fig, writer, title, sub, t_f, t_g, xmax, seconds, hold, stills, tag):
    fig.clf()
    ax0 = fig.add_axes([0, 0.80, 1, 0.20])
    ax0.axis("off")
    ax0.text(0.5, 0.62, title, ha="center", fontsize=30, weight="bold", color=C["ink"], transform=ax0.transAxes)
    ax0.text(0.5, 0.22, sub, ha="center", fontsize=16, color=C["ink2"], transform=ax0.transAxes)
    ax = fig.add_axes([0.16, 0.22, 0.76, 0.50])
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["FPGA\nKria KV260", "GPU\nRTX 5080 Laptop"], fontsize=18, color=C["ink"])
    ax.set_xlabel("microseconds after the last chunk of the frame arrives", fontsize=15)
    ax.tick_params(axis="x", labelsize=13)
    ax.grid(axis="x", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    bf = ax.barh(1, 0, height=0.42, color=C["fpga"])[0]
    bg = ax.barh(0, 0, height=0.42, color=C["gpu"])[0]
    clock = ax.axvline(0, color=C["ink2"], lw=1.2, ls=":")
    tf = ax.text(0, 1, "", va="center", fontsize=20, weight="bold", color=C["ink"])
    tg = ax.text(0, 0, "", va="center", fontsize=20, weight="bold", color=C["ink"])
    note = fig.text(0.5, 0.08, "", ha="center", fontsize=22, weight="bold", color=C["ink"])
    fig.text(0.5, 0.035, "Times from measurements (3 runs x 3,000 frames per platform, 2026-11-30); one frame shown, slowed down.",
             ha="center", fontsize=13, color=C["muted"])
    n = int(seconds * FPS)
    for i in range(n + int(hold * FPS)):
        t = min(xmax, xmax * i / n)
        for bar, txt, tt, y in ((bf, tf, t_f, 1), (bg, tg, t_g, 0)):
            w = min(t, tt)
            bar.set_width(w)
            done = t >= tt
            txt.set_position((w + xmax * 0.012, y))
            txt.set_text(("done  %.1f \u00b5s" % tt) if done else "%.1f \u00b5s" % w)
        clock.set_xdata([t, t])
        if t >= t_g:
            note.set_text("FPGA finished %.1f\u00d7 sooner" % (t_g / t_f))
        writer.append_data(grab(fig))
        if stills is not None and i == n + 5:
            stills.append((tag, grab(fig)))


def main_scene(fig, writer, tr, lat, stills):
    from matplotlib.patches import Rectangle
    n = len(lat["fpga"])
    fig.clf()
    hdr = fig.add_axes([0, 0.885, 1, 0.115])
    hdr.axis("off")
    hdr.text(0.5, 0.66, "Spike inference for 57,344 neurons, streaming at 30 Hz", ha="center", fontsize=28, weight="bold", transform=hdr.transAxes)
    hdr.text(0.5, 0.18, "Each frame arrives in 64 chunks.  Timer: from the last chunk until all 57,344 outputs are ready.  Played at real speed: one video frame per imaging frame.",
             ha="center", fontsize=15, color=C["ink2"], transform=hdr.transAxes)
    # traces
    axt = fig.add_axes([0.07, 0.56, 0.88, 0.27])
    win = 6 * FPS
    tt = np.arange(n) / FPS
    lines = []
    for j, r in enumerate(tr):
        off = (2 - j) * 1.15
        lo_, hi_ = np.percentile(r["x"], 1), np.percentile(r["x"], 99.5)
        xs = np.clip((r["x"] - lo_) / max(hi_ - lo_, 1e-3), -0.1, 1.1) * 0.9
        ys = r["y"] / max(r["y"].max(), 1e-3) * 0.9
        ps = r["p"] / max(r["y"].max(), 1e-3) * 0.9
        lx, = axt.plot([], [], color=C["muted"], lw=1.0)
        ly, = axt.plot([], [], color=C["true"], lw=1.6)
        lp, = axt.plot([], [], color=C["ink"], lw=2.0)
        lines.append((lx, ly, lp, xs + off, ys + off, ps + off))
        axt.text(-0.005, off + 0.45, "neuron %d\n%s" % (j + 1, r["ds"]), transform=axt.get_yaxis_transform(), ha="right", va="center",
                 fontsize=12, color=C["ink2"])
    axt.set_ylim(-0.15, 3.35)
    axt.set_yticks([])
    axt.tick_params(axis="x", labelsize=11)
    axt.set_xlabel("seconds", fontsize=12)
    for s in ("top", "right", "left"):
        axt.spines[s].set_visible(False)
    axt.legend([lines[0][0], lines[0][1], lines[0][2]], ["\u0394F/F (input)", "true spike rate (electrophysiology)", "network output (16-unit GRU, same model on both)"],
               loc="upper left", bbox_to_anchor=(0.0, 1.10), ncol=3, frameon=False, fontsize=12, labelcolor=C["ink2"])
    # platform panels
    panels = {}
    for k, x0, name, sub in (("fpga", 0.07, "FPGA \u2022 Kria KV260", "SA-GRU kernel v3, 250 MHz, whole module about 3.8 W"),
                             ("gpu", 0.53, "GPU \u2022 RTX 5080 Laptop", "tuned fused CUDA kernel, same model")):
        col = C[k]
        fig.text(x0, 0.475, name, fontsize=24, weight="bold", color=col)
        fig.text(x0, 0.445, sub, fontsize=13, color=C["ink2"])
        big = fig.text(x0 + 0.42, 0.455, "", fontsize=34, weight="bold", color=C["ink"], ha="right")
        axb = fig.add_axes([x0, 0.395, 0.42, 0.03])
        axb.set_xlim(0, 400)
        axb.set_ylim(0, 1)
        axb.axis("off")
        axb.add_patch(Rectangle((0, 0), 400, 1, color=C["box"]))
        bar = axb.barh(0.5, 0, height=1.0, color=col)[0]
        axl = fig.add_axes([x0, 0.175, 0.42, 0.195])
        axl.set_xlim(-149, 0)
        axl.set_ylim(0, 400)
        axl.set_yticks([0, 100, 200, 300, 400])
        axl.tick_params(labelsize=11)
        axl.set_ylabel("\u00b5s per frame", fontsize=12)
        axl.set_xticks([])
        axl.text(0.01, 0.97, "last 150 frames (5 s), newest at the right", transform=axl.transAxes, va="top", fontsize=11, color=C["muted"])
        axl.grid(axis="y", color=C["grid"], lw=0.8)
        for s in ("top", "right"):
            axl.spines[s].set_visible(False)
        ln, = axl.plot([], [], color=col, lw=1.6)
        clip, = axl.plot([], [], ls="none", marker="^", color=col, ms=7)
        stats = fig.text(x0, 0.155, "", fontsize=15, color=C["ink"], family="DejaVu Sans Mono", va="top")
        panels[k] = dict(big=big, bar=bar, ln=ln, clip=clip, stats=stats)
    ratio = fig.text(0.5, 0.035, "", ha="center", fontsize=19, weight="bold", color=C["ink"])
    fig.text(0.5, 0.008, "SIMULATION from measured statistics (FPGA measured on the board, GPU on the laptop, 2026-11-30; 3 runs x 3,000 frames each). Not a live run.",
             ha="center", fontsize=11.5, color=C["muted"])
    for i in range(n):
        lo = max(0, i - win + 1)
        for lx, ly, lp, xs, ys, ps in lines:
            lx.set_data(tt[lo:i + 1], xs[lo:i + 1])
            ly.set_data(tt[lo:i + 1], ys[lo:i + 1])
            lp.set_data(tt[lo:i + 1], ps[lo:i + 1])
        axt.set_xlim(max(0, tt[i] - win / FPS), max(win / FPS, tt[i]))
        for k, p in panels.items():
            v = lat[k][:i + 1]
            p["big"].set_text("%.1f \u00b5s" % v[-1])
            p["bar"].set_width(min(400, v[-1]))
            seg = v[-150:]
            xs_ = np.arange(-len(seg) + 1, 1)
            p["ln"].set_data(xs_, np.minimum(seg, 400))
            over = seg > 400
            p["clip"].set_data(xs_[over], np.full(over.sum(), 392))
            p["stats"].set_text("median %6.1f \u00b5s   p99 %6.1f \u00b5s\nworst  %6.1f \u00b5s   frames > 100 \u00b5s: %d of %d"
                                % (np.median(v), np.percentile(v, 99), v.max(), int((v > 100).sum()), len(v)))
        mf, mg = np.median(lat["fpga"][:i + 1]), np.median(lat["gpu"][:i + 1])
        qf, qg = np.percentile(lat["fpga"][:i + 1], 99), np.percentile(lat["gpu"][:i + 1], 99)
        ratio.set_text("FPGA answers %.1f\u00d7 sooner at the median, %.0f\u00d7 sooner at the 99th percentile" % (mg / mf, qg / qf))
        writer.append_data(grab(fig))
        if stills is not None and i in (n // 2, n - 1):
            stills.append(("main_%d" % i, grab(fig)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\Users\areeb\sagru-work\video\sagru_vs_rtx5080_streaming.mp4")
    ap.add_argument("--seconds", type=float, default=30.0, help="length of the real-speed part")
    ap.add_argument("--stills", action="store_true", help="also write PNG stills next to the video")
    a = ap.parse_args()
    import imageio
    n = int(a.seconds * FPS)
    lat = frame_times(n)
    tr = traces(n)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig, plt = setup_fig()
    stills = [] if a.stills else None
    w = imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8, pixelformat="yuv420p")
    card(fig, [("SA-GRU on an FPGA vs a laptop GPU", 40, C["ink"], "bold"),
               ("Real-time spike inference for 57,344 neurons, one imaging frame every 33.3 ms", 22, C["ink2"], "normal"),
               ("Streaming: the microscope delivers each frame in 64 chunks, and both platforms", 18, C["ink2"], "normal"),
               ("process every chunk as it arrives. What counts is how soon after the last chunk", 18, C["ink2"], "normal"),
               ("the spike rates of all 57,344 neurons are ready.", 18, C["ink2"], "normal")],
         foot="FPGA: AMD Kria KV260, SA-GRU kernel v3.   GPU: NVIDIA RTX 5080 Laptop, tuned single fused CUDA kernel.   Same 16-unit GRU on both.")
    for _ in range(int(4.5 * FPS)):
        w.append_data(grab(fig))
    if stills is not None:
        stills.append(("intro", grab(fig)))
    race_scene(fig, w, "One typical frame, slowed down 50,000\u00d7", "median frame of each platform",
               MEAS["fpga"]["p50"], MEAS["gpu"]["p50"], 60, 3.0, 1.5, stills, "race_typical")
    main_scene(fig, w, tr, lat, stills)
    race_scene(fig, w, "One frame in the worst 1%, slowed down 10,000\u00d7", "99th-percentile frame of each platform",
               MEAS["fpga"]["p99"], MEAS["gpu"]["p99"], 400, 4.0, 1.5, stills, "race_p99")
    card(fig, [("Measured, 57,344 neurons, 64 chunks per frame, 3 x 3,000 paced frames each", 22, C["ink"], "bold"),
               ("FPGA (KV260):   median 12.1 \u00b5s    99th percentile 13.4 \u00b5s    worst 164 \u00b5s", 21, C["fpga"], "bold"),
               ("GPU (RTX 5080 Laptop):   median 44.7 \u00b5s    99th percentile 351 \u00b5s    worst 625 \u00b5s", 21, C["gpu"], "bold"),
               ("FPGA: 3.7\u00d7 sooner at the median, 26\u00d7 sooner at the 99th percentile, and steady from frame to frame", 19, C["ink"], "normal"),
               ("The other side: for whole frames delivered at once, the GPU is faster (72 \u00b5s against 488 \u00b5s back to back).", 16, C["ink2"], "normal"),
               ("The FPGA's advantage is latency and predictability in streaming, at a few watts.", 16, C["ink2"], "normal")],
         foot="Per-frame times in the real-speed part are simulated from these statistics (the board is under repair). Sources: GPU_REPORT.md, results/gpu/g1_c8v.csv, g5_m2.csv.")
    for _ in range(int(7 * FPS)):
        w.append_data(grab(fig))
    if stills is not None:
        stills.append(("outro", grab(fig)))
    w.close()
    if stills:
        import imageio.v3 as iio
        for tag, img in stills:
            iio.imwrite(a.out.replace(".mp4", "_%s.png" % tag), img)
    print("wrote", a.out, "frames:", n, "| simulated medians fpga %.2f gpu %.2f, p99 fpga %.2f gpu %.2f, mean gpu %.2f"
          % (np.median(lat["fpga"]), np.median(lat["gpu"]), np.percentile(lat["fpga"], 99), np.percentile(lat["gpu"], 99), lat["gpu"].mean()))


if __name__ == "__main__":
    main()
