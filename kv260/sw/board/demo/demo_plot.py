"""Laptop side of the live demo: plots what sagru_demo.cpp sends from the KV260, one UDP packet per 30 Hz frame.

Top: four held-out EXC cells on the deployed generalist bank: dF/F (grey), ground-truth spike rate (black) and the
FPGA's rate (blue), shifted back by the 8-frame (267 ms) output delay so it lines up with what it estimates.
Bottom: two GCaMP8 cells, each shown on the generalist (blue) and on the GCaMP8 bank (orange) at the same time.
Side panel: frame, end-to-end latency p50 / p99 over the last 300 frames, kernel time, and the live check
(outputs compared with the bit-exact integer model / mismatches).

Keys: b = move the two GCaMP8 generalist slots to the GCaMP8 bank and back (one SET_BANKMAP between frames on the
board), q = stop the board program and quit.

usage: python demo_plot.py <demo dir> --board <board ip> [--port 5005]      live, from the board
       python demo_plot.py <demo dir> --sim                                  no board: replays the expected outputs
                                                                            (labelled SIMULATION on screen)
       add --save demo.mp4 to record (needs ffmpeg), --seconds S to stop after S seconds
"""
import argparse
import collections
import os
import socket
import struct
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

FMT = "<IIIIfffffQQII8B8H"
SIZE = struct.calcsize(FMT)
MAGIC = 0x53414744
WIN = 300                                   # frames on screen (10 s)


class SimSource:
    """Stands in for the board: same packets, outputs from the expected integer-model outputs, no timing."""

    def __init__(self, v, one_per_call=False):
        self.v, self.frame, self.t0, self.bank45, self.one = v, 0, time.time(), 0, one_per_call

    def packets(self):
        T = self.v["y_expect"].shape[1]
        due = self.frame + 1 if self.one else int((time.time() - self.t0) * 30)   # recording: one frame per drawn frame
        out = []
        while self.frame < due:
            t = self.frame % T
            ys = [int(self.v["y_expect"][i, t]) if (i not in (4, 5) or not self.bank45) else int(self.v["y_other"][i, t])
                  for i in range(8)]
            banks = [0, 0, 0, 0, self.bank45, self.bank45, 1, 1]
            out.append(dict(frame=self.frame, t=t, e2e=float("nan"), run=float("nan"), checked=0, mism=0, n=int(self.v["n_slots"]),
                            bank=banks, y=ys))
            self.frame += 1
        return out

    def send(self, c):
        if c == "b":
            self.bank45 ^= 1


class BoardSource:
    def __init__(self, board, port):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("0.0.0.0", port))
        self.s.setblocking(False)
        self.board, self.port = board, port

    def packets(self):
        out = []
        while True:
            try:
                d = self.s.recv(256)
            except BlockingIOError:
                return out
            if len(d) != SIZE:
                continue
            f = struct.unpack(FMT, d)
            if f[0] != MAGIC:
                continue
            out.append(dict(frame=f[1], t=f[2], e2e=f[7], run=f[5], checked=f[9], mism=f[10], n=f[11], bank=list(f[13:21]),
                            y=list(f[21:29])))

    def send(self, c):
        self.s.sendto(c.encode(), (self.board, self.port + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--board")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--save")
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    if not a.sim and not a.board:
        raise SystemExit("give --board <ip> or --sim")
    v = dict(np.load(os.path.join(a.dir, "demo_view.npz")))
    labels = [str(s) for s in v["labels"]]
    scale, D = float(v["y_scale"]), int(v["delay"])
    src = SimSource(v, one_per_call=bool(a.save)) if a.sim else BoardSource(a.board, a.port)

    hist = collections.deque(maxlen=WIN)                       # (t, y[8], bank[8])
    lat = collections.deque(maxlen=WIN)
    state = dict(frame=0, checked=0, mism=0, n=int(v["n_slots"]), run=float("nan"), last=time.time())

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(4, 3, width_ratios=[1, 1, 0.5], hspace=0.6, wspace=0.22, left=0.05, right=0.98, top=0.9, bottom=0.1)
    axes = [fig.add_subplot(gs[r, c]) for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    axes += [fig.add_subplot(gs[2:4, 0]), fig.add_subplot(gs[2:4, 1])]
    side = fig.add_subplot(gs[:, 2])
    side.axis("off")
    rate_max = max(1e-6, float(np.percentile(v["rate"], 99.5)), float(v["y_expect"].max() * scale))
    lines = []
    for i, ax in enumerate(axes):
        ax.set_ylim(-0.05 * rate_max, 1.15 * rate_max)
        ax.set_xlim(0, WIN / 30)
        ax.set_xticks([])
        dff = ax.plot([], [], color="#b8bec6", lw=0.8)[0]
        truth = ax.plot([], [], color="black", lw=1.1)[0]
        gen = ax.plot([], [], color="#2a78d6", lw=1.4)[0]
        g8 = ax.plot([], [], color="#eb6834", lw=1.4)[0] if i >= 4 else None
        title = labels[i].split(",")[0].split(" ", 1)[-1]          # "DS16:cell" (the label starts with the dataset)
        ax.set_title(title + (" (GCaMP8)" if i >= 4 else ""), fontsize=8.5, loc="left")
        lines.append((dff, truth, gen, g8))
    axes[0].legend([lines[0][0], lines[0][1], lines[0][2]], ["ΔF/F (scaled)", "ground truth rate", "FPGA, generalist bank"],
                   fontsize=7, loc="upper right")
    axes[4].legend([lines[4][2], lines[4][3]], ["FPGA, generalist", "FPGA, GCaMP8 bank*"], fontsize=7, loc="upper right")
    fig.text(0.02, 0.012, "*the GCaMP8 bank was trained on all GCaMP8 datasets, these cells included; its held-out accuracy "
             "(leave one dataset out) is median r 0.912.\nThe generalist never saw any of the six cells. FPGA traces are shifted "
             "back by the 267 ms output delay. Cells: the most active test / GCaMP8 cells (one recording each), not chosen by result.", fontsize=7, color="#555")
    head = fig.suptitle("", fontsize=12, x=0.02, ha="left")
    info = side.text(0.0, 1.0, "", va="top", family="monospace", fontsize=9.5)

    dff_scale = []
    for i in range(6):
        d = v["dff"][i]
        lo, hi = np.percentile(d, 1), np.percentile(d, 99.5)
        dff_scale.append((lo, max(hi - lo, 1e-6)))

    def update(_):
        for p in src.packets():
            hist.append((p["t"], p["y"], p["bank"]))
            if p["e2e"] == p["e2e"]:
                lat.append(p["e2e"])
            state.update(frame=p["frame"], checked=p["checked"], mism=p["mism"], n=p["n"], run=p["run"], last=time.time())
        if not hist:
            return []
        ts = np.array([h[0] for h in hist])
        ys = np.array([h[1] for h in hist], float) * scale
        bk = np.array([h[2] for h in hist])
        x = np.arange(len(ts)) / 30.0
        for i in range(6):
            dff, truth, gen, g8 = lines[i]
            tt = np.clip(ts - D, 0, None)                         # the output at frame t estimates the rate at t - D
            lo, sp = dff_scale[i]
            dff.set_data(x, (v["dff"][i][ts] - lo) / sp * rate_max * 0.9)
            truth.set_data(x, v["rate"][i][tt])
            if i < 4:
                gen.set_data(x, ys[:, i])
            else:                                                  # slot i on whatever bank it is on; slot i + 2 on bank 1
                gen.set_data(x, np.where(bk[:, i] == 0, ys[:, i], np.nan))
                g8.set_data(x, np.where(bk[:, i] == 1, ys[:, i], ys[:, i + 2]))
        mode = "SIMULATION (no board): expected integer-model outputs" if a.sim else "LIVE from the KV260"
        head.set_text("SA-GRU spike inference, %s" % mode)
        p50 = np.percentile(lat, 50) if lat else float("nan")
        p99 = np.percentile(lat, 99) if lat else float("nan")
        stale = time.time() - state["last"] > 1.0
        info.set_text("\n".join([
            "frame        %d" % state["frame"],
            "neurons      %s per frame" % format(state["n"], ","),
            "frame rate   30 Hz (33.3 ms)",
            "",
            "end to end   p50 %s ms" % ("%.3f" % (p50 / 1000) if p50 == p50 else "  n/a"),
            "  (last 300) p99 %s ms" % ("%.3f" % (p99 / 1000) if p99 == p99 else "  n/a"),
            "kernel       %s ms" % ("%.3f" % (state["run"] / 1000) if state["run"] == state["run"] else "  n/a"),
            "",
            "checked      %s outputs" % format(state["checked"], ","),
            "mismatches   %d" % state["mism"],
            "",
            "GCaMP8 cells on: %s" % ("GCaMP8 bank" if hist[-1][2][4] else "generalist"),
            "",
            "keys: b  switch bank",
            "      q  quit",
            "NO PACKETS FOR %.0f s" % (time.time() - state["last"]) if stale and not a.sim else "",
        ]))
        return []

    def on_key(e):
        if e.key == "b":
            src.send("b")
        elif e.key == "q":
            src.send("q")
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    frames = int(a.seconds * 30) if a.seconds else None
    anim = FuncAnimation(fig, update, interval=33, blit=False, frames=frames, cache_frame_data=False, repeat=False)
    if a.save:
        anim.save(a.save, fps=30, dpi=110)
    else:
        plt.show()


if __name__ == "__main__":
    main()
