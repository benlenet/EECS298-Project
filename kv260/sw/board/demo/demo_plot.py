"""Laptop side of the live demo: plots what sagru_demo.cpp sends from the KV260, one UDP packet per 30 Hz frame.

Top: four held-out EXC cells on the deployed generalist bank: dF/F (grey), ground-truth spike rate (black) and the
FPGA's rate (blue), shifted back by the 8-frame (267 ms) output delay so it lines up with what it estimates.
Bottom: two GCaMP8 cells, each shown on the generalist (blue) and on the GCaMP8 bank (orange) at the same time.
Side panel: frame, end-to-end latency p50 / p99 over the last 300 frames, kernel time, and the live check
(outputs compared with the bit-exact integer model / mismatches).

Keys: b = move the two GCaMP8 generalist slots to the GCaMP8 bank and back (one SET_BANKMAP between frames on the
board), q = stop the board program and quit. In --cpu mode, t cycles the CPU thread count (all, 8, 4, 2, 1).

usage: python demo_plot.py <demo dir> --board <board ip> [--port 5005]      live, from the board
       python demo_plot.py <demo dir> --cpu [--threads T] [--neurons N]      live, computed on this computer's CPU by
                                                                            sagru_demo_cpu (started and stopped here)
       python demo_plot.py <demo dir> --sim                                  no board: replays the expected outputs
                                                                            (labelled SIMULATION on screen)
       add --save demo.mp4 to record (needs ffmpeg), --seconds S to stop after S seconds
"""
import argparse
import collections
import os
import platform
import socket
import struct
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

FMT = "<IIIIfffffQQII8B8H"                  # board packet (sagru_demo.cpp), outputs on the kernel's 16-bit grid
SIZE = struct.calcsize(FMT)
MAGIC = 0x53414744
FMT_CPU = "<IIIIfffffQQII8B8fIIIf"          # CPU packet (sagru_demo_cpu.cpp), float outputs and CPU counters
SIZE_CPU = struct.calcsize(FMT_CPU)
MAGIC_CPU = 0x53414743
WIN = 300                                   # frames on screen (10 s)


class SimSource:
    """Stands in for the board: same packets, outputs from the expected integer-model outputs, no timing."""

    def __init__(self, v, one_per_call=False):
        self.v, self.frame, self.t0, self.bank45, self.one = v, 0, time.time(), 0, one_per_call
        self.scale = float(v["y_scale"])

    def packets(self):
        T = self.v["y_expect"].shape[1]
        due = self.frame + 1 if self.one else int((time.time() - self.t0) * 30)   # recording: one frame per drawn frame
        out = []
        while self.frame < due:
            t = self.frame % T
            ys = [self.scale * int(self.v["y_expect"][i, t]) if (i not in (4, 5) or not self.bank45)
                  else self.scale * int(self.v["y_other"][i, t]) for i in range(8)]
            banks = [0, 0, 0, 0, self.bank45, self.bank45, 1, 1]
            out.append(dict(frame=self.frame, t=t, e2e=float("nan"), run=float("nan"), checked=0, mism=0, n=int(self.v["n_slots"]),
                            bank=banks, y=ys))
            self.frame += 1
        return out

    def send(self, c):
        if c == "b":
            self.bank45 ^= 1


class BoardSource:
    """Packets from the board (sagru_demo.cpp) or from the CPU program (sagru_demo_cpu.cpp); told apart by magic."""

    def __init__(self, board, port, scale):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("0.0.0.0", port))
        self.s.setblocking(False)
        self.board, self.port, self.scale = board, port, scale

    def packets(self):
        out = []
        while True:
            try:
                d = self.s.recv(256)
            except BlockingIOError:
                return out
            if len(d) == SIZE_CPU:
                f = struct.unpack(FMT_CPU, d)
                if f[0] == MAGIC_CPU:
                    out.append(dict(frame=f[1], t=f[2], e2e=f[7], run=f[5], checked=f[9], mism=f[10], n=f[11],
                                    bank=list(f[13:21]), y=list(f[21:29]), threads=f[29], late=f[30], dropped=f[31],
                                    max_err=f[32]))
                continue
            if len(d) != SIZE:
                continue
            f = struct.unpack(FMT, d)
            if f[0] != MAGIC:
                continue
            out.append(dict(frame=f[1], t=f[2], e2e=f[7], run=f[5], checked=f[9], mism=f[10], n=f[11], bank=list(f[13:21]),
                            y=[self.scale * y for y in f[21:29]]))

    def send(self, c):
        self.s.sendto(c.encode(), (self.board, self.port + 1))


def count(n):
    """Short count for the side panel, so it stays inside its column on long runs: 278.2 M, 1.53 B."""
    return format(n, ",") if n < 10 ** 6 else "%.1f M" % (n / 1e6) if n < 10 ** 9 else "%.2f B" % (n / 1e9)


def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return " ".join(str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).split())
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "this CPU"


def start_cpu(a):
    exe = a.cpu_exe or os.path.join(a.dir, "sagru_demo_cpu.exe" if sys.platform == "win32" else "sagru_demo_cpu")
    if not os.path.exists(exe):
        raise SystemExit("%s not found: build sagru_demo_cpu.cpp into the demo folder first (see README.md)" % exe)
    cmd = [os.path.abspath(exe), ".", "127.0.0.1", str(a.port), str(a.threads), str(a.neurons)]
    return subprocess.Popen(cmd, cwd=a.dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--board")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="run sagru_demo_cpu on this computer and plot it")
    ap.add_argument("--cpu-exe", help="path of the sagru_demo_cpu executable (default: in the demo folder)")
    ap.add_argument("--threads", type=int, default=0, help="--cpu: start with T threads (0 = all)")
    ap.add_argument("--neurons", type=int, default=0, help="--cpu: N neuron slots (0 = as exported, 57,344)")
    ap.add_argument("--save")
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    if a.cpu:
        a.board = "127.0.0.1"
    if not a.sim and not a.board:
        raise SystemExit("give --board <ip>, --cpu or --sim")
    v = dict(np.load(os.path.join(a.dir, "demo_view.npz")))
    labels = [str(s) for s in v["labels"]]
    scale, D = float(v["y_scale"]), int(v["delay"])
    src = SimSource(v, one_per_call=bool(a.save)) if a.sim else BoardSource(a.board, a.port, scale)
    proc = start_cpu(a) if a.cpu else None
    cpu = cpu_name() if a.cpu else ""
    dev = "CPU" if a.cpu else "FPGA"

    hist = collections.deque(maxlen=WIN)                       # (t, y[8], bank[8])
    lat = collections.deque(maxlen=WIN)
    state = dict(frame=0, checked=0, mism=0, n=int(v["n_slots"]), run=float("nan"), last=time.time(), threads=0, late=0,
                 dropped=0, max_err=0.0)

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
    axes[0].legend([lines[0][0], lines[0][1], lines[0][2]], ["ΔF/F (scaled)", "ground truth rate", dev + ", generalist bank"],
                   fontsize=7, loc="upper right")
    axes[4].legend([lines[4][2], lines[4][3]], [dev + ", generalist", dev + ", GCaMP8 bank*"], fontsize=7, loc="upper right")
    fig.text(0.02, 0.012, "*the GCaMP8 bank was trained on all GCaMP8 datasets, these cells included; its held-out accuracy "
             "(leave one dataset out) is median r 0.912.\nThe generalist never saw any of the six cells. " + dev + " traces are shifted "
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
            if "threads" in p:
                state.update(threads=p["threads"], late=p["late"], dropped=p["dropped"], max_err=p["max_err"])
        if not hist:
            return []
        ts = np.array([h[0] for h in hist])
        ys = np.array([h[1] for h in hist], float)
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
        mode = ("SIMULATION (no board): expected integer-model outputs" if a.sim else
                "LIVE on this computer's CPU (%s), float32" % cpu if a.cpu else "LIVE from the KV260")
        head.set_text("SA-GRU spike inference, %s" % mode)
        p50 = np.percentile(lat, 50) if lat else float("nan")
        p99 = np.percentile(lat, 99) if lat else float("nan")
        stale = time.time() - state["last"] > 1.0
        if a.cpu:
            busy = 100 * p50 / 33333.3 if p50 == p50 else float("nan")
            info.set_text("\n".join([
                "frame        %d" % state["frame"],
                "neurons      %s per frame" % format(state["n"], ","),
                "frame rate   30 Hz (33.3 ms)",
                "threads      %d" % state["threads"],
                "",
                "end to end   p50 %s ms" % ("%.3f" % (p50 / 1000) if p50 == p50 else "  n/a"),
                "  (last 300) p99 %s ms" % ("%.3f" % (p99 / 1000) if p99 == p99 else "  n/a"),
                "compute      %s ms" % ("%.3f" % (state["run"] / 1000) if state["run"] == state["run"] else "  n/a"),
                "frame used   %s" % ("%.1f %%" % busy if busy == busy else "n/a"),
                "late frames  %d" % state["late"],
                "dropped      %d" % state["dropped"],
                "",
                "checked      %s outputs" % count(state["checked"]),
                "  vs float64 reference",
                "mismatches   %d" % state["mism"],
                "max |error|  %.1e" % state["max_err"],
                "",
                "GCaMP8 cells on: %s" % ("GCaMP8 bank" if hist[-1][2][4] else "generalist"),
                "",
                "keys: b  switch bank",
                "      t  threads",
                "      q  quit",
                "NO PACKETS FOR %.0f s" % (time.time() - state["last"]) if stale else "",
            ]))
            return []
        info.set_text("\n".join([
            "frame        %d" % state["frame"],
            "neurons      %s per frame" % format(state["n"], ","),
            "frame rate   30 Hz (33.3 ms)",
            "",
            "end to end   p50 %s ms" % ("%.3f" % (p50 / 1000) if p50 == p50 else "  n/a"),
            "  (last 300) p99 %s ms" % ("%.3f" % (p99 / 1000) if p99 == p99 else "  n/a"),
            "kernel       %s ms" % ("%.3f" % (state["run"] / 1000) if state["run"] == state["run"] else "  n/a"),
            "",
            "checked      %s outputs" % count(state["checked"]),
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
        elif e.key == "t" and a.cpu:
            src.send("t")
        elif e.key == "q":
            src.send("q")
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    frames = int(a.seconds * 30) if a.seconds else None
    anim = FuncAnimation(fig, update, interval=33, blit=False, frames=frames, cache_frame_data=False, repeat=False)
    try:
        if a.save:
            anim.save(a.save, fps=30, dpi=110)
        else:
            plt.show()
    finally:
        if proc is not None:                                       # stop the CPU program with the window
            src.send("q")
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
