"""Phase 6 figures from results/phase6_reconfig.csv (N = 10,000 neurons rows).

1. results/plots/phase6_switch_cost.png: switch cost per reconfiguration level against the idle part of a 30 Hz frame
2. results/plots/phase6_lost_frames.png: share of frames lost against the switch rate, for the levels that lose frames
Measured [board] rows are used where reconfig_model.py has them, else the [analytic] ones.
Colours: reference palette slots 1-3 (blue = [analytic], orange = [board], aqua = [analytic, from board L3]).
"""
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
OUT = os.path.join(RES, "plots")
FRAME_MS = 1000 / 30
COL = {"[analytic]": "#2a78d6", "[board]": "#eb6834", "[analytic, from board L3]": "#1baf7a"}
TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SWITCH_RATES = {"step, ramp, bleaching drift": 0.85, "oscillation around a band edge": 5.36}   # Phase 3 policy, per neuron


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8, which="major")
    ax.set_axisbelow(True)


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(RES, "phase6_reconfig.csv"))) if r["N"] == "10000"]
    idle = float(rows[0]["idle_ms"])
    os.makedirs(OUT, exist_ok=True)

    # ---- figure 1: cost per level (measured [board] rows where they exist, else the [analytic] model) ----------
    def pick_row(lvl, key):
        cand = [r for r in rows if r["level"] == lvl and key in r["what"]]
        board = [r for r in cand if r["label"] == "[board]"]
        return (board or cand or [None])[0]

    pick = [("L0", "global bank", "L0  global bank: register write"),
            ("L1", "LOAD_BANK into a shadow bank", "L1  weight bank load (897 words)"),
            ("L0", "per-neuron bank map", "L0  per-neuron bank map (N = 10k)"),
            ("L0", "RESET_STATE", "L0  state reset mask (N = 10k)"),
            ("L2", "4.04 MB slot", "L2  partial bitstream, 4.04 MB slot"),
            ("L3", "full PL load of our bitstream", "L3  full load of our bitstream, fpgautil"),
            ("L3", "our app: xmutil", "L3  our app, xmutil unload + load")]
    items = []
    for lvl, key, name in pick:
        r = pick_row(lvl, key)
        if r is not None:
            items.append((name, float(r["ms"]), float(r["ms"]), r["label"]))
    board_rows = [r for r in rows if r["label"] == "[board]" and r["level"] == "run"]
    if board_rows:
        idle = float(board_rows[0]["idle_ms"])
    fig, ax = plt.subplots(figsize=(8.2, 3.9), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    for i, (name, a, b, lab) in enumerate(items):
        y = len(items) - 1 - i
        ax.plot([a], [y], "o", color=COL[lab], markersize=8, markeredgecolor=SURF, markeredgewidth=2)
        txt = ("%.2f us" % (a * 1e3)) if a < 0.01 else (("%.2f ms" % a) if a < 10 else ("%.0f ms" % a))
        ax.text(b * 1.35, y, txt, va="center", fontsize=8.5, color=TEXT)
    ax.axvline(idle, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(idle * 1.08, len(items) - 0.45, "idle time per frame\n(%.1f ms at 30 Hz)" % idle, fontsize=8, color=TEXT2, va="top")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e4)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items][::-1], fontsize=9, color=TEXT)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("time per switch (ms, log scale)", fontsize=9, color=TEXT2)
    ax.set_title("Switch cost per reconfiguration level", loc="left", fontsize=11, color=TEXT, pad=10)
    used = {it[3] for it in items}
    if len(used) > 1:                       # one evidence level only: the footnote says it, no legend box
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7, label=k) for k, c in COL.items() if k in used]
        ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=False, labelcolor=TEXT2)
    fig.text(0.01, 0.01, "KV260 at 250 MHz, medians. L2: AMD's two-slot DFX example (partial written with fpgautil; dfx-mgr path not "
             "measured). L3: our 7.80 MB bitstream.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "phase6_switch_cost.png"), facecolor=SURF)

    # ---- figure 2: lost frames against switch rate ---------------------------------------------------------
    def lost(ms):
        return max(0, math.ceil((ms - idle) / FRAME_MS))

    SER = ["#2a78d6", "#eb6834", "#1baf7a"]                                 # categorical slots 1-3, one per series
    series = [(name.split("  ")[1], ms, SER[k], "-") for k, (name, ms, _, lab) in
              enumerate(it for it in items if it[0].startswith(("L2", "L3")))]
    rates = [0.1 * 10 ** (k / 20) for k in range(41)]                       # 0.1 to 10 switches per minute
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ends = []
    for name, ms, c, ls in series:
        n = lost(ms)
        ys = [100 * s * n / (60 * 30) for s in rates]
        ax.plot(rates, ys, color=c, linewidth=2, linestyle=ls if "xmutil" not in name else (0, (5, 3)))
        ends.append([ys[-1], ys[-1], "%s\n%d frame%s lost per switch" % (name, n, "" if n == 1 else "s")])
    ends.sort(key=lambda e: -e[0])                                          # keep the end labels apart (log axis)
    for i in range(1, len(ends)):
        ends[i][1] = min(ends[i][1], ends[i - 1][1] / 3.5)
    for _, ylab, txt in ends:
        ax.text(rates[-1] * 1.06, ylab, txt, fontsize=8, color=TEXT, va="center")
    for (name, s), (ha, dx) in zip(SWITCH_RATES.items(), (("right", 0.95), ("left", 1.05))):
        ax.axvline(s, color=TEXT2, linewidth=1, linestyle=(0, (2, 3)))
        ax.text(s * dx, 0.0012, "Phase 3: %s\n%.2f switches/min" % (name, s), fontsize=7.5, color=TEXT2, va="bottom", ha=ha)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 10)
    ax.set_ylim(1e-3, 30)
    ax.set_xlabel("switches per minute", fontsize=9, color=TEXT2)
    ax.set_ylabel("frames lost (%)", fontsize=9, color=TEXT2)
    ax.set_title("Frames lost to reconfiguration (L0 and L1 lose none)", loc="left", fontsize=11, color=TEXT, pad=10)
    fig.text(0.01, 0.01, "Lost frames per switch = ceil((switch time - idle time) / 33.3 ms), N = 10,000, measured on the KV260. L3 also loses every hidden state.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 0.78, 1))
    fig.savefig(os.path.join(OUT, "phase6_lost_frames.png"), facecolor=SURF)
    print("wrote", os.path.join(OUT, "phase6_switch_cost.png"), "and phase6_lost_frames.png")


if __name__ == "__main__":
    main()
