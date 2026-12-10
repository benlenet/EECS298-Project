"""Phase N2 figure: accuracy against output delay.

results/plots/n2_delay.png, two panels [float-sim], median r over cell groups (3 seeds):
  left   EXC validation: separate single-delay models (SEP; d = 8 is the deployed S0) and the plain multi-head model
         (mh_eq), at native noise and at nu = 8
  right  separate models on the held-out indicator groups at native noise (results/n2_delay_by_indicator.csv)
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
D = [2, 4, 8, 16]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xscale("log", base=2)
    ax.set_xticks(D)
    ax.set_xticklabels(["%d\n%d ms" % (d, round(d * 1000 / 30)) for d in D])
    ax.set_xlabel("output delay (frames, at 30 Hz)", fontsize=9, color=TEXT2)


def main():
    cur = {(r["variant"], int(r["head"]), r["eval_set"], r["level"]): float(r["median_r"]) for r in csv.DictReader(open(os.path.join(RES, "n2_curves.csv")))}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    for ax in (a1, a2):
        style(ax)
    for i, (lv, lab) in enumerate((("native", "native noise"), ("nu8", "nu = 8"))):
        sep = [cur[("sep%d" % d, d, "val", lv)] for d in D]
        mh = [cur[("mh_eq", d, "val", lv)] for d in D]
        a1.plot(D, sep, "-o", color=S[0] if i == 0 else S[1], linewidth=2, markersize=6, markeredgecolor=SURF, label="separate models, %s" % lab)
        a1.plot(D, mh, "--s", color=S[0] if i == 0 else S[1], linewidth=1.5, markersize=5, markeredgecolor=SURF, label="one multi-head model, %s" % lab)
    a1.set_ylabel("median r (EXC validation)", fontsize=9, color=TEXT2)
    a1.set_title("Delay curve: sharing one state costs 0.01-0.02", loc="left", fontsize=10, color=TEXT)
    a1.legend(fontsize=7.5, frameon=False, labelcolor=TEXT2, loc="lower right")
    rows = list(csv.DictReader(open(os.path.join(RES, "n2_delay_by_indicator.csv"))))
    for i, r in enumerate(rows):
        a2.plot(D, [float(r["r_native_d%d" % d]) for d in D], "-o", color=S[i % len(S)], linewidth=2, markersize=5, markeredgecolor=SURF,
                label="%s (shortest within 0.01: d=%s)" % (r["group"], r["shortest_within_0.01_native"]))
    a2.set_ylabel("median r, native noise", fontsize=9, color=TEXT2)
    a2.set_title("Look-ahead needed depends on the indicator", loc="left", fontsize=10, color=TEXT)
    a2.legend(fontsize=6.8, frameon=False, labelcolor=TEXT2, loc="center left", bbox_to_anchor=(0.0, 0.47))
    fig.text(0.01, 0.01, "[float-sim], 3 seeds. Separate models trained on EXC data with the deployed recipe; d = 8 is the deployed model. "
             "Right: held-out indicator groups, models never trained on them.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = os.path.join(RES, "plots", "n2_delay.png")
    fig.savefig(out, facecolor=SURF)
    print("wrote", out)


if __name__ == "__main__":
    main()
