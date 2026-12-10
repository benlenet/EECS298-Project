"""Phase C2 figure (the abstention plot promised in ml/c2_ladder.py's docstring).

results/plots/c2_abstention.png, two panels [float-sim, held-out, leave-one-dataset-out]:
  left   cell type: precision of "inhibitory" at prevalence pi = 0.2 against coverage (recall of inhibitory windows) as
         the threshold rises, HistGradientBoosting, all noise levels pooled, per window length; gate target 0.861 at
         >= 30% coverage (results/c2_abstention.csv)
  right  indicator family: share of deliberately mislabelled sessions flagged at a 1% false-alarm rate against the
         number of neurons pooled per session, 60 s windows (results/c2_session_level.csv; the lower of the two swap
         directions; the threshold is set on the held-out sessions, so this is an upper bound)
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


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ab = [r for r in csv.DictReader(open(os.path.join(RES, "c2_abstention.csv")))
          if r["task"] == "celltype" and r["clf"] == "hgb" and r["level"] == "all" and r["precision_pi02"] != ""]
    ses = list(csv.DictReader(open(os.path.join(RES, "c2_session_level.csv"))))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    for ax in (a1, a2):
        style(ax)
    for i, L in enumerate(("10", "30", "60")):
        pts = sorted(((float(r["coverage"]), float(r["precision_pi02"])) for r in ab if r["win_s"] == L), reverse=True)
        x, y = [p[0] for p in pts], [p[1] for p in pts]
        a1.plot(x, y, "-", color=S[i], linewidth=2, label="%s s window" % L)
    a1.axhline(0.861, color=TEXT2, linestyle="--", linewidth=1)
    a1.axvline(0.30, color=TEXT2, linestyle=":", linewidth=1)
    a1.text(0.98, 0.875, "needed: 0.861 (interneuron bank break-even + 0.05)", ha="right", fontsize=7.5, color=TEXT2,
            transform=a1.get_yaxis_transform())
    a1.text(0.305, 0.02, "30% coverage", fontsize=7.5, color=TEXT2)
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1)
    a1.set_xlabel("coverage (share of inhibitory windows above the threshold)", fontsize=9, color=TEXT2)
    a1.set_ylabel("precision of 'inhibitory' at prevalence 0.2", fontsize=9, color=TEXT2)
    a1.set_title("Cell type: no threshold comes close to the gate", loc="left", fontsize=10, color=TEXT)
    a1.legend(fontsize=7.5, frameon=False, labelcolor=TEXT2, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    for i, (lv, lab) in enumerate((("native", "native noise"), ("nu4", "nu = 4"), ("nu8", "nu = 8"))):
        rs = sorted((r for r in ses if r["task"] == "family" and r["level"] == lv), key=lambda r: int(r["neurons_per_session"]))
        n = [int(r["neurons_per_session"]) for r in rs]
        f = [min(float(r["flagged_pos_mislabeled_as_neg"]), float(r["flagged_neg_mislabeled_as_pos"])) for r in rs]
        a2.plot(n, f, "-o", color=S[i], linewidth=2, markersize=6, markeredgecolor=SURF, label=lab)
    a2.axhline(0.90, color=TEXT2, linestyle="--", linewidth=1)
    a2.text(50, 0.915, "gate: 90% flagged", ha="right", fontsize=7.5, color=TEXT2)
    a2.set_xscale("log")
    a2.set_xticks([1, 5, 20, 50])
    a2.set_xticklabels(["1", "5", "20", "50"])
    a2.set_ylim(0, 1.02)
    a2.set_xlabel("neurons pooled per session", fontsize=9, color=TEXT2)
    a2.set_ylabel("mislabelled sessions flagged (1% false alarms)", fontsize=9, color=TEXT2)
    a2.set_title("Indicator family: pooling a session helps at native noise only", loc="left", fontsize=10, color=TEXT)
    a2.legend(fontsize=7.5, frameon=False, labelcolor=TEXT2, loc="center right")
    fig.text(0.01, 0.01, "[float-sim, held-out]. Leave-one-dataset-out, gradient-boosted trees on 29 trace features. Right: lower of the "
             "two swap directions; threshold set on the held-out sessions (upper bound).", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = os.path.join(RES, "plots", "c2_abstention.png")
    fig.savefig(out, facecolor=SURF)
    print("wrote", out)


if __name__ == "__main__":
    main()
