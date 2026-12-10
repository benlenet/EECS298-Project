"""Phase N1 figure: cross-application matrix (results/n1_cross.csv) as a heatmap.

results/plots/n1_cross.png: paired difference in median r to the generalist at native noise [float-sim], per bank
(rows) and evaluation group (columns). Cells inside a bank's own group use only held-out data (outlined); other cells
are datasets the bank never saw. Diverging blue (gain) / red (loss) around a gray midpoint (reference palette).
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
TEXT, TEXT2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
CMAP = LinearSegmentedColormap.from_list("div", ["#a32d2d", "#e34948", "#f0efec", "#3987e5", "#1c5cab"])
COLS = [("GCaMP8f DS30", "GCaMP8f"), ("GCaMP8m DS31", "GCaMP8m"), ("GCaMP8s DS32", "GCaMP8s"), ("GCaMP7f DS29", "GCaMP7f"),
        ("XCaMP-Gf DS28", "XCaMP-Gf"), ("Interneurons GCaMP8 DS33", "IN GCaMP8"), ("Interneurons GCaMP6f DS24-27", "IN GCaMP6f"),
        ("Interneurons OGB-1 DS22-23", "IN OGB-1"), ("Spinal exc DS40", "spinal exc"), ("Spinal inh DS41", "spinal inh"), ("EXC val", "EXC (val)")]
ROWS = [("gcamp8", "a", "GCaMP8 bank (a, kept)"), ("gcamp8", "c", "GCaMP8 bank (c, mixed)"),
        ("interneurons", "b", "interneuron bank (b, kept)"), ("interneurons", "c", "interneuron bank (c, mixed)"),
        ("spinal", "b", "spinal bank (b, kept)"), ("spinal", "c", "spinal bank (c, mixed)"), ("gcamp7f", "a", "GCaMP7f bank (a; 4 test groups)")]
OWN = {"gcamp8": {"GCaMP8f DS30", "GCaMP8m DS31", "GCaMP8s DS32"}, "gcamp7f": {"GCaMP7f DS29"},
       "interneurons": {"Interneurons GCaMP8 DS33", "Interneurons GCaMP6f DS24-27", "Interneurons OGB-1 DS22-23"},
       "spinal": {"Spinal exc DS40", "Spinal inh DS41"}}


def main():
    m = {(r["bank"], r["variant"], r["eval_set"]): float(r["diff_native"]) for r in csv.DictReader(open(os.path.join(RES, "n1_cross.csv")))
         if r["bank"] != "generalist"}
    data = [[m.get((b, v, c), float("nan")) for c, _ in COLS] for b, v, _ in ROWS]
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    im = ax.imshow(data, cmap=CMAP, vmin=-0.3, vmax=0.3, aspect="auto")
    for i, (b, v, _) in enumerate(ROWS):
        for j, (c, _) in enumerate(COLS):
            val = data[i][j]
            ax.text(j, i, "%+.2f" % val, ha="center", va="center", fontsize=8, color=SURF if abs(val) > 0.17 else TEXT)
            if c in OWN[b]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.4))
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels([c for _, c in COLS], fontsize=8.5, color=TEXT2, rotation=30, ha="right")
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([r for _, _, r in ROWS], fontsize=8.5, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    cb.outline.set_visible(False)
    cb.set_label("median r gain over the generalist", fontsize=8, color=TEXT2)
    ax.set_title("Indicator and cell-type banks: gain on their own groups, cost on others (native noise)", loc="left", fontsize=11,
                 color=TEXT, pad=10)
    fig.text(0.01, 0.035, "Paired per cell group against the generalist of the same seed, 3 seeds [float-sim]. Outlined: the bank's own group, "
             "held-out datasets only", fontsize=7, color=TEXT2)
    fig.text(0.01, 0.01, "(leave-one-dataset-out; GCaMP7f: 4 held-out cell groups). Other cells: datasets the bank never saw.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(RES, "plots", "n1_cross.png")
    fig.savefig(out, facecolor=SURF)
    print("wrote", out)


if __name__ == "__main__":
    main()
