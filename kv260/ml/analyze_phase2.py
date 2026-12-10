"""Phase 2 analysis (validation split only): tables and Pareto figures.

Reads results/phase2_<coarse|final>_reeval*.jsonl (ml/eval.py: five noise seeds, none of them used to
select a checkpoint; the val_score in the sweep files is not used), writes results/phase2_*.csv and
results/plots/phase2_*.png. Accuracy is [float-sim]; parameters, MACs and state are [analytic].
"score" = mean over native, nu 2, 4, 6, 8 of the median r over cell groups.

Two training budgets exist and are never put on one axis:
  full-length chunks on the GPU   (T=1024, 4000 iterations coarse, 12000 final)
  reduced budget on the CPU       (T=512, 1500 iterations; Python-loop cells and their GRU reference)
"""
import collections
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "plots")
STATE_BYTES = 2                # assumption for the analytic table: 16-bit state words
LEVELS = ("native", "nu2", "nu4", "nu6", "nu8")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#dddcd8", "#fcfcfb"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"      # first three documented palette slots
NAMES = dict(gru="GRU", gru2="GRU, 2 layers", mingru="minGRU", gruref="GRU (reference)", ligru="Light GRU",
             mgu="MGU", gruh="GRU, hard activations", cnn="CNN, non-causal")


def load(stage):
    rows = {}
    for p in sorted(glob.glob(os.path.join(RES, "phase2_%s_reeval*.jsonl" % stage))):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                r["val"] = {q: r["eval"][q] for q in LEVELS}
                r["val_score"] = r["eval"]["score"]
                rows[r["key"]] = r
    return list(rows.values())


def conf(r):
    c = r["cfg"]
    return (c["family"], c["H"], c["layers"], c["front"], c["out"], c["kind"], c["delay"], c["iters"], c["T"])


def style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                         "legend.frameon": False})


def summary(rows, path):
    by = collections.defaultdict(list)
    for r in rows:
        by[conf(r)].append(r)
    out = []
    for k, g in by.items():
        row = dict(zip(("family", "H", "layers", "front", "out", "target", "delay_frames", "iters", "chunk"), k))
        row.update(delay_ms=round(row["delay_frames"] / 30 * 1000), params=g[0]["params"], macs=g[0]["cost"]["macs"],
                   state_words=g[0]["cost"]["state_words"], state_bytes=STATE_BYTES * g[0]["cost"]["state_words"],
                   seeds=len(g))
        sc = np.array([r["val_score"] for r in g])
        row["score_mean"] = round(float(sc.mean()), 4)
        row["score_std"] = round(float(sc.std(ddof=1)), 4) if len(sc) > 1 else ""
        for q in LEVELS:
            v = np.array([r["val"][q]["median_r"] for r in g])
            row["r_" + q] = round(float(v.mean()), 4)
            row["r_%s_std" % q] = round(float(v.std(ddof=1)), 4) if len(v) > 1 else ""
            row["error_" + q] = round(float(np.mean([r["val"][q]["median_error"] for r in g])), 4)
            row["bias_" + q] = round(float(np.mean([r["val"][q]["median_bias"] for r in g])), 4)
        out.append(row)
    out.sort(key=lambda r: (r["iters"], r["delay_frames"], r["family"], r["macs"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


def pareto_fig(tab, field, label, name):
    """Coarse GPU sweep, Gaussian target, raw input, softplus: score against cost, one panel per delay."""
    style()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    cnn = [r for r in tab if r["family"] == "cnn" and r["target"] == "gauss"]
    for ax, d in zip(axs, (4, 8)):
        for fam, col, mk in (("gru", S1, "o"), ("mingru", S2, "s"), ("gru2", S3, "^")):
            g = [r for r in tab if r["family"] == fam and r["delay_frames"] == d and r["target"] == "gauss"
                 and r["front"] == "raw" and r["out"] == "softplus" and r["chunk"] == 1024]
            g.sort(key=lambda r: r[field])
            ax.plot([r[field] for r in g], [r["score_mean"] for r in g], color=col, marker=mk, ms=7, mec=SURF, mew=1.5,
                    lw=2 if fam == "gru" else 0, label=NAMES[fam])
            if fam == "gru":
                for r in g:
                    if r["H"] in (8, 16, 32):
                        ax.annotate("H=%d" % r["H"], (r[field], r["score_mean"]), xytext=(0, 9),
                                    textcoords="offset points", ha="center", fontsize=8, color=INK2,
                                    bbox=dict(fc=SURF, ec="none", pad=0.6))
        if cnn:
            ax.axhline(cnn[0]["score_mean"], color=INK2, lw=1)
            ax.text(0.02, cnn[0]["score_mean"] + 0.003, "CNN, non-causal (31 frames of look-ahead)",
                    transform=ax.get_yaxis_transform(), fontsize=8, color=INK2)
        ax.set_xscale("log")
        if field == "state_bytes":
            ax.set_xticks([16, 32, 64, 128], ["16", "32", "64", "128"])
            ax.minorticks_off()
        ax.set_xlabel(label)
        ax.set_title("output delay %d frames (%d ms)" % (d, round(d / 30 * 1000)), fontsize=9, loc="left")
    axs[0].set_ylabel("median r, mean of 5 noise levels")
    axs[0].set_ylim(0.47, 0.74)
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Validation accuracy against cost: coarse sweep, one seed [float-sim, analytic cost]", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def delay_fig(tab, name, H=32):
    """One hidden size, one line per noise level: an ordinal ramp, labelled at the line ends."""
    style()
    ramp = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
    g = sorted((r for r in tab if r["family"] == "gru" and r["H"] == H and r["target"] == "gauss" and r["chunk"] == 1024
                and r["front"] == "raw" and r["out"] == "softplus"), key=lambda r: r["delay_frames"])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for q, col in zip(LEVELS, ramp):
        y = [r["r_" + q] for r in g]
        ax.plot([r["delay_ms"] for r in g], y, color=col, marker="o", ms=7, mec=SURF, mew=1.5, lw=2,
                label="native" if q == "native" else "nu = " + q[2:])
        ax.annotate("native" if q == "native" else "nu = " + q[2:], (g[-1]["delay_ms"], y[-1]),
                    xytext=(9, {"native": 2, "nu2": -8}.get(q, -3)),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xticks([r["delay_ms"] for r in g])
    ax.set_xlim(-10, 310)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("output delay (ms)")
    ax.set_ylabel("median r across 28 cell groups")
    ax.set_title("GRU H=%d, Gaussian target: coarse sweep, one seed [float-sim]" % H, fontsize=9, loc="left")
    ax.legend(title="noise level", loc="lower right", fontsize=8, title_fontsize=8, bbox_to_anchor=(0.98, 0.02))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    co = summary(load("coarse"), os.path.join(RES, "phase2_coarse_summary.csv"))
    print("coarse: %d configurations" % len(co))
    pareto_fig(co, "macs", "MACs per neuron step [analytic]", "phase2_pareto_macs.png")
    pareto_fig(co, "state_bytes", "state bytes per neuron (16-bit words) [analytic]", "phase2_pareto_state.png")
    delay_fig(co, "phase2_delay.png")
    fi = load("final")
    if not fi:
        return
    # seed 0 of the reduced-budget cell comparison lives in the coarse CPU files
    small = [r for r in load("coarse") if r["cfg"]["iters"] == 1500]
    ft = summary(fi + [r for r in small if any(conf(r) == conf(q) for q in fi)], os.path.join(RES, "phase2_final_summary.csv"))
    for r in ft:
        print("%-7s H%-2d %-8s d%d it%-5d macs %5d state %3d B seeds %d  score %.4f +- %s  native %.4f +- %s  nu8 %.4f +- %s" % (
            r["family"], r["H"], r["out"], r["delay_frames"], r["iters"], r["macs"], r["state_bytes"], r["seeds"], r["score_mean"],
            r["score_std"], r["r_native"], r["r_native_std"], r["r_nu8"], r["r_nu8_std"]))


if __name__ == "__main__":
    main()
