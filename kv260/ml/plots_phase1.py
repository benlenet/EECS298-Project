"""Phase 1 sanity figures and the causal-kernel check."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets import DEFAULT_PROC, FS, causal_kernel, make_target

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "plots")


def main():
    os.makedirs(OUT, exist_ok=True)
    k = causal_kernel()
    lag = np.arange(len(k)) - 99
    print("causal kernel: sum %.6f  peak lag %d frames (%.0f ms)  mean lag %.2f frames  mass at lag<0 %.4f" % (
        k.sum(), lag[np.argmax(k)], lag[np.argmax(k)] / FS * 1e3, (k * lag).sum(), k[lag < 0].sum()))
    man = json.load(open(os.path.join(DEFAULT_PROC, "manifest.json")))
    z = np.load(os.path.join(DEFAULT_PROC, "traces.npz"))
    picks = [("DS09", 0), ("DS13", 0), ("DS16", 0), ("DS04", 3), ("DS20", 1)]
    fig, axs = plt.subplots(len(picks), 1, figsize=(11, 2.1 * len(picks)))
    for ax, (ds, j) in zip(axs, picks):
        r = [r for r in man["recordings"] if r["ds"] == ds][j]
        x, s = z["x%d" % r["i"]], z["s%d" % r["i"]]
        a = slice(0, min(len(x), int(40 * FS)))
        t = np.arange(len(x))[a] / FS
        ax.plot(t, x[a], lw=0.7, color="#4C72B0")
        sp = np.flatnonzero(s[a])
        ax.vlines(t[sp], x[a].max() * 1.05, x[a].max() * 1.2, color="#222", lw=0.6)
        ax2 = ax.twinx()
        ax2.plot(t, make_target(s, "gauss")[a] * FS, lw=0.8, color="#C44E52", alpha=0.8, label="Gaussian 50 ms")
        ax2.plot(t, make_target(s, "causal")[a] * FS, lw=0.8, color="#55A868", alpha=0.8, label="causal kernel")
        ax.set_title("%s %s  nu=%.2f  native %.0f Hz" % (ds, r["file"][:34], r["nu"], r["fs_native"]), fontsize=8, loc="left")
        ax.set_ylabel("dF/F", fontsize=8)
        ax2.set_ylabel("Hz", fontsize=8)
    axs[0].legend(*ax2.get_legend_handles_labels(), fontsize=7, loc="upper right")
    axs[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "phase1_examples.png"), dpi=130)
    nus, splits = [], []
    for r in man["recordings"]:
        if r["part"] == "exc":
            nus.append(r["nu"])
            splits.append(r["split"])
    nus, splits = np.array(nus), np.array(splits)
    fig, ax = plt.subplots(figsize=(6, 3))
    for s, c in (("train", "#4C72B0"), ("val", "#DD8452"), ("test", "#55A868")):
        ax.hist(nus[splits == s], bins=np.linspace(0, 3, 40), alpha=0.6, label=s, color=c)
    ax.set_xlabel("native noise level nu (%/sqrt(Hz))")
    ax.set_ylabel("recordings")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "phase1_native_nu.png"), dpi=130)
    print("saved figures to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
