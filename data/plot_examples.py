"""Step 2 exit check: dF/F and target rate for one test neuron per noise bin.

    python -m data.plot_examples --data data/processed/cascade_30hz.npz --out data/processed/examples.png
"""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.pipeline import NOISE_BINS, load_processed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/cascade_30hz.npz")
    p.add_argument("--out", default="data/processed/examples.png")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    recs, meta = load_processed(a.data)
    rng = np.random.default_rng(a.seed)
    fig, axes = plt.subplots(len(NOISE_BINS), 1, figsize=(10, 7), sharex=True)
    for ax, nb in zip(axes, NOISE_BINS):
        pool = [r for r in recs if r["split"] == "test" and r["noise_bin"] == nb]
        if not pool:
            ax.set_title(f"{nb} noise: no test recordings")
            continue
        r = pool[rng.integers(len(pool))]
        n = min(len(r["dff"]), int(a.seconds * meta["fs"]))
        t = np.arange(n) / meta["fs"]
        ax.plot(t, r["dff"][:n], color="tab:green", lw=0.8, label="dF/F")
        ax2 = ax.twinx()
        ax2.plot(t, r["rate"][:n], color="black", lw=0.8, label="target rate (Hz)")
        ax.set_ylabel("dF/F")
        ax2.set_ylabel("rate (Hz)")
        ax.set_title(f"{nb} noise: {r['neuron_id']} (noise level {r['noise_level']:.2f})")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
