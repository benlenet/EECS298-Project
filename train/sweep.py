"""Sweep hidden size x training noise bin x seed, then tabulate (research guide, Step 3).

    python -m train.sweep --hidden 8 16 32 64 --seeds 0 1 2 --noise-bins all low medium high

Writes runs/sweep_results.csv: one row per (H, trained-on bin, evaluated-on bin)
with mean +/- std of the per-run test correlation across seeds.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from data.pipeline import NOISE_BINS
from train.train import parser as train_parser
from train.train import run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--noise-bins", nargs="+", default=["all", *NOISE_BINS])
    a, rest = p.parse_known_args()

    results = {}   # (H, trained_on, eval_on) -> [mean corr per seed]
    for h in a.hidden:
        for nb in a.noise_bins:
            for seed in a.seeds:
                args = train_parser().parse_args(rest + ["--hidden", str(h), "--noise-bin", nb, "--seed", str(seed)])
                test = run(args)["test"]
                for ev in ("all", *NOISE_BINS):
                    results.setdefault((h, nb, ev), []).append(test[ev]["mean"])

    out = Path(train_parser().parse_args(rest).out) / "sweep_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hidden", "trained_on", "eval_on", "corr_mean", "corr_std", "n_seeds"])
        for (h, nb, ev), v in sorted(results.items()):
            w.writerow([h, nb, ev, f"{np.nanmean(v):.4f}", f"{np.nanstd(v):.4f}", len(v)])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
