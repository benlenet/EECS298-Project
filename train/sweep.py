"""Sweep cell x hidden size x training noise bin x seed, then tabulate (research guide, Steps 2.5 and 3).

    python -m train.sweep --hidden 8 16 32 64 --seeds 0 1 2 --noise-bins all low medium high
    python -m train.sweep --cells gru mgu ligru mingru miru --hidden 8 16 32 --noise-bins all --match-state

--match-state compares cells at equal state bits per neuron: --hidden gives the state words,
so a 2-layer minGRU trains at H / 2. Extra flags (--epochs, --clip, ...) pass through to train.train.

Writes runs/sweep_results.csv: one row per (cell, H, trained-on bin, evaluated-on bin)
with mean +/- std of the per-run test correlation across seeds.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from data.pipeline import NOISE_BINS
from train.model import CELLS, n_state_layers
from train.train import parser as train_parser
from train.train import run


def sweep_hidden(cell, state_words, match_state):
    """H to train so the cell keeps `state_words` words of state per neuron (if match_state)."""
    if not match_state:
        return state_words
    layers = n_state_layers(cell)
    if state_words < layers or state_words % layers:
        raise SystemExit(f"--match-state: {cell} keeps {layers} state vectors; {state_words} words do not split evenly")
    return state_words // layers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--cells", nargs="+", choices=CELLS, default=["gru"])
    p.add_argument("--hidden", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--match-state", action="store_true", help="--hidden is state words per neuron, not H")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--noise-bins", nargs="+", default=["all", *NOISE_BINS])
    a, rest = p.parse_known_args()

    results = {}   # (cell, H, trained_on, eval_on) -> [mean corr per seed]
    for cell in a.cells:
        for hs in a.hidden:
            h = sweep_hidden(cell, hs, a.match_state)
            for nb in a.noise_bins:
                for seed in a.seeds:
                    args = train_parser().parse_args(
                        rest + ["--cell", cell, "--hidden", str(h), "--noise-bin", nb, "--seed", str(seed)])
                    test = run(args)["test"]
                    for ev in ("all", *NOISE_BINS):
                        results.setdefault((cell, h, nb, ev), []).append(test[ev]["mean"])

    out = Path(train_parser().parse_args(rest).out) / "sweep_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "hidden", "state_words", "trained_on", "eval_on", "corr_mean", "corr_std", "n_seeds"])
        for (cell, h, nb, ev), v in sorted(results.items()):
            w.writerow([cell, h, h * n_state_layers(cell), nb, ev, f"{np.nanmean(v):.4f}", f"{np.nanstd(v):.4f}", len(v)])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
