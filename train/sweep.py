"""Sweep cell x hidden size x training noise bin x seed, then tabulate (research guide, Steps 2.5 and 3).

    python -m train.sweep --hidden 8 16 32 64 --seeds 0 1 2
    python -m train.sweep --cells gru mgu ligru mingru miru --hidden 8 16 32 --noise-bins all --match-state

--match-state compares cells at equal state bits per neuron: --hidden gives the state words,
so a 2-layer minGRU trains at H / 2. Extra flags (--epochs, --clip, ...) pass through to train.train.

Every model trains on all noise bins (Step 9's noise-specialized models were dropped Nov 23;
--noise-bins low medium high still trains them). Each is scored on every bin.

Writes runs/sweep_results.csv: one row per (cell, H, trained-on bin, split, evaluated-on bin)
with mean +/- std across seeds of each run's median correlation over neurons. H and the
Step 2.5 cell are chosen from the split=val rows; the test rows are only reported.

The table is rebuilt from every finished run in the output folder (runs/*/metrics.json at the
sweep's --target-delay), not only this call's, so sweeps of different cells add up instead of
overwriting each other. The cell column is the run's label, so variants are separate rows:
rgru, miru-learn, ligru-relu (unclipped), and training options such as gru+nmse+byneuron or
gru+aug0-9. Rebuild without training:

    python -m train.sweep --tabulate
    python -m train.sweep --tabulate --target-delay 31     # -> runs/sweep_results_D31.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data.pipeline import NOISE_BINS
from train.model import CELLS, n_state_layers
from train.train import DEFAULT_DELAY, parser as train_parser, variant_label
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
    p.add_argument("--noise-bins", nargs="+", choices=["all", *NOISE_BINS], default=["all"])
    p.add_argument("--tabulate", action="store_true", help="only rebuild sweep_results.csv from finished runs")
    a, rest = p.parse_known_args()

    if not a.tabulate:
        for cell in a.cells:
            for hs in a.hidden:
                h = sweep_hidden(cell, hs, a.match_state)
                for nb in a.noise_bins:
                    for seed in a.seeds:
                        run(train_parser().parse_args(
                            rest + ["--cell", cell, "--hidden", str(h), "--noise-bin", nb, "--seed", str(seed)]))
    d = train_parser().parse_args(rest)
    tabulate(Path(d.out), d.target_delay)


def tabulate(out_dir, target_delay):
    """Write out_dir/sweep_results.csv (sweep_results_D<d>.csv at a non-default delay) from every
    out_dir/*/metrics.json trained at target_delay."""
    results = {}   # (label, H, trained_on, split, eval_on) -> [median corr per seed]
    layers = {}
    for f in sorted(out_dir.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        cfg = m.get("config", {})
        if "hidden" not in cfg or cfg.get("target_delay") != target_delay:
            continue   # baselines (OASIS, CASCADE) and runs at another delay
        key = (variant_label(cfg), cfg["hidden"], cfg["noise_bin"])
        layers[key[0]] = n_state_layers(cfg["cell"])
        for split in ("val", "test"):
            for ev in ("all", *NOISE_BINS):
                results.setdefault(key + (split, ev), []).append(m[split][ev]["median"])

    out = out_dir / ("sweep_results.csv" if target_delay == DEFAULT_DELAY else f"sweep_results_D{target_delay}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "hidden", "state_words", "trained_on", "split", "eval_on", "median_corr_mean", "median_corr_std", "n_seeds"])
        for (cell, h, nb, split, ev), v in sorted(results.items()):
            w.writerow([cell, h, h * layers[cell], nb, split, ev, f"{np.nanmean(v):.4f}", f"{np.nanstd(v):.4f}", len(v)])
    print(f"wrote {out} ({len({k[:3] for k in results})} cell/H/bin groups)")


if __name__ == "__main__":
    main()
