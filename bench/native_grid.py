"""Nested model selection on the native-rate protocol.

Yue's five noise-stratified source-neuron folds (bench.native_cv, fold seed 73) are reused unchanged.
Fold 5 is the held-out test fold and is never used to choose anything. Every configuration is scored
by 4-fold CV over folds 1-4 (train on three, score the fourth); the chosen configuration is then
retrained on folds 1-4 and scored once on fold 5 (`--final`).

Scoring follows bench.native_latency: at each reporting budget B (0, 100, 200 ms) the prediction
available at t + B is compared with the target rate at t; Pearson per recording, averaged over a
neuron's recordings, reported as the median across neurons per noise bin.

    python -m bench.native_grid --workers 8 --threads 2                     # the selection grid
    python -m bench.native_grid --summary                                   # table of finished runs
    python -m bench.native_grid --final --configs <name> --seeds 0,1,2      # test fold, once
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np

from bench.native_cv import group_trials, make_folds
from data.native import NOISE_GROUPS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/processed/cascade_native_real_grouped.npz"
DEFAULT_OUT = ROOT / "runs/native-grid"
FOLDS, FOLD_SEED, TEST_FOLD = 5, 73, 5
BUDGETS_MS = (0, 100, 200)
HEADLINE_MS = 100
# Loss recipes: (train.native --loss, --sample)
RECIPES = {"mse": ("mse", "length"), "wnmse": ("normalized-mse", "length"), "neuron": ("neuron-mse", "neuron")}


@dataclass(frozen=True)
class Config:
    cell: str
    hidden: int
    recipe: str
    steps: int
    delay_ms: int
    taps: int = 5
    channels: int = 8
    seed: int = 0

    @property
    def name(self):
        conv = f"_k{self.taps}c{self.channels}" if self.cell == "cnn-gru" else ""
        return f"{self.cell}{conv}_H{self.hidden}_{self.recipe}_s{self.steps}_d{self.delay_ms}"

    @staticmethod
    def parse(name, seed=0):
        cell_part, hidden, recipe, steps, delay = name.rsplit("_", 4)
        taps, channels = 5, 8
        if cell_part.startswith("cnn-gru_k"):
            cell, conv = "cnn-gru", cell_part.split("_k")[1]
            taps, channels = (int(v) for v in conv.split("c"))
        else:
            cell = cell_part
        return Config(cell, int(hidden[1:]), recipe, int(steps[1:]), int(delay[1:]), taps, channels, seed)


_DATA = {}


def _load(data_path):
    if "groups" not in _DATA:
        from train.native import load_data
        splits, metadata = load_data(data_path)
        groups = group_trials(splits)
        _DATA.update(groups=groups, metadata=metadata, folds=make_folds(groups, FOLDS, FOLD_SEED))
    return _DATA["groups"], _DATA["metadata"], _DATA["folds"]


def fold_split(folds, held_out):
    """held_out in 1..4: CV within the selection folds; TEST_FOLD: train on all of 1..4."""
    test = folds[held_out - 1]["test"]
    selection = [f for f in folds if f["fold"] != TEST_FOLD]
    train = sorted(n for f in selection if f["fold"] != held_out for n in f["test"])
    return train, test


def score(model, trials, warmup, device):
    from train.native import predict_recordings
    return score_pairs(predict_recordings(model, trials, warmup, device), warmup)


def score_pairs(pairs, warmup):
    """pairs: (trial, predicted rate at every sample). Per-neuron Pearson at each budget."""
    from bench.native_latency import timing_indices
    from train.native import pearson
    per_neuron = defaultdict(lambda: {"model": [], "raw": []})
    bins = {}
    for trial, predicted in pairs:
        targets, indices = timing_indices(trial.time, warmup)
        if len(targets) < 2:
            continue
        rate = trial.rate[targets]
        # A constant prediction (e.g. a dead ReLU output) has undefined Pearson: score it 0 rather than
        # dropping the neuron, so a model cannot gain by going silent. Recordings are kept only when the
        # target and raw dF/F themselves are defined, so every config is scored on the same recordings.
        model_r = [pearson(predicted[i], rate) for i in indices]
        model_r = [0.0 if v is None else v for v in model_r]
        raw_r = [pearson(trial.dff[i], rate) for i in indices]
        if all(v is not None for v in raw_r):
            per_neuron[trial.neuron]["model"].append(model_r)
            per_neuron[trial.neuron]["raw"].append(raw_r)
            bins[trial.neuron] = trial.noise_bin
    return {n: {"noise_bin": bins[n], "model": np.mean(v["model"], axis=0).tolist(),
                "raw": np.mean(v["raw"], axis=0).tolist()} for n, v in per_neuron.items()}


def run_job(config, held_out, data_path, out_root, threads):
    import torch
    from train.native import parse_args, resolve_device, train
    from train.native_model import NativeSpikeRNN
    folder = out_root / config.name / f"seed{config.seed}" / ("test" if held_out == TEST_FOLD else f"cv{held_out}")
    if (folder / "scores.json").is_file():
        return config.name, held_out, "reused", 0.0
    start = time.perf_counter()
    groups, metadata, folds = _load(data_path)
    train_ids, test_ids = fold_split(folds, held_out)
    splits = {"train": [t for n in train_ids for t in groups[n]], "val": [], "test": []}
    loss, sample = RECIPES[config.recipe]
    epochs = 25
    args = parse_args(["--data", str(data_path), "--out", str(folder / "run"), "--cell", config.cell,
                       "--hidden", str(config.hidden), "--loss", loss, "--sample", sample,
                       "--seed", str(config.seed), "--epochs", str(epochs),
                       "--steps-per-epoch", str(config.steps // epochs), "--device", "cpu",
                       "--threads", str(threads), "--target-delay-ms", str(config.delay_ms),
                       "--taps", str(config.taps), "--channels", str(config.channels)])
    if args.out.exists():  # an interrupted job: train again from scratch
        import shutil
        shutil.rmtree(args.out)
    train(args, (splits, {**metadata, "split_sha256": None}), fixed_epochs=True)
    device = resolve_device("cpu", threads)
    checkpoint = torch.load(args.out / "model.pt", map_location="cpu", weights_only=True)
    model = NativeSpikeRNN(config.cell, config.hidden, config.taps, config.channels)
    model.load_state_dict(checkpoint["state_dict"])
    scores = score(model, [t for n in test_ids for t in groups[n]], args.warmup, device)
    elapsed = time.perf_counter() - start
    (folder / "scores.json").write_text(json.dumps(
        {"config": config.__dict__, "held_out_fold": held_out, "train_neurons": len(train_ids),
         "test_neurons": len(test_ids), "budgets_ms": BUDGETS_MS, "seconds": elapsed,
         "dataset_sha256": metadata["sha256"], "per_neuron": scores}, indent=1) + "\n", encoding="utf-8")
    return config.name, held_out, "trained", elapsed


def summarize(out_root, part="cv"):
    """Pool per-neuron scores over a config's folds (and seeds: mean per neuron), median per bin."""
    rows = []
    for config_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        seeds = sorted(config_dir.glob("seed*"))
        per_seed = []
        for seed_dir in seeds:
            files = sorted(seed_dir.glob("cv*/scores.json")) if part == "cv" else [seed_dir / "test/scores.json"]
            if part == "cv" and len(files) != FOLDS - 1 or not all(f.is_file() for f in files):
                continue
            neurons = {}
            for f in files:
                neurons.update(json.loads(f.read_text(encoding="utf-8"))["per_neuron"])
            per_seed.append(neurons)
        if not per_seed:
            continue
        common = sorted(set.intersection(*(set(s) for s in per_seed)))
        model = {n: np.mean([s[n]["model"] for s in per_seed], axis=0) for n in common}
        raw = {n: np.array(per_seed[0][n]["raw"]) for n in common}
        bins = {n: per_seed[0][n]["noise_bin"] for n in common}
        seed_medians = [np.median([s[n]["model"][BUDGETS_MS.index(HEADLINE_MS)] for n in common]) for s in per_seed]
        row = {"config": config_dir.name, "seeds": len(per_seed), "neurons": len(common),
               "seed_std_all_100": float(np.std(seed_medians)) if len(per_seed) > 1 else ""}
        for group in ("all", *NOISE_GROUPS):
            members = [n for n in common if group == "all" or bins[n] == group]
            for b_i, budget in enumerate(BUDGETS_MS):
                row[f"{group}_{budget}"] = float(np.median([model[n][b_i] for n in members]))
                row[f"raw_{group}_{budget}"] = float(np.median([raw[n][b_i] for n in members]))
        rows.append(row)
    return rows


def model_macs(name):
    from train.native_model import NativeSpikeRNN, model_cost
    c = Config.parse(name)
    return model_cost(NativeSpikeRNN(c.cell, c.hidden, c.taps, c.channels))["estimated_macs_per_neuron_frame"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cells", default="gru,cnn-gru")
    p.add_argument("--hidden", default="16,32,64")
    p.add_argument("--recipes", default="mse,wnmse,neuron")
    p.add_argument("--steps", default="2500,10000")
    p.add_argument("--delays", default="0,100", help="training target delay(s) in ms")
    p.add_argument("--conv", default="5x8", help="cnn-gru taps x channels, comma-separated")
    p.add_argument("--configs", help="explicit config names (overrides the grid options)")
    p.add_argument("--seeds", default="0")
    p.add_argument("--final", action="store_true", help="train on folds 1-4, score the held-out fold 5")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--part", choices=("cv", "test"), default="cv")
    a = p.parse_args()
    out = a.out.resolve()

    if a.summary:
        rows = summarize(out, a.part)
        if not rows:
            raise SystemExit("no finished configurations")
        for row in rows:
            row["macs"] = model_macs(row["config"])
        rows.sort(key=lambda r: -r[f"all_{HEADLINE_MS}"])
        path = out / f"summary_{a.part}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{'config':44s} {'MACs':>5s} seeds  all@100  low   med   high | all@0  all@200")
        for r in rows:
            print(f"{r['config']:44s} {r['macs']:5d} {r['seeds']:5d}  {r['all_100']:.3f}  {r['low_100']:.3f} "
                  f"{r['medium_100']:.3f} {r['high_100']:.3f} | {r['all_0']:.3f}  {r['all_200']:.3f}")
        r = rows[0]
        print(f"{'raw dF/F':44s} {'':5s} {'':5s}  {r['raw_all_100']:.3f}  {r['raw_low_100']:.3f} "
              f"{r['raw_medium_100']:.3f} {r['raw_high_100']:.3f} | {r['raw_all_0']:.3f}  {r['raw_all_200']:.3f}")
        print(f"wrote {path}")
        return

    seeds = [int(s) for s in a.seeds.split(",")]
    if a.configs:
        bases = [Config.parse(n) for n in a.configs.split(",")]
    else:
        bases = []
        for cell, h, recipe, steps, delay in itertools.product(
                a.cells.split(","), a.hidden.split(","), a.recipes.split(","), a.steps.split(","), a.delays.split(",")):
            convs = a.conv.split(",") if cell == "cnn-gru" else ["5x8"]
            for conv in convs:
                taps, channels = (int(v) for v in conv.split("x"))
                bases.append(Config(cell, int(h), recipe, int(steps), int(delay), taps, channels))
    configs = [Config(**{**c.__dict__, "seed": s}) for c in bases for s in seeds]
    held = [TEST_FOLD] if a.final else [1, 2, 3, 4]
    jobs = [(c, k) for c in configs for k in held]
    # longest jobs first so the pool drains evenly
    jobs.sort(key=lambda j: -(j[0].steps * j[0].hidden * (2 if j[0].cell == "cnn-gru" else 1)))
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs ({len(configs)} configs x {len(held)} folds), {a.workers} workers x {a.threads} threads",
          flush=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    start, done = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_job, c, k, a.data.resolve(), out, a.threads) for c, k in jobs]
        for future in as_completed(futures):
            name, k, status, seconds = future.result()
            done += 1
            print(f"[{done}/{len(jobs)} {time.perf_counter() - start:7.0f}s] {name} fold {k}: {status} "
                  f"{seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
