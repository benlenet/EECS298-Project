"""Compare GRU and CNN-GRU training on identical native-rate neuron folds."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data.native import NOISE_GROUPS
from train.native import DEFAULT_DATA, ROOT, load_data, parse_args as training_args, resolve_device, train


DEFAULT_OUT = ROOT / "runs/native-cv"
CASES = {"gru": ("gru", "mse"), "cnn-gru": ("cnn-gru", "mse"),
         "cnn-gru-normalized-mse": ("cnn-gru", "normalized-mse")}
RATE_FIELDS = ("mse", "mae", "mean_prediction", "mean_target")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)


def group_trials(splits):
    groups = defaultdict(list)
    for trials in splits.values():
        for trial in trials:
            groups[trial.neuron].append(trial)
    return groups


def make_folds(groups, count, seed):
    rng = np.random.default_rng(seed)
    held_out = [[] for _ in range(count)]
    start = 0
    for noise in NOISE_GROUPS:
        neurons = sorted(key for key, trials in groups.items() if trials[0].noise_bin == noise)
        rng.shuffle(neurons)
        for index, neuron in enumerate(neurons, start):
            held_out[index % count].append(neuron)
        start += len(neurons)
    if not all(held_out):
        raise ValueError("each fold must contain at least one test neuron")
    return [{"fold": number, "train": sorted(set(groups).difference(test)), "test": sorted(test)}
            for number, test in enumerate(held_out, 1)]


def fold_data(groups, metadata, fold):
    training, test = fold["train"], fold["test"]
    if (len(set(training)) != len(training) or len(set(test)) != len(test)
            or set(training).intersection(test) or set(training).union(test) != groups.keys()):
        raise ValueError(f"invalid cohort in fold {fold['fold']}")
    fingerprint = hashlib.sha256(json.dumps([training, test]).encode("utf-8")).hexdigest()
    splits = {"train": [trial for neuron in training for trial in groups[neuron]],
              "val": [], "test": [trial for neuron in test for trial in groups[neuron]]}
    return splits, {**metadata, "split_sha256": fingerprint}


def summarize(folds, results):
    pearson_values, rate_errors = defaultdict(list), defaultdict(list)
    fold_rows = []
    for fold, models in zip(folds, results, strict=True):
        rows = {name: run["test"]["per_neuron"] for name, run in models.items()}
        common = [neuron for neuron in fold["test"]
                  if rows["gru"][neuron]["raw_dff_pearson"] is not None
                  and all(table[neuron]["model_pearson"] is not None for table in rows.values())]
        if not common:
            raise ValueError(f"no neurons with defined Pearson in fold {fold['fold']}")
        scores = {name: [table[neuron]["model_pearson"] for neuron in common] for name, table in rows.items()}
        scores["raw_dff"] = [rows["gru"][neuron]["raw_dff_pearson"] for neuron in common]
        for name, values in scores.items():
            pearson_values[name].extend(values)
        rate_common = [neuron for neuron in fold["test"] if all(
            table[neuron]["mse"] is not None for table in rows.values())]
        for name, table in rows.items():
            rate_errors[name].extend(tuple(table[neuron][field] for field in RATE_FIELDS) for neuron in rate_common)
        fold_rows.append({"fold": fold["fold"], "train_neurons": len(fold["train"]),
                          "test_neurons": len(fold["test"]), "jointly_scored_neurons": len(common),
                          "pearson": {name: float(np.mean(values)) for name, values in scores.items()}})
    return {"folds": fold_rows, "jointly_scored_neurons": len(pearson_values["raw_dff"]),
            "out_of_fold_pearson": {name: float(np.mean(values)) for name, values in pearson_values.items()},
            "absolute_rate_neurons": len(rate_errors["gru"]),
            "absolute_rate": {name: dict(zip(RATE_FIELDS, np.mean(values, axis=0).tolist(), strict=True))
                              for name, values in rate_errors.items()},
            "cost": {name: results[0][name]["cost"] for name in CASES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    args = parser.parse_args()
    if args.folds < 2 or min(args.epochs, args.steps_per_epoch) < 1:
        parser.error("at least two folds and positive training counts are required")

    data, out = args.data.resolve(), args.out.resolve()
    device = str(resolve_device(args.device))
    splits, metadata = load_data(data)
    groups = group_trials(splits)
    folds = make_folds(groups, args.folds, 73)
    plan = {"data": str(data), "dataset_sha256": metadata["sha256"], "device": device,
            "torch_version": str(torch.__version__), "fold_seed": 73, "training_seed": 0,
            "epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch, "folds": folds,
            "cases": {name: list(config) for name, config in CASES.items()},
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ("bench/native_cv.py", "train/native.py", "train/native_model.py")}}
    plan_path = out / "plan.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError(f"the existing run uses a different plan: {out}")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError(f"expected a new or empty output directory: {out}")
        write_json(plan_path, plan)

    results = []
    for fold in folds:
        dataset = fold_data(groups, metadata, fold)
        fold_results = {}
        for name, (cell, loss) in CASES.items():
            folder = out / f"fold-{fold['fold']}" / name
            options = training_args(["--data", str(data), "--out", str(folder), "--cell", cell,
                                     "--loss", loss, "--device", device, "--epochs", str(args.epochs),
                                     "--steps-per-epoch", str(args.steps_per_epoch)])
            if folder.exists():
                report = read_json(folder / "metrics.json")
                if (report["dataset"] != dataset[1] or report["config"]["cell"] != cell
                        or report["config"]["loss"] != loss or report["best_epoch"] != args.epochs
                        or not (folder / "model.pt").is_file()):
                    raise ValueError(f"saved checkpoint does not match the frozen plan: {folder}")
                print(f"Reusing fold {fold['fold']} {name}", flush=True)
            else:
                print(f"Training fold {fold['fold']} {name}", flush=True)
                report = train(options, dataset, fixed_epochs=True)
            fold_results[name] = report
        results.append(fold_results)
    report = summarize(folds, results)
    write_json(out / "results.json", report)
    print(report["out_of_fold_pearson"], flush=True)


if __name__ == "__main__":
    main()
