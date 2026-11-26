"""Replay native-rate fold checkpoints at fixed reporting deadlines."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from bench.native_cv import CASES, DEFAULT_OUT, fold_data, group_trials, read_json, write_json
from train.native import load_data, pearson, predict_recordings, resolve_device
from train.native_model import NativeSpikeRNN


DELAYS_MS = (0, 100, 200)


def timing_indices(time, warmup):
    end = np.searchsorted(time, time[-1] - DELAYS_MS[-1] / 1000, side="right")
    targets = np.arange(warmup, end)
    indices = [targets]
    for delay in DELAYS_MS[1:]:
        indices.append(np.searchsorted(time, time[targets] + delay / 1000, side="right") - 1)
    return targets, indices


def replay(checkpoint_path, tests, metadata, cell, loss, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["dataset_sha256"] != metadata["sha256"]
            or checkpoint["split_sha256"] != metadata["split_sha256"] or checkpoint["cell"] != cell
            or checkpoint.get("loss", loss) != loss):
        raise ValueError(f"checkpoint does not match the test fold: {checkpoint_path}")
    model = NativeSpikeRNN(cell, checkpoint["hidden"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    warmup = checkpoint["warmup"]
    aligned = {}
    for trial, predicted in predict_recordings(model, tests, warmup, device):
        targets, indices = timing_indices(trial.time, warmup)
        if len(targets) < 2:
            continue
        rate = trial.rate[targets]
        scores = [pearson(predicted[index], rate) for index in indices]
        raw = [pearson(trial.dff[index], rate) for index in indices]
        if all(value is not None for value in (*scores, *raw)):
            aligned[id(trial)] = (scores, raw)
    return aligned, warmup


def format_scores(values):
    return {str(delay): float(score) for delay, score in zip(DELAYS_MS, np.mean(values, axis=0), strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data", type=Path, help="relocated copy of the native archive")
    args = parser.parse_args()
    device = resolve_device("cpu")
    plan = read_json(args.cv / "plan.json")
    splits, metadata = load_data(args.data or plan["data"])
    if metadata["sha256"] != plan["dataset_sha256"]:
        raise ValueError("the archive does not match the cross-validation plan")
    groups = group_trials(splits)
    rows, pooled = [], defaultdict(list)

    for fold in plan["folds"]:
        tests, fold_metadata = fold_data(groups, metadata, fold)
        predictions = {}
        warmups = set()
        for name, (cell, loss) in CASES.items():
            checkpoint = args.cv / f"fold-{fold['fold']}" / name / "model.pt"
            predictions[name], warmup = replay(checkpoint, tests["test"], fold_metadata, cell, loss, device)
            warmups.add(warmup)
        if len(warmups) != 1:
            raise ValueError("the fold checkpoints use different warmups")
        scores = {name: defaultdict(list) for name in (*CASES, "raw_dff")}
        for trial in tests["test"]:
            key = id(trial)
            if all(key in aligned for aligned in predictions.values()):
                for name, aligned in predictions.items():
                    scores[name][trial.neuron].append(aligned[key][0])
                scores["raw_dff"][trial.neuron].append(predictions["gru"][key][1])
        if not scores["raw_dff"]:
            raise ValueError(f"no jointly scoreable recordings in fold {fold['fold']}")
        means = {name: [np.mean(values, axis=0) for values in neurons.values()]
                 for name, neurons in scores.items()}
        for name, values in means.items():
            pooled[name].extend(values)
        rows.append({"fold": fold["fold"], "jointly_scored_neurons": len(means["raw_dff"]),
                     "pearson": {name: format_scores(values) for name, values in means.items()}})
    result = {"dataset_sha256": metadata["sha256"], "delay_ms": DELAYS_MS,
              "jointly_scored_neurons": len(pooled["raw_dff"]), "folds": rows,
              "out_of_fold_pearson": {name: format_scores(values) for name, values in pooled.items()}}
    write_json(args.cv / "latency.json", result)
    print(result["out_of_fold_pearson"], flush=True)


if __name__ == "__main__":
    main()
