"""Train an H32 GRU or causal CNN-GRU on native-rate CASCADE recordings."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from data.native import NOISE_GROUPS
from train.native_model import CELLS, NativeSpikeRNN, model_cost


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/processed/cascade_native_real_grouped.npz"
EVAL_BATCH_SIZE = 32
EVAL_CHUNK_FRAMES = 512
LEARNING_RATE = 1e-3
LOSSES = ("mse", "normalized-mse", "neuron-mse")
SAMPLING = ("length", "neuron")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Trial:
    neuron: str
    noise_bin: str
    dff: np.ndarray
    rate: np.ndarray
    time: np.ndarray


def load_data(path):
    splits = {split: [] for split in SPLITS}
    assignments = {}
    with Path(path).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with np.load(source, allow_pickle=False) as dataset:
            if (dataset["sampling_mode"].item() != "native"
                    or dataset["split_strategy"].item() != "real-grouped"
                    or dataset["input_scale"].item() != 1):
                raise ValueError("expected an unscaled native-rate archive grouped by source neuron")
            dff, rate, time, offsets = (dataset[key] for key in ("dff", "rate", "time_s", "offsets"))
            files, neurons, bins, labels = (dataset[key] for key in (
                "neuron_id", "source_neuron_id", "noise_bin", "split"))
            if (dff.ndim != 1 or rate.shape != dff.shape or time.shape != dff.shape
                    or offsets.shape != (len(neurons) + 1,)
                    or not np.issubdtype(offsets.dtype, np.integer)
                    or offsets[0] != 0 or offsets[-1] != len(dff) or (np.diff(offsets) < 2).any()
                    or not all(np.isfinite(values).all() for values in (dff, rate, time))):
                raise ValueError("invalid sample arrays or recording offsets")
            for i, (file_id, neuron, group, split) in enumerate(zip(files, neurons, bins, labels, strict=True)):
                if split not in splits or group not in NOISE_GROUPS:
                    raise ValueError(f"invalid split or noise group for {neuron}")
                identity = (file_id, group, split)
                if assignments.setdefault(neuron, identity) != identity:
                    raise ValueError(f"multiple representations or inconsistent splits for {neuron}")
                span = slice(offsets[i], offsets[i + 1])
                if (np.diff(time[span]) <= 0).any():
                    raise ValueError(f"sample timestamps must increase for {neuron}")
                splits[split].append(Trial(str(neuron), str(group), dff[span], rate[span], time[span]))
            metadata = {"sha256": digest, "source_commit": dataset["source_commit"].item(),
                        "smoothing_s": float(dataset["smoothing_s"].item()), "input_scale": 1.0}
    if not all(splits.values()):
        raise ValueError("expected nonempty training, validation, and test splits")
    return splits, metadata


def resolve_device(name, threads=1):
    """threads: CPU threads for this process; 0 keeps PyTorch's default (all cores)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if device.type == "cpu" and threads:
        torch.set_num_threads(threads)
    return device


def delayed_rate(trial, delay_ms):
    """Target for the output at each sample: the rate at (sample time - delay), from the last
    sample at or before it; samples before the delay has elapsed take the first rate."""
    if delay_ms == 0:
        return trial.rate
    index = np.searchsorted(trial.time, trial.time - delay_ms / 1000, side="right") - 1
    return trial.rate[np.maximum(index, 0)]


def sampling_probabilities(trials, starts, mode):
    """length: windows uniform over all samples (long recordings dominate);
    neuron: each source neuron equally likely, split over its recordings by length."""
    if mode == "length":
        return starts / starts.sum()
    totals = defaultdict(float)
    for trial, count in zip(trials, starts, strict=True):
        totals[trial.neuron] += count
    weights = np.array([count / totals[trial.neuron] if count else 0.0
                        for trial, count in zip(trials, starts, strict=True)])
    return weights / weights.sum()


def neuron_loss_weights(trials, targets):
    """1 / each source neuron's target variance, scaled to mean 1 over neurons, so every
    neuron's squared error counts about equally (the 30 Hz pipeline's nmse)."""
    pooled = defaultdict(list)
    for trial, target in zip(trials, targets, strict=True):
        pooled[trial.neuron].append(target)
    variance = {neuron: max(float(np.var(np.concatenate(values))), 1e-6) for neuron, values in pooled.items()}
    scale = np.mean([1.0 / v for v in variance.values()])
    return np.array([1.0 / variance[trial.neuron] / scale for trial in trials], dtype=np.float32)


def sample_batch(trials, starts, probabilities, size, window, rng, targets=None, weights=None):
    x = np.empty((size, window, 1), dtype=np.float32)
    y = np.empty_like(x)
    w = np.ones(size, dtype=np.float32)
    for row, index in enumerate(rng.choice(len(trials), size=size, p=probabilities)):
        start = rng.integers(starts[index])
        frames = slice(start, start + window)
        x[row, :, 0] = trials[index].dff[frames]
        y[row, :, 0] = (targets[index] if targets is not None else trials[index].rate)[frames]
        if weights is not None:
            w[row] = weights[index]
    if weights is None:
        return torch.from_numpy(x), torch.from_numpy(y)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w)


def pearson(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    x, y = x - x.mean(), y - y.mean()
    norm = np.sqrt(np.square(x).sum() * np.square(y).sum())
    return float((x * y).sum() / norm) if np.isfinite(norm) and norm > 0 else None


def mean_defined(values):
    finite = [value for value in values if value is not None]
    return float(np.mean(finite)) if finite else None


def evaluation_batches(trials, warmup):
    eligible = sorted((trial for trial in trials if len(trial.dff) >= warmup + 2),
                      key=lambda trial: len(trial.dff), reverse=True)
    start = 0
    while start < len(eligible):
        limit = min(start + EVAL_BATCH_SIZE, len(eligible))
        stop = start + 1
        longest = len(eligible[start].dff)
        while stop < limit and len(eligible[stop].dff) * 2 >= longest:
            stop += 1
        yield eligible[start:stop]
        start = stop


def predict_recordings(model, trials, warmup, device):
    """Yield independent recording predictions while carrying state across chunks."""
    model.eval()
    for batch in evaluation_batches(trials, warmup):
        lengths = [len(trial.dff) for trial in batch]
        predictions = [np.empty(length, dtype=np.float32) for length in lengths]
        state = None
        with torch.inference_mode():
            for start in range(0, lengths[0], EVAL_CHUNK_FRAMES):
                end = min(start + EVAL_CHUNK_FRAMES, lengths[0])
                inputs = np.zeros((len(batch), end - start, 1), dtype=np.float32)
                for row, (trial, length) in enumerate(zip(batch, lengths, strict=True)):
                    stop = min(end, length)
                    if start < stop:
                        inputs[row, :stop - start, 0] = trial.dff[start:stop]
                rates, state = model(torch.from_numpy(inputs).to(device), state)
                rates = rates[..., 0].cpu().numpy()
                for row, length in enumerate(lengths):
                    stop = min(end, length)
                    if start < stop:
                        predictions[row][start:stop] = rates[row, :stop - start]
        yield from zip(batch, predictions, strict=True)


def evaluate(model, trials, warmup, device):
    fields = ("model_pearson", "raw_dff_pearson", "mse", "mae", "mean_prediction", "mean_target")
    by_neuron = defaultdict(list)
    for trial, rates in predict_recordings(model, trials, warmup, device):
        predicted = rates[warmup:].astype(np.float64)
        target = trial.rate[warmup:].astype(np.float64)
        error = predicted - target
        by_neuron[trial.neuron].append((
            pearson(predicted, target), pearson(trial.dff[warmup:], target),
            float(np.mean(error ** 2)), float(np.mean(np.abs(error))),
            float(np.mean(predicted)), float(np.mean(target)),
        ))
    neurons = {trial.neuron: trial.noise_bin for trial in trials}
    per_neuron = {neuron: {"noise_bin": noise, **{
        field: mean_defined(row[i] for row in by_neuron[neuron]) for i, field in enumerate(fields)
    }} for neuron, noise in neurons.items()}
    groups = {}
    for group in ("all", *NOISE_GROUPS):
        rows = [row for row in per_neuron.values() if group == "all" or row["noise_bin"] == group]
        groups[group] = {"neurons": len(rows)}
        for field in fields:
            groups[group][field] = mean_defined(row[field] for row in rows)
            groups[group][f"{field}_neurons"] = sum(row[field] is not None for row in rows)
    return {"per_neuron": per_neuron, "groups": groups}


def train(args, dataset=None, *, fixed_epochs=False):
    if args.out.exists():
        raise FileExistsError(f"run directory already exists: {args.out}")
    device = resolve_device(args.device, args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    splits, metadata = dataset if dataset is not None else load_data(args.data)
    window = args.length + args.warmup
    starts = np.maximum([len(trial.dff) - window + 1 for trial in splits["train"]], 0)
    if starts.sum() == 0:
        raise ValueError(f"no training trial has a {window}-sample window")
    probabilities = sampling_probabilities(splits["train"], starts, args.sample)
    targets = [delayed_rate(trial, args.target_delay_ms) for trial in splits["train"]]
    weights = neuron_loss_weights(splits["train"], targets) if args.loss == "neuron-mse" else None

    model = NativeSpikeRNN(args.cell, args.hidden, args.taps, args.channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    best_score, best_epoch, best_weights = -np.inf, 0, None
    best_validation = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        squared_error = torch.zeros((), device=device)
        for _ in range(args.steps_per_epoch):
            batch = sample_batch(splits["train"], starts, probabilities, args.batch, window, rng,
                                 targets, weights)
            x, y = batch[0], batch[1]
            optimizer.zero_grad(set_to_none=True)
            prediction, _ = model(x.to(device))
            prediction = prediction[:, args.warmup:]
            target = y.to(device)[:, args.warmup:]
            mse = F.mse_loss(prediction, target)
            loss = mse
            if args.loss == "normalized-mse":
                window_mse = (prediction - target).square().mean(dim=1)
                loss = (window_mse / (1.0 + target.square().mean(dim=1))).mean()
            elif args.loss == "neuron-mse":
                window_mse = (prediction - target).square().mean(dim=(1, 2))
                loss = (window_mse * batch[2].to(device)).mean()
            loss.backward()
            optimizer.step()
            squared_error += mse.detach()
        train_mse = squared_error.item() / args.steps_per_epoch
        if not np.isfinite(train_mse):
            raise RuntimeError(f"non-finite training MSE in epoch {epoch}")
        row = {"epoch": epoch, "train_mse": train_mse}
        history.append(row)
        if fixed_epochs:
            print(f"epoch {epoch:2d}  train MSE {train_mse:.4f}", flush=True)
            continue

        validation = evaluate(model, splits["val"], args.warmup, device)
        val = validation["groups"]["all"]["model_pearson"]
        row["val_model_pearson"] = val
        print(f"epoch {epoch:2d}  train MSE {train_mse:.4f}  val Pearson {val}", flush=True)
        score = val if val is not None else -np.inf
        if best_weights is None or score > best_score:
            best_score, best_epoch, best_validation = score, epoch, validation
            best_weights = {name: tensor.detach().to(device="cpu", copy=True)
                            for name, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break

    if fixed_epochs:
        best_epoch = args.epochs
        best_weights = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    else:
        model.load_state_dict(best_weights)
    test = evaluate(model, splits["test"], args.warmup, device)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(learning_rate=LEARNING_RATE, checkpoint_selection="final_epoch" if fixed_epochs else "validation")
    metrics = {"config": config, "dataset": metadata, "device": str(device), "torch_version": str(torch.__version__),
               "cost": model_cost(model), "best_epoch": best_epoch, "val": best_validation,
               "test": test, "history": history}
    checkpoint = {"state_dict": best_weights, "cell": args.cell, "hidden": args.hidden, "loss": args.loss,
                  "taps": args.taps, "channels": args.channels, "target_delay_ms": args.target_delay_ms,
                  "warmup": args.warmup, "dataset_sha256": metadata["sha256"],
                  "split_sha256": metadata.get("split_sha256"), "input_scale": 1.0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        stage = Path(directory) / "run"
        stage.mkdir()
        torch.save(checkpoint, stage / "model.pt")
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(args.out)
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/native-cnn-gru")
    parser.add_argument("--cell", choices=CELLS, default="cnn-gru")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--loss", choices=LOSSES, default="mse")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads; 0 = PyTorch default (all cores)")
    parser.add_argument("--sample", choices=SAMPLING, default="length")
    parser.add_argument("--target-delay-ms", type=float, default=0.0,
                        help="train the output at time t on the rate at t - delay (scoring replays at fixed budgets)")
    parser.add_argument("--taps", type=int, default=5, help="cnn-gru conv taps")
    parser.add_argument("--channels", type=int, default=8, help="cnn-gru conv channels")
    args = parser.parse_args(argv)
    if (min(args.hidden, args.epochs, args.steps_per_epoch, args.batch, args.length, args.patience) < 1
            or min(args.seed, args.warmup, args.threads, args.target_delay_ms) < 0
            or min(args.taps, args.channels) < 1):
        parser.error("sizes and epoch counts must be positive, and seed and warmup must be nonnegative")
    return args


if __name__ == "__main__":
    train(parse_args())
