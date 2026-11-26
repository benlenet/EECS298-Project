"""Train one float model on the processed CASCADE data (research guide, Steps 2.5 and 3).

    python -m train.train --data data/processed/cascade_30hz.npz --hidden 32 --seed 0
    python -m train.train --hidden 32 --noise-bin low      # noise-specialized model
    python -m train.train --cell miru --hidden 16           # Step 2.5 candidate cell
    python -m train.train --freeze-recurrent                # RGRU ablation: recurrent weights stay random
    python -m train.train --target-delay 0                  # score output t against the rate at t, not t - 3
    python -m train.train --hidden 16 --target-delay 31     # CASCADE's lookahead; run folder H16_all_s0_D31

Writes runs/<name>/: model.pt, weights.npz (for quant/export_hls.py), metrics.json, log.csv.
Every model is evaluated on every noise bin. The output at frame t is scored against the
spike rate at frame t - D (--target-delay, default 3 frames = 100 ms at 30 Hz): dF/F trails
the spikes, so a causal model is allowed a fixed delay. The raw-dF/F baseline gets the same D.
Accuracy is the median correlation across neurons.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.pipeline import NOISE_BINS, SPLITS, load_processed
from train.metrics import score
from train.model import CELLS, SpikeRNN

DEFAULT_DELAY = 3   # frames (100 ms at 30 Hz); runs at another delay get a _D<d> suffix


def delay_target(rate, d):
    """Target for an output delay of d frames: out[t] = rate[t - d], zero before the recording starts."""
    if d == 0:
        return rate
    return np.concatenate([np.zeros(d, dtype=rate.dtype), rate[:-d]])


def load_scored(data, target_delay, min_len):
    """Recordings per split as training and every later accuracy check score them: target
    delayed by target_delay frames, recordings of min_len frames or fewer left out."""
    recs, meta = load_processed(data)
    for r in recs:
        r["rate"] = delay_target(r["rate"], target_delay)
    return {s: [r for r in recs if r["split"] == s and len(r["dff"]) > min_len] for s in SPLITS}, meta


def sample_windows(recs, n, length, rng):
    """n random windows of `length` frames, drawn in proportion to recording length."""
    lens = np.array([len(r["dff"]) for r in recs])
    p = np.maximum(lens - length, 0).astype(np.float64)
    p /= p.sum()
    x = np.empty((n, length), dtype=np.float32)
    y = np.empty((n, length), dtype=np.float32)
    for i, ri in enumerate(rng.choice(len(recs), size=n, p=p)):
        s = rng.integers(0, lens[ri] - length + 1)
        x[i] = recs[ri]["dff"][s:s + length]
        y[i] = recs[ri]["rate"][s:s + length]
    return x, y


@torch.no_grad()
def predict(model, dff, scale, device):
    """Run one whole recording through the model, causally, from a zero state."""
    x = torch.from_numpy(dff / scale).float().unsqueeze(0).to(device)
    y, _ = model(x)
    return y.squeeze(0).cpu().numpy()


@torch.no_grad()
def predict_many(model, recs, scale, device, batch=32):
    """predict() for many recordings at once. Recordings of similar length share a batch and are
    zero-padded at the end; a causal model reaches the padding only after a recording's last
    frame, so each output equals predict() on that recording alone."""
    order = sorted(range(len(recs)), key=lambda i: len(recs[i]["dff"]))
    out = [None] * len(recs)
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        x = np.zeros((len(idx), max(len(recs[i]["dff"]) for i in idx)), dtype=np.float32)
        for j, i in enumerate(idx):
            x[j, :len(recs[i]["dff"])] = recs[i]["dff"] / scale
        y = model(torch.from_numpy(x).to(device))[0].cpu().numpy()
        for j, i in enumerate(idx):
            out[i] = y[j, :len(recs[i]["dff"])]
    return out


def evaluate(model, recs, scale, warmup, device):
    """Pearson correlation per neuron, overall and per noise bin, plus the raw-dF/F baseline."""
    model.eval()
    out = score(predict_many(model, recs, scale, device), recs, warmup)
    base = score([r["dff"] for r in recs], recs, warmup)
    out["raw_dff_baseline"] = base["all"]
    for b in NOISE_BINS:
        out[f"raw_dff_baseline_{b}"] = base[b]
    return out


def cell_label(cfg):
    """The candidate's name in run folders and sweep tables: the cell plus any variant flag
    (rgru, miru-learn, ligru-relu for an unclipped Li-GRU, <cell>-frozen). cfg: args or a dict."""
    c = cfg if isinstance(cfg, dict) else vars(cfg)
    label = c["cell"]
    if label == "miru" and c.get("miru_learn"):
        label += "-learn"
    if label == "ligru" and np.isinf(c.get("clip", 1.0)):
        label += "-relu"
    if c.get("freeze_recurrent"):
        label = "rgru" if label == "gru" else label + "-frozen"
    return label


def run_name(args):
    """runs/<name>: GRU runs keep the Step 3 names (H32_all_s0); other cells get their label as a prefix."""
    if args.name:
        return args.name
    label = cell_label(args)
    base = f"H{args.hidden}_{args.noise_bin}_s{args.seed}"
    if args.target_delay != DEFAULT_DELAY:
        base += f"_D{args.target_delay}"
    return base if label == "gru" else f"{label}_{base}"


def run(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not 0 <= args.target_delay <= args.warmup:
        raise SystemExit("--target-delay must be between 0 and --warmup, so the zero-padded frames are never scored")
    window = args.warmup + args.length
    split, meta = load_scored(args.data, args.target_delay, window)
    scale = meta["input_scale"]
    train_recs = split["train"]
    if args.noise_bin != "all":
        train_recs = [r for r in train_recs if r["noise_bin"] == args.noise_bin]
    if not train_recs:
        raise SystemExit("no training recordings longer than one window")

    model = SpikeRNN(args.hidden, args.out_act, cell=args.cell, freeze_recurrent=args.freeze_recurrent,
                     clip=args.clip, miru_lambda=args.miru_lambda, miru_beta=args.miru_beta,
                     miru_learn=args.miru_learn).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    name = run_name(args)
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    best, best_epoch, log = -np.inf, -1, []
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for _ in range(args.steps_per_epoch):
            x, y = sample_windows(train_recs, args.batch, window, rng)
            x = torch.from_numpy(x / scale).to(device)
            y = torch.from_numpy(y).to(device)
            pred, _ = model(x)
            # The first `warmup` frames let the hidden state settle; they carry no loss.
            loss = torch.mean((pred[:, args.warmup:] - y[:, args.warmup:]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = evaluate(model, split["val"], scale, args.warmup, device)["all"]["median"]
        log.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "val_corr": val, "sec": time.time() - t0})
        print(f"epoch {epoch:3d}  mse {log[-1]['train_mse']:.4f}  val corr {val:.4f}")
        score = val if np.isfinite(val) else -np.inf   # NaN when every prediction is constant
        if best_epoch < 0 or score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out_dir / "model.pt")
        elif epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))
    model.export_npz(out_dir / "weights.npz", input_scale=np.float32(scale))
    metrics = {
        "config": vars(args) | {"name": name, "n_params": model.n_params()},
        "data_meta": meta,
        "best_epoch": best_epoch,
        "val": evaluate(model, split["val"], scale, args.warmup, device),
        "test": evaluate(model, split["test"], scale, args.warmup, device),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    print(f"test corr (all): {metrics['test']['all']}")
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed/cascade_30hz.npz")
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default="")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--cell", choices=CELLS, default="gru", help="recurrent cell (Step 2.5); equations in train/model.py")
    p.add_argument("--freeze-recurrent", action="store_true", help="keep h -> gate matrices at random init (RGRU ablation; not mingru)")
    p.add_argument("--clip", type=float, default=1.0,
                   help="ligru: candidate clipped to [0, clip]; set from quant.profile_ranges' pre_n, or inf for plain ReLU")
    p.add_argument("--miru-lambda", type=float, default=0.7, help="miru: state retention (initial value if learned)")
    p.add_argument("--miru-beta", type=float, default=0.55, help="miru: recurrent scale (initial value if learned)")
    p.add_argument("--miru-learn", action="store_true", help="miru: learn lambda and beta per unit")
    p.add_argument("--out-act", choices=("relu", "softplus"), default="relu")
    p.add_argument("--noise-bin", choices=("all",) + NOISE_BINS, default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--length", type=int, default=256, help="frames per window that count toward the loss")
    p.add_argument("--warmup", type=int, default=32, help="frames per window excluded from the loss")
    p.add_argument("--target-delay", type=int, default=DEFAULT_DELAY,
                   help="output at frame t predicts the rate at t - D (frames); also applied to the baseline")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10, help="early stopping on median validation correlation")
    p.add_argument("--lr", type=float, default=1e-3)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
