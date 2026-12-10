"""Train one float model on the processed CASCADE data (research guide, Steps 2.5 and 3).

    python -m train.train --data data/processed/cascade_30hz.npz --hidden 32 --seed 0
    python -m train.train --hidden 32 --noise-bin low      # noise-specialized model
    python -m train.train --cell miru --hidden 16           # Step 2.5 candidate cell
    python -m train.train --freeze-recurrent                # RGRU ablation: recurrent weights stay random
    python -m train.train --target-delay 0                  # score output t against the rate at t, not t - 3
    python -m train.train --hidden 16 --target-delay 31     # CASCADE's lookahead; run folder H16_all_s0_D31
    python -m train.train --hidden 16 --loss nmse --sample neuron   # every neuron counts about equally
    python -m train.train --hidden 16 --aug-noise 0,9 --val-noise 0,2,4,6,8   # CASCADE-style noise training

Writes runs/<name>/: model.pt, weights.npz (for quant/export_hls.py), metrics.json, log.csv.
Every model is evaluated on every noise bin. The output at frame t is scored against the
spike rate at frame t - D (--target-delay, default 3 frames = 100 ms at 30 Hz): dF/F trails
the spikes, so a causal model is allowed a fixed delay. The raw-dF/F baseline gets the same D.
Accuracy is the median correlation across neurons; R^2 is reported next to it (r2, r2_<bin>).
metrics.json also scores val and test with noise added to fixed levels (--eval-noise; val_noise,
test_noise), since CASCADE's recordings are cleaner than typical population imaging.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.pipeline import NOISE_BINS, SPLITS, load_processed
from train.metrics import r2_score, score
from train.model import CELLS, SpikeRNN
from train.noise import add_noise, noisy_copy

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


def window_probs(recs, length, by="length"):
    """Chance of drawing each recording: in proportion to its length, or so every neuron is equally
    likely (and, within a neuron, its recordings in proportion to length). Recording counts and
    lengths vary a lot between neurons, so by length a few neurons supply most windows."""
    p = np.maximum(np.array([len(r["dff"]) for r in recs]) - length, 0).astype(np.float64)
    if by == "neuron":
        per = {}
        for r, pi in zip(recs, p):
            per[r["neuron_id"]] = per.get(r["neuron_id"], 0.0) + pi
        p = np.array([pi / per[r["neuron_id"]] if per[r["neuron_id"]] > 0 else 0.0 for r, pi in zip(recs, p)])
    return p / p.sum()


def neuron_weights(recs):
    """Loss weight per recording: 1 / (variance of its neuron's training rate), scaled so the median
    neuron weighs 1. Squared error in Hz^2 otherwise lets the few fast-firing neurons (variance up to
    ~500x the median) dominate, while accuracy is scored per neuron. The floor at the 10th percentile
    stops near-silent neurons from getting huge weights."""
    var = {}
    for r in recs:
        var.setdefault(r["neuron_id"], []).append(r["rate"])
    var = {k: float(np.var(np.concatenate(v))) for k, v in var.items()}
    v = np.array(list(var.values()))
    floor, med = np.quantile(v, 0.10), np.median(v)
    return np.array([med / max(var[r["neuron_id"]], floor) for r in recs], dtype=np.float32)


def sample_windows(recs, n, length, rng, p=None):
    """n random windows of `length` frames; recording i is drawn with probability p[i]
    (default: in proportion to its length). Also returns the recording index of each window."""
    lens = np.array([len(r["dff"]) for r in recs])
    if p is None:
        p = window_probs(recs, length)
    x = np.empty((n, length), dtype=np.float32)
    y = np.empty((n, length), dtype=np.float32)
    idx = rng.choice(len(recs), size=n, p=p)
    for i, ri in enumerate(idx):
        s = rng.integers(0, lens[ri] - length + 1)
        x[i] = recs[ri]["dff"][s:s + length]
        y[i] = recs[ri]["rate"][s:s + length]
    return x, y, idx


@torch.no_grad()
def predict(model, dff, scale, device, chunk=16384):
    """Run one whole recording through the model, causally, from a zero state.

    Long recordings go through in chunks that carry the hidden state across, which gives the
    same output as one pass. cuDNN's GRU rejects sequences somewhere between 40k and 70k frames,
    and the longest CASCADE recording is about 98k.
    """
    x = torch.from_numpy(dff / scale).float().unsqueeze(0).to(device)
    ys, h = [], None
    for s in range(0, x.shape[1], chunk):
        y, h = model(x[:, s:s + chunk], h)
        ys.append(y)
    return torch.cat(ys, dim=1).squeeze(0).cpu().numpy()


@torch.no_grad()
def predict_many(model, recs, scale, device, batch=32, chunk=16384):
    """predict() for many recordings at once. Recordings of similar length share a batch and are
    zero-padded at the end; a causal model reaches the padding only after a recording's last
    frame, so each output equals predict() on that recording alone. Like predict(), long
    batches go through in time chunks that carry the hidden state (cuDNN's sequence limit)."""
    order = sorted(range(len(recs)), key=lambda i: len(recs[i]["dff"]))
    out = [None] * len(recs)
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        x = np.zeros((len(idx), max(len(recs[i]["dff"]) for i in idx)), dtype=np.float32)
        for j, i in enumerate(idx):
            x[j, :len(recs[i]["dff"])] = recs[i]["dff"] / scale
        x = torch.from_numpy(x).to(device)
        ys, h = [], None
        for s in range(0, x.shape[1], chunk):
            y, h = model(x[:, s:s + chunk], h)
            ys.append(y)
        y = torch.cat(ys, dim=1).cpu().numpy()
        for j, i in enumerate(idx):
            out[i] = y[j, :len(recs[i]["dff"])]
    return out


def evaluate(model, recs, scale, warmup, device):
    """Pearson correlation per neuron, overall and per noise bin, plus the raw-dF/F baseline
    and R^2 (r2, r2_<bin>)."""
    model.eval()
    preds = predict_many(model, recs, scale, device)
    out = score(preds, recs, warmup)
    base = score([r["dff"] for r in recs], recs, warmup)
    r2 = r2_score(preds, recs, warmup)
    out["raw_dff_baseline"] = base["all"]
    out["r2"] = r2["all"]
    for b in NOISE_BINS:
        out[f"raw_dff_baseline_{b}"] = base[b]
        out[f"r2_{b}"] = r2[b]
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


def variant_label(cfg):
    """cell_label plus any non-default training option (layers, loss, window sampling, noise
    training), so sweep tables never pool runs trained differently: e.g. gru+nmse+byneuron."""
    c = cfg if isinstance(cfg, dict) else vars(cfg)
    label = cell_label(c)
    if c.get("layers", 1) != 1:
        label += f"+L{c['layers']}"
    if c.get("conv_taps", 0):
        label += f"+conv{c['conv_taps']}"
    if c.get("loss", "mse") != "mse":
        label += f"+{c['loss']}"
    if c.get("sample", "length") != "length":
        label += f"+by{c['sample']}"
    aug = parse_noise_range(c.get("aug_noise", ""))
    if aug:
        label += f"+nu{aug[0]:g}" if aug[0] == aug[1] else f"+aug{aug[0]:g}-{aug[1]:g}"
    return label


def parse_noise_range(s):
    """--aug-noise: "" (off), "4" (fixed target, a noise specialist) or "0,9" (uniform per window)."""
    if not s:
        return None
    v = [float(x) for x in s.split(",")]
    return (v[0], v[0]) if len(v) == 1 else (v[0], v[1])


def run_name(args):
    """runs/<name>: GRU runs keep the Step 3 names (H32_all_s0); other cells get their label as a prefix."""
    if args.name:
        return args.name
    label = cell_label(args)
    base = f"H{args.hidden}_{args.noise_bin}_s{args.seed}"
    if args.target_delay != DEFAULT_DELAY:
        base += f"_D{args.target_delay}"
    if getattr(args, "layers", 1) != 1:
        base = f"L{args.layers}{base}"
    if getattr(args, "conv_taps", 0):
        base += f"_conv{args.conv_taps}"
    if getattr(args, "loss", "mse") != "mse":
        base += f"_{args.loss}"
    if getattr(args, "sample", "length") != "length":
        base += f"_by{args.sample}"
    aug = parse_noise_range(getattr(args, "aug_noise", ""))
    if aug:
        base += f"_nu{aug[0]:g}" if aug[0] == aug[1] else f"_aug{aug[0]:g}-{aug[1]:g}"
    return base if label == "gru" else f"{label}_{base}"


def run(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    # cuDNN makes the GRU far faster on a GPU; the other cells loop over frames in Python and run
    # faster on the CPU, so "auto" picks the GPU only for the GRU.
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() and args.cell == "gru" else "cpu"
    device = torch.device(args.device)

    if not 0 <= args.target_delay <= args.warmup:
        raise SystemExit("--target-delay must be between 0 and --warmup, so the zero-padded frames are never scored")
    window = args.warmup + args.length
    split, meta = load_scored(args.data, args.target_delay, window)
    scale = meta["input_scale"]
    train_recs = split["train"]
    if args.noise_bin != "all":
        train_recs = [r for r in train_recs if r["noise_bin"] == args.noise_bin]
    aug = parse_noise_range(args.aug_noise)
    if aug and args.exclude_noisier:   # CASCADE's rule: a trace noisier than the target cannot be brought to it
        train_recs = [r for r in train_recs if r["noise_level"] <= aug[1]]
    if not train_recs:
        raise SystemExit("no training recordings longer than one window")
    val_levels = [float(v) for v in args.val_noise.split(",")]
    val_sets = {nu: noisy_copy(split["val"], nu) for nu in val_levels}
    probs = window_probs(train_recs, window, args.sample)
    weights = neuron_weights(train_recs) if args.loss == "nmse" else np.ones(len(train_recs), dtype=np.float32)

    model = SpikeRNN(args.hidden, args.out_act, cell=args.cell, freeze_recurrent=args.freeze_recurrent,
                     clip=args.clip, miru_lambda=args.miru_lambda, miru_beta=args.miru_beta,
                     miru_learn=args.miru_learn, layers=args.layers, conv_taps=args.conv_taps).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    name = run_name(args)
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    best, best_epoch, log = -np.inf, -1, []
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for _ in range(args.steps_per_epoch):
            x, y, idx = sample_windows(train_recs, args.batch, window, rng, probs)
            if aug:
                nu_now = np.array([train_recs[i]["noise_level"] for i in idx])
                x = add_noise(x, nu_now, rng.uniform(aug[0], aug[1], size=len(idx)), rng)
            x = torch.from_numpy(x / scale).to(device)
            y = torch.from_numpy(y).to(device)
            w = torch.from_numpy(weights[idx]).to(device).unsqueeze(1)
            pred, _ = model(x)
            # The first `warmup` frames let the hidden state settle; they carry no loss.
            loss = torch.mean(w * (pred[:, args.warmup:] - y[:, args.warmup:]) ** 2)
            opt.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(loss.item())
        # Early stopping on the median validation correlation, averaged over the --val-noise levels.
        val = float(np.mean([evaluate(model, val_sets[nu], scale, args.warmup, device)["all"]["median"]
                             for nu in val_levels]))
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
    for s in ("val", "test"):
        metrics[f"{s}_noise"] = {str(nu): evaluate(model, noisy_copy(split[s], nu), scale, args.warmup, device)
                                 for nu in (float(v) for v in args.eval_noise.split(",") if v) if split[s]}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    # Test scores go to metrics.json only: printing them invites choosing settings on the test set.
    print(f"val median corr (all): {metrics['val']['all']['median']:.4f}"
          f"  val median R2 (all): {metrics['val']['r2']['median']:.4f}")
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed/cascade_30hz.npz")
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default="")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--layers", type=int, default=1,
                   help="stacked GRU layers; > 1 only for accuracy-headroom probes (quant/ and HLS handle one layer)")
    p.add_argument("--conv-taps", type=int, default=0,
                   help="GRU only: causal conv front end of this many taps (8 channels, ReLU); 0 = none")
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
    p.add_argument("--loss", choices=("mse", "nmse"), default="mse",
                   help="nmse: squared error weighted by 1 / each neuron's rate variance, so every neuron counts about equally")
    p.add_argument("--sample", choices=("length", "neuron"), default="length",
                   help="draw training windows in proportion to recording length, or equally per neuron")
    p.add_argument("--grad-clip", type=float, default=0.0, help="clip the gradient norm to this value (0: off)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--aug-noise", default="",
                   help="CASCADE-style noise on training windows (train/noise.py): target level 'nu' or range 'lo,hi'")
    p.add_argument("--exclude-noisier", action="store_true",
                   help="drop training recordings noisier than the top --aug-noise level (CASCADE's rule for specialists)")
    p.add_argument("--val-noise", default="0", help="noise levels of the validation copies early stopping averages over")
    p.add_argument("--eval-noise", default="0,2,4,6,8",
                   help="noise levels reported in metrics.json (val_noise, test_noise); '' for none")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10, help="early stopping on median validation correlation")
    p.add_argument("--lr", type=float, default=1e-3)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
