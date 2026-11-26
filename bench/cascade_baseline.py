"""CASCADE as a non-causal accuracy ceiling (ROADMAP risk table: "report CASCADE's number as context").

    python -m bench.cascade_baseline                    # 5-model ensemble, CASCADE's recipe
    python -m bench.cascade_baseline --ensemble 1 --epochs 2   # quick check

CASCADE (Rupprecht et al. 2021) estimates the spike rate at frame t from a 64-frame window
of dF/F centred on t: 32 frames before and 31 after, about 1 s of lookahead at 30 Hz. The
GRU and OASIS may only look D frames past the spike, so CASCADE's score is an upper
reference for what seeing ahead buys, not a competitor.

The network and training recipe follow CASCADE's code (HelmchenLabSoftware/Cascade,
cascade2p/utils.py define_model and cascade.py train_model, read Nov 24, 2026), rewritten in
PyTorch because TensorFlow has no build for this Python:

- Conv1D(30, 31) -> Conv1D(40, 19) -> MaxPool(2) -> Conv1D(50, 5) -> MaxPool(2), all ReLU and
  'valid'; Dense(10, ReLU) applied at each remaining position; Flatten; Dense(1).
  Keras initialization (Glorot uniform weights, zero biases).
- Mean squared error, Adagrad with learning rate 0.05 (Keras accumulator start 0.1,
  epsilon 1e-7), batch 1,024, 20 epochs, no early stopping, no validation.
- Every full window in every training recording is a sample; reshuffled each epoch.
- An ensemble of 5 models whose predictions are averaged; negative outputs set to 0
  (CASCADE's predict, threshold=0).

Where it differs from CASCADE, so the comparison with the GRU stays like for like:

- Trained on our training split (the GRU's training recordings), input dF/F divided by the
  same input scale, target the same smoothed rate. No noise-matched resampling and no
  per-noise-level models: one model set for all neurons, like the GRU.
- Scored with train.metrics.score on the same recordings, frames and delayed target as the
  GRU: the estimate for frame t - D is the output at frame t.
- CASCADE leaves the first and last 32 frames of a recording undefined (NaN). Here the
  trace is zero-padded so every frame gets an estimate; scoring skips the first `warmup`
  frames, so only the last 32 frames of each recording see padding.

Writes runs/cascade_D<delay>/: metrics.json with ensemble scores (CASCADE's prediction) and each
member's scores, and model_s<seed>.pt per member, so the ensemble can be rescored without
retraining (--rescore) when the data's noise bins change.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train.metrics import score
from train.train import delay_target, load_scored, parser as train_parser

WINDOW = 64
BEFORE = 32   # before_frac 0.5: the estimated frame is window index 32


class CascadeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 30, 31), nn.ReLU(),
            nn.Conv1d(30, 40, 19), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(40, 50, 5), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.dense = nn.Linear(50, 10)
        self.out = nn.Linear(2 * 10, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: (batch, 64) windows -> (batch,) rate at the window's frame 32."""
        h = self.conv(x.unsqueeze(1))                  # (batch, 50, 2)
        h = torch.relu(self.dense(h.transpose(1, 2)))  # Keras Dense on a sequence: per position
        return self.out(h.flatten(1)).squeeze(1)


def train_windows(recs, scale):
    """All full windows of the training recordings: one flat trace, window starts, targets."""
    trace, starts, targets, off = [], [], [], 0
    for r in recs:
        n = len(r["dff"])
        trace.append(r["dff"] / scale)
        s = np.arange(n - WINDOW + 1)
        starts.append(off + s)
        targets.append(r["rate"][s + BEFORE])
        off += n
    return (torch.from_numpy(np.concatenate(trace).astype(np.float32)),
            torch.from_numpy(np.concatenate(starts)),
            torch.from_numpy(np.concatenate(targets).astype(np.float32)))


def fit(trace, starts, targets, seed, epochs, batch, lr):
    torch.manual_seed(seed)
    model = CascadeNet()
    opt = torch.optim.Adagrad(model.parameters(), lr=lr, initial_accumulator_value=0.1, eps=1e-7)
    offsets = torch.arange(WINDOW)
    for epoch in range(epochs):
        t0, total = time.time(), 0.0
        for idx in torch.randperm(len(starts)).split(batch):
            x = trace[starts[idx, None] + offsets]
            loss = torch.mean((model(x) - targets[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  seed {seed} epoch {epoch:2d}  mse {total / len(starts):.4f}  {time.time() - t0:.0f} s", flush=True)
    return model


@torch.no_grad()
def predict(model, dff, scale, batch=8192):
    """Rate estimate for every frame of one recording, from the window centred on it (zero-padded)."""
    model.eval()
    x = np.concatenate([np.zeros(BEFORE), dff / scale, np.zeros(WINDOW - BEFORE - 1)]).astype(np.float32)
    w = torch.from_numpy(x).unfold(0, WINDOW, 1)   # w[t] = frames t - 32 .. t + 31
    return torch.cat([model(b) for b in w.split(batch)]).numpy()


def main(argv=None):
    d = train_parser().parse_args([])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=d.data)
    p.add_argument("--target-delay", type=int, default=d.target_delay)
    p.add_argument("--warmup", type=int, default=d.warmup, help="frames left out of scoring, as in training")
    p.add_argument("--min-len", type=int, default=d.warmup + d.length,
                   help="recordings this long or shorter are left out (training's window), as for the GRU")
    p.add_argument("--ensemble", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--out", default="runs")
    p.add_argument("--rescore", action="store_true", help="score the saved members on the current data, no training")
    a = p.parse_args(argv)

    train = load_scored(a.data, 0, a.min_len)[0]["train"]          # undelayed rate: the window's centre
    split, meta = load_scored(a.data, a.target_delay, a.min_len)   # scored exactly like the GRU
    scale = meta["input_scale"]
    trace, starts, targets = train_windows(train, scale)
    if not a.rescore:
        print(f"{len(train)} training recordings, {len(starts):,} windows")

    out = Path(a.out) / f"cascade_D{a.target_delay}"
    out.mkdir(parents=True, exist_ok=True)
    preds = {s: [] for s in ("val", "test")}
    members = []
    for seed in range(a.ensemble):
        if a.rescore:
            model = CascadeNet()
            model.load_state_dict(torch.load(out / f"model_s{seed}.pt"))
        else:
            model = fit(trace, starts, targets, seed, a.epochs, a.batch, a.lr)
            torch.save(model.state_dict(), out / f"model_s{seed}.pt")
        m = {}
        for s in preds:
            p_s = [delay_target(np.maximum(predict(model, r["dff"], scale), 0), a.target_delay) for r in split[s]]
            preds[s].append(p_s)
            m[s] = score(p_s, split[s], a.warmup)
        members.append(m)
        print(f"seed {seed}: val median {m['val']['all']['median']:.4f}, test {m['test']['all']['median']:.4f}", flush=True)

    metrics = {"config": vars(a), "members": members}
    for s in preds:
        mean = [np.mean(ps, axis=0) for ps in zip(*preds[s])]
        metrics[s] = score(mean, split[s], a.warmup)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for s in preds:
        print(f"ensemble {s}: " + ", ".join(f"{b} {metrics[s][b]['median']:.4f}" for b in ("all", "low", "medium", "high")))
    print(f"wrote {out / 'metrics.json'}")
    return metrics


if __name__ == "__main__":
    main()
