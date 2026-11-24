"""OASIS as the causal accuracy baseline (ROADMAP Step 8; friedrich2017oasis).

    python -m bench.oasis_baseline                      # tune on val, score val and test
    python -m bench.oasis_baseline --taus 0.5 1.0 --kmins 1 2

Online OASIS for an AR(1) calcium model with a minimum spike size s_min (Friedrich et
al. 2017, Algorithm 1), written out in NumPy: the oasis-deconv package ships source only
and needs a C compiler. It is read causally, like the GRU: the output at frame t is the
target's Gaussian (sigma = SIGMA_S, centred D frames back) applied to the spike estimates
as known after frame t. Spikes found later never change an earlier output.

One setting for every neuron, like the GRU's one model: decay time tau (gamma =
exp(-1 / (tau * fs))) and s_min = k * noise SD, the SD estimated from each recording's first
30 s (a calibration period). The setting is chosen on validation by median correlation;
val and test are scored with train.metrics.score, the same scoring as the GRU.

Writes runs/oasis_D<delay>/metrics.json. This is an accuracy baseline only: a pure-Python
loop says nothing about OASIS's speed, so CPU throughput needs a compiled build.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from data.pipeline import FS_TARGET, SIGMA_S
from train.metrics import score
from train.train import load_scored, parser as train_parser


class OnlineOasis:
    """AR(1) OASIS, one frame at a time. Pools hold (value at start, weight, start frame, length).

    Matches the official oasis-deconv oasisAR1 (lam = 0) to machine precision: pools merge on
    unclipped values, and only the read-out clips (first pool below 0, later pools below s_min)."""

    def __init__(self, gamma, s_min=0.0):
        self.g, self.s_min = gamma, s_min
        self.v, self.w, self.start, self.len = [], [], [], []
        self.t = 0

    def step(self, y):
        v, w, start, n = float(y), 1.0, self.t, 1
        V, W, S, L = self.v, self.w, self.start, self.len
        while V:
            gl = self.g ** L[-1]
            if v >= gl * V[-1] + self.s_min:   # the jump into this pool is a spike of at least s_min
                break
            vp, wp = V.pop(), W.pop()
            start, n = S.pop(), L.pop() + n
            v = (wp * vp + gl * w * v) / (wp + gl * gl * w)
            w = wp + gl * gl * w
        V.append(v), W.append(w), S.append(start), L.append(n)
        self.t += 1

    def _value(self, j):
        """Pool j's calcium at its start, clipped as oasisAR1 clips when it builds c."""
        v = self.v[j]
        return 0.0 if (v < 0 if j == 0 else v < self.s_min) else v

    def recent_spikes(self, k):
        """Spike estimates for the last k frames as known now, oldest first. The first pool's
        start is the initial calcium level, not a spike."""
        out = np.zeros(k)
        lo = self.t - k
        for j in range(len(self.v) - 1, 0, -1):
            if self.start[j] < lo:
                break
            out[self.start[j] - lo] = self._value(j) - self.g ** self.len[j - 1] * self._value(j - 1)
        return out


def rate_kernel(delay, sigma_frames):
    """kernel[k] weights the spike estimate k frames back: the target's Gaussian centred `delay` frames back."""
    k = np.arange(delay + int(np.ceil(3 * sigma_frames)) + 1)
    return np.exp(-0.5 * ((k - delay) / sigma_frames) ** 2)


def oasis_causal(y, gamma, s_min, kernel):
    o = OnlineOasis(gamma, s_min)
    rev = kernel[::-1]
    out = np.empty(len(y))
    for t, yt in enumerate(y):
        o.step(yt)
        out[t] = o.recent_spikes(len(kernel)) @ rev
    return out


def noise_sd(y, frames=int(30 * FS_TARGET)):
    """Noise SD from the first `frames` frames: median |frame-to-frame difference|, as a Gaussian SD."""
    d = np.abs(np.diff(y[:frames]))
    return float(np.median(d) / (0.6745 * np.sqrt(2))) if d.size else 0.0


def predict_all(recs, tau, kmin, kernel, fs=FS_TARGET):
    gamma = np.exp(-1.0 / (tau * fs))
    return [oasis_causal(r["dff"].astype(np.float64), gamma, kmin * noise_sd(r["dff"]), kernel) for r in recs]


def main(argv=None):
    d = train_parser().parse_args([])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=d.data)
    p.add_argument("--target-delay", type=int, default=d.target_delay)
    p.add_argument("--warmup", type=int, default=d.warmup, help="frames left out of scoring, as in training")
    p.add_argument("--min-len", type=int, default=d.warmup + d.length,
                   help="recordings this long or shorter are not scored (training's window)")
    p.add_argument("--taus", type=float, nargs="+", default=[0.3, 0.6, 1.0, 1.5, 2.0, 3.0],
                   help="decay times to try (s); widen if the chosen one is at either end")
    p.add_argument("--kmins", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0], help="s_min in noise SDs")
    p.add_argument("--out", default="runs")
    a = p.parse_args(argv)

    split, meta = load_scored(a.data, a.target_delay, a.min_len)
    kernel = rate_kernel(a.target_delay, SIGMA_S * meta.get("fs", FS_TARGET))
    grid = []
    for tau, kmin in itertools.product(a.taus, a.kmins):
        val = score(predict_all(split["val"], tau, kmin, kernel), split["val"], a.warmup)
        grid.append({"tau": tau, "kmin": kmin, "val_median": val["all"]["median"]})
        print(f"tau {tau:.2f} s  s_min {kmin:.1f} SD  val median {val['all']['median']:.4f}")
    best = max(grid, key=lambda g: -np.inf if np.isnan(g["val_median"]) else g["val_median"])

    metrics = {"config": vars(a) | {"tau": best["tau"], "kmin": best["kmin"]}, "grid": grid}
    for s in ("val", "test"):
        metrics[s] = score(predict_all(split[s], best["tau"], best["kmin"], kernel), split[s], a.warmup)
    out = Path(a.out) / f"oasis_D{a.target_delay}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"chosen tau {best['tau']} s, s_min {best['kmin']} SD; test median "
          + ", ".join(f"{b} {metrics['test'][b]['median']:.4f}" for b in ("all", "low", "medium", "high")))
    print(f"wrote {out / 'metrics.json'}")
    return metrics


if __name__ == "__main__":
    main()
