"""Data access, targets, noise augmentation, and batch sampling.

Everything lives in GPU memory as flat tensors with per-recording offsets. Units:
x = dF/F (absolute, not z-scored), target = expected spikes per 30 Hz frame
(multiply by 30 for Hz). Output delay d: the prediction at frame t is compared
with the target at frame t-d.
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import convolve
from scipy.stats import invgauss

FS = 30.0
# median |diff| of unit-std white noise: 0.67449 * sqrt(2)
MAD_DIFF = 0.6744897501960817 * np.sqrt(2.0)
DEFAULT_PROC = os.environ.get("SAGRU_DATA", r"C:\Users\areeb\sagru-work\processed")


def causal_kernel(smoothing_s=0.05, fs=FS, length=199):
    """CASCADE's causal smoothing kernel (cascade2p/utils.py semantics, reimplemented):
    inverse Gaussian pdf with mu = 2*smoothing (s), loc = 101/fs, peak rolled so that
    its final position is 1/3 of the way from the peak to index 99."""
    xx = np.arange(length) / fs
    sm = smoothing_s * fs
    yy = invgauss.pdf(xx, sm / fs * 2.0, 101 / fs, 1)
    yy = np.nan_to_num(yy)
    ix = int(np.argmax(yy))
    yy = np.roll(yy, int((99 - ix) / 1.5))
    return yy / yy.sum()


def make_target(spikes, kind, smoothing_s=0.05, fs=FS):
    """spikes: float array (T,) -> smoothed target (T,) in spikes/frame (frames at fs; sigma in seconds)."""
    if kind == "gauss":
        return gaussian_filter1d(spikes.astype(np.float64), smoothing_s * fs).astype(np.float32)
    if kind == "causal":
        k = causal_kernel(smoothing_s, fs)
        return convolve(spikes.astype(np.float64), k, mode="same").astype(np.float32)
    raise ValueError(kind)


@dataclass
class Rec:
    i: int
    ds: str
    group: str
    split: str
    part: str
    n: int
    nu: float
    fs_native: float
    n_spikes: int


class Store:
    """Flat GPU storage for a set of recordings."""

    def __init__(self, recs, x, spikes, targets, device):
        self.recs = recs
        self.device = device
        self.lens = torch.tensor([len(a) for a in x])
        self.starts = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), self.lens]), 0)[:-1].to(device)
        self.lens = self.lens.to(device)
        self.x = torch.from_numpy(np.concatenate(x)).to(device)
        self.s = torch.from_numpy(np.concatenate(spikes)).to(device)
        self.targets = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in targets.items()}
        self.nu = torch.tensor([r.nu for r in recs], dtype=torch.float32, device=device)
        self.fs = FS                                           # frame rate of the stored traces (set by load)


def load(split_names, proc=DEFAULT_PROC, device="cuda", smoothing=0.05, kinds=("gauss", "causal")):
    """split_names: iterable of 'train','val','test','external' (or a callable on Rec). The frame rate is the
    manifest's 'fs' (30 for the original files; 60 / 120 for data/preprocess_rates.py outputs; per-record rates
    ('native') are not supported here)."""
    with open(os.path.join(proc, "manifest.json")) as f:
        man = json.load(f)
    fs = float(man.get("fs", FS))
    z = np.load(os.path.join(proc, "traces.npz"))
    recs, xs, ss, tg = [], [], [], {k: [] for k in kinds}
    for r in man["recordings"]:
        want = split_names(r) if callable(split_names) else r["split"] in split_names
        if not want:
            continue
        recs.append(Rec(r["i"], r["ds"], r["group"], r["split"], r["part"], r["n"], r["nu"],
                        r["fs_native"], r["n_spikes_binned"]))
        xs.append(z["x%d" % r["i"]].astype(np.float32))
        s = z["s%d" % r["i"]].astype(np.float32)
        ss.append(s)
        for k in kinds:
            tg[k].append(make_target(s, k, smoothing, fs))
    st = Store(recs, xs, ss, tg, device)
    st.fs = fs
    return st


def add_noise(x, base_nu, target_nu, eps, valid=None, fs=FS):
    """x: (B,T) dF/F, base_nu/target_nu: (B,), eps: (B,T) standard normal.
    Adds CASCADE-style noise (std scaled by sqrt(1+dF/F), Poisson-like) so the 30 Hz
    noise level rises from base_nu to target_nu (quadrature); unchanged if target<=base.
    valid: (B,T) bool, REQUIRED when rows are zero padded. The level is normalised by its median
    over the recording; padding in that median would inflate the noise (ml/test_noise.py)."""
    add = torch.clamp(target_nu ** 2 - base_nu ** 2, min=0.0).sqrt()      # nu units
    sd = add * np.sqrt(fs) / (100.0 * MAD_DIFF)              # nu is per sqrt(Hz): more noise per frame at a higher rate
    lvl = torch.sqrt(torch.clamp(torch.abs(x + 1.0), min=1e-6))
    med = lvl if valid is None else torch.where(valid, lvl, torch.full_like(lvl, float("nan")))
    lvl = lvl / med.nanmedian(dim=1, keepdim=True).values
    return x + sd[:, None] * lvl * eps


class ChunkSampler:
    """Random fixed-length chunks. Datasets are drawn with prob ~ sqrt(total frames)
    so small datasets are not swamped; recordings shorter than the chunk are padded."""

    def __init__(self, store, T=1024, seed=0):
        self.st, self.T = store, T
        self.g = torch.Generator(device=store.device).manual_seed(seed)
        self.cpu = np.random.default_rng(seed)
        ds = sorted({r.ds for r in store.recs})
        n = {d: sum(r.n for r in store.recs if r.ds == d) for d in ds}
        w = np.array([np.sqrt(n[d]) for d in ds])
        w = w / w.sum()
        # recording weight: dataset weight split evenly by frames inside the dataset
        self.p = np.array([w[ds.index(r.ds)] * r.n / n[r.ds] for r in store.recs])
        self.p = self.p / self.p.sum()

    def batch(self, B, nu_lo, nu_hi, kind, delay=0, return_nu=False):
        st, T = self.st, self.T
        idx = torch.from_numpy(self.cpu.choice(len(st.recs), size=B, p=self.p)).to(st.device)
        self.last_idx = idx                                    # the recordings of this batch (ml/o4_algo.py)
        L = st.lens[idx]
        maxoff = torch.clamp(L - T, min=0).float()
        off = (torch.rand(B, generator=self.g, device=st.device) * (maxoff + 1)).long()
        t = torch.arange(T, device=st.device)[None] + off[:, None]
        valid = t < L[:, None]
        pos = st.starts[idx][:, None] + torch.minimum(t, L[:, None] - 1)
        x = st.x[pos] * valid
        tgt = st.targets[kind]
        tp = st.starts[idx][:, None] + torch.clamp(t - delay, min=0)
        # for a delayed target, the index t-d must also be inside the recording
        y = torch.where(valid & (t >= delay), tgt[tp], torch.zeros((), device=st.device))
        mask = valid & (t >= delay)
        lo = torch.full((B,), float(nu_lo), device=st.device)
        tgt_nu = lo + torch.rand(B, generator=self.g, device=st.device) * (nu_hi - nu_lo)
        base = st.nu[idx]
        # never below the native level (noise cannot be removed); nu_hi <= native => clean
        eps = torch.randn(B, T, generator=self.g, device=st.device)
        x = add_noise(x, base, torch.maximum(tgt_nu, base), eps, valid, getattr(st, "fs", FS)) if nu_hi > 0 else x
        return (x, y, mask, torch.maximum(tgt_nu, base)) if return_nu else (x, y, mask)
