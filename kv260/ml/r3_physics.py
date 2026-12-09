"""Physics and Bayesian run, R3b: the physics-consistency (reconstruction) loss.

The model's output at frame t estimates the Gaussian-smoothed spikes at t - d. Convolved with the single-spike response
of the recording's indicator family (results/r_kernels.json: fitted on the EXC training cell groups, lags -2..59), those
spikes should reproduce the observed trace. Because the output is smoothed with the target's Gaussian, the observed
trace is smoothed with the same Gaussian before the comparison.

    loss = mean over scored frames of (a * (K * s_est) - (g * x) - offset)^2 / var(g * x)

offset: the mean difference over the chunk's scored frames (the baseline is free); var: per chunk, floored. Frames
without full support of the kernel, the burn-in and padding are not scored. The loss needs no ground-truth spikes.
Two forms:
  fixed   a = 1: the family's amplitude is imposed (the brief's wording). A check on training chunks showed that the
          true spikes do not minimise this form: cells differ from their family's amplitude by a factor of 2 to 3, and
          on traces without added noise the true target scores worse than an all-zero output (1.16 against 0.96).
  gain    a = the least-squares gain of the chunk (not below 0): only the shape and timing of the response are checked,
          the amplitude of each cell is free.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402
import r_smoother as S  # noqa: E402
from r_kernels import family_of  # noqa: E402


class Recon:
    def __init__(self, train, mode="fixed"):
        self.mode = mode
        k = json.load(open(os.path.join(R.RES, "r_kernels.json")))
        self.lags = k["lags"]                                   # -2 .. 59
        fams = sorted(k["families"])
        with open(os.path.join(R.DEFAULT_PROC, "manifest.json")) as f:
            names = {r["i"]: r["dataset"] for r in json.load(f)["recordings"]}
        dev = train.device
        fid = []
        for rec in train.recs:
            fam = family_of(names[rec.i])
            fid.append(fams.index(fam if fam in k["families"] else "all"))
        self.fid = torch.tensor(fid, device=dev)
        # conv weight m <-> lag (pre - m), so that out[t] = sum_lag K[lag] * s[t - lag]
        self.pre, self.post = self.lags[-1], -self.lags[0]
        K = np.array([k["families"][f]["fir"][::-1] for f in fams], np.float32)
        self.K = torch.tensor(K.copy(), device=dev)             # (families, 62), index m = lag 59 - m
        self.g = torch.tensor(S.gauss_kernel().astype(np.float32), device=dev)[None, None]

    def __call__(self, out, x, mask, idx, d):
        B, T = out.shape
        s = torch.zeros_like(out)
        s[:, :T - d] = out[:, d:]                               # estimated smoothed spikes on the trace's time axis
        w = self.K[self.fid[idx]][:, None, :]                   # (B, 1, 62)
        pred = F.conv1d(F.pad(s[None], (self.pre, self.post)), w, groups=B)[0]
        xs = F.conv1d(x[:, None], self.g, padding=S.GAUSS_RAD)[:, 0]
        m = mask.clone()
        m[:, :R.RECIPE["burn"] + self.pre] = False
        m[:, T - d - self.post - S.GAUSS_RAD:] = False
        mf = m.float()
        n = mf.sum(1).clamp(min=1.0)
        xm = (xs * mf).sum(1, keepdim=True) / n[:, None]
        var = (((xs - xm) * mf) ** 2).sum(1) / n
        if self.mode == "gain":
            pm = (pred * mf).sum(1, keepdim=True) / n[:, None]
            pc, xc = (pred - pm) * mf, (xs - xm) * mf
            a = ((pc * xc).sum(1) / (pc * pc).sum(1).clamp(min=1e-8)).clamp(min=0.0)
            pred = a[:, None] * pred
        off = ((pred - xs) * mf).sum(1, keepdim=True) / n[:, None]
        err = (((pred - xs - off) * mf) ** 2).sum(1) / n
        keep = (mf.sum(1) > 64).float()
        return ((err / var.clamp(min=1e-3)) * keep).sum() / keep.sum().clamp(min=1.0)
