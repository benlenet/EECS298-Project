"""Integer-only reference of the streaming GRU. The C++ kernel must match it bit for bit.

Equations (PyTorch GRU, reset after W_hn*h), with every rounding point explicit:
    a_r = Q_p(W_ir x + W_hr h + b_r)                 b_r = b_ir + b_hr
    a_z = Q_p(W_iz x + W_hz h + b_z)                 b_z = b_iz + b_hz
    u   = Q_u(W_hn h + b_hn)
    a_n = Q_p(W_in x + b_in + sigma(a_r) * u)
    n   = tanh(a_n),  z = sigma(a_z)                 tables, see gen_luts.py
    h'  = Q_h(n + z * (h - n))
    o   = Q_p(w_o . h' + b_o)
    y   = Q_y(max(o, 0))                             out = "relu"
    y   = Q_y(max(o, 0) + ln(1 + exp(-|o|)))         out = "softplus"
Q_* is AP_RND_CONV + AP_SAT. Accumulators are exact (checked bound below, see `acc_report`).
Biases are stored with the accumulator's fraction bits.

Matrix products use float64 BLAS on integer values: exact because every partial sum stays
below 2**53 (asserted from the weights).
"""
from dataclasses import dataclass

import numpy as np

from fxp import Fmt, from_float, quant, to_float
from gen_luts import Table


@dataclass(frozen=True)
class Spec:
    x: Fmt = Fmt(16, 6)                              # input dF/F (max 24 in val)
    w: Fmt = Fmt(12, 3)                              # all weights
    h: Fmt = Fmt(16, 2)                              # state and tanh output
    g: Fmt = Fmt(12, 1, False)                       # sigmoid output; must hold exactly 1.0
    p: Fmt = Fmt(14, 4)                              # pre-activations
    u: Fmt = Fmt(16, 6)                              # W_hn h + b_hn
    y: Fmt = Fmt(16, 4, False)                       # output rate, spikes/frame
    sig_range: int = 8
    tanh_range: int = 4
    n_half: int = 512                                # entries per half table
    out: str = "softplus"

    @property
    def f_acc(self):
        return self.w.f + max(self.x.f, self.h.f)


class FixedGRU:
    def __init__(self, sd, spec=Spec()):
        """sd: float arrays W_ih (3H,D), W_hh (3H,H), b_ih, b_hh (3H), w_o (H), b_o scalar.
        Row order r, z, n as in torch.nn.GRU."""
        s = self.spec = spec
        assert s.g.f >= 1 and (1 << s.g.f) <= s.g.hi, "gate format must represent 1.0"
        H = self.H = sd["W_hh"].shape[1]
        self.D = sd["W_ih"].shape[1]
        self.Wi, self.Wh = from_float(sd["W_ih"], s.w), from_float(sd["W_hh"], s.w)
        self.wo = from_float(sd["w_o"], s.w)
        wide = Fmt(48, 48 - s.f_acc)
        bi, bh = np.asarray(sd["b_ih"], float), np.asarray(sd["b_hh"], float)
        self.b = from_float(np.concatenate([(bi + bh)[:2 * H], bi[2 * H:]]), wide)
        self.bhn = from_float(bh[2 * H:], wide)
        self.bo = from_float(np.asarray(sd["b_o"], float).reshape(1), Fmt(48, 48 - (s.w.f + s.h.f)))
        self.sig = Table("sigmoid", s.sig_range, s.n_half, s.g)
        self.tanh = Table("tanh", s.tanh_range, s.n_half, s.h)
        self.sp = Table("softplus", 8, s.n_half, s.y)
        self.sat = {k: [0] for k in ("x", "p", "u", "h", "y")}
        self.count = 0
        mx = max(np.abs(self.Wi).sum(1).max() * max(-s.x.lo, s.x.hi), np.abs(self.Wh).sum(1).max() * (-s.h.lo))
        assert mx < 2 ** 52, "float64 matrix product would not be exact"

    def acc_report(self):
        """Proven bound on |accumulator|: row sums of |W| times the format limits, plus |bias|."""
        s = self.spec
        shx, shh = s.f_acc - s.w.f - s.x.f, s.f_acc - s.w.f - s.h.f
        bound = (np.abs(self.Wi).sum(1) * (max(-s.x.lo, s.x.hi) << shx) + np.abs(self.Wh).sum(1) * (-s.h.lo << shh))
        bound = bound + np.abs(self.b) + np.concatenate([np.zeros(2 * self.H, np.int64), np.abs(self.bhn)])
        bits = int(np.ceil(np.log2(float(bound.max()) + 1))) + 1
        return dict(bound=float(bound.max()) / (1 << s.f_acc), bits=bits, integer_bits=bits - s.f_acc)

    def step(self, x, h):
        """x (B, D) raw in spec.x, h (B, H) raw in spec.h -> y (B,) raw, h' (B, H) raw."""
        s, H = self.spec, self.H
        xh = (x.astype(np.float64) @ self.Wi.T.astype(np.float64)).astype(np.int64) << (s.f_acc - s.w.f - s.x.f)
        hh = (h.astype(np.float64) @ self.Wh.T.astype(np.float64)).astype(np.int64) << (s.f_acc - s.w.f - s.h.f)
        a = quant(xh[:, :2 * H] + hh[:, :2 * H] + self.b[:2 * H], s.f_acc, s.p, self.sat["p"])
        r, z = self.sig(a[:, :H], s.p.f), self.sig(a[:, H:], s.p.f)
        u = quant(hh[:, 2 * H:] + self.bhn, s.f_acc, s.u, self.sat["u"])
        f_n = max(s.f_acc, s.g.f + s.u.f)
        an = ((xh[:, 2 * H:] + self.b[2 * H:]) << (f_n - s.f_acc)) + ((r * u) << (f_n - s.g.f - s.u.f))
        n = self.tanh(quant(an, f_n, s.p, self.sat["p"]), s.p.f)
        h2 = quant((n << s.g.f) + z * (h - n), s.h.f + s.g.f, s.h, self.sat["h"])
        f_o = s.w.f + s.h.f
        o = quant((h2.astype(np.float64) @ self.wo.astype(np.float64)).astype(np.int64) + self.bo[0], f_o, s.p, self.sat["p"])
        f_y = max(s.p.f, s.y.f)
        t = np.maximum(o, 0) << (f_y - s.p.f)
        if s.out == "softplus":
            t = t + (self.sp(o, s.p.f) << (f_y - s.y.f))
        y = quant(t, f_y, s.y, self.sat["y"])
        self.count += x.shape[0]
        return y, h2

    def quantize_input(self, x):
        v = np.rint(np.asarray(x, float) * (1 << self.spec.x.f))
        self.sat["x"][0] += int(((v < self.spec.x.lo) | (v > self.spec.x.hi)).sum())
        return from_float(x, self.spec.x)

    def run(self, x, h0=None, trace=False):
        """x (B, T) or (B, T, D) float -> y (B, T) raw; optionally all states (B, T, H)."""
        x = np.asarray(x)
        x = x[..., None] if x.ndim == 2 else x
        xr = self.quantize_input(x)
        B, T, _ = xr.shape
        h = np.zeros((B, self.H), np.int64) if h0 is None else h0.copy()
        y = np.empty((B, T), np.int64)
        hs = np.empty((B, T, self.H), np.int64) if trace else None
        for t in range(T):
            y[:, t], h = self.step(xr[:, t], h)
            if trace:
                hs[:, t] = h
        return (y, hs) if trace else y

    def out_float(self, y):
        return to_float(y, self.spec.y.f)


def from_torch(state):
    """State dict of ml.models.nets.Net (family gru) -> float arrays for FixedGRU."""
    f = {k: v.detach().cpu().double().numpy() for k, v in state.items()}
    return dict(W_ih=f["rnn.weight_ih_l0"], W_hh=f["rnn.weight_hh_l0"], b_ih=f["rnn.bias_ih_l0"], b_hh=f["rnn.bias_hh_l0"],
                w_o=f["readout.weight"][0], b_o=f["readout.bias"])


def pad(sd, H2):
    """Zero-pad a model to H2 hidden units (runtime-scalable kernel, K2)."""
    H, D = sd["W_hh"].shape[1], sd["W_ih"].shape[1]
    Wi, Wh = np.zeros((3 * H2, D)), np.zeros((3 * H2, H2))
    bi, bh, wo = np.zeros(3 * H2), np.zeros(3 * H2), np.zeros(H2)
    for g in range(3):
        a, b = slice(g * H, (g + 1) * H), slice(g * H2, g * H2 + H)
        Wi[b], Wh[b, :H], bi[b], bh[b] = sd["W_ih"][a], sd["W_hh"][a], sd["b_ih"][a], sd["b_hh"][a]
    wo[:H] = sd["w_o"]
    return dict(W_ih=Wi, W_hh=Wh, b_ih=bi, b_hh=bh, w_o=wo, b_o=sd["b_o"])
