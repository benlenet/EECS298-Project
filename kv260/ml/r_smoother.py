"""Physics and Bayesian run, R1: a model-based fixed-lag smoother on a calcium grid.

Generative model, per neuron, at the 30 Hz frame rate:
    n_t in {0, 1, 2, 3}             spikes in frame t ("3" stands for 3 or more), Poisson(lam) cut at 3
    u_t = gamma * u_t-1 + n_t        calcium, AR(1), in units of one spike
    F_t = b + A * u_t + noise        noise variance sig^2 * (rho + (1 - rho) * (1 + b + A u)) / (rho + (1 - rho) * (1 + b)):
                                     rho = 0 is the project's shot-noise law (ml/datasets.add_noise), rho = 1 is constant
Not implemented from the brief's list: the Hill nonlinearity (the indicator is linear here) and AR(2). A second
(rise) component was tried on a product grid; at 32 x 8 states it lost accuracy at low noise (r 0.84 against 0.975
on 64 x 16 on its own simulated data), and a grid fine enough for it was too slow for this run. The rise is
approximated by a whole-frame onset shift per indicator family (ml/r_kernels.py).

Inference is exact on a grid: calcium is discretised (class Grid), which makes the model a hidden Markov model with G
states and four transition matrices (one per n).
  forward        filtered state posterior alpha_t and its spike-weighted twin q_t (one pass over time)
  lag_means      m_l(t) = E[n_t | F_1..F_t+l] for l = 0..L, exactly, from B_l(t, .) = p(F_t+1..F_t+l | state at t);
                 the recursion in l is vectorised over all t, so one model gives every delay
  em_stats       the full forward-backward posteriors, reduced to the sums the M step needs
  target_estimate  the estimate of the GRU's target at delay d: sum_k g(k) E[s_(t-d-k) | F_1..F_t], with g the target's
                 Gaussian kernel. Spikes later than t have no data and get the prior mean.
A model spike at index i is an actual spike at i - shift (the indicator's response starts `shift` frames late).

Recordings are cut into overlapping segments (256 new frames after 128 frames of warm-up) that run as one batch on the
GPU; the warm-up frames are discarded. Traces are passed as one flat tensor with per-recording starts and lengths.
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NV = 4                                   # spike classes 0..3
CORE, WARM = 256, 128
T_SEG = CORE + WARM
GAUSS_SIG, GAUSS_RAD = 1.5, 6            # the target's kernel: gaussian_filter1d(sigma = 0.05 s * 30 Hz), truncate 4
MAD = 0.6744897501960817 * math.sqrt(2.0)


def gauss_kernel():
    k = np.exp(-0.5 * (np.arange(-GAUSS_RAD, GAUSS_RAD + 1) / GAUSS_SIG) ** 2)
    return k / k.sum()


class Grid:
    """State space and transitions for one decay gamma.

    The calcium values are 0 and a geometric ladder c_min * gamma ** -(i / sub): one frame of decay moves a value
    exactly `sub` rungs down, so a silent neuron's posterior is not blurred by the grid. Only the frames with spikes
    (value * gamma + n) fall between rungs and are spread linearly over the two neighbours.
    Transition n: state i -> lo[n, i] with weight 1 - w[n, i] and lo[n, i] + 1 with weight w[n, i]."""

    def __init__(self, gamma, c_min=0.02, c_max=None, sub=1, device="cuda"):
        g = float(gamma)
        self.gamma = g
        c_max = min(3.0 / (1.0 - g), 40.0) if c_max is None else c_max
        nr = int(np.ceil(np.log(c_max / c_min) / (-np.log(g) / sub))) + 1
        vals = np.concatenate([[0.0], c_min * g ** (-np.arange(nr) / sub)])
        G = len(vals)
        lo, w = np.zeros((NV, G), np.int64), np.zeros((NV, G), np.float32)
        for n in range(NV):
            x = np.clip(vals * g + n, 0.0, vals[-1])
            i = np.clip(np.searchsorted(vals, x, side="right") - 1, 0, G - 2)
            wt = (x - vals[i]) / (vals[i + 1] - vals[i])
            wt = np.where(np.abs(wt - np.round(wt)) < 1e-6, np.round(wt), wt)   # exact rungs stay exact
            lo[n], w[n] = i, wt
        M = np.zeros((G, NV, G), np.float32)                # M[i, n, j] = p(state j at t | state i at t-1, n_t = n)
        src = np.arange(G)
        for n in range(NV):
            np.add.at(M, (src, n, lo[n]), 1.0 - w[n])
            np.add.at(M, (src, n, lo[n] + 1), w[n])
        self.G, self.vals = G, vals
        self.u = torch.tensor(vals, dtype=torch.float32, device=device)
        self.lo, self.w = torch.tensor(lo, device=device), torch.tensor(w, device=device)
        self.Mcat = torch.tensor(M.reshape(G, NV * G), device=device)


def poisson_pn(lam):
    """(S,) rates -> (S, 4) probabilities of 0, 1, 2 and 3-or-more spikes per frame."""
    lam = lam.clamp(1e-5, 2.0)
    p0 = torch.exp(-lam)
    p1 = p0 * lam
    p2 = p1 * lam / 2.0
    return torch.stack([p0, p1, p2, (1.0 - p0 - p1 - p2).clamp(min=1e-12)], 1)


def emission(x, valid, u, A, b, sig, rho):
    """p(F_t | state) divided by its largest value per frame, (S, T, G), and the log of that divisor (S, T), which the
    log-likelihood needs. Frames outside the recording carry no information."""
    mu = b[:, None, None] + A[:, None, None] * u[None, None, :]
    if rho >= 1.0:
        var = (sig ** 2)[:, None, None].expand_as(mu)
    else:
        var = (sig ** 2)[:, None, None] * (rho + (1.0 - rho) * torch.clamp(1.0 + mu, min=0.05)) \
            / (rho + (1.0 - rho) * torch.clamp(1.0 + b, min=0.05))[:, None, None]
    logp = -0.5 * (x[:, :, None] - mu) ** 2 / var - 0.5 * torch.log(var)
    off = logp.amax(-1, keepdim=True)
    e = torch.exp(logp - off)
    zero = torch.zeros((), device=x.device)
    return torch.where(valid[:, :, None], e, torch.ones((), device=x.device)), torch.where(valid, off[:, :, 0], zero)


def forward(e, gr, pn):
    """alpha (S, T, G); q (S, T, G) with sum_j q = E[n_t | F_1..t]; log of the per-frame normaliser (S, T)."""
    S, T, G = e.shape
    dev = e.device
    nv = torch.arange(NV, device=dev, dtype=e.dtype)
    pn1 = pn * nv[None]
    alpha = torch.full((S, G), 0.5 / G, device=dev)
    alpha[:, 0] += 0.5
    A_, Q_, ll = torch.empty(S, T, G, device=dev), torch.empty(S, T, G, device=dev), torch.empty(S, T, device=dev)
    for t in range(T):
        v = (alpha @ gr.Mcat).view(S, NV, G)
        et = e[:, t]
        a = (v * pn[:, :, None]).sum(1) * et
        q = (v * pn1[:, :, None]).sum(1) * et
        z = a.sum(1, keepdim=True).clamp(min=1e-30)
        alpha = a / z
        A_[:, t], Q_[:, t], ll[:, t] = alpha, q / z, torch.log(z[:, 0])
    return A_, Q_, ll


def back_apply(R, gr, pn):
    """sum_n p(n) sum_j M_n[i, j] R[..., j] for R (S, T, G) or (S, G)."""
    out = torch.zeros_like(R)
    for n in range(NV):
        lo, w = gr.lo[n], gr.w[n]
        term = R.index_select(-1, lo) * (1.0 - w) + R.index_select(-1, lo + 1) * w
        out += term * (pn[:, n, None, None] if R.dim() == 3 else pn[:, n, None])
    return out


def lag_means(A_, Q_, e, gr, pn, L):
    """m (L + 1, S, T): m[l, s, t] = E[n_t | F_1..F_t+l] within the segment."""
    S, T, G = e.shape
    out = torch.empty(L + 1, S, T, device=e.device)
    out[0] = Q_.sum(-1)
    B = torch.ones(S, T, G, device=e.device)
    one = torch.ones(S, 1, G, device=e.device)
    for l in range(1, L + 1):
        R = torch.cat([(e * B)[:, 1:], one], 1)                      # R(t) = e(t+1) * B(t+1)
        B = back_apply(R, gr, pn)
        B = B / B.amax(-1, keepdim=True).clamp(min=1e-30)
        out[l] = (Q_ * B).sum(-1) / (A_ * B).sum(-1).clamp(min=1e-30)
    return out


def em_stats(x, count, A_, Q_, e, gr, pn):
    """Full smoothing. Sums over the frames marked in `count` (S, T): N, sum F, sum F^2, sum E[u], sum E[u^2],
    sum F E[u], sum E[n]; (S, 7)."""
    S, T, G = e.shape
    beta = torch.ones(S, G, device=e.device)
    st = torch.zeros(S, 7, device=e.device, dtype=torch.float64)
    u, u2 = gr.u, gr.u * gr.u
    for t in range(T - 1, -1, -1):
        w = A_[:, t] * beta
        den = w.sum(1, keepdim=True).clamp(min=1e-30)
        g = w / den
        Eu, Euu = (g * u[None]).sum(1).double(), (g * u2[None]).sum(1).double()
        En = ((Q_[:, t] * beta).sum(1) / den[:, 0]).double()
        c = count[:, t].double()
        f = x[:, t].double()
        st += torch.stack([c, c * f, c * f * f, c * Eu, c * Euu, c * f * Eu, c * En], 1)
        beta = back_apply(e[:, t] * beta, gr, pn)
        beta = beta / beta.amax(1, keepdim=True).clamp(min=1e-30)
    return st


def target_estimate(m, lam_mean, d, shift):
    """m (L + 1, S, T) lag means of model spikes -> (S, T) estimate at delay d of the Gaussian-smoothed actual spikes:
    y(t) = sum_k g(k) E[s_(t-d-k) | F_1..t]; actual spike index i is model index i + shift, so the term for k uses model
    lag l = d + k - shift at model index t - l (prior mean when l < 0, lag L when l > L)."""
    L1, S, T = m.shape
    g = gauss_kernel()
    y = torch.zeros(S, T, device=m.device)
    for j, k in enumerate(range(-GAUSS_RAD, GAUSS_RAD + 1)):
        l = d + k - shift
        if l < 0:
            y += float(g[j]) * lam_mean[:, None]
            continue
        src = m[min(l, L1 - 1)]
        if l == 0:
            y += float(g[j]) * src
        else:
            y[:, l:] += float(g[j]) * src[:, :T - l]
            y[:, :l] += float(g[j]) * lam_mean[:, None]
    return y


class Smoother:
    """Runs recordings through the model.

    x: flat tensor of all traces; starts, lens: per recording (R,). par: per-recording tensors A, b, sig, lam (R,),
    gamma (R,) and shift (R,) long. Recordings that share gamma (rounded to 1e-5) and shift run in one batch."""

    def __init__(self, sub=1, L=14, rho=0.0, device="cuda", mem=2.0e9):
        self.sub, self.L, self.rho, self.dev, self.mem = sub, L, rho, device, mem
        self.grids = {}

    def grid(self, gamma):
        key = round(float(gamma), 5)
        if key not in self.grids:
            self.grids[key] = Grid(key, sub=self.sub, device=self.dev)
        return self.grids[key]

    def _segments(self, starts, lens, which):
        """(rec, window start in the flat tensor, window length, first new frame) for the recordings in `which`."""
        rec, a0, n, c0 = [], [], [], []
        st, ln = starts.tolist(), lens.tolist()
        for r in which:
            for cs in range(0, max(ln[r], 1), CORE):
                a = max(cs - WARM, 0)
                rec.append(r)
                a0.append(st[r] + a)
                n.append(min(cs + CORE, ln[r]) - a)
                c0.append(cs - a)
        t = lambda v: torch.tensor(v, device=self.dev, dtype=torch.long)
        return t(rec), t(a0), t(n), t(c0)

    def run(self, x, starts, lens, par, delays=(2, 4, 6, 8), stats=False, want_lags=False, only=None):
        """Returns {d: flat tensor like x}; with stats also the EM sums (R, 7) and log-likelihoods (R,);
        with want_lags also the lag means (L + 1, len(x)). only: optional list of recordings to process."""
        R = len(lens)
        dev = self.dev
        outs = {d: torch.zeros_like(x) for d in delays}
        lags = torch.zeros(self.L + 1, len(x), device=dev) if want_lags else None
        st = torch.zeros(R, 7, device=dev, dtype=torch.float64)
        ll = torch.zeros(R, device=dev, dtype=torch.float64)
        keys = {}
        gam, shf = par["gamma"].tolist(), par["shift"].tolist()
        for r in (range(R) if only is None else only):
            keys.setdefault((round(gam[r], 5), int(shf[r])), []).append(r)
        ar = torch.arange(T_SEG, device=dev)
        nvals = torch.arange(NV, device=dev, dtype=torch.float32)
        for (g, sh), which in keys.items():
            gr = self.grid(g)
            rec, a0, n, c0 = self._segments(starts, lens, which)
            chunk = int(max(8, min(4096, self.mem / (T_SEG * gr.G * 4.0 * 5.0))))
            for i in range(0, len(rec), chunk):
                rc, a, nn, cc = rec[i:i + chunk], a0[i:i + chunk], n[i:i + chunk], c0[i:i + chunk]
                valid = ar[None] < nn[:, None]
                count = valid & (ar[None] >= cc[:, None])
                idx = (a[:, None] + ar[None]).clamp(max=len(x) - 1)
                xs = torch.where(valid, x[idx], torch.zeros((), device=dev))
                pn = poisson_pn(par["lam"][rc])
                e, off = emission(xs, valid, gr.u, par["A"][rc], par["b"][rc], par["sig"][rc], self.rho)
                A_, Q_, l_ = forward(e, gr, pn)
                ll.index_add_(0, rc, ((l_ + off) * count).sum(1).double())
                if stats:
                    st.index_add_(0, rc, em_stats(xs, count, A_, Q_, e, gr, pn))
                if delays or want_lags:
                    m = lag_means(A_, Q_, e, gr, pn, self.L)
                    lam_mean = (pn * nvals[None]).sum(1)
                    for d in delays:
                        outs[d][idx[count]] = target_estimate(m, lam_mean, d, sh)[count]
                    if want_lags:
                        lags[:, idx[count]] = m[:, count]
                del e, A_, Q_
        res = [outs]
        if stats:
            res += [st, ll]
        if want_lags:
            res.append(lags)
        return res[0] if len(res) == 1 else tuple(res)


def m_step(st, group, free, par, a_range=(0.02, 1.5)):
    """One M step from the sums `st` (R, 7). b and sig are per recording; A and lam are shared within `group` (R,) ids.
    free: subset of {"A", "b", "sig", "lam"}. Recordings without data (N = 0) keep their values."""
    N, F, FF, U, UU, FU, En = [st[:, i] for i in range(7)]
    has = N > 0
    N = N.clamp(min=1.0)
    ng = int(group.max()) + 1
    agg = lambda v: torch.zeros(ng, dtype=torch.float64, device=st.device).index_add_(0, group, v)
    A = par["A"].double()
    if "A" in free:
        den = agg(UU - U * U / N)
        A = torch.where(den[group] > 1e-9, (agg(FU - F * U / N) / den.clamp(min=1e-9))[group].clamp(*a_range), A)
    b = torch.where(has, (F - A * U) / N, par["b"].double()) if "b" in free else par["b"].double()
    sig = par["sig"].double()
    if "sig" in free:
        var = (FF - 2 * b * F - 2 * A * FU + 2 * A * b * U + N * b * b + A * A * UU) / N
        sig = torch.where(has, var.clamp(min=1e-6).sqrt(), sig)
    lam = par["lam"].double()
    if "lam" in free:
        cnt = agg(torch.where(has, N, torch.zeros_like(N)))
        lam = torch.where(cnt[group] > 0, (agg(En) / cnt.clamp(min=1.0))[group].clamp(1e-4, 1.5), lam)
    return dict(par, A=A.float(), b=b.float(), sig=sig.float(), lam=lam.float())


def init_params(x, starts, lens, gamma, shift, A, lam):
    """Starting values from the traces alone: baseline = 15th percentile, noise from the median frame difference.
    gamma, shift, A, lam: scalars or per-recording sequences."""
    dev = x.device
    R = len(lens)
    b, sig = torch.zeros(R, device=dev), torch.zeros(R, device=dev)
    for r, (a, n) in enumerate(zip(starts.tolist(), lens.tolist())):
        v = x[a:a + n]
        b[r] = torch.quantile(v[:200000], 0.15)
        sig[r] = ((v[1:] - v[:-1]).abs().median() / MAD).clamp(min=1e-3) if n > 2 else 0.1
    full = lambda v, dt: (torch.full((R,), v, device=dev, dtype=dt) if np.isscalar(v) else torch.as_tensor(v, device=dev, dtype=dt))
    return dict(gamma=full(gamma, torch.float32), shift=full(shift, torch.long), A=full(A, torch.float32), b=b, sig=sig,
                lam=full(lam, torch.float32))


def fit(sm, x, starts, lens, par, group, free, iters, only=None):
    """EM. Returns the parameters and the log-likelihood per recording of the last E step."""
    ll = None
    for _ in range(iters):
        _, st, ll = sm.run(x, starts, lens, par, delays=(), stats=True, only=only)
        par = m_step(st, group, free, par)
    return par, ll
