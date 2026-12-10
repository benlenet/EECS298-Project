"""R1 step 3: the smoother on data simulated from its own generative model (PROMPT_PHYSICS.md section 4.3).

    python ml/r_smoother_test.py            -> results/r1_smoother_sim.csv, printed table

The simulation is the continuous model (no grid): Poisson spikes per frame (not cut at 3), the exact AR(1) recursion,
shot-noise variance. 48 neurons of 6,000 frames per condition. Checks, for a fast (0.6 s) and a slow (1.6 s) decay:
  1. with the true parameters: r between the estimate at delay d and the Gaussian-smoothed true spikes (the GRU's
     target) and the count bias, for three noise levels and d = 0, 2, 4, 8; r must rise with d and fall with noise
  2. grid convergence: a grid with twice the rungs must give the same numbers
  3. calibration: the sum of E[n] from full smoothing and from the lag-14 estimate against the true spike count
  4. self-calibration (EM on the trace alone) from four wrong starting amplitudes, on Poisson and on bursty firing:
     does it find the true amplitude, and does the likelihood pick the right start?
"""
import csv
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_smoother as S  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "r1_smoother_sim.csv")
BURN = 64


def simulate(R, T, gamma, A, b, sig, lam, seed, bursty=False):
    rng = np.random.default_rng(seed)
    if bursty:                                              # rate switches between quiet (0.3 lam) and bursts (8 lam)
        state = np.zeros((R, T), bool)
        s = np.zeros(R, bool)
        for t in range(T):
            s = np.where(s, rng.random(R) > 0.05, rng.random(R) < 0.005)
            state[:, t] = s
        n = rng.poisson(np.where(state, 8 * lam, 0.3 * lam))
    else:
        n = rng.poisson(lam, (R, T))
    u = np.zeros((R, T))
    v = np.zeros(R)
    for t in range(T):
        v = v * gamma + n[:, t]
        u[:, t] = v
    mu = b + A * u
    x = mu + sig * np.sqrt(np.clip(1 + mu, 0.05, None) / (1 + b)) * rng.standard_normal((R, T))
    return n.astype(np.float32), x.astype(np.float32)


def score(y, n, d):
    """Median over neurons of r(y(t), target(t - d)) and the pooled count bias."""
    rs, num, den = [], 0.0, 0.0
    for yi, ni in zip(y, n):
        tg = gaussian_filter1d(ni.astype(np.float64), S.GAUSS_SIG)
        p, t = yi[BURN + d:], (tg[BURN:len(tg) - d] if d else tg[BURN:])
        rs.append(np.corrcoef(p, t)[0, 1])
        num += (p - t).sum()
        den += t.sum()
    return float(np.median(rs)), float(num / den)


def main():
    dev = "cuda"
    rows = []
    R, T = 48, 6000
    starts = torch.arange(R, device=dev) * T
    lens = torch.full((R,), T, device=dev)
    grp = torch.arange(R, device=dev)
    t0 = time.time()
    for tau in (0.6, 1.6):
        name = "tau %.1f s" % tau
        gam = float(np.exp(-1 / (30 * tau)))
        for sig in (0.03, 0.1, 0.3):
            n, x = simulate(R, T, gam, A=0.2, b=0.0, sig=sig, lam=0.04, seed=1)
            xf = torch.tensor(x.reshape(-1), device=dev)
            res = {}
            for gname, sub in (("default", 1), ("double", 2)):
                sm = S.Smoother(sub=sub, L=14, rho=0.0, device=dev)
                par = S.init_params(xf, starts, lens, gam, 0, 0.2, 0.04)
                par["b"], par["sig"] = torch.zeros(R, device=dev), torch.full((R,), sig, device=dev)
                outs, st, ll, lags = sm.run(xf, starts, lens, par, delays=(0, 2, 4, 8), stats=True, want_lags=True)
                res[gname] = outs
                for d in (0, 2, 4, 8):
                    r, bias = score(outs[d].view(R, T).cpu().numpy(), n, d)
                    rows.append(dict(decay=name, check="true parameters", grid=gname, states=sm.grid(gam).G, sigma=sig, delay=d, r=round(r, 4),
                                     bias=round(bias, 4)))
                if gname == "default":
                    lg = lags.view(-1, R, T)
                    rows.append(dict(decay=name, check="calibration: sum of E[n], full smoothing / true (all frames); lag 14 / true (frames 64 to T - 64)",
                                     grid=gname, states=sm.grid(gam).G, sigma=sig,
                                     note="%.0f / %.0f; %.0f / %.0f" % (float(st[:, 6].sum()), n.sum(), float(lg[14, :, 64:-64].sum()), n[:, 64:-64].sum())))
            rows.append(dict(decay=name, check="grid convergence: largest and mean |default - double| of the estimate (spikes per frame)", sigma=sig,
                             note="%.4f, %.5f" % (max(float((res["default"][d] - res["double"][d]).abs().max()) for d in (0, 2, 4, 8)),
                                                  float(np.mean([float((res["default"][d] - res["double"][d]).abs().mean()) for d in (0, 2, 4, 8)])))))
        for firing in ("poisson", "bursty"):
            n, x = simulate(R, T, gam, A=0.25, b=0.05, sig=0.1, lam=0.04, seed=2, bursty=firing == "bursty")
            xf = torch.tensor(x.reshape(-1), device=dev)
            sm = S.Smoother(L=14, rho=0.0, device=dev)
            best = None
            for a0 in (0.08, 0.16, 0.32, 0.64):                      # none of the starts is the true amplitude 0.25
                p0 = S.init_params(xf, starts, lens, gam, 0, a0, 0.02)
                p1, ll = S.fit(sm, xf, starts, lens, p0, grp, {"A", "b", "sig", "lam"}, 10)
                rows.append(dict(decay=name, check="self-calibration, %s firing, start A = %.2f: median A / b / sigma / rate (true 0.25 / 0.05 / 0.1 / %.4f)"
                                 % (firing, a0, float(n.mean())), sigma=0.1,
                                 note="%.3f / %.3f / %.3f / %.4f; A 10th-90th percentile %.3f-%.3f; log-likelihood per frame %.4f"
                                 % (float(p1["A"].median()), float(p1["b"].median()), float(p1["sig"].median()), float(p1["lam"].median()),
                                    float(p1["A"].quantile(0.1)), float(p1["A"].quantile(0.9)), float(ll.mean()) / T)))
                if best is None:
                    best = (p1, ll)
                else:
                    better = ll > best[1]
                    best = ({k: torch.where(better, p1[k], best[0][k]) for k in p1}, torch.maximum(ll, best[1]))
            par = best[0]
            outs = sm.run(xf, starts, lens, par, delays=(4, 8))
            r4, b4 = score(outs[4].view(R, T).cpu().numpy(), n, 4)
            r8, b8 = score(outs[8].view(R, T).cpu().numpy(), n, 8)
            rows.append(dict(decay=name, check="self-calibration, %s firing, start chosen per neuron by likelihood: median A (true 0.25)" % firing, sigma=0.1,
                             note="%.3f; 10th-90th percentile %.3f-%.3f; with these parameters r / bias at d = 4: %.4f / %+.3f, at d = 8: %.4f / %+.3f"
                             % (float(par["A"].median()), float(par["A"].quantile(0.1)), float(par["A"].quantile(0.9)), r4, b4, r8, b8)))
        print("%s done (%.0f s)" % (name, time.time() - t0), flush=True)
    keys = ["decay", "check", "grid", "states", "sigma", "delay", "r", "bias", "note"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in keys))


if __name__ == "__main__":
    main()
