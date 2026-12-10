"""Phase E2 (PROMPT_ENSEMBLE.md section 4): scale estimators from the dF/F trace only, against the E1 true scale.

Fixed before any estimator result (EXPERIMENTS.md "Fourth round E2: protocol fixed before results"). Every duration is
in seconds, so the same estimator runs at 30 / 60 / 120 Hz and at the native rate; at 30 Hz (a) equals C3's settings.

Data: every non-test neuron (cell group) of a rate's files (data/preprocess_rates.py; 30 Hz = the original files), its
recordings in order, cut to the first M minutes (M = 1, 2, 5, 20; a neuron with less data uses all it has and the row
records the minutes used). Noise: native, or nu = 2 / 4 / 6 / 8 added with the per-sqrt(Hz) rule at the file's rate
(ml/datasets.add_noise semantics: sd = sqrt(nu^2 - nu_native^2) * sqrt(fs) / (100 * MAD_DIFF), scaled by
sqrt(|1 + dF/F|) normalized by its median), noise seeds 0-2 (generator seed 1000 * i + 100 * nu + seed).

Estimators (each returns a scale, a confident flag and the number of events used):
  (a) event clustering = C3: events with a 3.5 sigma onset after < 1 sigma (sigma = MAD(diff) / MAD_DIFF; Gaussian
      smoothing 1/30 s; baseline = running 8th percentile over 10 s), onsets >= 0.5 s apart, isolated = no other onset
      within +-2 s, amplitude = max over [onset, +1 s] minus the median over [-0.3 s, onset) on the baseline-corrected
      raw trace; mixture of components at 1/2/3 x a with s.d. sqrt((1.2 sigma)^2 + (0.25 k a)^2), EM, a on a log grid;
      confident iff >= 8 isolated events, a >= 2 sigma, >= 5 events in the 1x component and relative s.e. < 0.15.
  (b) fluctuation analysis: per recording the trace minus its mean; autocovariances C(L) and C(2L) at L = max(1,
      round(fs / 30)) frames, pooled over recordings; per-frame decay factor a = (C(2L) / C(L))^(1/L), signal variance
      at lag 0 S = C(L)^2 / C(2L) (exponential extrapolation, so white noise drops out); signal mean M = mean(x) - b,
      b = 8th percentile of the 1/30 s-smoothed trace + 1.405 x its noise s.d.; scale = (S / M) (1 + a), exact for
      Poisson firing and an exponential kernel with instantaneous rise. Assumes random (Poisson) firing: bursts inflate
      S, so the bias against the per-neuron Fano factor (1 s bins, ground truth, evaluation only) is measured.
      Confident iff S > 0, M > 2 x (noise s.d. / sqrt(frames)) and 0 < a < 1.
  (c) step counting: decay-corrected rise over w = max(1, round(0.025 fs)) frames, z[n] = x[n + w] - a^w x[n] (a from
      (b)), steps = local maxima of z above 3.5 sigma_z (sigma_z = MAD(z) / 0.6745), >= w frames apart; step heights
      fitted with (a)'s mixture (1.2 sigma_z, same confidence rule) -> the one-spike step.
  (d) pooled: one scale per pool of neurons from one dataset: (a) and (c) fit the concatenated event / step heights of
      the pool's neurons; (b) takes the median of the neurons' estimates. Pools of 5 and 20 (100 is not possible: the
      largest dataset has 41 usable neurons, results/e1_pools.csv), 50 random pools per dataset and size, neurons with
      a positive true scale only; target = the pool's mean true scale; pooled at 2 and 5 minutes per neuron.
Error: |log(estimate / true scale at the same rate)| per neuron (and per pool), median over neurons / pools.
-> results/e2_neuron.csv.gz (one row per neuron x rate x level x seed x minutes x estimator), results/e2_pool.csv.gz;
   event and step heights for pooling in C:/Users/areeb/sagru-work/e2/heights_<rate>.pkl
usage: python ml/e2_scale.py --rates 30 60 120 native [--procs 16]; python ml/e2_scale.py --pools
"""
import argparse
import csv
import gzip
import json
import os
import pickle
import zlib
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
WORK = r"C:\Users\areeb\sagru-work"
OUTW = os.path.join(WORK, "e2")
DIRS = {"30": "processed", "60": "processed_60", "120": "processed_120", "native": "processed_native"}
MAD_DIFF = 0.6744897501960817 * np.sqrt(2.0)
LEVELS = [None, 2.0, 4.0, 6.0, 8.0]
MINUTES = [1, 2, 5, 20]
SEEDS = [0, 1, 2]
POOLS, N_POOLS = (5, 20), 50


# --------------------------------------------------------------------------------------------------------------- data
def neurons(rate):
    d = os.path.join(WORK, DIRS[rate])
    man = json.load(open(os.path.join(d, "manifest.json")))
    out = {}
    for r in man["recordings"]:
        if r["split"] != "test":
            fs = 30.0 if rate == "30" else float(r["fs"])
            out.setdefault(r["group"], []).append(dict(i=r["i"], ds=r["ds"], split=r["split"], nu=r["nu"], fs=fs))
    return out


def noisy(x, fs, nu0, nu, seed, i):
    if nu is None or nu <= nu0:
        return x
    g = np.random.default_rng(1000 * i + int(100 * nu) + seed)
    sd = np.sqrt(nu ** 2 - nu0 ** 2) * np.sqrt(fs) / (100.0 * MAD_DIFF)
    lvl = np.sqrt(np.clip(np.abs(x + 1.0), 1e-6, None))
    return x + sd * lvl / np.median(lvl) * g.standard_normal(len(x))


def cut(segs, minutes):
    out, left = [], minutes * 60.0
    for x, s, fs in segs:
        if left <= 0:
            break
        n = min(len(x), int(round(left * fs)))
        if n >= int(4 * fs):
            out.append((x[:n], s[:n], fs))
        left -= n / fs
    return out


# ---------------------------------------------------------------------------------------------------------- estimators
def mixture(A, sig):
    A = A[A > 0]
    n = len(A)
    if n < 8 or sig <= 0:
        return np.nan, False, n
    sa = 1.2 * sig
    best = (-np.inf, np.nan, 0.0)
    for a in np.geomspace(0.5 * sig, 50 * sig, 120):
        mu = np.array([a, 2 * a, 3 * a])
        sd = np.sqrt(sa ** 2 + (0.25 * mu) ** 2)
        w = np.full(3, 1 / 3)
        for _ in range(30):
            lik = w * np.exp(-0.5 * ((A[:, None] - mu) / sd) ** 2) / sd
            post = lik / np.clip(lik.sum(1, keepdims=True), 1e-300, None)
            w = np.clip(post.mean(0), 1e-6, None)
            w /= w.sum()
        ll = float(np.log(np.clip((w * np.exp(-0.5 * ((A[:, None] - mu) / sd) ** 2) / sd).sum(1), 1e-300, None)).sum())
        if ll > best[0]:
            best = (ll, a, float(post[:, 0].sum()))
    a, n1 = best[1], best[2]
    rse = np.sqrt(sa ** 2 + (0.25 * a) ** 2) / (a * np.sqrt(max(n1, 1e-9)))
    return float(a), bool(a >= 2 * sig and n1 >= 5 and rse < 0.15), n


def iso_events(x, fs):
    """(isolated amplitudes, sigma) with C3's rules, durations in seconds."""
    sig = np.median(np.abs(np.diff(x))) / MAD_DIFF
    sm = gaussian_filter1d(x, fs / 30.0)
    base = percentile_filter(sm, 8, size=max(3, int(round(10 * fs))), mode="nearest")
    d, xb = sm - base, x - base
    hi, lo = d >= 3.5 * sig, d < 1.0 * sig
    on, armed, last, disarm, gap = [], True, -10 ** 9, 0, int(round(0.5 * fs))
    for t in np.nonzero(hi[1:] & ~hi[:-1])[0] + 1:          # upward 3.5 sigma crossings (C1 / C3 loop, same order)
        if not armed and lo[disarm:t].any():                 # re-armed once d fell below 1 sigma after the last disarm
            armed = True
        if armed:
            if t - last >= gap:                               # merge rule against the last kept onset
                on.append(t)
                last = t
            armed = False
            disarm = t
    on = np.array(on, int)
    pre_n, seg_n, iso_n = int(round(0.3 * fs)), int(round(1.0 * fs)), int(round(2.0 * fs))
    amp = np.array([xb[t:t + seg_n].max() - (np.median(xb[max(0, t - pre_n):t]) if t > 0 else 0.0) for t in on])
    iso = np.array([((on > t - iso_n) & (on < t + iso_n)).sum() == 1 for t in on], bool) if len(on) else np.zeros(0, bool)
    return (amp[iso] if len(on) else np.zeros(0)), sig


def acov(segs, L):
    num = {L: 0.0, 2 * L: 0.0}
    cnt = {L: 0, 2 * L: 0}
    for x, _, _ in segs:
        y = x - x.mean()
        for m in (L, 2 * L):
            if len(y) > m:
                num[m] += float(y[:-m] @ y[m:])
                cnt[m] += len(y) - m
    return (num[L] / cnt[L] if cnt[L] else np.nan), (num[2 * L] / cnt[2 * L] if cnt[2 * L] else np.nan)


def decay(segs, fs):
    L = max(1, int(round(fs / 30.0)))
    c1, c2 = acov(segs, L)
    if not (c1 > 0 and c2 > 0 and c2 < c1):
        return np.nan, c1, c2
    return (c2 / c1) ** (1.0 / L), c1, c2


def est_a(segs):
    A, sigs = [], []
    for x, _, fs in segs:
        a, sig = iso_events(x, fs)
        A.append(a)
        sigs.append(sig)
    A = np.concatenate(A) if A else np.zeros(0)
    sig = float(np.median(sigs)) if sigs else 0.0
    q, conf, n = mixture(A, sig)
    return q, conf, n, A, sig


def est_b(segs):
    if not segs:
        return np.nan, False, 0
    fs = segs[0][2]
    a, c1, c2 = decay(segs, fs)
    if not a == a:
        return np.nan, False, 0
    S = c1 ** 2 / c2
    Ms, nfr, sds = [], 0, []
    for x, _, f in segs:
        sig = np.median(np.abs(np.diff(x))) / MAD_DIFF
        g = f / 30.0
        sm = gaussian_filter1d(x, g)
        sd_sm = sig / np.sqrt(2 * np.sqrt(np.pi) * g) if g > 0.5 else sig
        b = np.percentile(sm, 8) + 1.405 * sd_sm
        Ms.append((x.mean() - b) * len(x))
        nfr += len(x)
        sds.append(sig)
    M = sum(Ms) / nfr
    q = S / M * (1 + a) if M > 0 else np.nan
    conf = bool(S > 0 and M > 2 * np.median(sds) / np.sqrt(nfr) and 0 < a < 1 and q == q and q > 0)
    return float(q), conf, nfr


def steps(segs):
    if not segs:
        return np.zeros(0), 0.0
    fs = segs[0][2]
    a, _, _ = decay(segs, fs)
    if not a == a:
        return np.zeros(0), 0.0
    w = max(1, int(round(0.025 * fs)))
    H, sz = [], []
    zs = []
    for x, _, _ in segs:
        z = x[w:] - a ** w * x[:-w]
        zs.append(z)
    zall = np.concatenate(zs)
    s = float(np.median(np.abs(zall - np.median(zall))) / 0.6745)
    for z in zs:
        thr = 3.5 * s
        cand = np.nonzero((z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:]) & (z[1:-1] > thr))[0] + 1
        last = -10 ** 9
        for t in cand:
            if t - last >= w:
                H.append(z[t])
                last = t
            elif z[t] > H[-1]:
                H[-1] = z[t]
                last = t
    return np.array(H), s


def est_c(segs):
    H, s = steps(segs)
    q, conf, n = mixture(H, s)
    return q, conf, n, H, s


def fano(segs):
    c = []
    for _, sp, fs in segs:
        k = int(round(fs))
        n = len(sp) // k
        if n:
            c.append(sp[:n * k].reshape(n, k).sum(1))
    c = np.concatenate(c) if c else np.zeros(0)
    return float(c.var() / c.mean()) if len(c) > 1 and c.mean() > 0 else np.nan


# ------------------------------------------------------------------------------------------------------------- runner
def work(job):
    rate, group, recs = job
    d = os.path.join(WORK, DIRS[rate])
    z = np.load(os.path.join(d, "traces.npz"))
    raw = [(z["x%d" % r["i"]].astype(np.float64), z["s%d" % r["i"]].astype(np.float64), r["fs"], r["nu"], r["i"]) for r in recs]
    rows, heights = [], {}
    for nu in LEVELS:
        lv = "native" if nu is None else "nu%g" % nu
        for seed in (SEEDS if nu is not None else [0]):
            # ml/metrics.predict drop rule: at a raised level, recordings already at or above it are left out
            segs_all = [(noisy(x, fs, nu0, nu, seed, i), s, fs) for x, s, fs, nu0, i in raw if nu is None or nu0 < nu]
            if not segs_all:
                continue
            for M in MINUTES:
                segs = cut(segs_all, M)
                if not segs:
                    continue
                used = sum(len(x) / fs for x, _, fs in segs) / 60
                fa = fano(segs)
                qa, ca, na, A, sa = est_a(segs)
                qb, cb, nb = est_b(segs)
                qc, cc, nc, H, sc = est_c(segs)
                base = dict(rate=rate, ds=recs[0]["ds"], group=group, split=recs[0]["split"], level=lv, seed=seed, minutes=M,
                            minutes_used=round(used, 2), fano=round(fa, 3) if fa == fa else "")
                for est, q, c, n in (("a", qa, ca, na), ("b", qb, cb, nb), ("c", qc, cc, nc)):
                    rows.append(dict(base, estimator=est, scale=round(q, 5) if q == q else "", confident=int(c), n_events=n))
                heights[(lv, seed, M)] = (A.astype(np.float32), float(sa), H.astype(np.float32), float(sc), qb if cb else np.nan)
    return rows, (rate, group, heights)


FIELDS = ["rate", "ds", "group", "split", "level", "seed", "minutes", "minutes_used", "fano", "estimator", "scale", "confident", "n_events"]


def run(rates, procs):
    os.makedirs(OUTW, exist_ok=True)
    out = os.path.join(RES, "e2_neuron.csv.gz")
    with gzip.open(out, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for rate in rates:
            jobs = [(rate, g, recs) for g, recs in sorted(neurons(rate).items())]
            allh = {}
            with Pool(procs) as p:
                for k, (rows, (_, g, h)) in enumerate(p.imap_unordered(work, jobs, chunksize=1)):
                    w.writerows(rows)
                    allh[g] = h
                    if (k + 1) % 50 == 0:
                        print("rate %s: %d / %d neurons" % (rate, k + 1, len(jobs)), flush=True)
            pickle.dump(allh, open(os.path.join(OUTW, "heights_%s.pkl" % rate), "wb"))
            print("rate %s done" % rate, flush=True)


POOL_MINUTES = (2, 5)


def pool_job(job):
    rate, ds, gs, true = job
    H = pickle.load(open(os.path.join(OUTW, "heights_%s.pkl" % rate), "rb"))
    rng = np.random.default_rng(zlib.crc32(("%s|%s" % (rate, ds)).encode()))
    rows = []
    for P in POOLS:
        if len(gs) < P:
            continue
        picks = [rng.choice(gs, P, replace=False) for _ in range(N_POOLS if len(gs) > P else 1)]
        keys = sorted({k for g in gs for k in H[g] if k[2] in POOL_MINUTES})
        for k in keys:
            lv, seed, M = k
            for j, pk in enumerate(picks):
                if any(k not in H[g] for g in pk):
                    continue
                tr = float(np.mean([true[g] for g in pk]))
                A = np.concatenate([H[g][k][0] for g in pk])
                qa, ca, _ = mixture(A.astype(np.float64), float(np.median([H[g][k][1] for g in pk])))
                C = np.concatenate([H[g][k][2] for g in pk])
                qc, cc, _ = mixture(C.astype(np.float64), float(np.median([H[g][k][3] for g in pk])))
                qbs = np.array([H[g][k][4] for g in pk], float)
                qb = float(np.nanmedian(qbs)) if np.isfinite(qbs).sum() >= max(2, P // 2) else np.nan
                for est, q, c in (("a", qa, ca), ("b", qb, qb == qb), ("c", qc, cc)):
                    rows.append(dict(rate=rate, ds=ds, pool_size=P, pool=j, level=lv, seed=seed, minutes=M, estimator=est,
                                     scale=round(q, 5) if q == q else "", confident=int(bool(c)), true=round(tr, 5),
                                     err=round(abs(np.log(q / tr)), 4) if q == q and q > 0 else ""))
    return rows


def pools(procs=16):
    """(d): pooled estimates from the saved heights / per-neuron (b) estimates; minutes 2 and 5 per neuron."""
    import pandas as pd
    ts = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    ts["sta"] = pd.to_numeric(ts.sta_amp, errors="coerce")
    jobs = []
    for rate in DIRS:
        p = os.path.join(OUTW, "heights_%s.pkl" % rate)
        if not os.path.exists(p):
            continue
        H = pickle.load(open(p, "rb"))
        t = ts[(ts.rate.astype(str) == rate) & (ts.sta > 0)].set_index("group")
        byds = {}
        for g in H:
            if g in t.index:
                byds.setdefault(t.loc[g, "ds"], []).append(g)
        for ds, gs in sorted(byds.items()):
            if len(gs) >= min(POOLS):
                jobs.append((rate, ds, sorted(gs), {g: float(t.loc[g, "sta"]) for g in gs}))
    rows = []
    with Pool(procs) as p:
        for k, r in enumerate(p.imap_unordered(pool_job, jobs, chunksize=1)):
            rows += r
            print("pool job %d / %d" % (k + 1, len(jobs)), flush=True)
    with gzip.open(os.path.join(RES, "e2_pool.csv.gz"), "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", nargs="+", default=list(DIRS))
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--pools", action="store_true")
    a = ap.parse_args()
    if a.pools:
        pools(a.procs)
    else:
        run(a.rates, a.procs)


if __name__ == "__main__":
    main()
