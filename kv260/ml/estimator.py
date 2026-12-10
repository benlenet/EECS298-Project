"""Streaming noise estimators nu-hat per neuron (Phase 3, section 8.2.5). Validation split only.

nu = 100 * median|x_t - x_{t-1}| / sqrt(30), estimated online from the 30 Hz input. Methods:
  exact  sliding median of the last W frame differences (the quantity the others approximate)
  hist   48 log-spaced bins of |diff|, all halved every W/4 frames, median read off the bins
  ema    clipped mean |diff| (clip at 4 x the running value) times the Gaussian median/mean ratio
  p2     P^2 median estimator (five markers), restarted every W frames; holds the last finished value

Evaluation on recordings with native nu < 3 and at least 60 s: the trace is kept native (true
band low) or raised to nu = 4 (mid) or 8 (high), so the true band is known. After one window:
accuracy = fraction of frames whose nu-hat falls in the true band. Step test: nu 2 -> 6 and
6 -> 2 at a random time near mid recording (recordings >= 120 s). lag = frames from the step until
nu-hat stays inside the new band for 2 s (inf if never); flicker = fraction of later frames that
leave the band again. The step time is random so that it does not align with window restarts.
Caution: 30 Hz nu-hat reads low on recordings upsampled from below 30 Hz, so on native traces the
low band is recovered, but a "true" native nu above 3 could not be checked this way.
"""
import json
import os

import numpy as np

from datasets import FS, MAD_DIFF, load

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase3_estimator.json")
BANDS = (3.0, 5.0)                        # low <= 3 < mid <= 5 < high
K = 100.0 / np.sqrt(FS)
EMA_FIX = 0.6745 / 0.7979                 # median / mean of |Gaussian difference|
WARM = 60                                 # frames before any estimate is reported


def band(v):
    return np.digitize(v, BANDS)          # 0 low, 1 mid, 2 high


def diffs(x):
    return np.abs(np.diff(x, prepend=x[0]))


class Exact:
    def __init__(self, W):
        self.W = W

    def run(self, x):
        d, out = diffs(x), np.full(len(x), np.nan)
        for t in range(WARM, len(x), 15):                      # recomputed every 0.5 s, held in between
            out[t:t + 15] = np.median(d[max(0, t + 1 - self.W):t + 1])
        return K * out


class Hist:
    def __init__(self, W, bins=48):
        self.W, self.edges = W, np.geomspace(1e-4, 10.0, bins + 1)

    def run(self, x):
        edges, b = self.edges, np.clip(np.digitize(diffs(x), self.edges) - 1, 0, len(self.edges) - 2)
        cnt, out, period = np.zeros(len(edges) - 1), np.full(len(x), np.nan), max(1, self.W // 4)
        for t, i in enumerate(b):
            cnt[i] += 1
            if t % period == period - 1:
                cnt *= 0.5
            if t >= WARM:
                c = np.cumsum(cnt)
                j = int(np.searchsorted(c, c[-1] / 2))
                below = c[j - 1] if j else 0.0
                f = min(max((c[-1] / 2 - below) / max(cnt[j], 1e-9), 0.0), 1.0)
                out[t] = edges[j] * (edges[j + 1] / edges[j]) ** f
        return K * out


class Ema:
    def __init__(self, W, clip=4.0):
        self.a, self.clip = 2.0 / (W + 1), clip

    def run(self, x):
        d, out = diffs(x), np.full(len(x), np.nan)
        m = float(np.mean(d[1:31])) + 1e-6
        for t, v in enumerate(d):
            m += self.a * (min(v, self.clip * m) - m)
            if t >= WARM:
                out[t] = m
        return K * EMA_FIX * out


class P2:
    def __init__(self, W):
        self.W = W

    def run(self, x):
        d, out, last = diffs(x), np.full(len(x), np.nan), np.nan
        q = None
        for t, v in enumerate(d):
            if q is None:
                q = dict(first=[], h=None)
            if q["h"] is None:
                q["first"].append(float(v))
                if len(q["first"]) == 5:
                    q["h"] = sorted(q["first"])
                    q["n"], q["np"], q["dn"] = [1, 2, 3, 4, 5], [1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.25, 0.5, 0.75, 1.0]
            else:
                h, n, m = q["h"], q["n"], q["np"]
                if v < h[0]:
                    h[0], k = v, 0
                elif v >= h[4]:
                    h[4], k = v, 3
                else:
                    k = next(i for i in range(4) if h[i] <= v < h[i + 1])
                for i in range(k + 1, 5):
                    n[i] += 1
                for i in range(5):
                    m[i] += q["dn"][i]
                for i in (1, 2, 3):
                    e = m[i] - n[i]
                    if (e >= 1 and n[i + 1] - n[i] > 1) or (e <= -1 and n[i - 1] - n[i] < -1):
                        s = 1 if e > 0 else -1
                        par = h[i] + s / (n[i + 1] - n[i - 1]) * (
                            (n[i] - n[i - 1] + s) * (h[i + 1] - h[i]) / (n[i + 1] - n[i])
                            + (n[i + 1] - n[i] - s) * (h[i] - h[i - 1]) / (n[i] - n[i - 1]))
                        h[i] = par if h[i - 1] < par < h[i + 1] else h[i] + s * (h[i + s] - h[i]) / (n[i + s] - n[i])
                        n[i] += s
                if len(q["first"]) == 5 and n[4] > 30:
                    last = h[2]
            out[t] = last
            if (t + 1) % self.W == 0:
                q = None
        return K * out


def make_noisy(x, base, nu_t, seed):
    """x (T), nu_t (T) target noise level per frame: time-varying version of datasets.add_noise."""
    rng = np.random.default_rng(seed)
    lvl = np.sqrt(np.clip(np.abs(x + 1.0), 1e-6, None))
    lvl = lvl / np.median(lvl)
    sd = np.sqrt(np.clip(nu_t ** 2 - base ** 2, 0, None)) * np.sqrt(FS) / (100.0 * MAD_DIFF)
    return x + sd * lvl * rng.normal(size=len(x))


def main():
    st = load(("val",), device="cpu")
    rows = [(k, r) for k, r in enumerate(st.recs) if r.nu < 3.0 and r.n >= 1800]
    print("%d recordings (native nu < 3, at least 60 s)" % len(rows))
    res = {}
    for sec in (10, 30, 60):
        W = int(sec * FS)
        for name, cls in (("exact", Exact), ("hist", Hist), ("ema", Ema), ("p2", P2)):
            acc, lags, flick = {}, [], []
            for k, r in rows:
                a = int(st.starts[k])
                x = st.x[a:a + r.n].numpy().astype(np.float64)
                for target in (None, 4.0, 8.0):
                    nu_t = np.full(len(x), r.nu if target is None else max(target, r.nu))
                    nh = cls(W).run(make_noisy(x, r.nu, nu_t, 7 + r.i))
                    ok = ~np.isnan(nh) & (np.arange(len(x)) >= W)
                    true = 0 if target is None else int(band(target))
                    acc.setdefault("native" if target is None else "nu%g" % target, []).append(
                        float((band(nh[ok]) == true).mean()) if ok.any() else np.nan)
                if len(x) < 3600:
                    continue
                rng = np.random.default_rng(1000 + r.i)
                for n0, n1 in ((2.0, 6.0), (6.0, 2.0)):
                    half = len(x) // 2 + int(rng.integers(-450, 451))
                    nt = np.maximum(np.where(np.arange(len(x)) < half, n0, n1), r.nu)
                    nh = cls(W).run(make_noisy(x, min(r.nu, n0, n1), nt, 11 + r.i))
                    ok = band(nh[half:]) == int(band(max(n1, r.nu)))
                    settle = next((t for t in range(len(ok) - 60) if ok[t:t + 60].all()), None)
                    lags.append(np.inf if settle is None else settle)
                    if settle is not None:
                        flick.append(float(1 - ok[settle + 60:].mean()) if len(ok) > settle + 60 else 0.0)
            key = "%s_%ds" % (name, sec)
            fin = np.array([v for v in lags if np.isfinite(v)]) / FS
            res[key] = dict(method=name, window_s=sec, accuracy={q: float(np.nanmean(v)) for q, v in acc.items()}, n_steps=len(lags),
                            never_settled=int(np.isinf(lags).sum()), lag_median_s=float(np.median(fin)) if len(fin) else None,
                            lag_p90_s=float(np.percentile(fin, 90)) if len(fin) else None, flicker=float(np.mean(flick)) if flick else None)
            a_ = res[key]["accuracy"]
            print("%-6s %2d s  accuracy native %.2f nu4 %.2f nu8 %.2f | step lag median %.1f s p90 %.1f s, never settled %d of %d, flicker %.3f" % (
                name, sec, a_["native"], a_["nu4"], a_["nu8"], res[key]["lag_median_s"] or np.nan, res[key]["lag_p90_s"] or np.nan,
                res[key]["never_settled"], res[key]["n_steps"], res[key]["flicker"] if res[key]["flicker"] is not None else np.nan), flush=True)
    # per-sample cost per neuron, counted by hand [analytic]
    cost = dict(exact="sliding buffer of W values: memory 2 W bytes at 16 bit; sort per update", hist="1 bin index, 1 increment, periodic halving of 48 bins; 96 bytes at 16 bit",
                ema="2 multiplies, 2 adds, 1 min; 4 bytes", p2="about 5 compares plus up to 3 parabolic marker moves; 40 bytes")
    json.dump(dict(results=res, cost=cost, n_recordings=len(rows), bands=list(BANDS)), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
