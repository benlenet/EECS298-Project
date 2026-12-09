"""Phase E2 summary: scale error, coverage, gates HE1 / HE2, data-needed curves.

Per neuron and configuration (rate, estimator, level, minutes): error = mean over noise seeds of |log(estimate / true
scale at the same rate)| over the seeds with a confident estimate; the neuron counts as covered if at least half of its
seeds are confident. Only neurons with a positive true scale (E1) are scored. Coverage = covered / scored neurons.
Median error over covered neurons with a 95% bootstrap interval over neurons (10,000).
HE1: estimator (c), rate 60 / 120 / native, <= 2 minutes, per fast-indicator dataset (DS28 XCaMP-Gf, DS29 GCaMP7f,
DS30-32 GCaMP8f/m/s): median error <= 0.14 and coverage >= 0.5 (at native noise; other levels reported).
HE2: pooled estimators, 30 Hz, native noise, pools of 5 or 20: median over datasets of the median pool error <= 0.14.
Fluctuation (b) bias vs burstiness: Spearman of log(estimate / true) with the neuron's Fano factor (ground truth).
-> results/e2_summary.csv, results/e2_pool_summary.csv, results/e2_gates.csv, results/plots/e2_data_needed.png,
   results/plots/e2_pools.png
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FAST = {"DS28": "XCaMP-Gf", "DS29": "GCaMP7f", "DS30": "GCaMP8f", "DS31": "GCaMP8m", "DS32": "GCaMP8s"}
CLASS = {**{d: "fast (GCaMP8 / 7f / XCaMP)" for d in FAST}, "DS33": "interneurons (DS33)", "DS03": "Cal-520 (DS03)"}
rng = np.random.default_rng(0)


def cls(ds):
    if ds in CLASS:
        return CLASS[ds]
    n = int(ds[2:])
    if n <= 20:
        return "EXC (DS04-20)"
    if n <= 27:
        return "interneurons GCaMP6f/OGB"
    return "spinal"


def boot_med(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    b = np.median(v[rng.integers(0, len(v), (10000, len(v)))], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_neuron():
    e = pd.read_csv(os.path.join(RES, "e2_neuron.csv.gz"), low_memory=False)
    e["rate"] = e.rate.astype(str)
    e["scale"] = pd.to_numeric(e.scale, errors="coerce")
    ts = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    ts["rate"] = ts.rate.astype(str)
    ts["true"] = pd.to_numeric(ts.sta_amp, errors="coerce")
    e = e.merge(ts[["rate", "group", "true"]], on=["rate", "group"], how="left")
    e = e[e.true > 0]
    e["lr"] = np.where((e.confident == 1) & (e.scale > 0), np.log(e.scale / e.true), np.nan)
    g = e.groupby(["rate", "ds", "group", "estimator", "level", "minutes"]).agg(
        err=("lr", lambda v: np.nanmean(np.abs(v)) if np.isfinite(v).any() else np.nan),
        lr=("lr", lambda v: np.nanmean(v) if np.isfinite(v).any() else np.nan),
        conf=("confident", "mean"), used=("minutes_used", "mean"), fano=("fano", "first")).reset_index()
    g["covered"] = g.conf >= 0.5
    g["cls"] = g.ds.map(cls)
    return g


def summarize(g):
    rows = []
    for keys, d in list(g.groupby(["rate", "estimator", "level", "minutes", "cls"])) + \
            [((r, est, lv, m, "all"), d) for (r, est, lv, m), d in g.groupby(["rate", "estimator", "level", "minutes"])] + \
            [((r, est, lv, m, "ds:" + ds), d) for (r, est, lv, m, ds), d in g[g.ds.isin(list(FAST) + ["DS03", "DS10", "DS11", "DS13", "DS33"])]
             .groupby(["rate", "estimator", "level", "minutes", "ds"])]:
        rate, est, lv, m, c = keys
        cov = d[d.covered]
        lo, hi = boot_med(cov.err.dropna())
        rows.append(dict(rate=rate, estimator=est, level=lv, minutes=m, subset=c, neurons=len(d), coverage=round(float(d.covered.mean()), 3),
                         median_err=round(float(cov.err.median()), 4) if len(cov) else "", lo=round(lo, 4) if lo == lo else "",
                         hi=round(hi, 4) if hi == hi else "", median_logratio=round(float(cov.lr.median()), 4) if len(cov) else "",
                         minutes_used=round(float(d.used.median()), 2)))
    return pd.DataFrame(rows)


def gates(s, g, ps):
    rows = []
    for ds, name in FAST.items():
        for rate in ("60", "120", "native"):
            for m in (1, 2):
                r = s[(s.rate == rate) & (s.estimator == "c") & (s.level == "native") & (s.minutes == m) & (s.subset == "ds:" + ds)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ok = r.median_err != "" and float(r.median_err) <= 0.14 and r.coverage >= 0.5
                rows.append(dict(gate="HE1", subset="%s %s" % (ds, name), rate=rate, minutes=m, level="native", median_err=r.median_err,
                                 coverage=r.coverage, passes=int(ok)))
    if ps is not None:
        for est in ("a", "b", "c"):
            for P in (5, 20):
                d = ps[(ps.rate.astype(str) == "30") & (ps.estimator == est) & (ps.pool_size == P) & (ps.level == "native")]
                for m in sorted(d.minutes.unique()):
                    dm = d[d.minutes == m]
                    per_ds = dm.groupby("ds").apply(lambda x: pd.Series(dict(err=np.nanmedian(pd.to_numeric(x.err, errors="coerce")),
                                                                             cov=float((x.confident == 1).mean()))))
                    if per_ds.empty:
                        continue
                    med = float(np.nanmedian(per_ds.err))
                    rows.append(dict(gate="HE2", subset="pooled (%s), %d datasets" % (est, len(per_ds)), rate="30", minutes=m, level="native",
                                     pool_size=P, median_err=round(med, 4), coverage=round(float(per_ds["cov"].median()), 3), passes=int(med <= 0.14),
                                     per_dataset="; ".join("%s %.3f" % (k, v) for k, v in per_ds.err.items())))
    b = g[(g.estimator == "b") & (g.level == "native") & (g.minutes == 5) & g.covered & g.fano.notna()]
    for rate, d in b.groupby("rate"):
        rho = spearmanr(d.lr, pd.to_numeric(d.fano, errors="coerce"), nan_policy="omit")[0]
        rows.append(dict(gate="b vs Fano", subset="all covered neurons", rate=rate, minutes=5, level="native",
                         median_err=round(float(d.err.median()), 4), coverage="", passes="", spearman=round(float(rho), 3),
                         per_dataset="median log ratio %.3f; Fano median %.2f" % (d.lr.median(), pd.to_numeric(d.fano, errors="coerce").median())))
    return pd.DataFrame(rows)


def plots(s, ps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURF)
    sub = "fast (GCaMP8 / 7f / XCaMP)"
    for ax, est, title in zip(axes, ("a", "b", "c"), ("(a) event clustering", "(b) fluctuation analysis", "(c) step counting")):
        ax.set_facecolor(SURF)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color=GRID, linewidth=0.8)
        for i, rate in enumerate(("30", "60", "120", "native")):
            d = s[(s.rate == rate) & (s.estimator == est) & (s.level == "native") & (s.subset == sub)].sort_values("minutes")
            d = d[d.median_err != ""]
            if len(d):
                ax.plot(d.minutes, d.median_err.astype(float), "-o", color=S[i], linewidth=2, markersize=5, label="%s Hz" % rate if rate != "native" else "native rate")
        ax.axhline(0.14, color=TEXT2, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 20])
        ax.set_xticklabels(["1", "2", "5", "20"])
        ax.set_xlabel("minutes of data per neuron", fontsize=9, color=TEXT2)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.tick_params(colors=TEXT2, labelsize=8.5)
    axes[0].set_ylabel("median |log(estimate / true scale)|", fontsize=9, color=TEXT2)
    axes[0].text(20, 0.15, "HE1 limit (15%)", ha="right", fontsize=7.5, color=TEXT2)
    axes[2].legend(fontsize=7.5, frameon=False, labelcolor=TEXT2)
    fig.text(0.01, 0.01, "[float-sim, held-out datasets]. Fast indicators (DS28-32), native noise, confident estimates only; "
             "true scale = isolated-spike-triggered average peak at the same rate (E1). 120 Hz and native coincide (native 110-128 Hz).", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RES, "plots", "e2_data_needed.png"), facecolor=SURF)
    if ps is None:
        return
    names = {"DS11": "DS11 EXC GCaMP6f", "DS30": "DS30 GCaMP8f", "DS31": "DS31 GCaMP8m", "DS32": "DS32 GCaMP8s"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, est, title in zip(axes, ("a", "c"), ("(a) event clustering, pooled", "(c) step counting, pooled")):
        ax.set_facecolor(SURF)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color=GRID, linewidth=0.8)
        for i, (ds, lab) in enumerate(names.items()):
            ys = []
            for P in (1, 5, 20):
                if P == 1:
                    d = s[(s.rate == "30") & (s.estimator == est) & (s.level == "native") & (s.minutes == 5) & (s.subset == "ds:" + ds)]
                    ys.append(float(d.median_err.iloc[0]) if len(d) and d.median_err.iloc[0] != "" else np.nan)
                else:
                    d = ps[(ps.rate.astype(str) == "30") & (ps.estimator == est) & (ps.pool_size == P) & (ps.level == "native") &
                           (ps.minutes == 5) & (ps.ds == ds)]
                    ys.append(float(np.nanmedian(pd.to_numeric(d.err, errors="coerce"))) if len(d) else np.nan)
            ax.plot([1, 5, 20], ys, "-o", color=S[i], linewidth=2, markersize=6, markeredgecolor=SURF, label=lab)
        ax.axhline(0.14, color=TEXT2, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 20])
        ax.set_xticklabels(["1 (per neuron)", "5", "20"])
        ax.set_xlabel("neurons pooled (30 Hz, native noise, 5 min each)", fontsize=9, color=TEXT2)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.tick_params(colors=TEXT2, labelsize=8.5)
    axes[0].set_ylabel("median |log(estimate / true scale)|", fontsize=9, color=TEXT2)
    axes[0].text(20, 0.17, "HE2 limit (15%)", ha="right", fontsize=7.5, color=TEXT2)
    axes[1].legend(fontsize=7.5, frameon=False, labelcolor=TEXT2)
    fig.text(0.01, 0.01, "[float-sim, held-out datasets]. The four datasets with >= 20 usable neurons; 50 random pools per size "
             "(pools of 20 overlap heavily); per neuron = median over neurons.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(RES, "plots", "e2_pools.png"), facecolor=SURF)


def main():
    g = per_neuron()
    s = summarize(g)
    s.to_csv(os.path.join(RES, "e2_summary.csv"), index=False)
    pp = os.path.join(RES, "e2_pool.csv.gz")
    ps = pd.read_csv(pp, low_memory=False) if os.path.exists(pp) else None
    if ps is not None:
        ps["err"] = pd.to_numeric(ps.err, errors="coerce")
        ps.groupby(["rate", "estimator", "level", "minutes", "pool_size", "ds"]).agg(
            median_err=("err", "median"), coverage=("confident", "mean"), pools=("pool", "nunique")).reset_index().to_csv(
            os.path.join(RES, "e2_pool_summary.csv"), index=False)
    gt = gates(s, g, ps)
    gt.to_csv(os.path.join(RES, "e2_gates.csv"), index=False)
    plots(s, ps)
    pd.set_option("display.width", 250)
    print(gt.to_string(index=False))


if __name__ == "__main__":
    main()
