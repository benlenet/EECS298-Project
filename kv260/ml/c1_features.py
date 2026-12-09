"""Phase C1: windows, labels and hand-built features for the meta-predictor (PROMPT_META.md section 3).

Classifier input is the dF/F trace only; ground-truth spikes are never used here. Everything below was fixed before
any classifier result (C2) existed.

Data: EXC train + validation recordings (DS03-DS20; the EXC test split is excluded) and the 14 external datasets.
Noise: native, and nu = 2, 4, 6, 8 with noise seeds 0, 1, 2, generated for the whole recording exactly as
ml/metrics.predict does (same per-recording generator seeds, ml/datasets.add_noise); a recording is skipped at a level
at or below its native noise (ml/eval.py drop rule). Windows: non-overlapping 10, 30 and 60 s (300, 900, 1800 frames
at 30 Hz) after the first 64 frames; at most 12 windows per cell group, window length and condition, drawn with a
fixed seed (the cap keeps long datasets from dominating).

Labels (per dataset; "usually known from metadata" vs "genuinely unknown per neuron" is in LABEL_SETS):
  family     slow = GCaMP6f/6s and OGB-1; fast = GCaMP7f, GCaMP8f/m/s, XCaMP-Gf; Cal-520, GCaMP5k, R-CaMP, jRCaMP1a and
             DS33 (mixed indicators, "mostly GCaMP8") are left out of this task
  fine       GCaMP8f / GCaMP8m / GCaMP8s (DS30/31/32 only)
  celltype   excitatory: DS03-DS20 except DS08 (olfactory bulb, includes unlabelled inhibitory cells) and DS40;
             inhibitory: DS22-DS27, DS33, DS41; DS08 and DS28-DS32 (cell type not stated) left out
  subtype    PV (DS23, DS24, DS27), SST (DS22, DS25), VIP (DS26), fast-spiking (DS33) - finer label, few datasets
  region     spinal cord (DS40, DS41) vs mouse brain (all other mouse datasets); zebrafish (DS04-DS08) left out
  noiseband  low (nu <= 3), mid (3 < nu <= 5), high (nu > 5) from the condition's level (native: the recording's nu)

Event detection (trace only):
  sigma   noise s.d. from the median absolute frame difference: MAD(diff) / (0.6745 * sqrt(2))
  smooth  Gaussian, sigma = 1 frame
  base    running 8th percentile over 10 s (300 frames)
  event   onset where smooth - base crosses 3.5 sigma upward after having been below 1 sigma; events closer than
          0.5 s (15 frames) to the previous onset are merged into it
  amp     peak of (x - base) within 1 s after onset, minus the median of (x - base) over the 0.3 s before onset
  isolated  no other onset within 2 s before or 2 s after
  rise    frames from onset to the peak; decay = frames from the peak until (x - base) falls below half the
          peak value (within 3 s); both on isolated events, median, in seconds
Features per window: nu; sigma; median and IQR of dF/F; drift (median of last third - median of first third, over
sigma); event rate; isolated-event count and fraction; amplitude p10/p50/p90 (all events) and p50 of isolated events,
in dF/F and in sigma units; p90/p10 amplitude ratio; amplitude "quantization" (fraction of isolated amplitudes within
+-25% of 1x, 2x, 3x the p20 isolated amplitude); rise and decay medians; inter-event-interval CV and fraction < 0.5 s;
fraction of frames active (smooth - base > 2 sigma); skewness and kurtosis of dF/F; autocorrelation at 1, 3, 10, 30
frames.

usage: python ml/c1_features.py  -> C:/Users/areeb/sagru-work/c1/features.csv.gz (not in the repo: derived per-window
       data, about 200k rows), results/c1_label_counts.csv
"""
import csv
import gzip
import os
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.stats import kurtosis, skew

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import FS, MAD_DIFF, add_noise, load  # noqa: E402
from eval import noise_base  # noqa: E402

WORK = r"C:\Users\areeb\sagru-work\c1"
LENS = {10: 300, 30: 900, 60: 1800}
LEVELS = [None, 2.0, 4.0, 6.0, 8.0]
NOISE_SEEDS = (0, 1, 2)
CAP, BURN = 12, 64

SLOW = {"DS04", "DS06", "DS07", "DS08", "DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16", "DS22", "DS23",
        "DS24", "DS25", "DS26", "DS27", "DS40", "DS41"}
FAST = {"DS28", "DS29", "DS30", "DS31", "DS32"}
EXC = {"DS03", "DS04", "DS05", "DS06", "DS07", "DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16", "DS17", "DS18",
       "DS19", "DS20", "DS40"}
INH = {"DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS33", "DS41"}
SUB = {"DS23": "PV", "DS24": "PV", "DS27": "PV", "DS22": "SST", "DS25": "SST", "DS26": "VIP", "DS33": "FS"}
ZEBRAFISH = {"DS04", "DS05", "DS06", "DS07", "DS08"}
LABEL_SETS = dict(family="usually known from metadata", fine="usually known from metadata",
                  celltype="genuinely unknown per neuron (mixed populations)", subtype="genuinely unknown per neuron",
                  region="usually known from metadata", noiseband="genuinely unknown (estimated from the trace)")


def labels(ds, nu):
    return dict(family="slow" if ds in SLOW else ("fast" if ds in FAST else ""),
                fine={"DS30": "8f", "DS31": "8m", "DS32": "8s"}.get(ds, ""),
                celltype="exc" if ds in EXC else ("inh" if ds in INH else ""),
                subtype=SUB.get(ds, ""),
                region="" if ds in ZEBRAFISH else ("spinal" if ds in ("DS40", "DS41") else "brain"),
                noiseband="low" if nu <= 3 else ("mid" if nu <= 5 else "high"))


def events(x):
    """Onsets, amplitudes and isolated flags of a window (dF/F only)."""
    sig = np.median(np.abs(np.diff(x))) / MAD_DIFF
    sm = gaussian_filter1d(x, 1.0)
    base = percentile_filter(sm, 8, size=300, mode="nearest")
    d = sm - base
    xb = x - base
    on, armed, last = [], True, -10 ** 9
    for t in range(1, len(d)):
        if d[t] < 1.0 * sig:
            armed = True
        if armed and d[t] >= 3.5 * sig and d[t - 1] < 3.5 * sig:
            if t - last >= 15:
                on.append(t)
                last = t
            armed = False
    amp, rise, decay = [], [], []
    for t in on:
        pre = np.median(xb[max(0, t - 9):t]) if t > 0 else 0.0
        seg = xb[t:t + 30]
        k = int(np.argmax(seg))
        a = seg[k] - pre
        amp.append(a)
        rise.append(k / FS)
        tail = xb[t + k:t + k + 90]
        below = np.nonzero(tail - pre < 0.5 * a)[0]
        decay.append(below[0] / FS if len(below) else np.nan)
    on, amp, rise, decay = np.array(on), np.array(amp), np.array(rise), np.array(decay)
    iso = np.array([((on > t - 60) & (on < t + 60)).sum() == 1 for t in on], bool) if len(on) else np.zeros(0, bool)
    return sig, sm, base, on, amp, rise, decay, iso


def features(x):
    sig, sm, base, on, amp, rise, decay, iso = events(x)
    n = len(x)
    f = dict(nu=100.0 * np.median(np.abs(np.diff(x))) / np.sqrt(FS), sigma=sig, med=float(np.median(x)),
             iqr=float(np.subtract(*np.percentile(x, [75, 25]))),
             drift=float((np.median(x[-n // 3:]) - np.median(x[:n // 3])) / (sig + 1e-9)),
             rate=len(on) / (n / FS), n_iso=int(iso.sum()), frac_iso=float(iso.mean()) if len(iso) else 0.0,
             active=float(np.mean(sm - base > 2 * sig)), skew=float(skew(x)), kurt=float(kurtosis(x)))
    for q in (10, 50, 90):
        f["amp_p%d" % q] = float(np.percentile(amp, q)) if len(amp) else np.nan
        f["ampsig_p%d" % q] = f["amp_p%d" % q] / (sig + 1e-9)
    f["amp_ratio"] = f["amp_p90"] / f["amp_p10"] if len(amp) and f["amp_p10"] > 0 else np.nan
    ia = amp[iso] if len(iso) else np.zeros(0)
    f["iso_amp_p50"] = float(np.median(ia)) if len(ia) else np.nan
    f["iso_ampsig_p50"] = f["iso_amp_p50"] / (sig + 1e-9)
    if len(ia) >= 3:
        u = np.percentile(ia, 20)
        f["quant"] = float(np.mean([any(abs(a / u - m) <= 0.25 * m for m in (1, 2, 3)) for a in ia])) if u > 0 else np.nan
    else:
        f["quant"] = np.nan
    f["rise"] = float(np.nanmedian(rise[iso])) if iso.any() else np.nan
    f["decay"] = float(np.nanmedian(decay[iso])) if iso.any() and np.isfinite(decay[iso]).any() else np.nan
    if len(on) >= 3:
        ieis = np.diff(on) / FS
        f["iei_cv"] = float(np.std(ieis) / np.mean(ieis))
        f["iei_short"] = float(np.mean(ieis < 0.5))
    else:
        f["iei_cv"], f["iei_short"] = np.nan, np.nan
    xc = x - x.mean()
    den = float((xc * xc).sum()) + 1e-12
    for lag in (1, 3, 10, 30):
        f["ac%d" % lag] = float((xc[:-lag] * xc[lag:]).sum() / den)
    return f


def main():
    os.makedirs(WORK, exist_ok=True)
    store = load(lambda r: r["split"] in ("train", "val", "external"), device="cpu", kinds=("gauss",))
    rng = np.random.default_rng(20261130)
    by_group = {}
    for k, r in enumerate(store.recs):
        by_group.setdefault(r.group, []).append(k)
    out = gzip.open(os.path.join(WORK, "features.csv.gz"), "wt", newline="")
    w = None
    counts = {}
    for gi, (g, ks) in enumerate(sorted(by_group.items())):
        for nu in LEVELS:
            for s in ((0,) if nu is None else NOISE_SEEDS):
                traces = []
                for k in ks:
                    rec = store.recs[k]
                    if nu is not None and rec.nu >= nu:
                        continue
                    a = int(store.starts[k])
                    x = store.x[a:a + rec.n].clone()[None]
                    if nu is not None:
                        gen = torch.Generator().manual_seed(noise_base(s) + 1000 * rec.i + int(100 * nu))
                        eps = torch.randn(rec.n, generator=gen)[None]
                        x = add_noise(x, torch.tensor([rec.nu]), torch.tensor([float(nu)]), eps, torch.ones_like(x, dtype=torch.bool))
                    traces.append((rec, x[0].numpy().astype(np.float64)))
                for L, nf in LENS.items():
                    cands = [(rec, xx, a) for rec, xx in traces for a in range(BURN, len(xx) - nf + 1, nf)]
                    if not cands:
                        continue
                    pick = rng.permutation(len(cands))[:CAP]
                    for j in pick:
                        rec, xx, a = cands[j]
                        f = features(xx[a:a + nf])
                        lvl = rec.nu if nu is None else nu
                        row = dict(ds=rec.ds, group=g, rec=rec.i, split=rec.split, win_s=L, level="native" if nu is None else "nu%g" % nu,
                                   noise_seed=s, start=a, true_nu=round(float(lvl), 3), **labels(rec.ds, lvl), **f)
                        if w is None:
                            w = csv.DictWriter(out, fieldnames=list(row))
                            w.writeheader()
                        w.writerow({k2: (round(v, 6) if isinstance(v, float) else v) for k2, v in row.items()})
                        key = (rec.ds, L, row["level"])
                        counts[key] = counts.get(key, 0) + 1
        if gi % 50 == 0:
            print("%d / %d cell groups" % (gi, len(by_group)), flush=True)
    out.close()
    with open(os.path.join(ROOT, "results", "c1_label_counts.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["ds", "win_s", "level", "windows", "groups", "family", "celltype", "subtype", "region"])
        groups_per_ds = {}
        for r in store.recs:
            groups_per_ds.setdefault(r.ds, set()).add(r.group)
        for (ds, L, lv), n in sorted(counts.items()):
            lab = labels(ds, 1.0)
            wr.writerow([ds, L, lv, n, len(groups_per_ds[ds]), lab["family"], lab["celltype"], lab["subtype"], lab["region"]])
    print("done: %d rows" % sum(counts.values()))


if __name__ == "__main__":
    main()
