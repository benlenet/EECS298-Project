"""Physics and Bayesian run: the single-spike response of each indicator family, from the EXC training cell groups only.

    python ml/r_kernels.py            -> results/r_kernels.json

For every family (the indicator named by the dataset) and for all training groups pooled ("all"):
  fir      the least-squares response of dF/F to one spike, lags -2 .. 59 frames at 30 Hz (ridge 1e-3 of the mean
           diagonal; one regression per cell group with its own offset, then the median over cell groups, so a cell
           with many spikes does not set the family's kernel)
  ar1      the best single-exponential description of that response: onset shift (frames), amplitude A (dF/F per
           spike) and decay gamma per frame, from a grid search on the median FIR kernel
  rate     the median spike rate of the family's cell groups (spikes per frame)
  amp_iqr  the 25th and 75th percentile over cell groups of the per-cell amplitude at the family's shift and decay
Used by the fixed-lag smoother (R1, family parameters) and by the reconstruction loss (R3b).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402

LAGS = np.arange(-2, 60)
OUT = os.path.join(R.RES, "r_kernels.json")


def family_of(dataset):
    """'DS09-GCaMP6f-m-V1' -> 'GCaMP6f'."""
    return dataset.split("-")[1]


def design(s, lags=LAGS):
    X = np.zeros((len(s), len(lags)), np.float64)
    for j, k in enumerate(lags):
        if k >= 0:
            X[k:, j] = s[:len(s) - k]
        else:
            X[:k, j] = s[-k:]
    return X


def cell_fir(xs, ss):
    """One cell group: recordings (x, s) -> FIR kernel, each recording with its own offset removed."""
    XtX, Xty, n = 0.0, 0.0, 0
    for x, s in zip(xs, ss):
        X = design(s)
        X = X - X.mean(0)
        y = x - np.median(x)
        XtX = XtX + X.T @ X
        Xty = Xty + X.T @ y
        n += int(s.sum())
    if n < 20:
        return None, n
    lam = 1e-3 * np.trace(XtX) / len(LAGS)
    return np.linalg.solve(XtX + lam * np.eye(len(LAGS)), Xty), n


def fit_ar1(k):
    """Best (shift, gamma, A) for k[lag] ~ A * gamma ** (lag - shift) for lag >= shift, 0 before."""
    best = None
    for sh in (0, 1, 2, 3):
        for tau in np.geomspace(0.1, 4.0, 60):
            g = np.exp(-1.0 / (tau * 30.0))
            b = np.where(LAGS >= sh, g ** np.clip(LAGS - sh, 0, None), 0.0)
            A = float(b @ k / (b @ b))
            err = float(((k - A * b) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, sh, float(g), A, float(tau))
    return dict(shift=best[1], gamma=best[2], A=best[3], tau_s=best[4], rel_err=best[0] / float((k ** 2).sum()))


def main():
    with open(os.path.join(R.DEFAULT_PROC, "manifest.json")) as f:
        man = json.load(f)
    z = np.load(os.path.join(R.DEFAULT_PROC, "traces.npz"))
    cells = {}
    for r in man["recordings"]:
        if r["split"] != "train":
            continue
        c = cells.setdefault(r["group"], dict(fam=family_of(r["dataset"]), xs=[], ss=[], frames=0))
        c["xs"].append(z["x%d" % r["i"]].astype(np.float64))
        c["ss"].append(z["s%d" % r["i"]].astype(np.float64))
        c["frames"] += r["n"]
    firs = {}
    for g, c in cells.items():
        k, n = cell_fir(c["xs"], c["ss"])
        c["rate"] = sum(float(s.sum()) for s in c["ss"]) / c["frames"]
        if k is not None:
            firs[g] = k
    out = {}
    fams = sorted({c["fam"] for c in cells.values()}) + ["all"]
    for fam in fams:
        gs = [g for g, c in cells.items() if (fam == "all" or c["fam"] == fam)]
        ks = np.array([firs[g] for g in gs if g in firs])
        if len(ks) == 0:
            continue
        med = np.median(ks, 0)
        ar = fit_ar1(med)
        b = np.where(LAGS >= ar["shift"], ar["gamma"] ** np.clip(LAGS - ar["shift"], 0, None), 0.0)
        amps = ks @ b / (b @ b)
        out[fam] = dict(n_groups=len(gs), n_fit=len(ks), fir=[round(float(v), 5) for v in med], ar1=ar,
                        rate=float(np.median([cells[g]["rate"] for g in gs])),
                        amp_iqr=[float(np.percentile(amps, 25)), float(np.percentile(amps, 75))])
        print("%-9s groups %3d (fit %3d)  shift %d  tau %.2f s  A %.3f (cells %.3f to %.3f)  rate %.4f /frame  fit error %.3f | kernel lags -2..8: %s"
              % (fam, len(gs), len(ks), ar["shift"], ar["tau_s"], ar["A"], out[fam]["amp_iqr"][0], out[fam]["amp_iqr"][1], out[fam]["rate"],
                 ar["rel_err"], " ".join("%.3f" % v for v in med[:11])), flush=True)
    json.dump(dict(lags=[int(v) for v in LAGS], families=out), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
