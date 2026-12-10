"""Physics and Bayesian run: the delay curve as a figure (PHYSICS_REPORT.md).

    python ml/r_plot.py        -> report/figures/phys_delay_curve.svg (PNG with report/figures/render_png.py)

Median r over cell groups against the output delay, at native noise and at nu = 8, on EXC validation and on the held-out
datasets: the single-delay GRUs (mean of 3 seeds), the fixed-lag smoother with family parameters and with
self-calibration, OASIS as a fixed-lag method, and the two ensembles at 200 ms (delays 2 / 4 / 6, and three seeds of
delay 6). Everything is read from the evaluation rows in results/ (float-sim).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "report", "figures"))
import build_figures as B  # noqa: E402
from r_summary import SETS, load, per_group  # noqa: E402

DELAYS = (2, 3, 4, 5, 6, 7, 8)
MS = 1000.0 / 30.0


def med(d, variant, eval_set, level):
    g = per_group(d, variant, eval_set, [level])
    return float(g.mean(axis=1).median()) if g is not None else np.nan


def main():
    d = load(["r_eval_r2.csv.gz", "r1_bayes.csv.gz", "r1_bayes_external.csv.gz", "r1_oasis.csv.gz"])
    f = B.Fig("phys_delay_curve", 960, 540, "Median correlation against output delay for the GRU, the Bayesian smoother and OASIS, at native noise "
              "and at the highest noise level, on EXC validation and the held-out datasets.")
    series = [("GRU, one model per delay", "sep%d", "l1", "f1"), ("smoother, family parameters", "bay_fam_d%d", "l2", "f2"),
              ("smoother, self-calibrated", "bay_self_d%d", "l3", "f3"), ("OASIS, fixed lag", "oasis_d%d", "ln0", "fn")]
    panels = [(s, lv) for s in ("val", "external") for lv in ("native", "nu8")]
    PW, PH, X0, Y0, GX, GY = 380, 166, 70, 84, 72, 74
    out = []
    for i, (s, lv) in enumerate(panels):
        px, py = X0 + (i % 2) * (PW + GX), Y0 + (i // 2) * (PH + GY)
        vals = {}
        for name, pat, _, _ in series:
            vals[name] = [med(d, pat % dd, s, lv) for dd in DELAYS]
        ens = {"avg246": med(d, "avg246", s, lv), "avg666": med(d, "avg666", s, lv)}
        allv = [v for vv in vals.values() for v in vv if np.isfinite(v)] + [v for v in ens.values() if np.isfinite(v)]
        lo, hi = np.floor(min(allv) * 20) / 20, np.ceil(max(allv) * 20) / 20
        sx = B.scale(2, 8, px, px + PW)
        sy = B.scale(lo, hi, py + PH, py)
        f.text(px, py - 14, "%s, %s" % (SETS[s], "native noise" if lv == "native" else "noise level ν = 8"), "tb")
        for k in range(int(round((hi - lo) / 0.05)) + 1):
            v = lo + 0.05 * k
            f.hline(px, px + PW, sy(v), "grid")
            f.text(px - 8, sy(v) + 4, "%.2f" % v, "tm tn", "end")
        for dd in DELAYS:
            f.text(sx(dd), py + PH + 18, "%d" % dd, "tm tn", "middle")
        f.text(px + PW / 2, py + PH + 36, "output delay (frames at 30 Hz; 6 frames = 200 ms)", "tm", "middle")
        for name, pat, lc, fc in series:
            pts = [(sx(dd), sy(v)) for dd, v in zip(DELAYS, vals[name]) if np.isfinite(v)]
            if len(pts) > 1:
                f.path(pts, lc)
            for (x, y), dd, v in zip(pts, [dd for dd, v in zip(DELAYS, vals[name]) if np.isfinite(v)], [v for v in vals[name] if np.isfinite(v)]):
                f.dot(x, y, 3.5, fc, tip="%s, d = %d: %.3f" % (name, dd, v))
            out.append(dict(set=s, level=lv, series=name, **{"d%d" % dd: v for dd, v in zip(DELAYS, vals[name])}))
        for key, lab, dx in (("avg246", "average of d = 2, 4, 6", -9), ("avg666", "average of 3 seeds, d = 6", 9)):
            if np.isfinite(ens[key]):
                x, y = sx(6) + dx, sy(ens[key])
                f.add('<path d="M%.1f,%.1f L%.1f,%.1f L%.1f,%.1f L%.1f,%.1f Z" class="%s ring"/>' % (x, y - 6, x + 6, y, x, y + 6, x - 6, y,
                                                                                             "f1" if key == "avg246" else "fn"))
                out.append(dict(set=s, level=lv, series=lab, d6=ens[key]))
        f.vline(px, py, py + PH, "axis")
    f.text(24, PH / 2 + Y0, "median r over cell groups", "tm", "middle", rot=-90)
    f.text(24, PH / 2 + Y0 + PH + GY, "median r over cell groups", "tm", "middle", rot=-90)
    B.legend(f, X0, 24, [(lc, name) for name, _, lc, _ in series])
    f.add('<path d="M%.1f,%.1f l6,6 l-6,6 l-6,-6 Z" class="f1"/>' % (X0 + 9, 34))
    f.text(X0 + 24, 46, "GRU: average of the models at d = 2, 4, 6", "t2")
    x2 = X0 + 24 + B.tw("GRU: average of the models at d = 2, 4, 6") + 30
    f.add('<path d="M%.1f,%.1f l6,6 l-6,6 l-6,-6 Z" class="fn"/>' % (x2 + 6, 34))
    f.text(x2 + 20, 46, "GRU: average of three seeds at d = 6", "t2")
    open(os.path.join(ROOT, "report", "figures", "phys_delay_curve.svg"), "w", encoding="utf-8", newline="\n").write(f.standalone())
    pd.DataFrame(out).to_csv(os.path.join(ROOT, "results", "r_delay_curve.csv"), index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
