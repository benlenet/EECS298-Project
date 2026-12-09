"""R5 item 1, first check (PROMPT_PHYSICS.md): how well does the baseline brightness F0 predict a cell's true single-spike size?

    python ml/r5_f0_check.py        -> results/r5_f0_amp.csv, printed table

F0 per cell group: results/r5_f0.csv (data/preprocess_extras.py). True single-spike size per cell group: the fourth
round's kernel-regression amplitude at 30 Hz (results/e1_truescale.csv, column kr_amp; needs ground-truth spikes, so it
is a description of the data, not something available at run time). Per dataset: Spearman and Pearson (of the logs)
correlation over cell groups with at least 10 isolated spikes, and a 95% bootstrap interval for Spearman's.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
INDIC = dict(DS04="OGB1", DS05="Cal520", DS06="GCaMP6f", DS07="GCaMP6f", DS08="GCaMP6f", DS09="GCaMP6f", DS14="GCaMP6s", DS17="GCaMP5k",
             DS18="R-CaMP", DS19="R-CaMP", DS28="XCaMPgf", DS29="GCaMP7f", DS30="GCaMP8f", DS31="GCaMP8m", DS32="GCaMP8s", DS33="interneurons")


def main():
    f = pd.read_csv(os.path.join(RES, "r5_f0.csv"))
    a = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    a = a[(a.rate.astype(str) == "30") & (a.n_isolated >= 10) & (a.kr_amp > 0)]
    d = f.merge(a[["group", "kr_amp", "n_isolated"]], on="group")
    rng = np.random.default_rng(0)
    rows = []
    for ds, x in list(d.groupby("ds")) + [("DS29-DS32 pooled (one lab, GCaMP7f/8)", d[d.ds.isin(["DS29", "DS30", "DS31", "DS32"])])]:
        if len(x) < 5:
            rows.append(dict(dataset=ds, indicator=INDIC.get(ds, ""), cell_groups=len(x), note="too few cell groups with 10 isolated spikes"))
            continue
        lf, la = np.log(x.f0_median.values), np.log(x.kr_amp.values)
        rho = spearmanr(lf, la).statistic
        bs = []
        for _ in range(4000):
            i = rng.integers(0, len(x), len(x))
            if len(set(i)) > 2:
                bs.append(spearmanr(lf[i], la[i]).statistic)
        slope = np.polyfit(lf, la, 1)[0]
        rows.append(dict(dataset=ds, indicator=INDIC.get(ds, ""), cell_groups=len(x), spearman=round(float(rho), 3),
                         lo=round(float(np.nanpercentile(bs, 2.5)), 3), hi=round(float(np.nanpercentile(bs, 97.5)), 3),
                         pearson_log=round(float(np.corrcoef(lf, la)[0, 1]), 3), slope_log=round(float(slope), 3),
                         f0_range="%.0f-%.0f" % (x.f0_median.min(), x.f0_median.max()),
                         amp_range="%.3f-%.3f" % (x.kr_amp.min(), x.kr_amp.max())))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "r5_f0_amp.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
