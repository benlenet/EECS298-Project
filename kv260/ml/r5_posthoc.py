"""R5, descriptive follow-up after HR7 (not pre-registered): does the count error of the dF/F-only model follow F0?

    python ml/r5_posthoc.py        -> results/r5_posthoc.csv, printed table

Per held-out dataset (DS30, DS31, DS32; models trained on the other five, ml/r5_extras.py, variant base, native noise):
  rho      Spearman correlation over cell groups of ln F0 and ln(1 + bias), bias = CASCADE's count bias (seed mean)
  slope    of ln(1 + bias) on ln F0
  |bias|   median over cell groups: as it is; after a correction fitted on the other cells of the same dataset
           (leave one cell group out: ln(1 + bias) = a + b ln F0, prediction divided out); and after a constant correction
           fitted the same way (the dataset's median scale, no F0), to separate what F0 adds from what any per-dataset
           calibration would give.
The corrections use ground truth of other cells of the same dataset, so this describes what a per-indicator
calibration could gain; it is not a result for a deployed model.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def main():
    d = pd.read_csv(os.path.join(RES, "r_eval_r5.csv.gz"))
    f = pd.read_csv(os.path.join(RES, "r5_f0.csv")).set_index("group").f0_median
    rows = []
    for v in ("r5_base", "r5_f0", "r5_npil"):
        for ds in ("DS30", "DS31", "DS32"):
            x = d[(d.variant == v) & (d.eval_set == ds) & (d.level == "native")].groupby("group").bias.mean()
            j = pd.concat([x.rename("bias"), f.rename("f0")], axis=1).dropna()
            j = j[(j.bias > -0.99)]
            lf, ls = np.log(j.f0.values), np.log1p(j.bias.values)
            rho = spearmanr(lf, ls).statistic
            slope = np.polyfit(lf, ls, 1)[0]
            cor_f0, cor_c = [], []
            for i in range(len(j)):
                m = np.arange(len(j)) != i
                b, a = np.polyfit(lf[m], ls[m], 1)
                cor_f0.append(np.exp(ls[i] - (a + b * lf[i])) - 1.0)
                cor_c.append(np.exp(ls[i] - np.median(ls[m])) - 1.0)
            rows.append(dict(variant=v, heldout=ds, cell_groups=len(j), rho=round(float(rho), 3), slope=round(float(slope), 3),
                             abs_bias=round(float(np.median(np.abs(j.bias))), 3), abs_bias_const=round(float(np.median(np.abs(cor_c))), 3),
                             abs_bias_f0=round(float(np.median(np.abs(cor_f0))), 3)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "r5_posthoc.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
