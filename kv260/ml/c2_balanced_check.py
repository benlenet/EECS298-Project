"""Phase C2 robustness check (after the rung (a) result): is the cell-type failure a leave-one-dataset-out prevalence
artifact? With an uninformative input (the nu-only probe) the calibrated output tracks the training prevalence, which
drops when a positive dataset is held out, so the pooled AUC falls below 0.5. Here every fold is trained and calibrated
with class-balanced sample weights (training prevalence fixed at 0.5 in every fold); everything else is as in
ml/c2_ladder.py (HistGradientBoosting, 20% calibration groups, isotonic). Descriptive check, no new gate.
-> results/c2_balanced_check.csv
"""
import csv
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from c2_ladder import META, PI, RES, WORK, calib_split, prep


def bal(y):
    w = np.where(y == 1, 0.5 / max(1, y.sum()), 0.5 / max(1, (1 - y).sum()))
    return w * len(y)


def main():
    df = pd.read_csv(os.path.join(WORK, "features.csv.gz"), keep_default_na=True)
    for c in ("family", "fine", "celltype", "subtype", "region"):
        df[c] = df[c].fillna("")
    feats = [c for c in df.columns if c not in META]
    rows = []
    for task, pos in (("celltype", "inh"), ("family", "fast"), ("region", "spinal")):
        sub = df[df[task] != ""].copy()
        sub["y"] = (sub[task] == pos).astype(int)
        out = []
        for h in sorted(sub["ds"].unique()):
            tr, te = sub[sub["ds"] != h], sub[sub["ds"] == h]
            cm = calib_split(tr).values
            fit, cal = tr[~cm], tr[cm]
            Xf, med = prep(fit, feats)
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
            clf.fit(Xf, fit["y"].values, sample_weight=bal(fit["y"].values))
            pc = clf.predict_proba(prep(cal, feats, med)[0])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pc, cal["y"].values, sample_weight=bal(cal["y"].values))
            o = te[["win_s", "level", "y"]].copy()
            o["p"] = iso.predict(clf.predict_proba(prep(te, feats, med)[0])[:, 1])
            out.append(o)
        pred = pd.concat(out)
        for L, g in pred.groupby("win_s"):
            y, p = g["y"].values, g["p"].values
            best = (np.nan, np.nan, np.nan)
            for t in np.round(np.arange(0.5, 0.996, 0.01), 3):
                tpr, fpr = float((p[y == 1] >= t).mean()), float((p[y == 0] >= t).mean())
                if tpr >= 0.30 and tpr + fpr > 0:
                    q = tpr * PI / (tpr * PI + fpr * (1 - PI))
                    if not best[0] >= q:
                        best = (q, t, tpr)
            rows.append(dict(task=task, win_s=L, auc_all=round(roc_auc_score(y, p), 4),
                             auc_native=round(roc_auc_score(g.y[g.level == "native"], g.p[g.level == "native"]), 4),
                             best_precision_pi02_cov30=round(best[0], 4) if best[0] == best[0] else "",
                             at_threshold=best[1], coverage=best[2]))
            print(rows[-1], flush=True)
    with open(os.path.join(RES, "c2_balanced_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
