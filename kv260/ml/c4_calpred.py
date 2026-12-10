"""Phase C4 input: calibration-fold predictions of the C2 rung (a) classifier (HistGradientBoosting), for setting the
C4 policy thresholds on validation folds only (PROMPT_META.md 6.3).

For every leave-one-dataset-out fold of the family and celltype tasks, the model is refitted exactly as in
ml/c2_ladder.lodo (same data, calibration split, seed and isotonic step; the fit is deterministic) and the calibrated
probabilities of its calibration windows (20% of the training cell groups, never the held-out dataset) are saved with
the fold's held-out dataset. The held-out predictions are recomputed and compared with c2_pred.csv.gz as a check.
-> C:/Users/areeb/sagru-work/c1/c4_calpred.csv.gz (60 s windows; columns task, fold, ds, group, level, y, p)
"""
import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from c2_ladder import META, TASKS, WORK, calib_split, make_clf, prep


def main():
    df = pd.read_csv(os.path.join(WORK, "features.csv.gz"), keep_default_na=True, low_memory=False)
    for c in ("family", "fine", "celltype", "subtype", "region"):
        df[c] = df[c].fillna("")
    feats = [c for c in df.columns if c not in META]
    ref = pd.read_csv(os.path.join(WORK, "c2_pred.csv.gz"), low_memory=False)
    out, worst = [], 0.0
    for task in ("family", "celltype"):
        pos = TASKS[task]
        sub = df[df[task] != ""].copy()
        sub["y"] = (sub[task] == pos).astype(int).values
        r = ref[(ref.task == task) & (ref.clf == "hgb")]
        for h in sorted(sub["ds"].unique()):
            tr, te = sub[sub["ds"] != h], sub[sub["ds"] == h]
            cmask = calib_split(tr).values
            fit, cal = tr[~cmask], tr[cmask]
            Xf, med = prep(fit, feats)
            clf = make_clf("hgb").fit(Xf, fit["y"].values)
            pc = clf.predict_proba(prep(cal, feats, med)[0])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pc, cal["y"].values)
            pt = iso.predict(clf.predict_proba(prep(te, feats, med)[0])[:, 1])
            rr = r[r.ds == h]["p"].values
            worst = max(worst, float(np.abs(np.sort(pt) - np.sort(rr)).max()) if len(rr) == len(pt) else np.inf)
            o = cal[cal.win_s == 60][["ds", "group", "level", "y"]].copy()
            o["p"] = iso.predict(pc[(cal.win_s == 60).values])
            o["task"], o["fold"] = task, h
            out.append(o)
            print("%s fold %s: %d calibration windows (60 s); held-out check max |dp| so far %.2e" % (task, h, len(o), worst), flush=True)
    pd.concat(out).to_csv(os.path.join(WORK, "c4_calpred.csv.gz"), index=False)
    print("held-out predictions reproduce c2_pred.csv.gz: max |dp| = %.2e" % worst)


if __name__ == "__main__":
    main()
