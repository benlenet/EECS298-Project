"""Phase C2, descriptive follow-up (after the rung (a) gates failed): pooling the per-window classifier probabilities
over a simulated session. Indicator and region are properties of the whole preparation, so a mislabel is a session-level
event; averaging over n neurons of one held-out dataset shows how much pooling helps.

Session = n cell groups drawn from one held-out dataset (with replacement when it has fewer than n), one random 60 s
window each at the given noise level; score = mean calibrated probability (HistGradientBoosting, leave-one-dataset-out
predictions from ml/c2_ladder.py); 200 sessions per dataset and n. Detection is read at a 1% false-alarm rate with the
threshold set on the held-out session scores themselves (an oracle threshold: an upper bound, not a gate). The
deployable version (threshold from calibration folds) belongs to C4.
This is the code that wrote results/c2_session_level.csv (it was first run inline; saved here unchanged).
usage: python ml/c2_session.py
"""
import csv

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

p = pd.read_csv(r"C:\Users\areeb\sagru-work\c1\c2_pred.csv.gz")
rng = np.random.default_rng(0)
rows = []
for task in ("family", "region"):
    for lvl in ("native", "nu4", "nu8"):
        d = p[(p.task == task) & (p.clf == "hgb") & (p.win_s == 60) & (p.level == lvl)]
        for n in (1, 5, 20, 50):
            scores, labels = [], []
            for ds, g in d.groupby("ds"):
                groups = g.group.unique()
                for _ in range(200):
                    pick = rng.choice(groups, size=min(n, len(groups)), replace=len(groups) < n)
                    w = [g[g.group == gr].sample(1, random_state=int(rng.integers(1e9)))["p"].iloc[0] for gr in pick]
                    scores.append(float(np.mean(w))); labels.append(int(g.y.iloc[0]))
            s, y = np.array(scores), np.array(labels)
            auc = roc_auc_score(y, s)
            # detection at FA <= 1% when the threshold is set on the negatives' own 99th percentile (descriptive, not a gate)
            thr_hi = np.quantile(s[y == 0], 0.99); det_pos = float((s[y == 1] > thr_hi).mean())
            thr_lo = np.quantile(s[y == 1], 0.01); det_neg = float((s[y == 0] < thr_lo).mean())
            rows.append(dict(task=task, level=lvl, neurons_per_session=n, sessions=len(s), auc=round(auc, 4),
                             flagged_pos_mislabeled_as_neg=round(det_pos, 3), flagged_neg_mislabeled_as_pos=round(det_neg, 3)))
            print(rows[-1])
with open("results/c2_session_level.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
