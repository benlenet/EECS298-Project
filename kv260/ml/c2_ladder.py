"""Phase C2, rung (a): logistic regression and gradient-boosted trees on the C1 features, leave-one-dataset-out.
Protocol fixed in EXPERIMENTS.md ("Third round C1/C2: definitions fixed before any classifier result").

Tasks (positive class): celltype (inh; gate), family (fast; mislabel check), region (spinal; mislabel check).
For every held-out dataset of a task: train on the other labelled datasets (all conditions), hold back 20% of their
cell groups (stratified by dataset, seed 0) for isotonic calibration and thresholds, predict every window of the held-out
dataset. Pooled over held-out datasets: AUC, precision / recall at p >= 0.5, expected calibration error, reliability
bins, abstention curve (threshold -> coverage = recall of the positive class, precision at the data's prevalence and at
pi = 0.2), per noise level and window length. Mislabel check: tau = 1% quantile of p(true label) on calibration windows;
held-out flag rate on swapped labels and held-out false-alarm rate. Leakage probes: dataset identity with 5-fold
GroupKFold by cell group, the tasks under the same grouped CV, and a nu-only classifier per task.

usage: python ml/c2_ladder.py  -> results/c2_summary.csv, c2_abstention.csv, c2_gates.csv, c2_leakage.csv,
       results/plots/c2_abstention.png; per-window predictions in C:/Users/areeb/sagru-work/c1/c2_pred.csv.gz
"""
import csv
import gzip
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
WORK = r"C:\Users\areeb\sagru-work\c1"
TASKS = dict(celltype="inh", family="fast", region="spinal")
META = ["ds", "group", "rec", "split", "win_s", "level", "noise_seed", "start", "true_nu", "family", "fine", "celltype",
        "subtype", "region", "noiseband"]
PI = 0.2
QMIN = dict(celltype=0.811, celltype_avg=0.657)


def make_clf(kind):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)


def prep(df, feats, med=None):
    X = df[feats].astype(float)
    if med is None:
        med = X.median()
    miss = X.isna().astype(float).add_suffix("_nan")
    return pd.concat([X.fillna(med), miss], axis=1).values, med


def calib_split(df, seed=0):
    rng = np.random.default_rng(seed)
    cal = set()
    for ds, g in df.groupby("ds"):
        gs = sorted(g["group"].unique())
        k = max(1, int(round(0.2 * len(gs))))
        cal |= set(rng.permutation(gs)[:k])
    return df["group"].isin(cal)


def lodo(df, task, pos, feats, kind):
    sub = df[df[task] != ""].copy()
    y = (sub[task] == pos).astype(int).values
    sub["y"] = y
    out = []
    taus = []
    for h in sorted(sub["ds"].unique()):
        tr, te = sub[sub["ds"] != h], sub[sub["ds"] == h]
        cmask = calib_split(tr).values
        fit, cal = tr[~cmask], tr[cmask]
        Xf, med = prep(fit, feats)
        clf = make_clf(kind).fit(Xf, fit["y"].values)
        pc = clf.predict_proba(prep(cal, feats, med)[0])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pc, cal["y"].values)
        p = iso.predict(clf.predict_proba(prep(te, feats, med)[0])[:, 1])
        pt_cal = np.where(cal["y"].values == 1, iso.predict(pc), 1 - iso.predict(pc))
        taus.append(float(np.quantile(pt_cal, 0.01)))
        o = te[["ds", "group", "win_s", "level", "true_nu", "y"]].copy()
        o["p"] = p
        o["tau"] = taus[-1]
        out.append(o)
    return pd.concat(out)


def summarize(pred, task, kind, rows, curves, gates):
    for (L, lv), g in list(pred.groupby(["win_s", "level"])) + [((L, "all"), gg) for L, gg in pred.groupby("win_s")]:
        y, p = g["y"].values, g["p"].values
        if len(np.unique(y)) < 2:
            continue
        hat = p >= 0.5
        tp, fp = int((hat & (y == 1)).sum()), int((hat & (y == 0)).sum())
        bins = np.clip((p * 10).astype(int), 0, 9)
        ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
        pt = np.where(y == 1, p, 1 - p)
        mis_flag = float(((1 - pt) < g["tau"].values).mean())          # swapped metadata label flagged
        fa = float((pt < g["tau"].values).mean())                        # correct metadata label flagged
        rows.append(dict(task=task, clf=kind, win_s=L, level=lv, n=len(g), n_pos=int(y.sum()), auc=round(roc_auc_score(y, p), 4),
                         precision_pos=round(tp / max(1, tp + fp), 4), recall_pos=round(tp / max(1, y.sum()), 4),
                         recall_neg=round(int((~hat & (y == 0)).sum()) / max(1, (y == 0).sum()), 4), ece=round(float(ece), 4),
                         mislabel_flagged=round(mis_flag, 4), false_alarm=round(fa, 4)))
        if lv == "all" or lv == "native":
            for t in np.round(np.arange(0.5, 0.996, 0.01), 3):
                tpr = float((p[y == 1] >= t).mean())
                fpr = float((p[y == 0] >= t).mean())
                prev = float(y.mean())
                q_data = tpr * prev / (tpr * prev + fpr * (1 - prev)) if tpr + fpr > 0 else np.nan
                q_pi = tpr * PI / (tpr * PI + fpr * (1 - PI)) if tpr + fpr > 0 else np.nan
                curves.append(dict(task=task, clf=kind, win_s=L, level=lv, threshold=t, coverage=round(tpr, 4), fpr=round(fpr, 5),
                                   precision_data=round(q_data, 4) if q_data == q_data else "", precision_pi02=round(q_pi, 4) if q_pi == q_pi else ""))
    if task == "celltype":
        for L in sorted(pred["win_s"].unique()):
            cs = [c for c in curves if c["task"] == task and c["clf"] == kind and c["win_s"] == L and c["level"] == "all"]
            for qname, qmin in (("native", QMIN["celltype"]), ("avg", QMIN["celltype_avg"])):
                ok = [c for c in cs if c["precision_pi02"] != "" and c["precision_pi02"] > qmin + 0.05 and c["coverage"] >= 0.30]
                best = max(cs, key=lambda c: (c["precision_pi02"] if c["precision_pi02"] != "" else -1) if c["coverage"] >= 0.30 else -1)
                gates.append(dict(task=task, clf=kind, win_s=L, q_min=qname, target=round(qmin + 0.05, 3), passes=int(bool(ok)),
                                  best_precision_at_cov30=best["precision_pi02"] if best["coverage"] >= 0.30 else "",
                                  at_threshold=best["threshold"], coverage=best["coverage"],
                                  first_passing_threshold=ok[0]["threshold"] if ok else ""))
    else:
        for L in sorted(pred["win_s"].unique()):
            r = [x for x in rows if x["task"] == task and x["clf"] == kind and x["win_s"] == L and x["level"] == "all"][0]
            gates.append(dict(task=task, clf=kind, win_s=L, q_min="mislabel check", target=">= 0.90 flagged, FA <= 0.01",
                              passes=int(r["mislabel_flagged"] >= 0.90 and r["false_alarm"] <= 0.01),
                              best_precision_at_cov30="", at_threshold="tau (calibration 1% quantile)", coverage=r["mislabel_flagged"],
                              first_passing_threshold="FA %.4f" % r["false_alarm"]))


def leakage(df, feats):
    out = []
    d = df[df["win_s"] == 30]
    X, _ = prep(d, feats)
    gkf = GroupKFold(n_splits=5)
    yds = d["ds"].values
    acc = []
    for tr, te in gkf.split(X, yds, d["group"].values):
        clf = make_clf("hgb").fit(X[tr], yds[tr])
        acc.append(float((clf.predict(X[te]) == yds[te]).mean()))
    maj = float(pd.Series(yds).value_counts(normalize=True).iloc[0])
    out.append(dict(probe="dataset identity (30 s, all conditions, GroupKFold by cell group)", n_classes=int(pd.Series(yds).nunique()),
                    accuracy=round(float(np.mean(acc)), 4), baseline=round(maj, 4), auc="", note=""))
    for task, pos in TASKS.items():
        s = d[d[task] != ""]
        Xs, _ = prep(s, feats)
        ys = (s[task] == pos).astype(int).values
        aucs = []
        for tr, te in gkf.split(Xs, ys, s["group"].values):
            clf = make_clf("hgb").fit(Xs[tr], ys[tr])
            if len(np.unique(ys[te])) == 2:
                aucs.append(roc_auc_score(ys[te], clf.predict_proba(Xs[te])[:, 1]))
        out.append(dict(probe="%s under GroupKFold by cell group (same datasets in train and test)" % task, n_classes=2, accuracy="",
                        baseline="", auc=round(float(np.mean(aucs)), 4), note="compare with the leave-one-dataset-out AUC"))
    return out


def main():
    df = pd.read_csv(os.path.join(WORK, "features.csv.gz"), keep_default_na=True)
    for c in ("family", "fine", "celltype", "subtype", "region"):
        df[c] = df[c].fillna("")
    feats = [c for c in df.columns if c not in META]
    rows, curves, gates, preds = [], [], [], []
    for task, pos in TASKS.items():
        for kind in ("lr", "hgb"):
            pred = lodo(df, task, pos, feats, kind)
            pred["task"], pred["clf"] = task, kind
            preds.append(pred)
            summarize(pred, task, kind, rows, curves, gates)
            print("%-9s %-3s done: AUC (all levels) %s" % (task, kind, [r["auc"] for r in rows if r["task"] == task and r["clf"] == kind and r["level"] == "all"]), flush=True)
        # nu-only probe (matched-nu check): leave-one-dataset-out with the noise level alone
        pred = lodo(df, task, pos, ["nu"], "lr")
        pred["task"], pred["clf"] = task, "nu_only"
        preds.append(pred)
        summarize(pred, task, "nu_only", rows, curves, [])
    pd.concat(preds).to_csv(os.path.join(WORK, "c2_pred.csv.gz"), index=False)
    for name, data in (("c2_summary.csv", rows), ("c2_abstention.csv", curves), ("c2_gates.csv", gates), ("c2_leakage.csv", leakage(df, feats))):
        with open(os.path.join(RES, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for g in gates:
        print(g)


if __name__ == "__main__":
    main()
