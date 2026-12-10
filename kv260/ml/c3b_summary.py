"""Phase C3b summary: count-preserving fine-tunes against the deployed bank of the same seed.

generalist: c3b_gen_<loss><L>_s<s> vs S0_s<s> on EXC validation (results/c3b_eval.csv.gz vs results/n1_eval.csv.gz)
gcamp8:     c3b_gcamp8_<heldout>_<loss><L>_s<s> vs gcamp8_<heldout>_a_s<s> on the fold's held-out dataset
Per level: median r (per cell group, mean over seeds) and the paired difference [95% bootstrap CI]; pooled isolated-spike
count (mean inferred spikes per isolated true spike) and burst count bias (sum(inferred - true)/sum(true)); median bias
and error. Gate: burst bias within +-0.10 and isolated count within 0.90-1.10 (native), r loss <= 0.005 at native and
<= 0.01 averaged over levels. -> results/c3b_summary.csv, printed. --fixed: the same on the bit-exact rows
(results/e0_c3b_fixed_*.csv.gz) -> results/c3b_summary_fixed.csv.
"""
import collections
import csv
import gzip
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results")
LEVELS = ["native", "nu2", "nu4", "nu6", "nu8"]
rng = np.random.default_rng(0)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def rows_of(path):
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    fixed = "--fixed" in sys.argv          # E0 item 2: the same gate on the bit-exact re-evaluation (ml/e0_c3b_fixed.py)
    if fixed:
        import glob
        R = [r for p in sorted(glob.glob(os.path.join(RES, "e0_c3b_fixed_*.csv.gz"))) for r in rows_of(p)]
    else:
        R = rows_of(os.path.join(RES, "c3b_eval.csv.gz")) + [r for r in rows_of(os.path.join(RES, "n1_eval.csv.gz"))
                                                              if r["model"].startswith(("S0_s", "gcamp8_DS"))]
    v = {(r["model"], r["eval_set"], r["group"], r["level"]): r for r in R}
    out = []
    jobs = []
    for loss in ("cnt", "bur"):
        for lam in (1, 3):
            jobs.append(("generalist", loss, lam, [("c3b_gen_%s%d_s%d" % (loss, lam, s), "S0_s%d" % s, "val", s) for s in (0, 1, 2)]))
            jobs.append(("gcamp8", loss, lam, [("c3b_gcamp8_%s_%s%d_s%d" % (h, loss, lam, s), "gcamp8_%s_a_s%d" % (h, s), "external", s)
                                               for h in ("DS30", "DS31", "DS32") for s in (0, 1, 2)]))
    for target, loss, lam, pairs in jobs:
        res = {}
        for lv in LEVELS + ["avg"]:
            levels = LEVELS if lv == "avg" else [lv]
            per = collections.defaultdict(lambda: collections.defaultdict(list))
            ev = collections.defaultdict(float)
            for new, ref, es, s in pairs:
                groups = {k[2] for k in v if k[0] == new and k[1] == es}
                for g in groups:
                    a = [f(v[(new, es, g, l)]["r"]) for l in levels if (new, es, g, l) in v and (ref, es, g, l) in v]
                    b = [f(v[(ref, es, g, l)]["r"]) for l in levels if (new, es, g, l) in v and (ref, es, g, l) in v]
                    if not a:
                        continue
                    per[g]["new"].append(np.nanmean(a))
                    per[g]["ref"].append(np.nanmean(b))
                    for l in levels:
                        if (new, es, g, l) in v and (ref, es, g, l) in v:
                            per[g]["bias_new"].append(f(v[(new, es, g, l)]["bias"]))
                            per[g]["bias_ref"].append(f(v[(ref, es, g, l)]["bias"]))
                            per[g]["err_new"].append(f(v[(new, es, g, l)]["error"]))
                            per[g]["err_ref"].append(f(v[(ref, es, g, l)]["error"]))
                            for tag, m in (("new", new), ("ref", ref)):
                                row = v[(m, es, g, l)]
                                ns = f(row["n_single"]) if row["n_single"] != "" else 0.0
                                ev[tag + "_ns"] += ns
                                ev[tag + "_ss"] += f(row["single_mean"]) * ns if row["single_mean"] not in ("", None) else 0.0
                                ev[tag + "_bt"] += f(row["burst_true"]) if row["burst_true"] != "" else 0.0
                                ev[tag + "_bi"] += f(row["burst_inferred"]) if row["burst_inferred"] != "" else 0.0
            d = np.array([np.mean(x["new"]) - np.mean(x["ref"]) for x in per.values()])
            d = d[np.isfinite(d)]
            bs = np.median(d[rng.integers(0, len(d), (10000, len(d)))], axis=1) if len(d) > 1 else np.array([np.nan])
            res[lv] = dict(n=len(d), r_new=float(np.nanmedian([np.mean(x["new"]) for x in per.values()])),
                           r_ref=float(np.nanmedian([np.mean(x["ref"]) for x in per.values()])),
                           dr=float(np.median(d)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                           bias_new=float(np.nanmedian([np.mean(x["bias_new"]) for x in per.values()])),
                           bias_ref=float(np.nanmedian([np.mean(x["bias_ref"]) for x in per.values()])),
                           err_new=float(np.nanmedian([np.mean(x["err_new"]) for x in per.values()])),
                           err_ref=float(np.nanmedian([np.mean(x["err_ref"]) for x in per.values()])),
                           single_new=ev["new_ss"] / ev["new_ns"] if ev["new_ns"] else np.nan,
                           single_ref=ev["ref_ss"] / ev["ref_ns"] if ev["ref_ns"] else np.nan,
                           burst_new=(ev["new_bi"] - ev["new_bt"]) / ev["new_bt"] if ev["new_bt"] else np.nan,
                           burst_ref=(ev["ref_bi"] - ev["ref_bt"]) / ev["ref_bt"] if ev["ref_bt"] else np.nan)
            if res[lv]["n"] == 0:
                continue
            out.append(dict(target=target, loss=loss, lam=lam, level=lv, **{k: (round(x, 4) if isinstance(x, float) else x) for k, x in res[lv].items()}))
        if "native" not in res or res["native"]["n"] == 0:
            continue
        nat, avg = res["native"], res["avg"]
        ok = (abs(nat["burst_new"]) <= 0.10 and 0.90 <= nat["single_new"] <= 1.10 and nat["dr"] >= -0.005 and avg["dr"] >= -0.01)
        out.append(dict(target=target, loss=loss, lam=lam, level="GATE", n=nat["n"], r_new="PASS" if ok else "FAIL",
                        r_ref="burst %+.3f single %.3f dr_native %+.4f dr_avg %+.4f" % (nat["burst_new"], nat["single_new"], nat["dr"], avg["dr"])))
    with open(os.path.join(RES, "c3b_summary_fixed.csv" if fixed else "c3b_summary.csv"), "w", newline="") as fh:
        keys = sorted({k for r in out for k in r}, key=lambda k: list(out[0]).index(k) if k in out[0] else 99)
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    for r in out:
        print({k: r[k] for k in r if k not in ("r_ref",) or r["level"] == "GATE"} if r["level"] in ("native", "avg", "nu8", "GATE") else "", end="\n" if r["level"] in ("native", "avg", "nu8", "GATE") else "")


if __name__ == "__main__":
    main()
