"""Phase E4 summary and gate HE4 (protocol: ml/e4_stack.py docstring).

Per ensemble type (delays at D = 4 / 6 / 8 / 16; groups, ncl_l1 / l3 / l10, seeds at D = 8), evaluation set (EXC
validation, external pooled) and level: per cell group, the mean over seeds of r and bias for the stacker (plain and
+dis), the plain average and every single expert with delay D. The best single expert = the one with the highest median
r on that set (a choice that favours the baseline). Paired differences per cell group, median with a 95% bootstrap
interval (10,000); averaged = per-group mean over the five levels. HE4 passes for a stacker if it beats the best single
expert by >= 0.01 at native noise or >= 0.02 averaged, with the interval excluding 0, without raising the median |bias|
by more than 0.1. Separately: +dis minus plain stack.
-> results/e4_summary.csv, results/e4_gate.csv
"""
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rng = np.random.default_rng(0)


def boot(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    b = np.median(v[rng.integers(0, len(v), (10000, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v)


def main():
    d = pd.read_csv(os.path.join(RES, "e4_eval.csv.gz"), low_memory=False)
    pb = os.path.join(RES, "e4b_eval.csv.gz")
    if os.path.exists(pb):                                    # attempt 2 (convex stackers); baselines from attempt 1
        d = pd.concat([d, pd.read_csv(pb, low_memory=False)], ignore_index=True)
    d["type"] = d.ensemble.str.replace(r"_s\d$", "", regex=True)
    d["vname"] = d.variant.str.extract(r"(D\d+)$")[0]
    single = d.variant.str.startswith("single_")
    d["kind"] = np.where(single, "single:" + d.experts.astype(str).str.replace(r"_s\d+", "", regex=True),
                         d.variant.str.replace(r"_D\d+$", "", regex=True))
    d["absbias"] = d.bias.abs()
    g = d.groupby(["type", "vname", "set", "level", "kind", "group"]).agg(r=("r", "mean"), absbias=("absbias", "mean")).reset_index()
    rows, gates = [], []
    for (t, vn, st), x in g.groupby(["type", "vname", "set"]):
        nat = x[x.level == "native"].pivot(index="group", columns="kind", values="r")
        avg = x.groupby(["group", "kind"]).r.mean().unstack("kind")
        ab = x[x.level == "native"].pivot(index="group", columns="kind", values="absbias")
        singles = [c for c in nat.columns if c.startswith("single:")]
        if not singles:
            continue
        best = max(singles, key=lambda c: nat[c].median())
        for kind in ("stack", "stack+dis", "cvx+dis", "cvx", "cvxs", "average"):
            if kind not in nat:
                continue
            for cond, tab in (("native", nat), ("avg", avg)):
                m, lo, hi, n = boot(tab[kind] - tab[best])
                rows.append(dict(type=t, D=vn, set=st, level=cond, variant=kind, vs=best, n=n, r=round(float(tab[kind].median()), 4),
                                 r_best=round(float(tab[best].median()), 4), dr=round(m, 4), lo=round(lo, 4), hi=round(hi, 4),
                                 absbias=round(float(ab[kind].median()), 3), absbias_best=round(float(ab[best].median()), 3)))
        for kind in ("stack", "stack+dis", "cvx+dis", "cvx", "cvxs"):
            if kind not in nat:
                continue
            rn = [r for r in rows if r["type"] == t and r["D"] == vn and r["set"] == st and r["variant"] == kind]
            n_, a_ = [r for r in rn if r["level"] == "native"][0], [r for r in rn if r["level"] == "avg"][0]
            ok = ((n_["dr"] >= 0.01 and n_["lo"] > 0) or (a_["dr"] >= 0.02 and a_["lo"] > 0)) and (n_["absbias"] - n_["absbias_best"] <= 0.1)
            gates.append(dict(attempt=1 if kind.startswith("stack") else 2, primary=int(kind in ("stack", "stack+dis", "cvx+dis")),
                              type=t, D=vn, set=st, variant=kind, best_single=best, dr_native=n_["dr"], ci_native="[%+.4f, %+.4f]" % (n_["lo"], n_["hi"]),
                              dr_avg=a_["dr"], ci_avg="[%+.4f, %+.4f]" % (a_["lo"], a_["hi"]), absbias_change=round(n_["absbias"] - n_["absbias_best"], 3),
                              passes=int(ok)))
        for a_, b_ in (("stack+dis", "stack"), ("cvx+dis", "cvx"), ("cvx+dis", "average")):
            if a_ in nat and b_ in nat:
                for cond, tab in (("native", nat), ("avg", avg)):
                    m, lo, hi, n = boot(tab[a_] - tab[b_])
                    rows.append(dict(type=t, D=vn, set=st, level=cond, variant=a_, vs=b_, n=n, r=round(float(tab[a_].median()), 4),
                                     r_best=round(float(tab[b_].median()), 4), dr=round(m, 4), lo=round(lo, 4), hi=round(hi, 4)))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "e4_summary.csv"), index=False)
    gt = pd.DataFrame(gates)
    gt.to_csv(os.path.join(RES, "e4_gate.csv"), index=False)
    pd.set_option("display.width", 250)
    print(gt.to_string(index=False))
    for att in (1, 2):
        g_ = gt[(gt.attempt == att) & (gt.primary == 1)]
        if len(g_):
            print("HE4 attempt %d (primary %s): %s (%d of %d comparisons pass)" % (att, "stack / stack+dis" if att == 1 else "cvx+dis",
                  "PASS" if g_.passes.any() else "FAIL", int(g_.passes.sum()), len(g_)))


if __name__ == "__main__":
    main()
