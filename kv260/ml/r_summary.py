"""Physics and Bayesian run: tables and pre-registered comparisons from the evaluation rows.

    python ml/r_summary.py <what> [...]      what: curve | r2 | r3a | r3bc | r4 | r5 | hr3 | post | fixed | all
        -> printed tables, results/r_summary_<what>.txt

Statistic (EXPERIMENTS.md, pre-registration): per cell group, r averaged over the levels a comparison names (a level in
which the group has no recording is skipped); the paired difference candidate minus comparator of the same seed,
averaged over seeds; the median over cell groups with a 95% interval from 10,000 bootstrap resamples of cell groups.
A variant with a single seed (the smoother) is paired with every seed of the other side.
"""
import csv
import warnings
warnings.simplefilter("ignore")
import glob
import gzip
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
ALL = ["native", "nu2", "nu4", "nu6", "nu8"]
HIGH = ["nu4", "nu6", "nu8"]
SETS = {"val": "EXC validation", "external": "held-out datasets"}


def load(names):
    d = pd.concat([pd.read_csv(os.path.join(RES, n)) for n in names if os.path.exists(os.path.join(RES, n))], ignore_index=True)
    return d


def per_group(d, variant, eval_set, levels, rho=0.0, col="r"):
    """DataFrame index group, columns seed: the level-mean of `col`."""
    x = d[(d.variant == variant) & (d.eval_set == eval_set) & d.level.isin(levels) & (d.rho == rho)]
    if x.empty:
        return None
    return x.groupby(["group", "seed"])[col].mean().unstack("seed")


def paired(d, cand, comp, eval_set, levels, rho=0.0, rho_comp=None, col="r", absval=False, n_boot=10000):
    a = per_group(d, cand, eval_set, levels, rho, col)
    b = per_group(d, comp, eval_set, levels, rho if rho_comp is None else rho_comp, col)
    if a is None or b is None:
        return None
    if absval:
        a, b = a.abs(), b.abs()
    seeds = sorted(set(a.columns) | set(b.columns))
    ga = lambda s: a[s] if s in a.columns else a[a.columns[0]]
    gb = lambda s: b[s] if s in b.columns else b[b.columns[0]]
    diffs = pd.concat([(ga(s) - gb(s)).rename(s) for s in seeds], axis=1).dropna()
    v = diffs.mean(axis=1).values
    rng = np.random.default_rng(0)
    bs = np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
    return dict(n=len(v), median=float(np.median(v)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                per_seed=[float(np.median(diffs[s].values)) for s in seeds],
                a=float(np.median(pd.concat([ga(s) for s in seeds], axis=1).loc[diffs.index].mean(axis=1))),
                b=float(np.median(pd.concat([gb(s) for s in seeds], axis=1).loc[diffs.index].mean(axis=1))))


def fmt(p):
    if p is None:
        return "no data"
    return "%+.4f [%+.4f, %+.4f] (n = %d; seeds %s; medians %.4f vs %.4f)" % (p["median"], p["lo"], p["hi"], p["n"],
                                                                          ", ".join("%+.4f" % s for s in p["per_seed"]), p["a"], p["b"])


def level_table(d, variants, eval_set, rho=0.0, col="r", absval=False):
    """Median over cell groups of the seed-mean, per level and averaged over noise."""
    rows = []
    for v in variants:
        row = dict(variant=v, set=eval_set)
        for name, levels in [(l, [l]) for l in ALL] + [("avg", ALL)]:
            g = per_group(d, v, eval_set, levels, rho, col)
            row[name] = float((g.abs() if absval else g).mean(axis=1).median()) if g is not None else np.nan
        g = per_group(d, v, eval_set, ALL, rho, col)
        row["groups"] = len(g) if g is not None else 0
        rows.append(row)
    return pd.DataFrame(rows)


def counts(d, variant, eval_set, level="native", rho=0.0):
    """Median over cell groups of: isolated-spike count (inferred spikes per true isolated spike) and burst ratio."""
    x = d[(d.variant == variant) & (d.eval_set == eval_set) & (d.level == level) & (d.rho == rho)]
    if x.empty:
        return np.nan, np.nan
    g = x.groupby("group").agg(n_single=("n_single", "sum"), single=("single_mean", "mean"), bt=("burst_true", "sum"), bi=("burst_inferred", "sum"))
    burst = (g.bi / g.bt)[g.bt > 0]
    return float(g.single[g.n_single > 0].median()), float(burst.median() - 1.0) if len(burst) else np.nan


def gate(text, ok):
    return "%s -> %s" % (text, "PASS" if ok else "FAIL")


def main():
    what = sys.argv[1:] or ["all"]
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: "%.4f" % v)
    out = []
    say = lambda s="": (print(s), out.append(s))
    if "curve" in what or "r2" in what or "all" in what:
        d = load(["r_eval_r2.csv.gz"])
        say("== R2: delay curve, single models (median over cell groups of the mean over 3 seeds) ==")
        vs = ["sep%d" % k for k in (2, 3, 4, 5, 6, 7, 8, 16)] + ["avg246", "avg666", "avg23456_eq", "avg23456_w", "h28d6", "h48d6", "base8", "base4"]
        for s in SETS:
            say(level_table(d, vs, s).to_string(index=False))
        say("== harness check: base8 (this run's training script) against sep8 = S0 (the deployed model class), averaged over noise ==")
        for s in SETS:
            say("%-18s %s" % (SETS[s], fmt(paired(d, "base8", "sep8", s, ALL))))
        say("== HR1: avg246 against avg666 ==")
        r = {s: paired(d, "avg246", "avg666", s, ALL) for s in SETS}
        for s in SETS:
            say("%-18s %s" % (SETS[s], fmt(r[s])))
        say(gate("HR1 (>= +0.01 on both)", all(r[s]["median"] >= 0.01 for s in SETS)))
        say("   for reference, avg246 against the single d = 6 model: " + "; ".join("%s %s" % (SETS[s], fmt(paired(d, "avg246", "sep6", s, ALL))) for s in SETS))
        say("   and avg666 against the single d = 6 model: " + "; ".join("%s %s" % (SETS[s], fmt(paired(d, "avg666", "sep6", s, ALL))) for s in SETS))
        say("== HR1b: five delays against avg246 ==")
        ok_any = False
        for v in ("avg23456_eq", "avg23456_w"):
            r = {s: paired(d, v, "avg246", s, ALL) for s in SETS}
            r8 = {s: paired(d, v, "avg246", s, ["nu8"]) for s in SETS}
            for s in SETS:
                say("%-12s %-18s avg %s | nu8 %s" % (v, SETS[s], fmt(r[s]), fmt(r8[s])))
            ok = all(r[s]["median"] >= 0.005 for s in SETS) and all(r8[s]["median"] >= -0.01 for s in SETS)
            ok_any |= ok
            say(gate("  %s (>= +0.005 on both, nu8 not below -0.01)" % v, ok))
        say(gate("HR1b (either weighting)", ok_any))
        say("== HR2: one d = 6 model with 28 hidden units against avg246 ==")
        r = {s: paired(d, "h28d6", "avg246", s, ALL) for s in SETS}
        for s in SETS:
            say("%-18s %s" % (SETS[s], fmt(r[s])))
        say(gate("HR2 (>= -0.005 on both)", all(r[s]["median"] >= -0.005 for s in SETS)))
        for v in ("h28d6", "h48d6"):
            say("   %s against the single 16-unit d = 6 model: " % v + "; ".join("%s %s" % (SETS[s], fmt(paired(d, v, "sep6", s, ALL))) for s in SETS))
        say("== counts at native noise (float): isolated-spike count, burst count bias ==")
        for v in vs:
            say("%-12s " % v + " | ".join("%s: isolated %.2f, bursts %+.2f" % ((SETS[s],) + counts(d, v, s)) for s in SETS))
        say("== median |bias| ==")
        for s in SETS:
            say(level_table(d, vs, s, col="bias", absval=True)[["variant", "set", "native", "nu8", "avg"]].to_string(index=False))
    if "r3a" in what or "all" in what:
        d = load(["r_eval_r3a.csv.gz"])
        if len(d):
            say("== R3a: training noise (rows: evaluation noise share rho 0 = standard, 1 = constant) ==")
            for rho in (0.0, 1.0):
                for s in SETS:
                    say("evaluation rho %g\n" % rho + level_table(d, ["base8", "mix8", "const8"], s, rho).to_string(index=False))
            for rho in (0.0, 1.0):
                a = paired(d, "base8", "const8", "val", HIGH, rho)
                b = paired(d, "base8", "const8", "val", ["native"], rho)
                say("HR4a, evaluation rho %g: current - constant, EXC validation, nu 4/6/8: %s | native: %s" % (rho, fmt(a), fmt(b)))
                if rho == 0.0:
                    say(gate("HR4a (current ahead by >= +0.01 at nu 4/6/8, not behind by more than 0.005 at native)", a["median"] >= 0.01 and b["median"] >= -0.005))
                a = paired(d, "mix8", "base8", "val", HIGH, rho)
                b = paired(d, "mix8", "base8", "val", ["native"], rho)
                say("HR4b, evaluation rho %g: mixture - current, EXC validation, nu 4/6/8: %s | native: %s" % (rho, fmt(a), fmt(b)))
                if rho == 0.0:
                    say(gate("HR4b (>= +0.01 at nu 4/6/8, not behind by more than 0.005 at native)", a["median"] >= 0.01 and b["median"] >= -0.005))
            for v in ("const8", "mix8"):
                say("   held-out datasets, %s - base8, averaged over noise (standard evaluation noise): %s" % (v, fmt(paired(d, v, "base8", "external", ALL))))
    if "r3bc" in what or "all" in what:
        d = load(["r_eval_r3b.csv.gz", "r_eval_r3c.csv.gz"])
        if len(d):
            vs = sorted(set(d.variant))
            say("== R3b / R3c ==")
            for s in SETS:
                say(level_table(d, vs, s).to_string(index=False))
            for v in vs:
                if v.startswith("rec8"):
                    a = paired(d, v, "base8", "external", ALL)
                    b = paired(d, v, "base8", "val", ["native"])
                    say("HR5 %s - base8: held-out, averaged over noise: %s | EXC validation, native: %s" % (v, fmt(a), fmt(b)))
                    say(gate("HR5 (>= +0.01 on held-out, not behind by more than 0.005 at native on EXC validation)", a["median"] >= 0.01 and b["median"] >= -0.005))
                if v.startswith("diff8"):
                    for s in SETS:
                        say("R3c diff8 - base8, %s, averaged over noise: %s" % (SETS[s], fmt(paired(d, v, "base8", s, ALL))))
    if "hr3" in what or "all" in what:
        d = load(["r_eval_r2.csv.gz", "r1_bayes.csv.gz", "r1_bayes_external.csv.gz", "r1_oasis.csv.gz"])
        if "bay_fam_d6" in set(d.variant):
            say("== HR3: the smoother against the GRU at the same delay (median over cell groups) ==")
            for s in SETS:
                vs = [v for dd in (2, 4, 6, 8) for v in ("sep%d" % dd, "bay_fam_d%d" % dd, "bay_self_d%d" % dd, "oasis_d%d" % dd)]
                say(level_table(d, vs, s).to_string(index=False))
                for dd in (2, 4, 6, 8):
                    for v in ("bay_fam", "bay_self", "oasis"):
                        for name, lv in (("avg", ALL), ("native", ["native"]), ("nu8", ["nu8"])):
                            p = paired(d, "%s_d%d" % (v, dd), "sep%d" % dd, s, lv)
                            if p is not None:
                                say("  %s d = %d, %s, %s: smoother - GRU %s" % (v, dd, SETS[s], name, fmt(p)))
            say("== R2 item 4: the smoother's own lags 2, 4, 6 averaged against its lag 6 ==")
            for v in ("bay_fam", "bay_self"):
                for s in SETS:
                    say("%s %s: %s" % (v, SETS[s], fmt(paired(d, "%s_avg246" % v, "%s_d6" % v, s, ALL))))
            say("== |bias| and counts at native noise ==")
            for s in SETS:
                for v in ("bay_fam_d8", "bay_self_d8", "sep8"):
                    g = per_group(d, v, s, ["native"], col="bias")
                    if g is not None:
                        say("%-12s %-18s median bias %+.3f, median |bias| %.3f, isolated %.2f, bursts %+.2f" % ((v, SETS[s], float(g.mean(axis=1).median()),
                                                                                                           float(g.abs().mean(axis=1).median())) + counts(d, v, s)))
            say("== HR3 by dataset family at native noise, d = 8: smoother (family parameters) minus GRU, median over the family's cell groups ==")
            x = d[(d.level == "native") & d.variant.isin(["bay_fam_d8", "sep8"])]
            g = x.groupby(["eval_set", "ds", "group", "variant"]).r.mean().unstack("variant").dropna()
            g["diff"] = g["bay_fam_d8"] - g["sep8"]
            say(g.groupby(["eval_set", "ds"]).agg(groups=("diff", "size"), smoother=("bay_fam_d8", "median"), gru=("sep8", "median"), diff=("diff", "median")).to_string())
    if "r4" in what or "all" in what:
        d = load(["r_eval_r4_val.csv.gz", "r_eval_r4_ext.csv.gz", "r_eval_r4prep.csv.gz", "r1_bayes.csv.gz", "r1_bayes_external.csv.gz"])
        if len(d):
            say("== R4 / HR6: GRU with the smoother's estimate as a second input ==")
            say("(base = one-input recipe; prep = one input, trained on the 16 prepared noise realizations; bay = two inputs; bay_fam = the smoother alone)")
            for s in SETS:
                say(level_table(d, ["base4", "prep4", "bay4", "bay_fam_d4", "base8", "prep8", "bay8", "bay_fam_d8"], s).to_string(index=False))
            say("== R4: control and the smoother alone, averaged over noise ==")
            new_ind = ["DS28", "DS29", "DS30", "DS31", "DS32", "DS33"]
            for dd in (4, 8):
                for s in SETS:
                    for cand, comp in (("prep%d", "base%d"), ("bay%d", "prep%d"), ("bay%d", "bay_fam_d%d")):
                        say("d = %d %-18s %-5s minus %-11s %s" % (dd, SETS[s], cand % dd, comp % dd, fmt(paired(d, cand % dd, comp % dd, s, ALL))))
                say("d = %d held-out datasets |bias| change, bay minus base: %s" % (dd, fmt(paired(d, "bay%d" % dd, "base%d" % dd, "external", ALL, col="bias", absval=True))))
                for lab, part in (("DS28 to DS33 (indicators not in training)", d[d.ds.isin(new_ind)]), ("the other held-out datasets", d[~d.ds.isin(new_ind)])):
                    say("d = %d held-out, %s: bay minus base %s" % (dd, lab, fmt(paired(part, "bay%d" % dd, "base%d" % dd, "external", ALL))))
                for lv in ("native", "nu8"):
                    say("d = %d held-out, %s only: bay minus base %s" % (dd, lv, fmt(paired(d, "bay%d" % dd, "base%d" % dd, "external", [lv]))))
            ok = False
            for dd in (4, 8):
                a = paired(d, "bay%d" % dd, "base%d" % dd, "val", ALL)
                b = paired(d, "bay%d" % dd, "base%d" % dd, "val", ALL, col="bias", absval=True)
                e = paired(d, "bay%d" % dd, "base%d" % dd, "external", ALL)
                if a is None:
                    continue
                say("HR6 d = %d: EXC validation %s | |bias| change %s | held-out %s" % (dd, fmt(a), fmt(b), fmt(e)))
                ok |= a["median"] >= 0.01 and b["median"] <= 0.05
            say(gate("HR6 (>= +0.01 on EXC validation at either delay, |bias| not worse by more than 0.05)", ok))
    if "post" in what or "all" in what:
        d = load(["r_eval_r2.csv.gz", "r_eval_post.csv.gz"])
        if "avg888_S0" in set(d.variant):
            say("== Description added after R2 (not a registered comparison): three seeds of the deployed d = 8 class, averaged ==")
            for s in SETS:
                say(level_table(d, ["sep8", "avg888_S0", "base8", "avg888_base", "avg666", "avg246"], s).to_string(index=False))
            for s in SETS:
                for cand, comp in (("avg888_S0", "sep8"), ("avg888_base", "base8"), ("avg888_S0", "avg666"), ("avg888_S0", "avg246")):
                    say("%-18s %-11s minus %-6s %s" % (SETS[s], cand, comp, fmt(paired(d, cand, comp, s, ALL))))
    if "r5" in what or "all" in what:
        d = load(["r_eval_r5.csv.gz"])
        if len(d):
            say("== R5 / HR7: extra inputs on DS28 to DS33, held-out DS30 / DS31 / DS32 pooled ==")
            d = d.copy()
            d["heldout"] = d["eval_set"]
            d["eval_set"] = "r5"

            def burst(variant):
                """Per cell group: seed-mean of (inferred / true spikes in bursts) - 1, at native noise."""
                x = d[(d.variant == variant) & (d.level == "native") & (d.burst_true > 0)].copy()
                x["bb"] = x.burst_inferred / x.burst_true - 1.0
                return x.groupby("group").bb.mean()

            def single(variant):
                x = d[(d.variant == variant) & (d.level == "native") & (d.n_single > 0)]
                return x.groupby("group").single_mean.mean()

            vs = ["r5_base", "r5_f0", "r5_npil"]
            say(level_table(d, vs, "r5").to_string(index=False))
            say(level_table(d, vs, "r5", col="bias", absval=True)[["variant", "native", "nu8", "avg"]].to_string(index=False))
            bb = {v: burst(v) for v in vs}
            rng = np.random.default_rng(0)
            for v in vs:
                say("%-8s burst-count bias at native noise: median %+.3f, median magnitude %.3f (n = %d cell groups); isolated-spike count median %.3f; "
                    "median bias %+.3f" % (v, bb[v].median(), bb[v].abs().median(), len(bb[v]), single(v).median(),
                                           per_group(d, v, "r5", ["native"], col="bias").mean(axis=1).median()))
            for v in ("r5_f0", "r5_npil"):
                j = pd.concat([bb["r5_base"].abs().rename("b"), bb[v].abs().rename("c")], axis=1).dropna()
                red = 1.0 - j.c.median() / j.b.median()
                idx = rng.integers(0, len(j), (10000, len(j)))
                bs = 1.0 - np.median(j.c.values[idx], axis=1) / np.median(j.b.values[idx], axis=1)
                r = paired(d, v, "r5_base", "r5", ALL)
                rn = paired(d, v, "r5_base", "r5", ["native"])
                say("HR7 %s: burst-bias magnitude reduced by %.1f%% [%.1f%%, %.1f%%] (%.3f -> %.3f); r averaged over noise %s; r native %s"
                    % (v, 100 * red, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), j.b.median(), j.c.median(), fmt(r), fmt(rn)))
                say(gate("HR7 %s (burst-bias magnitude down by at least a quarter, r not worse by more than 0.005)" % v, red >= 0.25 and r["median"] >= -0.005))
                for h in sorted(set(d.heldout)):
                    g = d[d.heldout == h].group.unique()
                    jj = j[j.index.isin(g)]
                    x = d[d.heldout == h]
                    pr = paired(x, v, "r5_base", "r5", ALL)
                    say("   held-out %s: burst-bias magnitude %.3f -> %.3f (n = %d); r averaged over noise %+.4f" % (h, jj.b.median(), jj.c.median(), len(jj), pr["median"]))
    if ("fixed" in what or "all" in what) and os.path.exists(os.path.join(RES, "r_fixed.csv.gz")):
        d = load(["r_fixed.csv.gz"])
        say("== Fixed point [fixed-sim]: the deployed 12-bit formats against float; same models, same noise (ml/r_fixed.py) ==")
        vs = sorted({v.split("@")[0] for v in set(d.variant)})
        both = [v + "@" + f for v in vs for f in ("float", "fixed")]
        for s in SETS:
            say(level_table(d, both, s).to_string(index=False))
        for v in vs:
            for s in SETS:
                say("%-7s %-18s fixed minus float, averaged over noise: %s" % (v, SETS[s], fmt(paired(d, v + "@fixed", v + "@float", s, ALL))))
        say("== counts at native noise: median bias, median |bias|, isolated-spike count, bursts ==")
        for v in both:
            for s in SETS:
                g = per_group(d, v, s, ["native"], col="bias")
                say("%-13s %-18s median bias %+.3f, median |bias| %.3f, isolated %.2f, bursts %+.2f" % ((v, SETS[s], float(g.mean(axis=1).median()),
                                                                                                    float(g.abs().mean(axis=1).median())) + counts(d, v, s)))
        if "avg246" in vs and "sep6" in vs:
            say("== the delay ensemble against one d = 6 model, in each number format, averaged over noise ==")
            for f in ("float", "fixed"):
                for s in SETS:
                    say("%-5s %-18s avg246 minus sep6: %s" % (f, SETS[s], fmt(paired(d, "avg246@" + f, "sep6@" + f, s, ALL))))
    with open(os.path.join(RES, "r_summary_%s.txt" % "_".join(what)), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
