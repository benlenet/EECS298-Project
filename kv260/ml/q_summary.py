"""d = 5 run: tables and the pre-registered gates (EXPERIMENTS.md, "d = 5 at high noise: pre-registration").

    python ml/q_summary.py <what> [...]    what: q0 | stagea | q2 | q3 | q4 | q5 | ctx | all  -> results/q_summary_<what>.txt

Statistic: a level's value = median over cell groups of the 3-seed mean of r (interval: 10,000 bootstrap resamples of
cell groups); a comparison = ml/r_summary.paired (candidate minus comparator of the same seed, averaged over seeds,
median over cell groups). "% max" = value / 0.593 (the 16-unit d = 16 model at nu = 8 on EXC validation).
"""
import os
import sys
import warnings

warnings.simplefilter("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r_summary import ALL, SETS, fmt, paired, per_group  # noqa: E402

RES = os.path.join(HERE, "..", "results")
REF, TARGET = 0.593, 0.534


def load(*names):
    fs = [os.path.join(RES, n) for n in names if os.path.exists(os.path.join(RES, n))]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(["variant", "seed", "eval_set", "level", "rho", "group"], keep="last")


def value(d, v, s, levels, n_boot=10000):
    """Median over cell groups of the seed-mean r, its bootstrap interval and per-seed medians."""
    g = per_group(d, v, s, levels)
    if g is None:
        return None
    m = g.mean(axis=1).dropna().values
    rng = np.random.default_rng(0)
    bs = np.median(m[rng.integers(0, len(m), (n_boot, len(m)))], axis=1)
    return dict(med=float(np.median(m)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(m),
                seeds=[float(np.median(g[c].dropna())) for c in g.columns])


def table(d, vs, s, own16=None):
    """Rows: native, nu = 8, averaged over noise; % of 0.593 at nu = 8 and averaged; % of the own d = 16 version."""
    rows = []
    for v in vs:
        nat, n8, avg = value(d, v, s, ["native"]), value(d, v, s, ["nu8"]), value(d, v, s, ALL)
        if n8 is None:
            continue
        row = dict(variant=v, set=s, native=nat["med"], nu8=n8["med"], nu8_lo=n8["lo"], nu8_hi=n8["hi"], avg=avg["med"],
                   pct_max_nu8=100 * n8["med"] / REF, seeds_nu8=" ".join("%.3f" % x for x in n8["seeds"]), groups=n8["n"])
        if own16 and v in own16:
            o = value(d, own16[v], s, ["nu8"])
            if o is not None:
                row["pct_own16_nu8"] = 100 * n8["med"] / o["med"]
        rows.append(row)
    return pd.DataFrame(rows)


def gate(text, ok):
    return "%s -> %s" % (text, "PASS" if ok else "FAIL")


def main():
    what = sys.argv[1:] or ["all"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: "%.4f" % v)
    for w in (["q0", "stagea", "q2", "q3", "q4", "q5", "ctx"] if "all" in what else what):
        out = []
        say = lambda s="": (print(s), out.append(s))
        if w == "q0":
            q = load("q_eval_q0.csv.gz")
            r = load("r_eval_r2.csv.gz")
            say("== Q0: the 16-unit d = 5 and d = 16 models, physics-run rows (r_eval_r2) against this run's re-training and evaluation ==")
            for s in SETS:
                say(table(r, ["sep5", "sep16"], s).to_string(index=False))
                say(table(q, ["g16d5", "sep16"], s).to_string(index=False))
                for a, b in (("g16d5", "sep5"), ("sep16", "sep16")):
                    x = q[(q.variant == a) & (q.eval_set == s)].set_index(["seed", "level", "group"]).r
                    y = r[(r.variant == b) & (r.eval_set == s)].set_index(["seed", "level", "group"]).r
                    j = x.to_frame("a").join(y.to_frame("b"), how="inner")
                    say("  %s: %s (this run) against %s (physics run): %d rows, max |difference in r| %.2e" % (SETS[s], a, b, len(j), float((j.a - j.b).abs().max())))
        elif w == "stagea":
            d = load("q_eval_stagea.csv.gz", "q_eval_stagea2.csv.gz")
            say("== Stage A (inner validation split, seed 0): median r over cell groups ==")
            rows = []
            for v in sorted(d.variant.unique()):
                x = d[d.variant == v]
                rows.append(dict(config=v, native=x[x.level == "native"].r.median(), nu8=x[x.level == "nu8"].r.median(), groups=x[x.level == "nu8"].group.nunique()))
            t = pd.DataFrame(rows)
            say(t.to_string(index=False))
            say("selection rule: highest nu = 8; within 0.005 of the best, fewer parameters, then the larger learning rate")
        elif w == "q2":
            d = load("q_eval_q0.csv.gz", "q_eval_q2.csv.gz", "q_eval_q2b.csv.gz", "q_eval_q2c.csv.gz")
            vs = [v for v in ["g16d5", "g128d5", "g256d5", "gg128d5", "tcn64d5", "tcn128d5"] + sorted(x for x in d.variant.unique() if "d5_lr" in x)
                  if v in set(d.variant)]
            d16 = [v for v in d.variant.unique() if "d16" in v] + ["sep16"]
            own = {v: v.replace("d5", "d16") for v in vs if v.replace("d5", "d16") in set(d.variant)}
            own["g16d5"] = "sep16"
            for s in SETS:
                say("== Q2, %s (float): median r, %% of 0.593 at nu = 8 ==" % SETS[s])
                say(table(d, vs + [x for x in d16 if x in set(d.variant)], s, own).to_string(index=False))
            say("== Q2 against the 16-unit d = 5 model, paired ==")
            for v in vs[1:]:
                for s in SETS:
                    say("%-10s %-18s nu8 %s" % (v, SETS[s], fmt(paired(d, v, "g16d5", s, ["nu8"]))))
                    say("%-10s %-18s native %s" % (v, SETS[s], fmt(paired(d, v, "g16d5", s, ["native"]))))
            cand = [(value(d, v, "val", ["nu8"])["med"], v) for v in vs[1:]]
            best = max(cand)
            b = value(d, best[1], "val", ["nu8"])
            say("== HQ1: best Q2 model on EXC validation at nu = 8: %s, median r %.4f [%.4f, %.4f], per seed %s; target 0.534 -> %s"
                % (best[1], b["med"], b["lo"], b["hi"], ", ".join("%.4f" % x for x in b["seeds"]), "PASS" if b["med"] >= TARGET else "FAIL"))
        elif w == "q3":
            d = load("q_eval_q0.csv.gz", "q_eval_q3.csv.gz")
            cost = pd.read_csv(os.path.join(RES, "q_cost.csv")).set_index("model")
            singles = [v for v in ["g16d5", "g32d5", "g48d5", "g64d5", "gg32d5"] if v in set(d.variant)]
            avgs = sorted(v for v in d.variant.unique() if v.startswith("avg3_"))
            for s in SETS:
                say("== Q3, %s (float) ==" % SETS[s])
                say(table(d, singles + avgs, s).to_string(index=False))
            say("== Q3 against the 16-unit d = 5 model, paired, EXC validation (float) ==")
            for v in singles[1:] + avgs:
                for lv, levels in (("nu8", ["nu8"]), ("native", ["native"]), ("avg", ALL)):
                    say("%-14s %-6s %s" % (v, lv, fmt(paired(d, v, "g16d5", "val", levels))))
            feas = [v for v in ("g32d5", "g48d5") if v in set(d.variant)]
            if feas:
                best = max(feas, key=lambda v: value(d, v, "val", ["nu8"])["med"])
                say("best feasible single model (float, nu = 8, EXC validation): %s" % best)
            if os.path.exists(os.path.join(RES, "q_fixed.csv.gz")):
                fx = load("q_fixed.csv.gz")
                bases = sorted({v.split("@")[0] for v in fx.variant.unique()})
                say("== Q3 fixed point [fixed-sim] against float, EXC validation ==")
                say(table(fx, ["%s@%s" % (b, f) for b in bases for f in ("float", "fixed")], "val").to_string(index=False))
                for b in bases:
                    for lv, levels in (("nu8", ["nu8"]), ("native", ["native"]), ("avg", ALL)):
                        say("  %s fixed minus float, %s: %s" % (b, lv, fmt(paired(fx, b + "@fixed", b + "@float", "val", levels))))
                ref16 = "sep5@fixed"
                say("== HQ2 (feasible candidates in fixed point; native against the 16-unit d = 5 model in fixed point) ==")
                ok_any = False
                for b in bases:
                    if b.startswith("sep") or not (b in ("g32d5", "g48d5") or b == "avg3_g32d5"):
                        continue
                    n8 = value(fx, b + "@fixed", "val", ["nu8"])
                    nat = paired(fx, b + "@fixed", ref16, "val", ["native"])
                    ok = n8["med"] >= TARGET and nat["median"] >= -0.01
                    ok_any |= ok
                    say("  %s: nu = 8 median r %.4f [%.4f, %.4f] (target 0.534); native against 16 units %s -> %s"
                        % (b, n8["med"], n8["lo"], n8["hi"], fmt(nat), "meets both" if ok else "fails"))
                say(gate("HQ2", ok_any))
        elif w in ("q4", "q5"):
            d = load("q_eval_q3.csv.gz", "q_eval_q0.csv.gz", "q_eval_%s.csv.gz" % w)
            base = open(os.path.join(RES, "q_size.txt")).read().strip()
            cands = sorted(v for v in d.variant.unique() if v != base and (v.startswith(base + "_") or v.startswith("route_" + base)))
            say("== %s: candidates against the recipe at the same size (%s) ==" % (w.upper(), base))
            for s in SETS:
                say(table(d, [base] + cands, s).to_string(index=False))
            res = {}
            for v in cands:
                for s in SETS:
                    for lv, levels in (("nu8", ["nu8"]), ("native", ["native"]), ("avg", ALL)):
                        p = paired(d, v, base, s, levels)
                        if s == "val":
                            res[(v, lv)] = p
                        say("%-24s %-18s %-6s %s" % (v, SETS[s], lv, fmt(p)))
            gated = [v for v in cands if v.startswith("route_") or not v.endswith("_spec")]          # the specialist alone is description only
            if gated:
                say("gated variants: %s (the specialist alone, if listed above, is description only)" % ", ".join(gated))
                best = max(gated, key=lambda v: res[(v, "nu8")]["median"])
                ok = res[(best, "nu8")]["median"] >= 0.02 and res[(best, "native")]["median"] >= -0.01
                say(gate("%s (%s: +%.4f at nu = 8 needs >= +0.02; %+.4f native needs >= -0.01)"
                         % ("HQ3" if w == "q4" else "HQ4", best, res[(best, "nu8")]["median"], res[(best, "native")]["median"]), ok))
        elif w == "q6":                     # d = 6 at high noise (pre-registration of 2026-12-01, HD1 and HD2)
            d = load("q6_eval.csv.gz")
            vs = ["sep6", "g32d6", "avg3_g32d6", "h48d6", "avg3_h48d6", "gg128d6_lr2e-3", "avg3_gg128d6_lr2e-3"]
            for s in SETS:
                say("== d = 6, %s (float) ==" % SETS[s])
                say(table(d, vs, s).to_string(index=False))
            say("== against the 16-unit d = 6 model, paired, EXC validation (float) ==")
            for v in vs[1:]:
                for lv, levels in (("nu8", ["nu8"]), ("native", ["native"]), ("avg", ALL)):
                    say("%-20s %-6s %s" % (v, lv, fmt(paired(d, v, "sep6", "val", levels))))
            b = value(d, "avg3_gg128d6_lr2e-3", "val", ["nu8"])
            say(gate("HD1: 3-seed average of GRU 128 + 128 at d = 6, nu = 8 median r %.4f [%.4f, %.4f] (target 0.534)" % (b["med"], b["lo"], b["hi"]), b["med"] >= TARGET))
            if os.path.exists(os.path.join(RES, "q6_fixed.csv.gz")):
                fx = load("q6_fixed.csv.gz")
                say("== d = 6 fixed point [fixed-sim] against float, EXC validation ==")
                say(table(fx, ["%s@%s" % (b_, f) for b_ in ("sep6", "h48d6", "g32d6", "avg3_g32d6", "avg3_h48d6") for f in ("float", "fixed")], "val").to_string(index=False))
                for b_ in ("sep6", "h48d6", "g32d6", "avg3_g32d6", "avg3_h48d6"):
                    say("  %s fixed minus float, nu8: %s" % (b_, fmt(paired(fx, b_ + "@fixed", b_ + "@float", "val", ["nu8"]))))
                ok_any = False
                for b_ in ("h48d6", "avg3_g32d6"):
                    n8 = value(fx, b_ + "@fixed", "val", ["nu8"])
                    nat = paired(fx, b_ + "@fixed", "sep6@fixed", "val", ["native"])
                    ok = n8["med"] >= TARGET and nat["median"] >= -0.01
                    ok_any |= ok
                    say("  HD2 candidate %s: nu = 8 median r %.4f [%.4f, %.4f], per seed %s; native against 16 units %s -> %s"
                        % (b_, n8["med"], n8["lo"], n8["hi"], ", ".join("%.4f" % x for x in n8["seeds"]), fmt(nat), "meets both" if ok else "fails"))
                say(gate("HD2", ok_any))
        elif w == "ctx":
            d = load("r1_bayes.csv.gz", "r1_bayes_external.csv.gz", "q_eval_q0.csv.gz")
            for s in SETS:
                say("== smoother at lag 5 against the 16-unit GRU at d = 5, %s ==" % SETS[s])
                say(table(d, ["bay_fam_d5", "bay_self_d5", "g16d5"], s).to_string(index=False))
                for v in ("bay_fam_d5", "bay_self_d5"):
                    for lv, levels in (("nu8", ["nu8"]), ("native", ["native"]), ("avg", ALL)):
                        say("  %s minus GRU, %s: %s" % (v, lv, fmt(paired(d, v, "g16d5", s, levels))))
            # GCaMP8 bank at d = 5 against the 267 ms bank (ml/n1_followup.py, item 1, with d = 5), held-out GCaMP8 groups
            import n1_followup as NF
            v = NF.load()
            fl = {h: te for h, _, _, te in NF.folds("gcamp8", NF.manifest())}
            if any(k[0].startswith("gcamp8_d5_") for k in v):
                say("== GCaMP8 bank at d = 5 against the d = 8 bank (held-out GCaMP8 cell groups, seed-matched, leave-one-dataset-out) ==")
                for d_ in (4, 5):
                    for which in ("native", "nu8", "avg"):
                        diffs, rb, r8 = [], [], []
                        for h, te in fl.items():
                            for g in te:
                                xs = [NF.lv_value(v, "gcamp8_d%d_%s_a_s%d" % (d_, h, s), g, which) - NF.lv_value(v, "gcamp8_%s_a_s%d" % (h, s), g, which) for s in (0, 1, 2)]
                                xs = [x for x in xs if np.isfinite(x)]
                                if xs:
                                    diffs.append(np.mean(xs))
                                    rb.append(np.nanmean([NF.lv_value(v, "gcamp8_d%d_%s_a_s%d" % (d_, h, s), g, which) for s in (0, 1, 2)]))
                                    r8.append(np.nanmean([NF.lv_value(v, "gcamp8_%s_a_s%d" % (h, s), g, which) for s in (0, 1, 2)]))
                        st = NF.stat(diffs)
                        say("  d = %d, %-6s: bank median r %.4f (d = 8 bank %.4f); difference %+.4f [%+.4f, %+.4f] over %d groups"
                            % (d_, which, np.nanmedian(rb), np.nanmedian(r8), st["median"], st["ci"][0], st["ci"][1], st["n"]))
        with open(os.path.join(RES, "q_summary_%s.txt" % w), "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
