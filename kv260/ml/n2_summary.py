"""Phase N2 summary (EXC validation; every choice is made here, never on test): delay curves, sharing cost, gates.

Input results/n2_eval.csv.gz (ml/n2_multihead.py). Model naming: <variant>_s<seed>; SEP d = 8 is the deployed S0
("sep8"). Per cell group, values are means over the noise seeds of a level (as N0/N1).
Paired comparisons: model A (seed s) against model B (seed s) on the same EXC validation cell groups; per group the
difference is averaged over the 3 seeds; reported: median over groups with a 95% bootstrap interval (10,000 resamples).
"avg" = per-group mean over native, nu 2, 4, 6, 8. Noise bands (as Phase 3): low = native, nu 2; mid = nu 4; high = nu 6, 8.

Gates (PROMPT_FOLLOWUP.md 5.4):
  adopt MH       some head with delay <= 4 is within 0.01 of the current d = 8 model (sep8 = S0) in median r (paired
                 median difference >= -0.01) at native noise or in a band, AND the d = 8 and d = 16 heads are within
                 0.01 of their SEP models (paired median difference >= -0.01, at native and averaged over nu)
  report gain    the d = 16 head beats the d = 8 model at nu >= 6 (mean of nu 6 and 8) by >= 0.02
  keep distill / curriculum   beats plain MH (same head weights: mh_eq) by >= 0.01 on the short heads (d = 2 and 4,
                 averaged over nu) with the interval excluding 0
Writes results/n2_curves.csv, results/n2_pairs.csv, results/n2_gates.csv; figure results/plots/n2_delay.png.
usage: python ml/n2_summary.py
"""
import collections
import csv
import gzip
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
LEVELS = ["native", "nu2", "nu4", "nu6", "nu8"]
BANDS = dict(low=["native", "nu2"], mid=["nu4"], high=["nu6", "nu8"])
NB = 10000


def load():
    v = collections.defaultdict(dict)    # (variant, head, eval_set, level, group) -> {seed: row}
    with gzip.open(os.path.join(RES, "n2_eval.csv.gz"), "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            v[(r["variant"], int(r["head"]), r["eval_set"], r["level"], r["group"])][int(r["seed"])] = r
    return v


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def per_group(v, variant, head, levels, key="r", eval_set="val"):
    """{group: {seed: mean over levels of key}}"""
    out = collections.defaultdict(dict)
    groups = {k[4] for k in v if k[0] == variant and k[1] == head and k[2] == eval_set}
    for g in groups:
        for seed in (0, 1, 2):
            xs = [f(v[(variant, head, eval_set, l, g)][seed][key]) for l in levels
                  if seed in v.get((variant, head, eval_set, l, g), {})]
            if xs:
                out[g][seed] = float(np.nanmean(xs))
    return out


def paired(v, a, b, levels, rng, eval_set="val"):
    A, B = per_group(v, a[0], a[1], levels, eval_set=eval_set), per_group(v, b[0], b[1], levels, eval_set=eval_set)
    d = []
    for g in A:
        if g in B:
            s = [A[g][k] - B[g][k] for k in A[g] if k in B[g]]
            if s:
                d.append(np.mean(s))
    d = np.array(d)
    d = d[np.isfinite(d)]
    bs = np.median(d[rng.integers(0, len(d), (NB, len(d)))], axis=1)
    return float(np.median(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


def median_of(v, variant, head, levels, key="r", eval_set="val"):
    pg = per_group(v, variant, head, levels, key, eval_set)
    return float(np.nanmedian([np.mean(list(s.values())) for s in pg.values()])) if pg else np.nan


def main():
    v = load()
    rng = np.random.default_rng(0)
    variants = sorted({k[0] for k in v})
    heads = {var: sorted({k[1] for k in v if k[0] == var}) for var in variants}
    curves = []
    for var in variants:
        for h in heads[var]:
            for es in ("val", "external"):
                for lv in LEVELS + ["avg"]:
                    levels = LEVELS if lv == "avg" else [lv]
                    curves.append(dict(variant=var, head=h, eval_set=es, level=lv, median_r=round(median_of(v, var, h, levels, "r", es), 4),
                                       median_bias=round(median_of(v, var, h, levels, "bias", es), 3),
                                       median_error=round(median_of(v, var, h, levels, "error", es), 3)))
    with open(os.path.join(RES, "n2_curves.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curves[0]))
        w.writeheader()
        w.writerows(curves)
    pairs = []

    def add(name, a, b, levels_name):
        levels = LEVELS if levels_name == "avg" else BANDS.get(levels_name, [levels_name])
        med, lo, hi, n = paired(v, a, b, levels, rng)
        pairs.append(dict(comparison=name, a="%s d=%d" % a, b="%s d=%d" % b, levels=levels_name, median_diff=round(med, 4),
                          ci_lo=round(lo, 4), ci_hi=round(hi, 4), n_groups=n))
        return med, lo, hi

    sep = {2: ("sep2", 2), 4: ("sep4", 4), 8: ("sep8", 8), 16: ("sep16", 16)}
    mh_variants = [x for x in variants if not x.startswith("sep")]
    for var in mh_variants:
        for h in heads[var]:
            if h in sep:
                for lv in ("native", "avg", "low", "mid", "high"):
                    add("sharing cost: %s - SEP" % var, (var, h), sep[h], lv)
            if h <= 4:
                for lv in ("native", "avg", "low", "mid", "high"):
                    add("short head vs deployed d=8: %s" % var, (var, h), ("sep8", 8), lv)
            if h == 16:
                add("d=16 head vs deployed d=8 at nu>=6: %s" % var, (var, 16), ("sep8", 8), "high")
    for var in mh_variants:
        if var in ("mh_eq",) or var == "mh_short" or var == "mh_d0":
            continue
        for h in (2, 4):
            if h in heads[var]:
                add("vs plain MH (mh_eq): %s" % var, (var, h), ("mh_eq", h), "avg")
                add("vs plain MH (mh_eq): %s" % var, (var, h), ("mh_eq", h), "native")
    for lv in ("native", "avg", "high"):
        add("SEP d=16 vs deployed d=8", ("sep16", 16), ("sep8", 8), lv)
        add("SEP d=4 vs deployed d=8", ("sep4", 4), ("sep8", 8), lv)
        add("SEP d=2 vs deployed d=8", ("sep2", 2), ("sep8", 8), lv)
    with open(os.path.join(RES, "n2_pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)

    P = {(p["comparison"], p["a"], p["levels"]): p for p in pairs}
    gates = []
    for var in mh_variants:
        short_ok = [(h, lv) for h in heads[var] if h <= 4 for lv in ("native", "low", "mid", "high")
                    if P[("short head vs deployed d=8: %s" % var, "%s d=%d" % (var, h), lv)]["median_diff"] >= -0.01]
        share = {h: [P[("sharing cost: %s - SEP" % var, "%s d=%d" % (var, h), lv)]["median_diff"] for lv in ("native", "avg")] for h in (8, 16)}
        share_ok = all(x >= -0.01 for h in (8, 16) for x in share[h])
        g16 = P[("d=16 head vs deployed d=8 at nu>=6: %s" % var, "%s d=16" % var, "high")]
        row = dict(variant=var, short_heads_within_001=";".join("d%d@%s" % x for x in short_ok) or "none",
                   d8_sharing_native=share[8][0], d8_sharing_avg=share[8][1], d16_sharing_native=share[16][0], d16_sharing_avg=share[16][1],
                   adopt=int(bool(short_ok) and share_ok), d16_gain_high=g16["median_diff"], d16_gain_high_ci="[%.4f, %.4f]" % (g16["ci_lo"], g16["ci_hi"]),
                   report_gain=int(g16["median_diff"] >= 0.02))
        if var not in ("mh_eq", "mh_short", "mh_d0"):
            vs = [P[("vs plain MH (mh_eq): %s" % var, "%s d=%d" % (var, h), "avg")] for h in (2, 4)]
            row["vs_mh_eq_d2_avg"] = "%+.4f [%.4f, %.4f]" % (vs[0]["median_diff"], vs[0]["ci_lo"], vs[0]["ci_hi"])
            row["vs_mh_eq_d4_avg"] = "%+.4f [%.4f, %.4f]" % (vs[1]["median_diff"], vs[1]["ci_lo"], vs[1]["ci_hi"])
            row["keep_over_mh"] = int(any(x["median_diff"] >= 0.01 and x["ci_lo"] > 0 for x in vs))
        gates.append(row)
    fields = sorted({k for g in gates for k in g}, key=lambda k: list(gates[0]).index(k) if k in gates[0] else 99)
    with open(os.path.join(RES, "n2_gates.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(gates)

    print("== delay curve, EXC validation, median r (native / nu2 / nu4 / nu6 / nu8 / avg) and bias native")
    for var in variants:
        for h in heads[var]:
            r = [c for c in curves if c["variant"] == var and c["head"] == h and c["eval_set"] == "val"]
            print("  %-13s d=%2d  %s   bias %+.2f" % (var, h, " ".join("%.3f" % c["median_r"] for c in r), r[0]["median_bias"]))
    print("== gates")
    for g in gates:
        print("  ", {k: g[k] for k in g})


if __name__ == "__main__":
    main()
