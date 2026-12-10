"""Phase N0 summary from results/n0_groups.csv (written by ml/n0_eval.py).

Convention (used for every N-phase comparison): per cell group, metrics are first averaged over the noise seeds of a
level; medians, IQRs and bootstrap intervals are then taken over cell groups. (ml/eval.py instead averaged the median
of each seed; the two differ by well under 0.005 here, see the EXC validation row against Phase 2/3 numbers.)

Event metrics, pooled over the groups of a set (and over noise seeds):
  single_mean     mean inferred count for isolated single spikes (true count 1)
  burst_bias      sum(inferred - true) / sum(true) over bursts (negative = bursts under-counted)
  burst_rel       burst_bias - (single_mean - 1): how much more bursts are under-counted than single spikes

Deficit criteria (PROMPT_FOLLOWUP.md, N0 exit), per set and level, against EXC validation at the same level:
  r_deficit       median r more than 0.05 below EXC validation (point estimate; the 95% interval of the difference
                  is reported alongside)
  bias_flag       |median bias| > 0.2
  burst_flag      burst_bias < -0.1
Bootstrap: 10,000 resamples of cell groups (seed 0); for differences the two sets are resampled independently
(different neurons, so the comparison is unpaired).

Writes results/n0_summary.csv (one row per model x set x level), results/n0_deficits.csv (ranked flags, fixed point),
results/n0_worst_quartile.csv, results/n0_inventory.csv.
usage: python ml/n0_summary.py
"""
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results")
NB = 10000

# indicator / cell type / region: from the dataset names and the local CASCADE README (commit 5c5ccef3)
META = {
    "DS22": ("OGB-1", "SST interneurons", "V1"), "DS23": ("OGB-1", "PV interneurons", "V1"),
    "DS24": ("GCaMP6f", "PV interneurons", "V1"), "DS25": ("GCaMP6f", "SST interneurons", "V1"),
    "DS26": ("GCaMP6f", "VIP interneurons", "V1"), "DS27": ("GCaMP6f", "PV interneurons (in vivo)", "V1"),
    "DS28": ("XCaMP-Gf", "not stated in local docs", "V1"), "DS29": ("GCaMP7f", "not stated in local docs", "V1"),
    "DS30": ("GCaMP8f", "not stated in local docs", "V1"), "DS31": ("GCaMP8m", "not stated in local docs", "V1"),
    "DS32": ("GCaMP8s", "not stated in local docs", "V1"),
    "DS33": ("mostly GCaMP8 variants", "putative fast-spiking interneurons", "V1"),
    "DS40": ("GCaMP6s", "excitatory", "spinal cord"), "DS41": ("GCaMP6s", "inhibitory", "spinal cord"),
}
SETS = collections.OrderedDict([
    ("EXC val", None),
    ("GCaMP8 (DS30-32)", ("DS30", "DS31", "DS32")), ("GCaMP8f DS30", ("DS30",)), ("GCaMP8m DS31", ("DS31",)),
    ("GCaMP8s DS32", ("DS32",)), ("GCaMP7f DS29", ("DS29",)), ("XCaMP-Gf DS28", ("DS28",)),
    ("Interneurons GCaMP8 DS33", ("DS33",)),
    ("Inhibitory GCaMP6f V1 (DS24-27)", ("DS24", "DS25", "DS26", "DS27")), ("PV DS24", ("DS24",)), ("SST DS25", ("DS25",)),
    ("VIP DS26", ("DS26",)), ("PV in vivo DS27", ("DS27",)),
    ("Inhibitory OGB-1 V1 (DS22-23)", ("DS22", "DS23")),
    ("Spinal exc GCaMP6s DS40", ("DS40",)), ("Spinal inh GCaMP6s DS41", ("DS41",)),
])
LEVELS = ["native", "nu2", "nu4", "nu6", "nu8"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def boot_median(v, rng, nb=NB):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    b = np.median(v[rng.integers(0, len(v), (nb, len(v)))], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_diff(a, b, rng, nb=NB):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    d = np.median(a[rng.integers(0, len(a), (nb, len(a)))], axis=1) - np.median(b[rng.integers(0, len(b), (nb, len(b)))], axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def burst_from(rows):
    st = sum(r["burst_true"] for r in rows)
    si = sum(r["burst_inferred"] for r in rows)
    ns = sum(r["n_single"] for r in rows)
    sm = sum(r["single_mean"] * r["n_single"] for r in rows if r["n_single"]) / ns if ns else np.nan
    bb = (si - st) / st if st > 0 else np.nan
    return dict(n_single=ns, single_mean=sm, n_burst=sum(r["n_burst"] for r in rows), burst_true=st,
                burst_bias=bb, burst_rel=bb - (sm - 1) if np.isfinite(bb) and np.isfinite(sm) else np.nan)


def main():
    raw = list(csv.DictReader(open(os.path.join(RES, "n0_groups.csv"))))
    if os.path.exists(os.path.join(RES, "n0_groups_baselines.csv")):        # ml/n0_baselines.py (optional)
        raw += list(csv.DictReader(open(os.path.join(RES, "n0_groups_baselines.csv"))))
    # per (model, set, level, group): mean over seeds; event counts summed over seeds (pooled)
    agg = collections.defaultdict(list)
    for r in raw:
        agg[(r["model"], r["set"], r["level"], r["group"])].append(r)
    per = collections.defaultdict(list)           # (model, set name, level) -> list of group dicts
    for (model, sset, level, g), rs in agg.items():
        d = dict(group=g, ds=rs[0]["ds"], r=np.nanmean([fnum(x["r"]) for x in rs]), error=np.nanmean([fnum(x["error"]) for x in rs]),
                 bias=np.nanmean([fnum(x["bias"]) for x in rs]), rate=fnum(rs[0]["rate"]), seeds=len(rs),
                 n_single=sum(int(fnum(x["n_single"]) or 0) if np.isfinite(fnum(x["n_single"])) else 0 for x in rs),
                 burst_true=sum(fnum(x["burst_true"]) for x in rs if np.isfinite(fnum(x["burst_true"]))),
                 burst_inferred=sum(fnum(x["burst_inferred"]) for x in rs if np.isfinite(fnum(x["burst_inferred"]))),
                 n_burst=sum(int(fnum(x["n_burst"])) for x in rs if np.isfinite(fnum(x["n_burst"]))))
        sm = [fnum(x["single_mean"]) * fnum(x["n_single"]) for x in rs if np.isfinite(fnum(x["single_mean"]))]
        d["single_mean"] = sum(sm) / d["n_single"] if d["n_single"] else np.nan
        for name, dss in SETS.items():
            if (dss is None and sset == "val") or (dss is not None and sset == "external" and d["ds"] in dss):
                per[(model, name, level)].append(d)
    rng = np.random.default_rng(0)
    rows = []
    present = ["float", "fixed"] + sorted({k[0] for k in per} - {"float", "fixed"})
    for model in present:
        for level in LEVELS:
            ref = per.get((model, "EXC val", level), [])            # baselines have no EXC val row: no difference
            ref_r = [g["r"] for g in ref]
            ref_med = float(np.nanmedian(ref_r)) if ref_r else np.nan
            for name in SETS:
                gs = per.get((model, name, level), [])
                if not gs:
                    continue
                r = [g["r"] for g in gs]
                med = float(np.nanmedian(r))
                lo, hi = boot_median(r, rng)
                dlo, dhi = boot_diff(r, ref_r, rng) if name != "EXC val" else (np.nan, np.nan)
                ev = burst_from(gs)
                bias = float(np.nanmedian([g["bias"] for g in gs]))
                row = dict(model=model, set=name, level=level, n_groups=len(gs), n_nan=int(np.sum(~np.isfinite(r))),
                           median_r=round(med, 4), r_ci_lo=round(lo, 4), r_ci_hi=round(hi, 4),
                           iqr_lo=round(float(np.nanpercentile(r, 25)), 4), iqr_hi=round(float(np.nanpercentile(r, 75)), 4),
                           diff_vs_exc_val=round(med - ref_med, 4) if name != "EXC val" else "",
                           diff_ci_lo=round(dlo, 4) if name != "EXC val" else "", diff_ci_hi=round(dhi, 4) if name != "EXC val" else "",
                           median_error=round(float(np.nanmedian([g["error"] for g in gs])), 3), median_bias=round(bias, 3),
                           n_single=ev["n_single"], single_mean=round(ev["single_mean"], 3) if np.isfinite(ev["single_mean"]) else "",
                           n_burst=ev["n_burst"], burst_bias=round(ev["burst_bias"], 3) if np.isfinite(ev["burst_bias"]) else "",
                           burst_rel=round(ev["burst_rel"], 3) if np.isfinite(ev["burst_rel"]) else "")
                row["r_deficit"] = int(name != "EXC val" and med - ref_med < -0.05)
                row["bias_flag"] = int(abs(bias) > 0.2)
                row["burst_flag"] = int(np.isfinite(ev["burst_bias"]) and ev["burst_bias"] < -0.1)
                rows.append(row)
    with open(os.path.join(RES, "n0_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ranked deficit list (fixed point = what the board runs): per set, count flags over levels, then size of r deficit
    rank = []
    for name in SETS:
        if name == "EXC val":
            continue
        rs = [r for r in rows if r["model"] == "fixed" and r["set"] == name]
        if not rs:
            continue
        flags = [("%s r %+.3f" % (r["level"], r["diff_vs_exc_val"])) for r in rs if r["r_deficit"]]
        flags += [("%s bias %+.2f" % (r["level"], r["median_bias"])) for r in rs if r["bias_flag"]]
        flags += [("%s burst %+.2f" % (r["level"], r["burst_bias"])) for r in rs if r["burst_flag"]]
        mean_diff = float(np.mean([r["diff_vs_exc_val"] for r in rs]))
        rank.append(dict(set=name, n_groups=rs[0]["n_groups"], n_flags=len(flags), mean_r_diff_vs_exc_val=round(mean_diff, 4),
                         native_r=next(r["median_r"] for r in rs if r["level"] == "native"),
                         nu8_r=next((r["median_r"] for r in rs if r["level"] == "nu8"), ""),
                         native_bias=next(r["median_bias"] for r in rs if r["level"] == "native"),
                         native_burst_bias=next(r["burst_bias"] for r in rs if r["level"] == "native"),
                         clearly_underperforms=int(len(flags) > 0), flags="; ".join(flags)))
    rank.sort(key=lambda d: (-d["clearly_underperforms"], d["mean_r_diff_vs_exc_val"]))
    with open(os.path.join(RES, "n0_deficits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rank[0]))
        w.writeheader()
        w.writerows(rank)

    # inventory and worst quartile need the traces
    from datasets import load
    st = load(("external",), device="cpu", kinds=("gauss",))
    by_g = collections.defaultdict(list)
    for k, rec in enumerate(st.recs):
        a = int(st.starts[k])
        x = st.x[a:a + rec.n].numpy()
        by_g[rec.group].append((rec, float(np.percentile(x, 99) - np.median(x))))
    man = json.load(open(os.path.join(r"C:\Users\areeb\sagru-work\processed", "manifest.json")))
    inv = []
    for ds in sorted(META):
        rr = [r for r in man["recordings"] if r["ds"] == ds and r["split"] == "external"]
        if not rr:
            continue
        ind, ct, reg = META[ds]
        inv.append(dict(ds=ds, dataset=rr[0]["dataset"], indicator=ind, cell_type=ct, species="mouse", region=reg,
                        native_rate_hz=round(float(np.median([r["fs_native"] for r in rr])), 1),
                        native_nu_median=round(float(np.median([r["nu"] for r in rr])), 2),
                        native_nu_max=round(float(np.max([r["nu"] for r in rr])), 2),
                        cell_groups=len({r["group"] for r in rr}), neurons=len({r["file"] for r in rr}), recordings=len(rr),
                        hours=round(sum(r["n"] for r in rr) / 30 / 3600, 2)))
    with open(os.path.join(RES, "n0_inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inv[0]))
        w.writeheader()
        w.writerows(inv)

    nat = [g for name, dss in SETS.items() if dss is not None and len(dss) == 1 for g in per.get(("fixed", name, "native"), [])]
    nat = sorted(nat, key=lambda g: g["r"])
    q = int(np.ceil(len(nat) / 4))
    wq = []
    for i, g in enumerate(nat):
        recs = by_g[g["group"]]
        wq.append(dict(quartile="worst" if i < q else "rest", group=g["group"], ds=g["ds"], indicator=META[g["ds"]][0],
                       cell_type=META[g["ds"]][1], r=round(g["r"], 4), bias=round(g["bias"], 3), rate_hz=round(g["rate"], 3),
                       dff_amp_p99_minus_median=round(float(np.median([a for _, a in recs])), 3),
                       native_nu=round(float(np.median([rec.nu for rec, _ in recs])), 2)))
    with open(os.path.join(RES, "n0_worst_quartile.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(wq[0]))
        w.writeheader()
        w.writerows(wq)
    worst = [x for x in wq if x["quartile"] == "worst"]
    rest = [x for x in wq if x["quartile"] == "rest"]
    print("worst quartile: %d of %d external groups (r <= %.3f)" % (len(worst), len(wq), worst[-1]["r"]))
    print("  by dataset:", dict(collections.Counter(x["ds"] for x in worst)))
    for k in ("rate_hz", "dff_amp_p99_minus_median", "native_nu", "bias"):
        print("  %-26s worst median %.3f   rest median %.3f" % (k, np.median([x[k] for x in worst]), np.median([x[k] for x in rest])))
    print("wrote n0_summary.csv, n0_deficits.csv, n0_inventory.csv, n0_worst_quartile.csv")


if __name__ == "__main__":
    main()
