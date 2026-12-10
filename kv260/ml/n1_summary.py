"""Phase N1 summary: gate per bank and the cross-application matrix, from results/n1_eval.csv.gz (ml/n1_banks.py).

Held-out data only: a bank of group G evaluated on a dataset d of G counts only from the fold that held d out (for
gcamp7f only the fold's test cell groups); on datasets outside G every fold counts (none saw them) and per cell group
the folds are averaged.
Pairing: every bank seed s is compared with the generalist S0 seed s on the same cell groups and levels. Per cell group
the paired difference is averaged over seeds (and folds where several apply); the gain is the median over cell groups
of that difference, with a 95% bootstrap interval over cell groups (10,000 resamples, seed 0).
Metrics: r at native noise, and r averaged over the five levels (native, nu 2/4/6/8) per cell group over the levels it
has (the drop rule removes a recording at levels at or below its native noise, identically for bank and generalist).
Gate (PROMPT_FOLLOWUP.md 4.5): gain >= 0.02 with the interval excluding 0, at native OR averaged over nu; and
|median bias| not worse than the generalist's by more than 0.1. Prefer variant b over a if b is within 0.005 of a.

Writes results/n1_gate.csv, results/n1_gate_by_dataset.csv, results/n1_cross.csv; prints the tables.
usage: python ml/n1_summary.py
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
from n1_banks import GROUPS, folds, manifest  # noqa: E402

RES = os.path.join(ROOT, "results")
LEVELS = ["native", "nu2", "nu4", "nu6", "nu8"]
NB = 10000
EVAL_SETS = collections.OrderedDict([
    ("GCaMP8f DS30", ("DS30",)), ("GCaMP8m DS31", ("DS31",)), ("GCaMP8s DS32", ("DS32",)), ("GCaMP7f DS29", ("DS29",)),
    ("XCaMP-Gf DS28", ("DS28",)), ("Interneurons GCaMP8 DS33", ("DS33",)), ("Interneurons GCaMP6f DS24-27", ("DS24", "DS25", "DS26", "DS27")),
    ("Interneurons OGB-1 DS22-23", ("DS22", "DS23")), ("Spinal exc DS40", ("DS40",)), ("Spinal inh DS41", ("DS41",)), ("EXC val", None)])


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def boot(d, rng):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return np.nan, np.nan
    b = np.median(d[rng.integers(0, len(d), (NB, len(d)))], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    with gzip.open(os.path.join(RES, "n1_eval.csv.gz"), "rt", newline="") as fh:
        rows = list(csv.DictReader(fh))
    man = manifest()
    test_groups = {(g, h): te for g in GROUPS for h, _, _, te in folds(g, man)}
    # value[(model, eval_set, group, level)] = row
    val = {(r["model"], r["eval_set"], r["group"], r["level"]): r for r in rows}
    models = collections.defaultdict(list)          # (bank, variant) -> [(model id, heldout, seed)]
    for r in rows:
        if r["bank"] != "generalist":
            models[(r["bank"], r["variant"])].append((r["model"], r["heldout"], int(r["seed"])))
    for k in models:
        models[k] = sorted(set(models[k]))
    cells = collections.defaultdict(set)            # (eval_set, ds) -> groups
    for r in rows:
        if r["model"] == "S0_s0":
            cells[(r["eval_set"], r["ds"])].add(r["group"])

    def per_group(bank, variant, eval_ds, eval_set="external"):
        """{group: {"d_native", "d_avg", "r_native", "g_native", "r_avg", "g_avg", "bias", "gbias", events}} for
        the cell groups of the eval datasets, using only held-out evaluations."""
        out = collections.defaultdict(lambda: collections.defaultdict(list))
        for mid, heldout, seed in models[(bank, variant)]:
            for ds in (eval_ds or [None]):
                key = (eval_set, ds) if ds else ("val", r_ds_val)
                in_group = ds in GROUPS[bank] if ds else False
                if in_group and ds != heldout:
                    continue                          # trained on it
                for g in cells.get(key, ()):
                    if bank == "gcamp7f" and in_group and g not in test_groups[(bank, heldout)]:
                        continue
                    rb = {l: val.get((mid, key[0], g, l)) for l in LEVELS}
                    rg = {l: val.get(("S0_s%d" % seed, key[0], g, l)) for l in LEVELS}
                    if rb["native"] is None or rg["native"] is None:
                        continue
                    lv = [l for l in LEVELS if rb[l] is not None and rg[l] is not None]
                    o = out[g]
                    o["r_native"].append(f(rb["native"]["r"]))
                    o["gen_native"].append(f(rg["native"]["r"]))
                    o["r_avg"].append(np.nanmean([f(rb[l]["r"]) for l in lv]))
                    o["gen_avg"].append(np.nanmean([f(rg[l]["r"]) for l in lv]))
                    o["bias"].append(f(rb["native"]["bias"]))
                    o["gbias"].append(f(rg["native"]["bias"]))
                    for k in ("n_single", "n_burst", "burst_true", "burst_inferred"):
                        o["b_" + k].append(f(rb["native"][k]) if rb["native"][k] != "" else 0.0)
                        o["g_" + k].append(f(rg["native"][k]) if rg["native"][k] != "" else 0.0)
                    o["b_single_sum"].append(f(rb["native"]["single_mean"]) * f(rb["native"]["n_single"]) if rb["native"]["single_mean"] not in ("", None) else 0.0)
                    o["g_single_sum"].append(f(rg["native"]["single_mean"]) * f(rg["native"]["n_single"]) if rg["native"]["single_mean"] not in ("", None) else 0.0)
        res = {}
        for g, o in out.items():
            m = {k: float(np.nanmean(v)) for k, v in o.items() if not k.startswith(("b_", "g_"))}
            m.update({k: float(np.nansum(v)) for k, v in o.items() if k.startswith(("b_", "g_"))})
            m["d_native"] = m["r_native"] - m["gen_native"]
            m["d_avg"] = m["r_avg"] - m["gen_avg"]
            res[g] = m
        return res

    r_ds_val = "val"                                 # EXC validation groups, pooled under one key ("val", "val")
    val_cells = collections.defaultdict(set)
    for r in rows:
        if r["model"] == "S0_s0" and r["eval_set"] == "val":
            val_cells[r["ds"]].add(r["group"])
    for ds, gs in val_cells.items():
        cells[("val", "val")] |= gs
    rng = np.random.default_rng(0)

    def stats(pg):
        if not pg:
            return None
        d_n = [m["d_native"] for m in pg.values()]
        d_a = [m["d_avg"] for m in pg.values()]
        bt = sum(m["b_burst_true"] for m in pg.values())
        gt = sum(m["g_burst_true"] for m in pg.values())
        ns, gs_ = sum(m["b_n_single"] for m in pg.values()), sum(m["g_n_single"] for m in pg.values())
        return dict(n_groups=len(pg),
                    r_native=np.nanmedian([m["r_native"] for m in pg.values()]), gen_native=np.nanmedian([m["gen_native"] for m in pg.values()]),
                    gain_native=np.nanmedian(d_n), gain_native_ci=boot(d_n, rng),
                    r_avg=np.nanmedian([m["r_avg"] for m in pg.values()]), gen_avg=np.nanmedian([m["gen_avg"] for m in pg.values()]),
                    gain_avg=np.nanmedian(d_a), gain_avg_ci=boot(d_a, rng),
                    bias=np.nanmedian([m["bias"] for m in pg.values()]), gen_bias=np.nanmedian([m["gbias"] for m in pg.values()]),
                    single=sum(m["b_single_sum"] for m in pg.values()) / ns if ns else np.nan,
                    gen_single=sum(m["g_single_sum"] for m in pg.values()) / gs_ if gs_ else np.nan,
                    burst=(sum(m["b_burst_inferred"] for m in pg.values()) - bt) / bt if bt else np.nan,
                    gen_burst=(sum(m["g_burst_inferred"] for m in pg.values()) - gt) / gt if gt else np.nan)

    gate, by_ds = [], []
    for (bank, variant) in sorted(models):
        st = stats(per_group(bank, variant, GROUPS[bank]))
        if st is None:
            continue
        ok_r = (st["gain_native"] >= 0.02 and st["gain_native_ci"][0] > 0) or (st["gain_avg"] >= 0.02 and st["gain_avg_ci"][0] > 0)
        ok_b = abs(st["bias"]) - abs(st["gen_bias"]) <= 0.1
        gate.append(dict(bank=bank, variant=variant, weak_evidence=int(bank == "gcamp7f"), n_groups=st["n_groups"],
                         r_native=round(st["r_native"], 4), generalist_native=round(st["gen_native"], 4),
                         gain_native=round(st["gain_native"], 4), gain_native_ci="[%.4f, %.4f]" % st["gain_native_ci"],
                         r_avg=round(st["r_avg"], 4), generalist_avg=round(st["gen_avg"], 4),
                         gain_avg=round(st["gain_avg"], 4), gain_avg_ci="[%.4f, %.4f]" % st["gain_avg_ci"],
                         bias=round(st["bias"], 3), generalist_bias=round(st["gen_bias"], 3),
                         single=round(st["single"], 3), generalist_single=round(st["gen_single"], 3),
                         burst_bias=round(st["burst"], 3), generalist_burst_bias=round(st["gen_burst"], 3),
                         passes_r=int(ok_r), passes_bias=int(ok_b), passes=int(ok_r and ok_b)))
        for ds in GROUPS[bank]:
            s2 = stats(per_group(bank, variant, [ds]))
            if s2:
                by_ds.append(dict(bank=bank, variant=variant, heldout=ds, n_groups=s2["n_groups"], r_native=round(s2["r_native"], 4),
                                  generalist_native=round(s2["gen_native"], 4), gain_native=round(s2["gain_native"], 4),
                                  gain_native_ci="[%.4f, %.4f]" % s2["gain_native_ci"], gain_avg=round(s2["gain_avg"], 4),
                                  gain_avg_ci="[%.4f, %.4f]" % s2["gain_avg_ci"], bias=round(s2["bias"], 3),
                                  generalist_bias=round(s2["gen_bias"], 3), burst_bias=round(s2["burst"], 3)))
    # prefer b over a
    for bank in {g["bank"] for g in gate}:
        ga = next((g for g in gate if g["bank"] == bank and g["variant"] == "a"), None)
        gb = next((g for g in gate if g["bank"] == bank and g["variant"] == "b"), None)
        for g in gate:
            if g["bank"] == bank:
                g["preferred"] = ""
        kept = [g for g in gate if g["bank"] == bank and g["passes"]]
        if kept:
            best = max(kept, key=lambda g: max(g["gain_native"], g["gain_avg"]))
            if gb and gb["passes"] and ga and ga["passes"] and max(gb["gain_native"], gb["gain_avg"]) >= max(ga["gain_native"], ga["gain_avg"]) - 0.005:
                best = gb
            best["preferred"] = "keep"
    for name, rows_ in (("n1_gate.csv", gate), ("n1_gate_by_dataset.csv", by_ds)):
        with open(os.path.join(RES, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)

    # cross-application matrix: median r native and averaged, and the paired difference to the generalist
    cross = []
    banks = [("generalist", "")] + sorted(models)
    for bank, variant in banks:
        for name, dss in EVAL_SETS.items():
            if bank == "generalist":
                pg = {}
                for ds in (dss or ["val"]):
                    es = "val" if dss is None else "external"
                    for g in cells.get((es, ds), ()):
                        rr = [[f(val.get(("S0_s%d" % s, es, g, l), {}).get("r")) for l in LEVELS] for s in (0, 1, 2)]
                        pg[g] = dict(r_native=np.nanmean([x[0] for x in rr]), r_avg=np.nanmean([np.nanmean(x) for x in rr]),
                                     d_native=0.0, d_avg=0.0)
            else:
                pg = per_group(bank, variant, list(dss) if dss else None, "val" if dss is None else "external")
            if not pg:
                continue
            dn = [m["d_native"] for m in pg.values()]
            da = [m["d_avg"] for m in pg.values()]
            cross.append(dict(bank=bank, variant=variant, eval_set=name, n_groups=len(pg),
                              r_native=round(float(np.nanmedian([m["r_native"] for m in pg.values()])), 4),
                              r_avg=round(float(np.nanmedian([m["r_avg"] for m in pg.values()])), 4),
                              diff_native=round(float(np.nanmedian(dn)), 4), diff_native_ci="[%.4f, %.4f]" % boot(dn, rng) if bank != "generalist" else "",
                              diff_avg=round(float(np.nanmedian(da)), 4), diff_avg_ci="[%.4f, %.4f]" % boot(da, rng) if bank != "generalist" else ""))
    with open(os.path.join(RES, "n1_cross.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cross[0]))
        w.writeheader()
        w.writerows(cross)

    print("%-13s %s %5s %4s %7s %7s %8s %18s %7s %7s %8s %18s %7s %7s %6s %6s %s" % (
        "bank", "v", "weak", "n", "r nat", "gen", "gain", "95% CI", "r avg", "gen", "gain", "95% CI", "bias", "gen", "burst", "gen", "gate"))
    for g in gate:
        print("%-13s %s %5s %4d %7.4f %7.4f %+8.4f %18s %7.4f %7.4f %+8.4f %18s %7.3f %7.3f %6.2f %6.2f %s %s" % (
            g["bank"], g["variant"], "yes" if g["weak_evidence"] else "", g["n_groups"], g["r_native"], g["generalist_native"],
            g["gain_native"], g["gain_native_ci"], g["r_avg"], g["generalist_avg"], g["gain_avg"], g["gain_avg_ci"], g["bias"],
            g["generalist_bias"], g["burst_bias"], g["generalist_burst_bias"], "PASS" if g["passes"] else "fail", g.get("preferred", "")))


if __name__ == "__main__":
    main()
