"""Overnight O3 (PROMPT_OVERNIGHT.md section 7): a 9-bit hidden state against the deployed 12-bit state, [fixed-sim].

One pre-registered comparison (EXPERIMENTS.md "O3: protocol"): state format <9,1> (sign + 8 fraction bits, range
[-1, 1 - 1/256]; the state is a convex mix of tanh outputs, so |h| <= 1 and one integer bit is the split the range
analysis gives) against the deployed <12,2>; every other format unchanged (weights <12,3>, x <16,6>, gates <12,1>u,
p <14,4>, u <16,6>, y <16,4>u, 1024-entry tables). Same trained weights, no retraining.
Models (seed 0, the deployable set):
  generalist  S0 (d 8)                                          on EXC validation and all held-out datasets
  gcamp8      the three leave-one-dataset-out GCaMP8 banks      each on its held-out dataset (pooled, 117 neurons)
  ensemble    SEP d 2 / 4 / 6, delay-aligned average at 6       on EXC validation and all held-out datasets
Levels native + nu 2/4/6/8, the five ml/eval.py noise seeds; per cell group r and bias (means over noise seeds); N0
event statistics (isolated count, burst count bias) pooled over groups and noise seeds.
Gate (9-bit against 12-bit, every model x set): median r drop <= 0.005 at native noise and <= 0.01 averaged over the
five levels; |change of the median bias| <= 0.05 and |change of the burst count bias| <= 0.05 at native noise.
-> results/overnight/o3_state9.csv.gz (rows), o3_state9_summary.csv, o3_state9.json
usage: python ml/o3_state9.py [--procs 6]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
RES = os.path.join(ROOT, "results", "overnight")
CKW = r"C:\Users\areeb\sagru-work\ckpt"
GC8 = ("DS30", "DS31", "DS32")


def specs():
    from fixed_gru import Spec
    from fxp import Fmt
    base = dict(x=Fmt(16, 6), w=Fmt(12, 3), g=Fmt(12, 1, False), p=Fmt(14, 4), u=Fmt(16, 6), y=Fmt(16, 4, False), n_half=512, out="relu")
    return {"h12": Spec(h=Fmt(12, 2), **base), "h9": Spec(h=Fmt(9, 1), **base)}


def state(rel):
    st = dict(torch.load(os.path.join(CKW, rel), map_location="cpu", weights_only=False)["state"])
    if st["ro_w"].dim() == 2:
        st["ro_w"], st["ro_b"] = st["ro_w"][:, 0].clone(), st["ro_b"][:1].clone()
    return st


def fixed(rel, spec):
    from final_test import FixedModule
    from fixed_gru import FixedGRU
    from n1_fixed import arrays
    fx = FixedGRU(arrays(state(rel)), spec)
    return FixedModule(fx).eval(), fx


def job(arg):
    nu, s = arg
    torch.set_num_threads(1)
    from datasets import load
    from eval import noise_base
    from metrics import group_metrics, predict
    from n0_eval import event_stats
    sp = specs()
    lv = "native" if nu is None else "nu%g" % nu
    rows = []

    def add(model, fmt, sname, preds, st, delay):
        ev = event_stats(preds, st, delay)
        for g in group_metrics(preds, st, delay):
            e = ev.get(g["group"], {})
            rows.append(dict(model=model, fmt=fmt, set=sname, level=lv, seed=s, group=g["group"], ds=g["ds"], r=g["r"], bias=g["bias"],
                             n_single=e.get("n_single", 0), single_sum=(e.get("single_mean", 0.0) or 0.0) * e.get("n_single", 0) if e.get("n_single", 0) else 0.0,
                             burst_true=e.get("burst_true", 0.0), burst_inferred=e.get("burst_inferred", 0.0)))

    for sname in ("val", "external"):
        st = load((sname,), device="cpu", kinds=("gauss",))
        for fmt, spec in sp.items():
            m = fixed("phase3/S0_s0.pt", spec)[0]
            with torch.no_grad():
                add("generalist", fmt, sname, predict(m, st, nu, "gauss", 8, noise_seed_base=noise_base(s)), st, 8)
            P = {}
            for d in (2, 4, 6):
                m = fixed("n2/sep%d_s0.pt" % d, spec)[0]
                with torch.no_grad():
                    P[d] = {k: (y, t) for y, t, k in predict(m, st, nu, "gauss", 0, noise_seed_base=noise_base(s))}
            av = []
            for k in sorted(P[6]):
                n = len(P[6][k][0])
                al = np.zeros((3, n), np.float32)
                for j, d in enumerate((2, 4, 6)):
                    sh = 6 - d
                    al[j, sh:] = P[d][k][0][:n - sh] if sh > 0 else P[d][k][0]
                av.append((al.mean(0), P[6][k][1], k))
            add("ensemble", fmt, sname, av, st, 6)
    for ds in GC8:
        st = load(lambda r, ds=ds: r["split"] == "external" and r["ds"] == ds, device="cpu", kinds=("gauss",))
        for fmt, spec in sp.items():
            m = fixed("n1/gcamp8_%s_a_s0.pt" % ds, spec)[0]
            with torch.no_grad():
                add("gcamp8", fmt, "heldout_gcamp8", predict(m, st, nu, "gauss", 8, noise_seed_base=noise_base(s)), st, 8)
    print("level %s seed %d done" % (lv, s), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    sp = specs()
    info = {}
    for name, rel in [("generalist", "phase3/S0_s0.pt")] + [("sep%d" % d, "n2/sep%d_s0.pt" % d) for d in (2, 4, 6)] + \
                     [("gcamp8_" + ds, "n1/gcamp8_%s_a_s0.pt" % ds) for ds in GC8]:
        info[name] = {fmt: fixed(rel, spec)[1].acc_report()["integer_bits"] for fmt, spec in sp.items()}
    print("accumulator integer bits needed (kernel has 21):", json.dumps(info), flush=True)
    jobs = [(None, 0)] + [(nu, s) for nu in (2.0, 4.0, 6.0, 8.0) for s in range(5)]
    rows = []
    with Pool(a.procs) as p:
        for r in p.imap_unordered(job, jobs):
            rows += r
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "o3_state9.csv.gz"), index=False)
    summarize(d, info)


def summarize(d, info=None):
    g = d.groupby(["model", "fmt", "set", "level", "group"]).agg(r=("r", "mean"), bias=("bias", "mean"), n_single=("n_single", "sum"),
                                                                  single_sum=("single_sum", "sum"), burst_true=("burst_true", "sum"),
                                                                  burst_inferred=("burst_inferred", "sum")).reset_index()
    rng = np.random.default_rng(0)
    out, verdict = [], {}
    levels = ["native", "nu2", "nu4", "nu6", "nu8"]
    for (model, sset), x in g.groupby(["model", "set"]):
        drops = []
        for lv in levels:
            y = x[x.level == lv]
            t = {f: y[y.fmt == f].set_index("group") for f in ("h12", "h9")}
            ks = t["h12"].index.intersection(t["h9"].index)
            a, b = t["h12"].loc[ks], t["h9"].loc[ks]
            dv = (a.r - b.r).dropna().values
            bs = np.median(dv[rng.integers(0, len(dv), (10000, len(dv)))], axis=1)
            pool = lambda q: (q.single_sum.sum() / max(q.n_single.sum(), 1), (q.burst_inferred.sum() - q.burst_true.sum()) / max(q.burst_true.sum(), 1e-9))  # noqa: E731
            (sa, ba), (sb, bb) = pool(a), pool(b)
            row = dict(model=model, set=sset, level=lv, n=len(ks), median_r_h12=round(float(a.r.median()), 4), median_r_h9=round(float(b.r.median()), 4),
                       drop_median_r=round(float(a.r.median() - b.r.median()), 4), median_paired_drop=round(float(np.median(dv)), 4),
                       paired_lo=round(float(np.percentile(bs, 2.5)), 4), paired_hi=round(float(np.percentile(bs, 97.5)), 4),
                       median_bias_h12=round(float(a.bias.median()), 4), median_bias_h9=round(float(b.bias.median()), 4),
                       isolated_h12=round(float(sa), 4), isolated_h9=round(float(sb), 4), burst_bias_h12=round(float(ba), 4), burst_bias_h9=round(float(bb), 4))
            out.append(row)
            drops.append(row["drop_median_r"])
        nat = [r for r in out if r["model"] == model and r["set"] == sset and r["level"] == "native"][0]
        v = dict(drop_native=nat["drop_median_r"], drop_avg=round(float(np.mean(drops)), 4),
                 bias_change=round(nat["median_bias_h9"] - nat["median_bias_h12"], 4),
                 burst_change=round(nat["burst_bias_h9"] - nat["burst_bias_h12"], 4))
        v["pass"] = bool(v["drop_native"] <= 0.005 and v["drop_avg"] <= 0.01 and abs(v["bias_change"]) <= 0.05 and abs(v["burst_change"]) <= 0.05)
        verdict["%s / %s" % (model, sset)] = v
    verdict["gate_pass"] = bool(all(v["pass"] for v in verdict.values()))
    if info:
        verdict["acc_integer_bits"] = info
    pd.DataFrame(out).to_csv(os.path.join(RES, "o3_state9_summary.csv"), index=False)
    json.dump(verdict, open(os.path.join(RES, "o3_state9.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out).to_string(index=False))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize(pd.read_csv(os.path.join(RES, "o3_state9.csv.gz")))
    else:
        main()
