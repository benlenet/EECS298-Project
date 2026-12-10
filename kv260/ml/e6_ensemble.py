"""Phase E6 check (2): the HE4 delay ensemble in the deployed number formats (protocol: EXPERIMENTS.md "Fourth round E6").

Models (seed 0, the deployable set): SEP d = 2 / 4 / 6 (N2's single-delay generalists, converted to SpecGRU) and the
deployed S0 (d = 8). Each runs in float and through the bit-exact integer model (ml/n1_fixed.SPEC) on EXC validation
and every external dataset, native + nu 2/4/6/8, the five ml/eval.py noise seeds. Variants scored per cell group
(mean over noise seeds): deployed (S0, D = 8), sep6 (D = 6), avg246 (aligned average of d = 2, 4, 6 at D = 6), each in
float and fixed. Gate: median paired r drop (float - fixed) of avg246 <= 0.01. -> results/e6_ensemble.csv.gz,
results/e6_ensemble_summary.csv
usage: python ml/e6_ensemble.py [--procs 16]
"""
import argparse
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
RES = os.path.join(ROOT, "results")
DS_ = (2, 4, 6)


def models():
    from final_test import FixedModule
    from fixed_gru import FixedGRU
    from n1_banks import CK3, s0
    from n1_fixed import SPEC, arrays, clipped
    from spec import SpecGRU
    out = {}
    for d in DS_:
        ck = torch.load(os.path.join(os.path.dirname(CK3), "n2", "sep%d_s0.pt" % d), map_location="cpu", weights_only=False)
        st = dict(ck["state"])
        st["ro_w"], st["ro_b"] = st["ro_w"][:, 0].clone(), st["ro_b"][:1].clone()
        m = SpecGRU(16, 1, "relu")
        m.load_state_dict(st)
        out[d] = m
    out[8] = s0(0)
    res = {}
    for d, m in out.items():
        sd = arrays({k: v.cpu() for k, v in m.state_dict().items()})
        fx = FixedGRU(sd, SPEC)
        res[d] = (m.eval(), FixedModule(fx).eval(), clipped(sd), fx.acc_report()["integer_bits"])
    return res


def job(arg):
    nu, s = arg
    torch.set_num_threads(1)
    from datasets import load
    from eval import noise_base
    from metrics import group_metrics, predict
    ms = models()
    rows = []
    for sname in ("val", "external"):
        st = load((sname,), device="cpu")
        for fmt in ("float", "fixed"):
            P = {}
            for d, (fl, fx, _, _) in ms.items():
                with torch.no_grad():
                    P[d] = {k: y for y, _, k in predict(fl if fmt == "float" else fx, st, nu, "gauss", 0, noise_seed_base=noise_base(s))}
            keys = sorted(P[8])
            tg = {k: st.targets["gauss"][int(st.starts[k]):int(st.starts[k]) + st.recs[k].n].numpy() for k in keys}
            variants = {"deployed": ([(P[8][k], tg[k], k) for k in keys], 8), "sep6": ([(P[6][k], tg[k], k) for k in keys], 6)}
            av = []
            for k in keys:
                n = len(P[8][k])
                al = np.zeros((3, n), np.float32)
                for j, d in enumerate(DS_):
                    sh = 6 - d
                    al[j, sh:] = P[d][k][:n - sh] if sh > 0 else P[d][k]
                av.append((al.mean(0), tg[k], k))
            variants["avg246"] = (av, 6)
            for v, (preds, D) in variants.items():
                for g in group_metrics(preds, st, D):
                    rows.append(dict(level="native" if nu is None else "nu%g" % nu, seed=s, set=sname, format=fmt, variant=v, group=g["group"],
                                     ds=g["ds"], r=g["r"], bias=g["bias"]))
    print("level %s seed %d done" % (nu, s), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    ms = models()
    for d, (_, _, (nc, mx), ab) in ms.items():
        print("d = %d: clipped weights %d (max |w| %.3f), accumulator integer bits %d (kernel 21)" % (d, nc, mx, ab), flush=True)
    jobs = [(None, 0)] + [(nu, s) for nu in (2.0, 4.0, 6.0, 8.0) for s in range(5)]
    rows = []
    with Pool(a.procs) as p:
        for r in p.imap_unordered(job, jobs):
            rows += r
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "e6_ensemble.csv.gz"), index=False)
    g = d.groupby(["set", "level", "format", "variant", "group"]).agg(r=("r", "mean"), bias=("bias", "mean")).reset_index()
    rng = np.random.default_rng(0)
    out = []
    for (sset, lv), x in list(g.groupby(["set", "level"])) + [((sset, "avg"), x.groupby(["format", "variant", "group"]).agg(r=("r", "mean"), bias=("bias", "mean")).reset_index())
                                                             for sset, x in g.groupby("set")]:
        t = x.pivot_table(index="group", columns=["format", "variant"], values="r")
        b = x.pivot_table(index="group", columns=["format", "variant"], values="bias").abs()
        for name, a_, b_ in (("drop avg246 (float - fixed)", ("float", "avg246"), ("fixed", "avg246")),
                             ("drop deployed (float - fixed)", ("float", "deployed"), ("fixed", "deployed")),
                             ("avg246 - deployed (fixed)", ("fixed", "avg246"), ("fixed", "deployed")),
                             ("avg246 - sep6 (fixed)", ("fixed", "avg246"), ("fixed", "sep6"))):
            v = (t[a_] - t[b_]).dropna().values
            bs = np.median(v[rng.integers(0, len(v), (10000, len(v)))], axis=1)
            out.append(dict(set=sset, level=lv, comparison=name, n=len(v), median=round(float(np.median(v)), 4),
                            lo=round(float(np.percentile(bs, 2.5)), 4), hi=round(float(np.percentile(bs, 97.5)), 4),
                            r_a=round(float(t[a_].median()), 4), r_b=round(float(t[b_].median()), 4),
                            absbias_a=round(float(b[a_].median()), 3), absbias_b=round(float(b[b_].median()), 3)))
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(RES, "e6_ensemble_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(s[s.level.isin(["native", "avg", "nu8"])].to_string(index=False))


if __name__ == "__main__":
    main()
