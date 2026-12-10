"""Physics and Bayesian run: re-check of candidates in the deployed 12-bit number formats [fixed-sim].

    python ml/r_fixed.py <variant> [<variant> ...] [--procs 3] [--noise-seeds 5] [--out results/r_fixed.csv.gz]

Variants are those of ml/r_eval.py group r2 (for example avg246 avg666 avg23456_eq sep6 h28d6). Every member model runs
in float and through the bit-exact integer model (ref/fixed_gru.FixedGRU with ml/n1_fixed.SPEC: x <16,6>, weights <12,3>,
state <12,2>, 512-entry half tables) on EXC validation and the held-out datasets, native + nu 2/4/6/8, `--noise-seeds`
noise seeds per level (float and fixed see the same noise, so their difference is paired at any number of seeds).
Each finished job is saved to <work>/r_fixed_parts, and a restart skips the jobs already there. One worker needs
about 2 GB. Rows as ml/r_eval.py with the variant named "<variant>@float" or "<variant>@fixed"; ml/r_summary.py reads them
like any other rows. Weights beyond the +-4 range of the weight format saturate; their number is printed per model.
"""
import argparse
import csv
import gzip
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))

WANT = []


def build(names):
    """{model name: (float module, fixed module, clipped count, max |w|)}"""
    import r_lib as R
    from final_test import FixedModule
    from fixed_gru import FixedGRU
    from n1_fixed import SPEC, clipped
    from r_eval import model_path
    out = {}
    for n in names:
        core = R.load_core(model_path(n))
        s = {k: v.double().cpu().numpy() for k, v in core.state_dict().items()}
        g, o = s["in_gain"], s["in_off"]
        sd = dict(W_ih=s["w_ih"] * g[None, :], W_hh=s["w_hh"], b_ih=s["b_ih"] + s["w_ih"] @ o, b_hh=s["b_hh"], w_o=s["ro_w"][:, 0], b_o=s["ro_b"])
        fx = FixedGRU(sd, SPEC)
        nc, mx = clipped(sd)
        out[n] = (core.eval(), FixedModule(fx).eval(), nc, mx)
    return out


def job(arg):
    nu, s, vnames = arg
    torch.set_num_threads(1)
    import r_lib as R
    from datasets import load
    from eval import noise_base
    from r_eval import GroupAcc, variants
    vs = [v for v in variants("r2") if v["variant"] in vnames]
    members = sorted({m for v in vs for m, _, _ in v["members"]})
    ms = build(members)
    rows = []
    for sname in ("val", "external"):
        st = load((sname,), device="cpu")
        tg = {k: st.targets[R.KIND][int(st.starts[k]):int(st.starts[k]) + st.recs[k].n].numpy() for k in range(len(st.recs))}
        for fi, fmt in enumerate(("float", "fixed")):
            P = {}
            for m in members:
                with torch.no_grad():
                    P[m] = {k: y for y, _, k in R.r_predict(ms[m][fi], st, nu, noise_seed_base=noise_base(s))}
            for v in vs:
                al = R.align(P, v["members"], v["D"])
                acc = GroupAcc(st, v["D"])
                acc.add([(al[k], tg[k], k) for k in sorted(al)])
                rows += acc.rows(dict(variant="%s@%s" % (v["variant"], fmt), seed=v["seed"], eval_set=sname, level="native" if nu is None else "nu%g" % nu,
                                      rho=0.0, noise_seed=s))
    print("level %s noise seed %d done" % (nu, s), flush=True)
    return arg, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--noise-seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "r_fixed.csv.gz"))
    a = ap.parse_args()
    import pandas as pd
    import r_lib as R
    from r_eval import variants
    vs = [v for v in variants("r2") if v["variant"] in a.variants]
    members = sorted({m for v in vs for m, _, _ in v["members"]})
    for n, (_, _, nc, mx) in build(members).items():
        print("%s: clipped weights %d (max |w| %.3f)" % (n, nc, mx), flush=True)
    jobs = [(None, 0, a.variants)] + [(nu, s, a.variants) for nu in (2.0, 4.0, 6.0, 8.0) for s in range(a.noise_seeds)]
    parts = os.path.join(os.path.dirname(R.CKROOT), "r_fixed_parts")
    os.makedirs(parts, exist_ok=True)
    part = lambda j: os.path.join(parts, "%s_%s_s%d.pkl" % ("-".join(j[2]), j[0], j[1]))
    rows = []
    todo = []
    for j in jobs:
        if os.path.exists(part(j)):
            rows += pd.read_pickle(part(j)).to_dict("records")
            print("level %s noise seed %d read from %s" % (j[0], j[1], parts), flush=True)
        else:
            todo.append(j)
    with Pool(a.procs) as p:
        for j, r in p.imap_unordered(job, todo):
            pd.DataFrame(r).to_pickle(part(j))
            rows += r
    d = pd.DataFrame(rows)
    d["single_mean"] = pd.to_numeric(d["single_mean"], errors="coerce")       # "" where a cell group has no isolated spike
    keys = ["variant", "seed", "eval_set", "level", "rho", "group", "ds"]
    g = d.groupby(keys).agg(r=("r", "mean"), error=("error", "mean"), bias=("bias", "mean"), rate=("rate", "first"), n=("n", "first"),
                            n_single=("n_single", "sum"), single_mean=("single_mean", "mean"), n_burst=("n_burst", "sum"),
                            burst_true=("burst_true", "sum"), burst_inferred=("burst_inferred", "sum")).reset_index()
    g[R.FIELDS].to_csv(a.out, index=False)
    print("wrote %d rows" % len(g))


if __name__ == "__main__":
    main()
