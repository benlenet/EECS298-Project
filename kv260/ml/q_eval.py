"""d = 5 run: evaluate variants per cell group [float-sim] (rows as ml/r_eval.py).

    python ml/q_eval.py <variant> [<variant> ...] --out results/q_eval_<tag>.csv.gz [--sets val external] [--seeds 0 1 2]
                        [--theta <nu-hat threshold>] [--stage A]

Variants:
  <name>:<d>                    one model per seed: checkpoint <name>_s<seed> (ckpt q, r, n2 or phase3), output delay d
  avg3:<name>:<d>               the three seeds of <name> averaged (one variant, reported as seed 0)
  route:<spec>:<base>:<d>       Q4 combined system: per recording the model <spec>_s<seed> when the noise level of the
                                first 60 s of its input (q_lib.nu_hat) is above --theta, else <base>_s<seed>
Stage A (--stage A): the inner validation split of the EXC training groups is evaluated instead of the sets, as set "inner".
Every (set, level, noise seed): each member model predicts once on the same noisy input; variants are scored from those.
"""
import argparse
import csv
import gzip
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q_lib as Q  # noqa: E402
import r_lib as R  # noqa: E402
from datasets import load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from r_eval import GroupAcc  # noqa: E402


def variants(specs, seeds, stage):
    out = []
    pre = "A_" if stage == "A" else ""
    for sp in specs:
        p = sp.split(":")
        if p[0] == "avgall":                                   # avgall:<name>,<name>,...:<d>: every seed of every model averaged
            names = p[1].split(",")
            out.append(dict(variant="avgall_%d" % len(names), seed=0, D=int(p[2]),
                            members=[(pre + "%s_s%d" % (n, k), int(p[2]), 1.0) for n in names for k in seeds]))
        elif p[0] == "avg3":
            out.append(dict(variant="avg3_" + p[1], seed=0, D=int(p[2]), members=[(pre + "%s_s%d" % (p[1], k), int(p[2]), 1.0) for k in seeds]))
        elif p[0] == "route":
            for s in seeds:
                out.append(dict(variant="route_" + p[1], seed=s, D=int(p[3]), route=(pre + "%s_s%d" % (p[1], s), pre + "%s_s%d" % (p[2], s)),
                                members=[(pre + "%s_s%d" % (p[1], s), int(p[3]), 1.0), (pre + "%s_s%d" % (p[2], s), int(p[3]), 1.0)]))
        else:
            for s in seeds:
                out.append(dict(variant=p[0], seed=s, D=int(p[1]), members=[(pre + "%s_s%d" % (p[0], s), int(p[1]), 1.0)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=["val", "external"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--stage", default="B", choices=("A", "B"))
    ap.add_argument("--levels", nargs="+", default=None, help="subset of native 2 4 6 8")
    ap.add_argument("--batch", type=int, default=64, help="recordings per prediction batch (smaller: less GPU memory; same numbers)")
    ap.add_argument("--noise-seed-start", type=int, default=0, help="first of the five noise seeds of each noisy level (robustness checks; default: the standard seeds 0-4)")
    a = ap.parse_args()
    vs = variants(a.variants, a.seeds, a.stage)
    if any("route" in v for v in vs) and a.theta is None:
        raise SystemExit("route needs --theta")
    members = sorted({m for v in vs for m, _, _ in v["members"]})
    models = {m: Q.load(Q.model_path(m))[0].cuda().eval() for m in members}
    levels = LEVELS if a.levels is None else tuple(None if l == "native" else float(l) for l in a.levels)
    print("%d variant-seeds, %d member models -> %s" % (len(vs), len(members), a.out), flush=True)
    t0 = time.time()
    rows = []
    sets = ["inner"] if a.stage == "A" else a.sets
    for sname in sets:
        store = R.stores("A")[1] if sname == "inner" else load((sname,))
        for nu in levels:
            level = "native" if nu is None else "nu%g" % nu
            accs = {(v["variant"], v["seed"]): GroupAcc(store, v["D"]) for v in vs}
            for s in (range(1) if nu is None else range(a.noise_seed_start, a.noise_seed_start + N_SEEDS)):
                P, tg, nh = {}, {}, {}
                for m in members:
                    pr = Q.predict_x(models[m], store, nu, batch=a.batch, noise_seed_base=noise_base(s))
                    P[m] = {k: y for y, _, k, _ in pr}
                    for y, t, k, x in pr:
                        tg.setdefault(k, t)
                        nh.setdefault(k, Q.nu_hat(x))
                for v in vs:
                    if "route" in v:
                        sp, base = v["route"]
                        al = {k: (P[sp][k] if nh[k] > a.theta else P[base][k]) for k in P[base]}
                    else:
                        al = R.align(P, v["members"], v["D"])
                    accs[(v["variant"], v["seed"])].add([(al[k], tg[k], k) for k in sorted(al)])
                del P
            for v in vs:
                rows += accs[(v["variant"], v["seed"])].rows(dict(variant=v["variant"], seed=v["seed"], eval_set=sname, level=level, rho=0.0))
            print("%s %s done (%.0f s)" % (sname, level, time.time() - t0), flush=True)
        del store
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with gzip.open(a.out, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=R.FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote %d rows" % len(rows), flush=True)


if __name__ == "__main__":
    main()
