"""Physics and Bayesian run: evaluate model variants per cell group [float-sim].

    python ml/r_eval.py <group> [<group> ...] [--out results/r_eval_<group>.csv.gz] [--sets val external]

A variant is one model or an aligned (weighted) average of models; every variant exists for seeds 0, 1, 2.
Groups:
  r2      single delays d = 2..8 and 16 ("sep<d>"; d = 8 is the deployed model class S0), the delay ensembles
          avg246, avg23456_eq, avg23456_w, the seed ensemble avg666 (d = 6 seeds s, s + 3, s + 6), and the single
          d = 6 models with 28 and 48 hidden units (h28d6, h48d6)
  r3a     base8, const8, mix8, each with the standard evaluation noise (rho 0) and with constant evaluation noise (rho 1)
  r3b     base8 and the reconstruction-loss models rec8_<w> given with --names
  r3c     base8 and diff8
  names   the variants named with --names (single models, any delay given as name:delay)
  post    three seeds of the d = 8 model class averaged (S0 seeds; this run's base8 seeds): a description added after R2
For every (set, level, noise seed) each member model predicts once; variants are then scored from those predictions.
Rows: per variant, seed, set, level and cell group: r, error, bias (means over the five noise seeds) and the burst /
isolated-spike counts (ml/n0_eval.event_stats), as in results/n2_eval.csv.gz.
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
import r_lib as R  # noqa: E402
from datasets import load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics  # noqa: E402
from n0_eval import event_stats  # noqa: E402

SEEDS = (0, 1, 2)


def model_path(name):
    for sub in ("r", "n2", "phase3"):
        p = os.path.join(R.CKROOT, sub, name + ".pt")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def sep(d, s):
    return "S0_s%d" % s if d == 8 else "sep%d_s%d" % (d, s)


def variants(group, names=()):
    """-> list of dict(variant, seed, D, members=[(model name, delay, weight)], rho)."""
    out = []
    one = lambda v, s, m, d, rho=0.0: out.append(dict(variant=v, seed=s, D=d, members=[(m, d, 1.0)], rho=rho))
    if group == "post":                                    # described after the fact: three seeds averaged at the deployed delay
        out.append(dict(variant="avg888_S0", seed=0, D=8, members=[("S0_s%d" % k, 8, 1.0) for k in range(3)], rho=0.0))
        out.append(dict(variant="avg888_base", seed=0, D=8, members=[("base8_s%d" % k, 8, 1.0) for k in range(3)], rho=0.0))
        return out
    for s in SEEDS:
        if group == "r2":
            for d in (2, 3, 4, 5, 6, 7, 8, 16):
                one("sep%d" % d, s, sep(d, s), d)
            out.append(dict(variant="avg246", seed=s, D=6, members=[(sep(d, s), d, 1.0) for d in (2, 4, 6)], rho=0.0))
            out.append(dict(variant="avg666", seed=s, D=6, members=[("sep6_s%d" % k, 6, 1.0) for k in (s, s + 3, s + 6)], rho=0.0))
            out.append(dict(variant="avg23456_eq", seed=s, D=6, members=[(sep(d, s), d, 1.0) for d in (2, 3, 4, 5, 6)], rho=0.0))
            out.append(dict(variant="avg23456_w", seed=s, D=6, members=[(sep(d, s), d, float(d)) for d in (2, 3, 4, 5, 6)], rho=0.0))
            one("h28d6", s, "h28d6_s%d" % s, 6)
            one("h48d6", s, "h48d6_s%d" % s, 6)
            one("base8", s, "base8_s%d" % s, 8)
            one("base4", s, "base4_s%d" % s, 4)
        elif group == "r3a":
            for rho in (0.0, 1.0):
                for v in ("base8", "const8", "mix8"):
                    one(v, s, "%s_s%d" % (v, s), 8, rho)
        elif group == "r3c":
            for v in ("base8", "diff8"):
                one(v, s, "%s_s%d" % (v, s), 8)
        elif group in ("r3b", "names"):
            for nm in (["base8:8"] if group == "r3b" else []) + list(names):
                v, d = nm.split(":")
                one(v, s, "%s_s%d" % (v, s), int(d))
        else:
            raise SystemExit("unknown group " + group)
    return out


def load_model(name):
    ck = torch.load(model_path(name), map_location="cpu", weights_only=False)
    core = R.load_core(model_path(name))
    feat = (ck.get("cfg") or {}).get("feat")
    if feat == "diff":
        return R.Featured(core, R.Diff()).cuda().eval()
    if feat is not None:
        raise SystemExit("%s needs its own evaluation script (feature %s)" % (name, feat))
    return core.cuda().eval()


class GroupAcc:
    """Per cell group: r, error, bias averaged over the noise seeds added; event counts summed."""

    def __init__(self, store, delay):
        self.store, self.delay, self.acc = store, delay, {}

    def add(self, preds):
        ev = event_stats(preds, self.store, self.delay)
        for g in group_metrics(preds, self.store, self.delay):
            a = self.acc.setdefault(g["group"], dict(ds=g["ds"], r=[], error=[], bias=[], rate=g["rate"], n=g["n"], n_single=0, single_sum=0.0,
                                                     n_burst=0, burst_true=0.0, burst_inferred=0.0))
            for kk in ("r", "error", "bias"):
                a[kk].append(g[kk])
            e = ev.get(g["group"])
            if e:
                a["n_single"] += e["n_single"]
                a["single_sum"] += e["single_mean"] * e["n_single"] if e["n_single"] else 0.0
                a["n_burst"] += e["n_burst"]
                a["burst_true"] += e["burst_true"]
                a["burst_inferred"] += e["burst_inferred"]

    def rows(self, meta):
        out = []
        for g, a in self.acc.items():
            out.append(dict(meta, group=g, ds=a["ds"], r=round(float(np.nanmean(a["r"])), 5), error=round(float(np.nanmean(a["error"])), 4),
                            bias=round(float(np.nanmean(a["bias"])), 4), rate=round(a["rate"], 4), n=a["n"], n_single=a["n_single"],
                            single_mean=round(a["single_sum"] / a["n_single"], 4) if a["n_single"] else "", n_burst=a["n_burst"],
                            burst_true=round(a["burst_true"], 2), burst_inferred=round(a["burst_inferred"], 3)))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+")
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--sets", nargs="+", default=["val", "external"])
    a = ap.parse_args()
    vs = [v for g in a.groups for v in variants(g, a.names)]
    out = a.out or os.path.join(R.RES, "r_eval_%s.csv.gz" % "_".join(a.groups))
    members = sorted({m for v in vs for m, _, _ in v["members"]})
    models = {m: load_model(m) for m in members}
    rhos = sorted({v["rho"] for v in vs})
    print("%d variant-seeds, %d member models, evaluation noise shares %s -> %s" % (len(vs), len(members), rhos, out), flush=True)
    t0 = time.time()
    rows = []
    for sname in a.sets:
        store = load((sname,))
        tg = None
        for nu in LEVELS:
            level = "native" if nu is None else "nu%g" % nu
            accs = {(v["variant"], v["seed"], v["rho"]): GroupAcc(store, v["D"]) for v in vs}
            for rho in ([0.0] if nu is None else rhos):
                for s in range(1 if nu is None else N_SEEDS):
                    P = {}
                    for m in members:
                        pr = R.r_predict(models[m], store, nu, noise_seed_base=noise_base(s), rho=rho)
                        P[m] = {k: y for y, _, k in pr}
                        if tg is None:
                            tg = {}
                        for y, t, k in pr:
                            tg.setdefault(k, t)
                    for v in vs:
                        if nu is not None and v["rho"] != rho:
                            continue
                        al = R.align(P, v["members"], v["D"])
                        accs[(v["variant"], v["seed"], v["rho"])].add([(al[k], tg[k], k) for k in sorted(al)])
                    del P
            for v in vs:
                rows += accs[(v["variant"], v["seed"], v["rho"])].rows(dict(variant=v["variant"], seed=v["seed"], eval_set=sname, level=level,
                                                                          rho=v["rho"]))
            print("%s %s done (%.0f s)" % (sname, level, time.time() - t0), flush=True)
        del store
        torch.cuda.empty_cache()
    with gzip.open(out, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=R.FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote %d rows" % len(rows), flush=True)


if __name__ == "__main__":
    main()
