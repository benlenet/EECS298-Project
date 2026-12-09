"""Phase E2 metric 3 (PROMPT_ENSEMBLE.md 4.3): gain correction on the host, deployed model in fixed point.

Fixed before any estimator result (EXPERIMENTS.md "Fourth round E2: protocol fixed before results"):
  model      the deployed generalist (bank 0, S0 seed 0) through the bit-exact integer model (ml/n1_fixed.SPEC), 30 Hz,
             d = 8; EXC validation and every external dataset; native + nu 2/4/6/8, the five ml/eval.py noise seeds;
             per cell group means over seeds (r, error, bias, isolated count, burst counts; as ml/n1_banks.evaluate_all)
  gain       x_corrected = gain x (noisy dF/F), per neuron and noise level, applied after the noise (the host sees
             the noisy trace); gain = reference / estimate; an unconfident or missing estimate leaves gain = 1
  configs    none     no correction (the paired reference)
             oracle   estimate = the neuron's true scale at 30 Hz (E1); reference = median true scale of EXC train neurons
             a30      estimator (a), 30 Hz, first 5 min, E2 noise seed 0 at the same level; reference = median confident
                      (a) estimate of EXC train neurons in the same configuration (self-consistent)
             b30      the same with estimator (b)
             pa30     pooled (a), 30 Hz, 5 min per neuron: one estimate per dataset from 20 random neurons of it (all of
                      them if fewer, at least 5; else no correction); reference = the same pooled estimator on EXC train
                      neurons (pooled over the EXC train set in pools of 20, median over pools)
             pb30     the same with pooled (b) (median of the pool's confident per-neuron estimates)
             c120     estimator (c), 120 Hz, first 2 min (the HE1 configuration), applied to the 30 Hz model; reference =
                      median confident (c) estimate of EXC train neurons at 120 Hz in the same configuration
  gate       per configuration, all evaluated groups (EXC validation + external): median |bias| with correction <= 0.5 x
             without, and paired median r difference >= -0.005, at native noise (averaged over levels also reported);
             correction is kept for later phases if a non-oracle configuration passes.
The estimates come from E2's own noise realizations (numpy, seed 0); the evaluation uses ml/eval.py's realizations of
the same level, so estimate and evaluated trace share the noise level but not the noise sample.
-> results/e2_downstream.csv.gz (rows per config x group x level), results/e2_downstream_summary.csv
usage: python ml/e2_downstream.py --configs none oracle a30 ... ; python ml/e2_downstream.py --summary
"""
import argparse
import csv
import gzip
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
from datasets import add_noise, load  # noqa: E402
from e2_scale import mixture  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from final_test import FixedModule  # noqa: E402
from fixed_gru import FixedGRU  # noqa: E402
from metrics import group_metrics  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from n1_banks import s0  # noqa: E402
from n1_fixed import SPEC, arrays  # noqa: E402

RES = os.path.join(ROOT, "results")
WORK = r"C:\Users\areeb\sagru-work"
CONFIGS = ["none", "oracle", "a30", "b30", "pa30", "pb30", "c120"]


def lv_name(nu):
    return "native" if nu is None else "nu%g" % nu


def gains(config, groups):
    """{(group, level): gain} for the neurons of the evaluation stores."""
    out = {}
    if config == "none":
        return out
    ts = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    ts["sta"] = pd.to_numeric(ts.sta_amp, errors="coerce")
    if config == "oracle":
        t = ts[(ts.rate.astype(str) == "30")]
        ref = float(t[(t.split == "train") & (t.ds <= "DS20") & (t.sta > 0)].sta.median())
        tv = t.set_index("group").sta
        for g in groups:
            if g in tv.index and tv[g] > 0:
                for nu in LEVELS:
                    out[(g, lv_name(nu))] = ref / float(tv[g])
        return out
    e = pd.read_csv(os.path.join(RES, "e2_neuron.csv.gz"), low_memory=False)
    est, rate, M = {"a30": ("a", "30", 5), "b30": ("b", "30", 5), "pa30": ("a", "30", 5), "pb30": ("b", "30", 5),
                    "c120": ("c", "120", 2)}[config]
    e = e[(e.rate.astype(str) == rate) & (e.estimator == est) & (e.minutes == M) & (e.seed == 0)]
    e = e.assign(scale=pd.to_numeric(e.scale, errors="coerce"))
    exc_train = e[(e.split == "train")]
    if config in ("a30", "b30", "c120"):
        for lv, g in e.groupby("level"):
            r = exc_train[(exc_train.level == lv) & (exc_train.confident == 1)].scale.median()
            for _, row in g.iterrows():
                if row.confident == 1 and row.scale > 0 and row.group in groups:
                    out[(row.group, lv)] = float(r / row.scale)
        return out
    # pooled: one estimate per dataset (and per level) from 20 random neurons; EXC train pooled for the reference
    import pickle
    H = pickle.load(open(os.path.join(WORK, "e2", "heights_30.pkl"), "rb"))
    rng = np.random.default_rng(0)

    def pooled(gs, lv):
        k = (lv, 0, M)
        gs = [g for g in gs if g in H and k in H[g]]
        if len(gs) < 5:
            return np.nan
        pk = rng.choice(gs, min(20, len(gs)), replace=False)
        if est == "a":
            A = np.concatenate([H[g][k][0] for g in pk]).astype(np.float64)
            q, c, _ = mixture(A, float(np.median([H[g][k][1] for g in pk])))
            return q if c else np.nan
        qb = np.array([H[g][k][4] for g in pk], float)
        return float(np.nanmedian(qb)) if np.isfinite(qb).sum() >= len(pk) // 2 else np.nan
    train_groups = sorted(set(exc_train.group))
    for nu in LEVELS:
        lv = lv_name(nu)
        refs = [pooled(list(rng.permutation(train_groups)[:20]), lv) for _ in range(20)]
        ref = float(np.nanmedian(refs))
        byds = {}
        for g in groups:
            byds.setdefault(g.split(":")[0], []).append(g)
        for ds, gs in byds.items():
            q = pooled(gs, lv)
            if q == q and q > 0:
                for g in gs:
                    out[(g, lv)] = ref / q
    return out


def predict_gain(model, store, nu, gmap, seed_base, delay=8):
    """ml/metrics.predict with a per-recording gain applied after the noise."""
    out = []
    order = sorted(range(len(store.recs)), key=lambda k: -store.recs[k].n)
    lv = lv_name(nu)
    for i in range(0, len(order), 64):
        ids = order[i:i + 64]
        if nu is not None:
            ids = [k for k in ids if store.recs[k].nu < nu]
            if not ids:
                continue
        L = [store.recs[k].n for k in ids]
        T = max(L)
        x = torch.zeros(len(ids), T, device=store.device)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            x[j, :L[j]] = store.x[a:a + L[j]]
        if nu is not None:
            base = torch.tensor([store.recs[k].nu for k in ids], device=store.device)
            eps = torch.zeros(len(ids), T, device=store.device)
            for j, k in enumerate(ids):
                g = torch.Generator(device=store.device).manual_seed(seed_base + 1000 * store.recs[k].i + int(100 * nu))
                eps[j, :L[j]] = torch.randn(L[j], generator=g, device=store.device)
            valid = torch.arange(T, device=store.device)[None] < torch.tensor(L, device=store.device)[:, None]
            x = add_noise(x, base, torch.full_like(base, float(nu)), eps, valid)
        gv = torch.tensor([gmap.get((store.recs[k].group, lv), 1.0) for k in ids], device=store.device, dtype=x.dtype)
        x = x * gv[:, None]
        with torch.no_grad():
            y = model(x)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            out.append((y[j, :L[j]].cpu().numpy(), store.targets["gauss"][a:a + L[j]].cpu().numpy(), k))
    return out


def run(configs):
    stores = dict(val=load(("val",), device="cpu"), external=load(("external",), device="cpu"))
    model = FixedModule(FixedGRU(arrays({k: v.cpu() for k, v in s0(0).state_dict().items()}), SPEC)).eval()
    for cfg in configs:
        groups = {r.group for st in stores.values() for r in st.recs}
        gmap = gains(cfg, groups)
        rows = []
        for sname, store in stores.items():
            for nu in LEVELS:
                acc = {}
                for s in range(1 if nu is None else N_SEEDS):
                    preds = predict_gain(model, store, nu, gmap, noise_base(s))
                    ev = event_stats(preds, store, 8)
                    for g in group_metrics(preds, store, 8):
                        a = acc.setdefault(g["group"], dict(ds=g["ds"], r=[], error=[], bias=[], ns=0, ss=0.0, bt=0.0, bi=0.0))
                        for k in ("r", "error", "bias"):
                            a[k].append(g[k])
                        e = ev.get(g["group"])
                        if e:
                            a["ns"] += e["n_single"]
                            a["ss"] += e["single_mean"] * e["n_single"] if e["n_single"] else 0.0
                            a["bt"] += e["burst_true"]
                            a["bi"] += e["burst_inferred"]
                for g, a in acc.items():
                    rows.append(dict(config=cfg, eval_set=sname, level=lv_name(nu), group=g, ds=a["ds"],
                                     gain=round(gmap.get((g, lv_name(nu)), 1.0), 4), corrected=int((g, lv_name(nu)) in gmap),
                                     r=round(float(np.nanmean(a["r"])), 5), error=round(float(np.nanmean(a["error"])), 4),
                                     bias=round(float(np.nanmean(a["bias"])), 4), n_single=a["ns"],
                                     single_mean=round(a["ss"] / a["ns"], 4) if a["ns"] else "", burst_true=round(a["bt"], 2),
                                     burst_inferred=round(a["bi"], 3)))
        out = os.path.join(RES, "e2_downstream_%s.csv.gz" % cfg)
        with gzip.open(out, "wt", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("%s: %d rows, %d neuron-levels corrected" % (cfg, len(rows), len(gmap)), flush=True)


def summary():
    d = pd.concat([pd.read_csv(os.path.join(RES, "e2_downstream_%s.csv.gz" % c)) for c in CONFIGS
                   if os.path.exists(os.path.join(RES, "e2_downstream_%s.csv.gz" % c))])
    ref = d[d.config == "none"].set_index(["group", "level"])
    rng = np.random.default_rng(0)
    rows = []
    for cfg in CONFIGS[1:]:
        c = d[d.config == cfg].set_index(["group", "level"])
        if c.empty:
            continue
        for lv in ["native", "nu2", "nu4", "nu6", "nu8", "avg"]:
            if lv == "avg":
                j = c.join(ref, rsuffix="_ref", how="inner").reset_index()
                j = j.groupby("group").agg(r=("r", "mean"), r_ref=("r_ref", "mean"), bias=("bias", lambda v: np.mean(np.abs(v))),
                                           bias_ref=("bias_ref", lambda v: np.mean(np.abs(v))), corrected=("corrected", "mean"))
                ab, abr = j.bias, j.bias_ref
            else:
                j = c.xs(lv, level="level").join(ref.xs(lv, level="level"), rsuffix="_ref", how="inner")
                ab, abr = j.bias.abs(), j.bias_ref.abs()
            dr = (j.r - j.r_ref).dropna().values
            bs = np.median(dr[rng.integers(0, len(dr), (10000, len(dr)))], axis=1)
            cut = 1 - np.nanmedian(ab) / np.nanmedian(abr)
            rows.append(dict(config=cfg, level=lv, n_groups=len(j), share_corrected=round(float(j.corrected.mean()), 3),
                             absbias=round(float(np.nanmedian(ab)), 4), absbias_ref=round(float(np.nanmedian(abr)), 4),
                             absbias_cut=round(float(cut), 3), dr=round(float(np.median(dr)), 4),
                             dr_lo=round(float(np.percentile(bs, 2.5)), 4), dr_hi=round(float(np.percentile(bs, 97.5)), 4),
                             gate=("PASS" if cut >= 0.5 and np.median(dr) >= -0.005 else "FAIL") if lv == "native" else ""))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "e2_downstream_summary.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        run(a.configs)


if __name__ == "__main__":
    main()
