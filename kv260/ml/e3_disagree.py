"""Phase E3 (PROMPT_ENSEMBLE.md section 5): does expert disagreement predict large errors?

Fixed before any E3 result (EXPERIMENTS.md "Fourth round E3: protocol fixed before results"):
Ensembles (K = 4; one instance per seed s = 0, 1, 2 unless stated; all float [float-sim]):
  seeds      the deployed recipe at four seeds: S0 seeds 0-2 + N2-recipe sep8 seed 3 (one instance; the control)
  delays     SEP d = 2, 4, 8, 16 of seed s (d = 8 = S0 seed s)
  groups     generalist S0 s, GCaMP8 bank (variant a), interneuron bank (variant b), GCaMP8 mixed bank (variant c), seed s;
             a bank expert is the fold model that held out the neuron's dataset if that dataset is in the bank's group,
             else the fold model of the group's first dataset (never trained on the neuron in either case)
  ncl_l1 / ncl_l3 / ncl_l10   negative-correlation ensembles (ml/e3_ncl.py), lambda 0.1 / 0.3 / 1, seed s
Data: EXC validation and every external dataset (held out from every expert), native + nu 2/4/6/8, noise seed 0
(ml/eval.py realization). Alignment: an expert with delay d estimates target frame t at time t + d; every measure
compares outputs for the same target frame; frames t in [64, n - 1 - max d] per recording.
Error to predict (primary): the deployed model's (S0 seed 0, d = 8) absolute error |y(t + 8) - target(t)|;
(secondary) the ensemble mean's own absolute error. Large = the top 20% within an evaluation set and level.
Measures and latency (latency = the slowest expert's delay; windows add their length):
  frame       s.d. and range across experts at target frame t
  window      s.d. across experts of the summed output over non-overlapping 333 ms (10 frames) and 1 s (30 frames)
              windows; error = |window sum of the deployed output - window sum of the target|
  neuron      coefficient of variation across experts of the total predicted count (implied scale) per neuron and
              level; scored against the deployed model's |bias| per neuron (Spearman; AUROC for the worst 20%) and,
              at native noise, against the scale deviation |log(true scale / median EXC-train true scale)| (E1)
Statistics: exact AUROC with a 95% interval from 2,000 bootstrap resamples of cell groups (frames stay with their neuron;
computed on per-group score histograms over 1,000 quantile bins);
sets: EXC validation, external pooled (the held-out evidence), and per category (GCaMP8 DS30-32, GCaMP7f/XCaMP-Gf
DS28-29, interneurons DS22-27 + DS33, spinal DS40-41). Expert accuracy (median r per expert) is reported per ensemble.
Gate HE3: some non-seed ensemble (delays, groups or ncl) reaches AUROC >= 0.75 for frames or neurons on the external
pooled set at native noise or averaged over levels, and beats the seed ensemble by >= 0.05 there.
-> results/e3_auroc.csv, results/e3_experts.csv
usage: python ml/e3_disagree.py [--ensembles seeds delays_s0 ...]
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import load  # noqa: E402
from e3_ncl import CK as CKE3, Ensemble  # noqa: E402
from eval import LEVELS, noise_base  # noqa: E402
from metrics import predict  # noqa: E402
from n1_banks import CK as CKN1, GROUPS, s0  # noqa: E402
from n2_multihead import CK as CKN2, MHGRU, Head  # noqa: E402
from spec import SpecGRU  # noqa: E402

RES = os.path.join(ROOT, "results")
BURN, TOP, NB = 64, 0.2, 2000
CATS = dict(gcamp8=("DS30", "DS31", "DS32"), gcamp7f_xcamp=("DS28", "DS29"),
            interneurons=("DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS33"), spinal=("DS40", "DS41"))


def n2_model(v, seed):
    d = int(v[3:])
    m = MHGRU([d])
    m.load_state_dict(torch.load(os.path.join(CKN2, "%s_s%d.pt" % (v, seed)), map_location="cpu", weights_only=False)["state"])
    return Head(m, 0)


def bank_model(mid):
    m = SpecGRU(16, 1, "relu")
    m.load_state_dict(torch.load(os.path.join(CKN1, mid + ".pt"), map_location="cpu", weights_only=False)["state"])
    return m


class NCLExpert(torch.nn.Module):
    def __init__(self, ens, i):
        super().__init__()
        self.e, self.i = ens, i

    def forward(self, x):
        return self.e.experts[self.i](x)[..., 0]


def experts(name):
    """[(label, delay, {ds or None: model})]: None = the model for every dataset not listed."""
    if name == "seeds":
        return [("S0_s%d" % s, 8, {None: s0(s)}) for s in (0, 1, 2)] + [("sep8_s3", 8, {None: n2_model("sep8", 3)})]
    kind, s = name.rsplit("_s", 1)
    s = int(s)
    if kind == "delays":
        return [("sep%d_s%d" % (d, s), d, {None: s0(s) if d == 8 else n2_model("sep%d" % d, s)}) for d in (2, 4, 8, 16)]
    if kind == "groups":
        out = [("S0_s%d" % s, 8, {None: s0(s)})]
        for grp, v in (("gcamp8", "a"), ("interneurons", "b"), ("gcamp8", "c")):
            dss = GROUPS[grp]
            mp = {ds: bank_model("%s_%s_%s_s%d" % (grp, ds, v, s)) for ds in dss}
            mp[None] = mp[dss[0]]
            out.append(("%s_%s_s%d" % (grp, v, s), 8, mp))
        return out
    if kind.startswith("ncl_l"):
        ck = torch.load(os.path.join(CKE3, "%s_s%d.pt" % (kind, s)), map_location="cpu", weights_only=False)
        ens = Ensemble(s, 0)
        ens.load_state_dict(ck["state"])
        return [("%s_s%d_e%d" % (kind, s, i), 8, {None: NCLExpert(ens, i)}) for i in range(4)]
    raise ValueError(name)


def run_expert(mp, stores, nu):
    """{(set, rec index): prediction} with the per-dataset model choice."""
    out = {}
    for sname, st in stores.items():
        for key, m in mp.items():
            m = m.cuda().eval()
            with torch.no_grad():
                preds = predict(m, st, nu, "gauss", 0, noise_seed_base=noise_base(0))
            for y, _, k in preds:
                ds = st.recs[k].ds
                chosen = ds if ds in mp else None
                if chosen == key:
                    out[(sname, k)] = y
            m.cpu()
    return out


def auc_ci(lab, score, grp, rng, bins=1000):
    """Exact AUROC; 95% interval from NB resamples of cell groups, computed on per-group histograms of the score over
    1,000 quantile bins (ties within a bin count one half), so each resample is a weighted sum of histograms."""
    lab, score = np.asarray(lab, bool), np.asarray(score, float)
    ok = np.isfinite(score)
    lab, score, grp = lab[ok], score[ok], np.asarray(grp)[ok]
    if lab.all() or not lab.any():
        return np.nan, np.nan, np.nan
    a = roc_auc_score(lab, score)
    edges = np.unique(np.quantile(score, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 1)
    ug, gi = np.unique(grp, return_inverse=True)
    nb = len(edges)
    P = np.zeros((len(ug), nb))
    N = np.zeros((len(ug), nb))
    np.add.at(P, (gi[lab], b[lab]), 1)
    np.add.at(N, (gi[~lab], b[~lab]), 1)
    w = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(NB)]).astype(float)
    ph, nh = w @ P, w @ N
    cn = np.cumsum(nh, 1) - nh                       # negatives strictly below each bin
    num = (ph * (cn + 0.5 * nh)).sum(1)
    den = ph.sum(1) * nh.sum(1)
    bs = num[den > 0] / den[den > 0]
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def subsets(stores):
    out = {"exc_val": [("val", k) for k in range(len(stores["val"].recs))],
           "external": [("external", k) for k in range(len(stores["external"].recs))]}
    for c, dss in CATS.items():
        out[c] = [("external", k) for k, r in enumerate(stores["external"].recs) if r.ds in dss]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensembles", nargs="+", default=["seeds"] + ["%s_s%d" % (k, s) for k in ("delays", "groups", "ncl_l1", "ncl_l3", "ncl_l10")
                                                                     for s in (0, 1, 2)])
    ap.add_argument("--smoke", action="store_true", help="code-path test: native only, outputs to *_smoke.csv")
    a = ap.parse_args()
    levels = [None] if a.smoke else LEVELS
    stores = dict(val=load(("val",)), external=load(("external",)))
    sets = subsets(stores)
    ts = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    ts = ts[ts.rate.astype(str) == "30"].assign(sta=lambda d: pd.to_numeric(d.sta_amp, errors="coerce"))
    ref_scale = float(ts[(ts.split == "train") & (ts.ds <= "DS20") & (ts.sta > 0)].sta.median())
    scale_dev = {g: abs(np.log(v / ref_scale)) for g, v in zip(ts.group, ts.sta) if v == v and v > 0}
    rng = np.random.default_rng(0)
    out_auc = os.path.join(RES, "e3_auroc%s.csv" % ("_smoke" if a.smoke else ""))
    out_exp = os.path.join(RES, "e3_experts%s.csv" % ("_smoke" if a.smoke else ""))
    new = not os.path.exists(out_auc)
    fa = open(out_auc, "a", newline="")
    fe = open(out_exp, "a", newline="")
    wa = csv.DictWriter(fa, fieldnames=["ensemble", "level", "set", "measure", "target", "latency_ms", "auroc", "lo", "hi", "n", "spearman"])
    we = csv.DictWriter(fe, fieldnames=["ensemble", "expert", "delay", "level", "set", "median_r"])
    if new:
        wa.writeheader()
        we.writeheader()
    deployed = {}
    for nu in levels:
        deployed[nu] = run_expert({None: s0(0)}, stores, nu)
    for name in a.ensembles:
        ex = experts(name)
        dmax = max(d for _, d, _ in ex)
        for nu in levels:
            lv = "native" if nu is None else "nu%g" % nu
            outs = [(lab, d, run_expert(mp, stores, nu)) for lab, d, mp in ex]
            for sname, keys in sets.items():
                F = dict(err=[], err_ens=[], sd=[], rng=[], grp=[])
                W = {10: dict(err=[], sd=[], grp=[]), 30: dict(err=[], sd=[], grp=[])}
                neu = {}
                rs = {lab: [] for lab, _, _ in ex}
                for key in keys:
                    if key not in deployed[nu]:
                        continue
                    st = stores[key[0]]
                    rec = st.recs[key[1]]
                    a0 = int(st.starts[key[1]])
                    tgt = st.targets["gauss"][a0:a0 + rec.n].cpu().numpy()
                    n = rec.n
                    T = np.arange(BURN, n - dmax)
                    if len(T) < 40:
                        continue
                    al = np.stack([o[key][T + d] for _, d, o in outs])          # (K, frames) aligned to target frames T
                    dep = deployed[nu][key][T + 8]
                    y = tgt[T]
                    for (lab, _, _), row in zip(ex, al):
                        if row.std() > 0 and y.std() > 0:
                            rs[lab].append((rec.group, np.corrcoef(row, y)[0, 1]))
                    F["err"].append(np.abs(dep - y))
                    F["err_ens"].append(np.abs(al.mean(0) - y))
                    F["sd"].append(al.std(0))
                    F["rng"].append(al.max(0) - al.min(0))
                    F["grp"].append(np.full(len(T), rec.group, object))
                    for w in (10, 30):
                        m = len(T) // w
                        if m:
                            ws = al[:, :m * w].reshape(len(ex), m, w).sum(-1)
                            W[w]["err"].append(np.abs(dep[:m * w].reshape(m, w).sum(-1) - y[:m * w].reshape(m, w).sum(-1)))
                            W[w]["sd"].append(ws.std(0))
                            W[w]["grp"].append(np.full(m, rec.group, object))
                    z = neu.setdefault(rec.group, dict(tot=np.zeros(len(ex)), dep=0.0, y=0.0))
                    z["tot"] += al.sum(1)
                    z["dep"] += dep.sum()
                    z["y"] += y.sum()
                if not F["err"]:
                    continue
                grp = np.concatenate(F["grp"])
                for tgtname, err in (("deployed", np.concatenate(F["err"])), ("ensemble_mean", np.concatenate(F["err_ens"]))):
                    lab = err >= np.quantile(err, 1 - TOP)
                    for meas, sc in (("frame_sd", np.concatenate(F["sd"])), ("frame_range", np.concatenate(F["rng"]))):
                        au, lo, hi = auc_ci(lab, sc, grp, rng)
                        wa.writerow(dict(ensemble=name, level=lv, set=sname, measure=meas, target=tgtname, latency_ms=round(dmax * 1000 / 30),
                                         auroc=round(au, 4), lo=round(lo, 4), hi=round(hi, 4), n=len(lab)))
                for w in (10, 30):
                    if W[w]["err"]:
                        err = np.concatenate(W[w]["err"])
                        lab = err >= np.quantile(err, 1 - TOP)
                        au, lo, hi = auc_ci(lab, np.concatenate(W[w]["sd"]), np.concatenate(W[w]["grp"]), rng)
                        wa.writerow(dict(ensemble=name, level=lv, set=sname, measure="window%dms_sd" % round(w * 1000 / 30), target="deployed",
                                         latency_ms=round((dmax + w) * 1000 / 30), auroc=round(au, 4), lo=round(lo, 4), hi=round(hi, 4), n=len(lab)))
                gs = [g for g in neu if neu[g]["y"] > 0]
                if len(gs) >= 8:
                    cv = np.array([neu[g]["tot"].std() / max(neu[g]["tot"].mean(), 1e-9) for g in gs])
                    ab = np.array([abs(neu[g]["dep"] - neu[g]["y"]) / neu[g]["y"] for g in gs])
                    lab = ab >= np.quantile(ab, 1 - TOP)
                    au, lo, hi = auc_ci(lab, cv, np.array(gs, object), rng)
                    wa.writerow(dict(ensemble=name, level=lv, set=sname, measure="neuron_count_cv", target="deployed_absbias", latency_ms="session",
                                     auroc=round(au, 4), lo=round(lo, 4), hi=round(hi, 4), n=len(gs), spearman=round(spearmanr(cv, ab)[0], 4)))
                    if nu is None:
                        sd_ = [(c, scale_dev[g]) for c, g in zip(cv, gs) if g in scale_dev]
                        if len(sd_) >= 8:
                            c_, s_ = zip(*sd_)
                            wa.writerow(dict(ensemble=name, level=lv, set=sname, measure="neuron_count_cv", target="scale_deviation",
                                             latency_ms="session", n=len(sd_), spearman=round(spearmanr(c_, s_)[0], 4)))
                for lab_, v in rs.items():
                    per = pd.DataFrame(v, columns=["g", "r"]).groupby("g").r.mean()
                    we.writerow(dict(ensemble=name, expert=lab_, delay=dict((l, d) for l, d, _ in ex)[lab_], level=lv, set=sname,
                                     median_r=round(float(per.median()), 4) if len(per) else ""))
            fa.flush()
            fe.flush()
            print("%s %s done" % (name, lv), flush=True)
    fa.close()
    fe.close()


if __name__ == "__main__":
    main()
