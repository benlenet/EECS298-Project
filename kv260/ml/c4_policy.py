"""Phase C4: end-to-end policy simulation (PROMPT_META.md section 6). Protocol fixed before any result
(EXPERIMENTS.md, "Third round C4: protocol fixed before results").

Limitation (stated as the brief asks): CASCADE has no mixed-population ground truth, so a "session" is a set of held-out
neurons (cell groups) drawn from different recordings and datasets; per-neuron accuracy is looked up from the existing
held-out evaluations (results/n1_eval.csv.gz, n2_eval.csv.gz, c3b_eval.csv.gz: r and bias per cell group and noise
level, mean over 5 noise seeds and over the 3 training seeds), and classifier scores from the C2 leave-one-dataset-out
predictions (one random 60 s window per neuron and session). No new inference.

Sessions (N = 20 neurons):
  EXC   20 EXC validation neurons whose dataset is labelled slow-indicator and excitatory (pooled over datasets)
  MIX   16 EXC (as above) + 4 interneurons from one interneuron dataset (DS22-27, DS33), drawn at random
  G8    20 neurons from one GCaMP8 dataset (DS30, DS31, DS32), drawn at random
Scenarios: (0) EXC, correct metadata; (i-a) MIX, cell type known; (i-b) MIX, cell type unknown (no marker line);
  (ii) G8, metadata fast; (iii-a) G8 labelled slow (GCaMP8 recorded as GCaMP6); (iii-b) EXC labelled fast;
  (iv) drift: gain steps from C3 (results/c3_selfcal.csv) and a noise step native -> nu 8 (static lookup, upper bound).
Noise: every neuron of a session at one level (native, nu 2/4/6/8), or "mix": each neuron's level drawn uniformly.
  The noise class is taken as known (the 60 s trace estimate has a median error of 0.1-0.3 in nu, C1 features).
Banks: gen8 = deployed generalist (S0), gen4 / gen16 = N2 separate models at d = 4 / 16; g8_8 / g8_4 / g8_2 = GCaMP8
  bank (variant a) at d = 8 / 4 / 2; inh = interneuron bank (variant b). A fold bank is scored with the fold that held
  out the neuron's own dataset; on other datasets, the mean over all fold models.
Policies (bank per neuron):
  P0 generalist for all. P1 metadata: indicator fast -> g8_8; else known interneuron -> inh; else gen8.
  P2 = P1 banks + classifier warnings (log only). P3 = P1 + self-calibration: C3 failed its gate and is dropped
  (identical to P1 here; its measured effect on gain drift is reported under (iv)).
  P4 metadata + classifier, setting "follow classifier": session indicator check (mean p(metadata label) over the
  session's neurons < tau_session) flips the indicator for the whole session. No cell-type auto-assignment: C2 failed
  its cell-type gate, and the brief's early-stop rule then excludes it from P4 and P5 (an unknown cell type gets the
  generalist, a known one its metadata bank).
  P4ct (descriptive only, outside the gates): P4 plus the excluded cell-type auto-assignment, to show what it would do:
  where the cell type is unknown, a neuron gets the interneuron bank if p(inh) >= t_inh, else the generalist.
  P5 = P4 + noise-aware delay: a neuron on the generalist gets gen4 / gen8 / gen16, a neuron on the GCaMP8 bank
  g8_2 / g8_4 / g8_8, whichever has the highest median r for its noise class on choice data (generalist: the other
  half of the EXC validation groups for EXC validation neurons, 2-fold split by group, seed 0, else all of them;
  GCaMP8: the other two GCaMP8 datasets' held-out rows). The interneuron bank exists only at d = 8.
  P1+C3b <variant>: P1 with the C3b fine-tuned generalist / GCaMP8 bank where those rows exist (EXC validation, GCaMP8).
Thresholds (validation folds only, results/c4_thresholds.json; from C:/Users/areeb/sagru-work/c1/c4_calpred.csv.gz):
  tau_session[level] = 1% quantile of the mean p(true label) over pseudo-sessions of 20 calibration neurons (drawn
  with replacement within one calibration dataset of one fold, 50 per fold and dataset) -> session false alarms <= 1%
  on calibration. tau_neuron[level] = 1% quantile of p(true label) over calibration windows (P2 per-neuron warnings).
  t_inh[level] = lowest threshold on the 0.50-0.995 grid whose calibration-window precision at pi = 0.2 is >= q_min +
  0.05 = 0.861 (interneuron bank b, native); none -> always abstain.
Metrics per session: median over neurons of r, bias and |bias|; distinct banks (bank, delay) used; mean delay; session
  flag; fraction of neurons with a per-neuron warning; abstentions and interneuron assignments (i-b).
Statistics: point estimates from 2,000 sessions on the observed neurons; 95% intervals from 10,000 bootstrap replicates
  that resample cell groups with replacement within each pool (EXC; each interneuron and GCaMP8 dataset) and draw 100
  sessions each. Paired differences vs P1 = median over sessions of the per-session difference.
Gates (adopt P4 or P5 as the default only if all hold):
  1. matches P1 within 0.01 r when the metadata is right: paired r difference >= -0.01 at every level in (0), (i-a), (ii)
  2. recovers >= 50% of the r and of the |bias| lost to mislabelled metadata in (iii-a) and (iii-b), at native and mix
     (lost = P1 correct - P1 mislabelled on the same sessions; recovered = policy mislabelled - P1 mislabelled)
  3. improves r by >= 0.02 or cuts median |bias| by >= 50% vs P1 in at least one scenario and level.
Otherwise recommend P2 or P3.
-> results/c4_policy.csv, c4_recovery.csv, c4_gates.csv, c4_drift.csv, c4_thresholds.json
usage: python ml/c4_policy.py [--boot 10000]
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
WORK = r"C:\Users\areeb\sagru-work\c1"
LEVELS = ["native", "nu2", "nu4", "nu6", "nu8"]
KEYS = LEVELS + ["mix"]
N, N_INH = 20, 4
G8 = ["DS30", "DS31", "DS32"]
INH = ["DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS33"]
BANKS = ["gen4", "gen8", "gen16", "g8_2", "g8_4", "g8_8", "inh"]
BI = {b: i for i, b in enumerate(BANKS)}
DELAY = np.array([4, 8, 16, 2, 4, 8, 8])
QMIN_INH, MARGIN, PI = 0.811, 0.05, 0.2
POLICIES = ["P0", "P1", "P2", "P3", "P4", "P5"]


# ----------------------------------------------------------------------------------------------------------------- data
def metric_tables():
    e1 = pd.read_csv(os.path.join(RES, "n1_eval.csv.gz"), low_memory=False)
    e2 = pd.read_csv(os.path.join(RES, "n2_eval.csv.gz"), low_memory=False)
    e3 = pd.read_csv(os.path.join(RES, "c3b_eval.csv.gz"), low_memory=False)

    def agg(df, models):
        return df[df.model.isin(models)].groupby(["group", "level"])[["r", "bias"]].mean()

    def fold_bank(df, fmt, folds, own_only=False):
        base = None if own_only else agg(df, [fmt % (h, s) for h in folds for s in range(3)])
        owns = []
        for h in folds:
            own = agg(df, [fmt % (h, s) for s in range(3)])
            owns.append(own[own.index.get_level_values(0).str.startswith(h + ":")])
        own = pd.concat(owns)
        if base is None:
            return own
        base.loc[own.index] = own
        return base

    t = dict(gen8=agg(e1, ["S0_s%d" % s for s in range(3)]), gen4=agg(e2, ["sep4_s%d" % s for s in range(3)]),
             gen16=agg(e2, ["sep16_s%d" % s for s in range(3)]),
             g8_8=fold_bank(e1, "gcamp8_%s_a_s%d", G8), g8_4=fold_bank(e1, "gcamp8_d4_%s_a_s%d", G8),
             g8_2=fold_bank(e1, "gcamp8_d2_%s_a_s%d", G8), inh=fold_bank(e1, "interneurons_%s_b_s%d", INH))
    c3b = {}
    tags = sorted({m.split("_")[2] for m in e3.model.unique() if m.startswith("c3b_gen_")})
    for tag in tags:
        c3b[tag] = dict(gen8=agg(e3, ["c3b_gen_%s_s%d" % (tag, s) for s in range(3)]),
                        g8_8=fold_bank(e3, "c3b_gcamp8_%%s_%s_s%%d" % tag, G8, own_only=True))
    val = sorted(e1[(e1.eval_set == "val") & (e1.model == "S0_s0")].group.unique())
    return t, c3b, val


def windows(pred, task, groups):
    d = pred[(pred.task == task) & (pred.clf == "hgb") & (pred.win_s == 60) & pred.group.isin(groups)]
    gi = {g: i for i, g in enumerate(groups)}
    by = {(g, l): x.p.values for (g, l), x in d.groupby(["group", "level"])}
    wmax = max(len(v) for v in by.values())
    W = np.full((len(groups), len(LEVELS), wmax), np.nan)
    C = np.zeros((len(groups), len(LEVELS)), int)
    for (g, l), v in by.items():
        W[gi[g], LEVELS.index(l), :len(v)] = v
        C[gi[g], LEVELS.index(l)] = len(v)
    return W, C


def thresholds(rng):
    cal = pd.read_csv(os.path.join(WORK, "c4_calpred.csv.gz"), low_memory=False)
    fam, ct = cal[cal.task == "family"], cal[cal.task == "celltype"]
    out = dict(tau_session={}, tau_neuron={}, t_inh={}, calib_precision_inh={})
    pt = np.where(fam.y.values == 1, fam.p.values, 1 - fam.p.values)
    for l in LEVELS:
        out["tau_neuron"][l] = float(np.quantile(pt[(fam.level == l).values], 0.01))
    by = {}
    for (f, ds, g, l), x in fam.groupby(["fold", "ds", "group", "level"]):
        by.setdefault((f, ds), {}).setdefault(g, {})[l] = np.where(x.y.values == 1, x.p.values, 1 - x.p.values)
    for key in KEYS:
        scores = []
        for (f, ds), groups in by.items():
            names = sorted(groups)
            for _ in range(50):
                vals = []
                for gname in rng.choice(names, N, replace=True):
                    l = key if key != "mix" else LEVELS[rng.integers(5)]
                    w = groups[gname].get(l)
                    if w is not None and len(w):
                        vals.append(w[rng.integers(len(w))])
                if vals:
                    scores.append(float(np.mean(vals)))
        out["tau_session"][key] = float(np.quantile(scores, 0.01))
    grid = np.round(np.arange(0.5, 0.996, 0.005), 3)
    for l in LEVELS:
        d = ct[ct.level == l]
        y, p = d.y.values, d.p.values
        out["t_inh"][l], out["calib_precision_inh"][l] = None, None
        for t in grid:
            tpr, fpr = float((p[y == 1] >= t).mean()), float((p[y == 0] >= t).mean())
            if tpr > 0:
                q = tpr * PI / (tpr * PI + fpr * (1 - PI))
                if q >= QMIN_INH + MARGIN:
                    out["t_inh"][l], out["calib_precision_inh"][l] = float(t), round(q, 4)
                    break
    return out


# ----------------------------------------------------------------------------------------------------------- simulation
class World:
    def __init__(self, rng):
        t, c3b, val = metric_tables()
        feats = pd.read_csv(os.path.join(WORK, "features.csv.gz"), low_memory=False,
                            usecols=["ds", "group", "family", "celltype"]).drop_duplicates("group")
        pred = pd.read_csv(os.path.join(WORK, "c2_pred.csv.gz"), low_memory=False)
        fam_g = set(pred[(pred.task == "family") & (pred.win_s == 60)].group)
        ct_g = set(pred[(pred.task == "celltype") & (pred.win_s == 60)].group)
        lab = feats.set_index("group")
        exc = [g for g in val if g in fam_g and g in ct_g and lab.loc[g, "family"] == "slow" and lab.loc[g, "celltype"] == "exc"]
        inh = {h: sorted(g for g in lab.index if g.startswith(h + ":") and g in ct_g and (g, "native") in t["inh"].index) for h in INH}
        g8 = {h: sorted(g for g in lab.index if g.startswith(h + ":") and g in fam_g and (g, "native") in t["g8_8"].index) for h in G8}
        self.groups = sorted(set(val) | set(exc) | {g for v in inh.values() for g in v} | {g for v in g8.values() for g in v})
        gi = {g: i for i, g in enumerate(self.groups)}
        self.pool_exc = np.array([gi[g] for g in exc])
        self.pool_inh = [np.array([gi[g] for g in inh[h]]) for h in INH]
        self.pool_g8 = [np.array([gi[g] for g in g8[h]]) for h in G8]
        nG = len(self.groups)

        def arr(tab):
            R = np.full((nG, len(LEVELS)), np.nan)
            B = np.full((nG, len(LEVELS)), np.nan)
            for (g, l), row in tab.iterrows():
                if g in gi and l in LEVELS:
                    R[gi[g], LEVELS.index(l)] = row.r
                    B[gi[g], LEVELS.index(l)] = row.bias
            return R, B
        self.R = np.full((nG, len(LEVELS), len(BANKS)), np.nan)
        self.B = np.full_like(self.R, np.nan)
        for b in BANKS:
            self.R[:, :, BI[b]], self.B[:, :, BI[b]] = arr(t[b])
        self.c3b = {}
        for tag, tabs in c3b.items():
            R, B = self.R.copy(), self.B.copy()
            for b in ("gen8", "g8_8"):
                r2, b2 = arr(tabs[b])
                ok = np.isfinite(r2)
                R[:, :, BI[b]] = np.where(ok, r2, np.nan)
                B[:, :, BI[b]] = np.where(ok, b2, np.nan)
            self.c3b[tag] = (R, B)
        self.isinh = np.array([any(g.startswith(h + ":") for h in INH) for g in self.groups])
        self.g8ds = np.array([next((i for i, h in enumerate(G8) if g.startswith(h + ":")), 3) for g in self.groups])
        self.FW, self.FC = windows(pred, "family", self.groups)
        self.CW, self.CC = windows(pred, "celltype", self.groups)
        self.th = thresholds(rng)
        # delay choice tables
        vi = np.array([gi[g] for g in val])
        perm = np.random.default_rng(0).permutation(len(vi))
        half = np.full(nG, 2)
        half[vi[perm[: len(vi) // 2]]] = 0
        half[vi[perm[len(vi) // 2:]]] = 1
        self.half = half
        sets = {0: vi[perm[len(vi) // 2:]], 1: vi[perm[: len(vi) // 2]], 2: vi}      # choice data for half 0 / 1 / other
        gen = [BI["gen4"], BI["gen8"], BI["gen16"]]
        self.choose_gen = np.zeros((len(LEVELS), 3), int)
        for l in range(len(LEVELS)):
            for h in range(3):
                med = [np.nanmedian(self.R[sets[h], l, b]) for b in gen]
                self.choose_gen[l, h] = gen[int(np.nanargmax(med))]
        g8b = [BI["g8_2"], BI["g8_4"], BI["g8_8"]]
        self.choose_g8 = np.zeros((len(LEVELS), 4), int)
        for l in range(len(LEVELS)):
            for h in range(4):
                idx = np.concatenate([self.pool_g8[k] for k in range(3) if k != h])
                med = [np.nanmedian(self.R[idx, l, b]) for b in g8b]
                self.choose_g8[l, h] = g8b[int(np.nanargmax(med))]

    # draw sessions ----------------------------------------------------------------------------------------------------
    def draw(self, kind, S, rng, boot=False):
        def rs(p):
            return p[rng.integers(0, len(p), len(p))] if boot else p

        def pick(pool, k):
            if len(pool) >= k:
                return pool[np.argsort(rng.random((S, len(pool))), 1)[:, :k]]
            return pool[rng.integers(0, len(pool), (S, k))]
        if kind == "EXC":
            U = pick(rs(self.pool_exc), N)
        elif kind == "MIX":
            U = pick(rs(self.pool_exc), N - N_INH)
            pools = [rs(p) for p in self.pool_inh]
            h = rng.integers(0, len(pools), S)
            ui = np.stack([pick(pools[k], N_INH)[0] for k in h])
            U = np.concatenate([U, ui], 1)
        else:
            pools = [rs(p) for p in self.pool_g8]
            h = rng.integers(0, len(pools), S)
            U = np.stack([pick(pools[k], N)[0] for k in h])
        return U

    def window(self, W, C, U, L, rng):
        c = C[U, L]
        idx = np.minimum((rng.random(U.shape) * np.maximum(c, 1)).astype(int), W.shape[2] - 1)
        v = W[U, L, idx]
        return np.where(c > 0, v, np.nan)

    def run(self, U, key, meta_fast, ct_known, rng, tables=None):
        S = U.shape[0]
        L = np.full(U.shape, LEVELS.index(key)) if key != "mix" else rng.integers(0, len(LEVELS), U.shape)
        R, Bm = tables if tables is not None else (self.R, self.B)
        pf = self.window(self.FW, self.FC, U, L, rng)
        pm = pf if meta_fast else 1 - pf
        with np.errstate(all="ignore"):
            score = np.nanmean(pm, 1)
        sflag = score < self.th["tau_session"][key]
        tn = np.array([self.th["tau_neuron"][l] for l in LEVELS])[L]
        nflag = np.where(np.isfinite(pm), pm < tn, False)
        pct = self.window(self.CW, self.CC, U, L, rng)
        tinh = np.array([self.th["t_inh"][l] if self.th["t_inh"][l] is not None else np.inf for l in LEVELS])[L]
        inh_true = self.isinh[U]
        out = {}
        # P0 / P1
        b0 = np.full(U.shape, BI["gen8"])
        slow_bank = np.where(inh_true & ct_known, BI["inh"], BI["gen8"])
        b1 = np.where(meta_fast, BI["g8_8"], slow_bank) * np.ones(U.shape, int)
        # P4: indicator flip on a session flag (no cell-type auto-assignment); P4ct adds it (descriptive)
        fast_eff = np.where(sflag[:, None], not meta_fast, meta_fast) * np.ones(U.shape, bool)
        b4 = np.where(fast_eff, BI["g8_8"], slow_bank)
        assign = (~ct_known) & np.where(np.isfinite(pct), pct >= tinh, False)
        b4ct = np.where(fast_eff, BI["g8_8"], np.where(ct_known, slow_bank, np.where(assign, BI["inh"], BI["gen8"])))
        # P5: delay choice
        hv = self.half[U]
        cg = self.choose_gen[L, hv]
        c8 = self.choose_g8[L, self.g8ds[U]]
        b5 = np.where(b4 == BI["gen8"], cg, np.where(b4 == BI["g8_8"], c8, b4))
        banks = dict(P0=b0, P1=b1, P2=b1, P3=b1, P4=b4, P5=b5, P4ct=b4ct)
        for p, b in banks.items():
            r = R[U, L, b]
            bi = Bm[U, L, b]
            nb = sum((b == k).any(1) for k in range(len(BANKS)))
            out[p] = dict(r=np.nanmedian(r, 1), bias=np.nanmedian(bi, 1), absbias=np.nanmedian(np.abs(bi), 1),
                          nbanks=nb.astype(float), delay=DELAY[b].mean(1))
        out["_flags"] = dict(session_flag=sflag.astype(float), neuron_flag=nflag.mean(1),
                             abstain=np.where(ct_known, np.nan, ((~assign) & np.ones(U.shape, bool)).mean(1)) if not ct_known else np.full(S, np.nan),
                             assigned=np.full(S, np.nan) if ct_known else assign.mean(1),
                             assigned_true_inh=np.full(S, np.nan) if ct_known else
                             np.where(assign.sum(1) > 0, (assign & inh_true).sum(1) / np.maximum(assign.sum(1), 1), np.nan))
        return out


SCEN = [("0", "EXC", False, True), ("i-a", "MIX", False, True), ("i-b", "MIX", False, False),
        ("ii", "G8", True, True), ("iii-a", "G8", False, True), ("iii-b", "EXC", True, True)]
CORRECT = {"iii-a": "ii", "iii-b": "0"}


def one_pass(world, S, rng, boot):
    """All scenarios x noise keys on one set of draws -> {(scen, key): run output}."""
    res = {}
    for kind in ("EXC", "MIX", "G8"):
        U = world.draw(kind, S, rng, boot)
        for key in KEYS:
            seed = int(rng.integers(1 << 31))
            for name, k2, mf, ck in SCEN:
                if k2 != kind:
                    continue
                res[(name, key)] = world.run(U, key, mf, ck, np.random.default_rng(seed))   # same windows / levels across metadata variants
                if not boot and kind in ("EXC", "MIX", "G8") and ck and (name in ("0", "i-a", "ii")):
                    for tag, tabs in world.c3b.items():
                        o = world.run(U, key, mf, ck, np.random.default_rng(seed), tabs)
                        res[(name, key)]["P1+C3b " + tag] = o["P1"]
    return res


def frac(m, c, pp):
    """Mislabel recovery on the same sessions: (r lost, fraction of r recovered, |bias| lost, fraction recovered)."""
    lost_r = np.nanmedian(c["P1"]["r"] - m["P1"]["r"])
    got_r = np.nanmedian(m[pp]["r"] - m["P1"]["r"])
    lost_b = np.nanmedian(m["P1"]["absbias"]) - np.nanmedian(c["P1"]["absbias"])
    got_b = np.nanmedian(m["P1"]["absbias"]) - np.nanmedian(m[pp]["absbias"])
    return (lost_r, got_r / lost_r if lost_r > 0 else np.nan, lost_b, got_b / lost_b if lost_b > 0 else np.nan)


def compact(res):
    """Per bootstrap replicate: only the statistics the intervals need."""
    out = {}
    for (name, key), o in res.items():
        for p in o:
            if not p.startswith("_"):
                out[("pol", name, key, p)] = (float(np.nanmedian(o[p]["r"] - o["P1"]["r"])),
                                              float(1 - np.nanmedian(o[p]["absbias"]) / np.nanmedian(o["P1"]["absbias"])))
    for mis, cor in CORRECT.items():
        for key in KEYS:
            for p in ("P2", "P4", "P5"):
                out[("rec", mis, key, p)] = frac(res[(mis, key)], res[(cor, key)], p)
    return out


def summarize(point, boots):
    rows, rec, gates = [], [], []
    for (name, key), o in point.items():
        pol = [p for p in o if not p.startswith("_")]
        for p in pol:
            d = o[p]
            dr = d["r"] - o["P1"]["r"]
            row = dict(scenario=name, level=key, policy=p, sessions=len(d["r"]), r=round(float(np.nanmedian(d["r"])), 4),
                       dr_vs_P1=round(float(np.nanmedian(dr)), 4), bias=round(float(np.nanmedian(d["bias"])), 4),
                       absbias=round(float(np.nanmedian(d["absbias"])), 4),
                       absbias_cut_vs_P1=round(1 - float(np.nanmedian(d["absbias"]) / np.nanmedian(o["P1"]["absbias"])), 4),
                       nbanks_median=float(np.median(d["nbanks"])), nbanks_max=int(np.max(d["nbanks"])),
                       delay_frames=round(float(np.mean(d["delay"])), 2))
            bs = np.array([b[("pol", name, key, p)] for b in boots if ("pol", name, key, p) in b])
            if len(bs):
                row.update(dr_lo=round(float(np.nanpercentile(bs[:, 0], 2.5)), 4), dr_hi=round(float(np.nanpercentile(bs[:, 0], 97.5)), 4),
                           cut_lo=round(float(np.nanpercentile(bs[:, 1], 2.5)), 4), cut_hi=round(float(np.nanpercentile(bs[:, 1], 97.5)), 4))
            if p in ("P2", "P4", "P5", "P4ct"):
                f = o["_flags"]
                row.update(session_flagged=round(float(np.mean(f["session_flag"])), 4),
                           neuron_warned=round(float(np.nanmean(f["neuron_flag"])), 4))
                if np.isfinite(f["assigned"]).any() and p == "P4ct":
                    row.update(neurons_assigned_inh=round(float(np.nanmean(f["assigned"])), 4),
                               assigned_truly_inh=round(float(np.nanmean(f["assigned_true_inh"])), 4) if np.isfinite(f["assigned_true_inh"]).any() else "")
            rows.append(row)
    for mis, cor in CORRECT.items():
        for key in KEYS:
            for p in ("P2", "P4", "P5"):
                lr, fr, lb, fb = frac(point[(mis, key)], point[(cor, key)], p)
                bb = np.array([b[("rec", mis, key, p)] for b in boots]) if boots else None
                rec.append(dict(scenario=mis, level=key, policy=p, r_lost=round(float(lr), 4), r_recovered=round(float(fr), 3),
                                r_rec_lo=round(float(np.nanpercentile(bb[:, 1], 2.5)), 3) if bb is not None else "",
                                r_rec_hi=round(float(np.nanpercentile(bb[:, 1], 97.5)), 3) if bb is not None else "",
                                absbias_lost=round(float(lb), 4), absbias_recovered=round(float(fb), 3),
                                b_rec_lo=round(float(np.nanpercentile(bb[:, 3], 2.5)), 3) if bb is not None else "",
                                b_rec_hi=round(float(np.nanpercentile(bb[:, 3], 97.5)), 3) if bb is not None else ""))
    for p in ("P4", "P5"):
        g1 = [r for r in rows if r["policy"] == p and r["scenario"] in ("0", "i-a", "ii")]
        ok1 = all(r["dr_vs_P1"] >= -0.01 for r in g1)
        worst = min(g1, key=lambda r: r["dr_vs_P1"])
        g2 = [r for r in rec if r["policy"] == p and r["level"] in ("native", "mix")]
        ok2 = all((r["r_recovered"] >= 0.5) and (r["absbias_recovered"] >= 0.5) for r in g2)
        g3 = [r for r in rows if r["policy"] == p]
        best = max(g3, key=lambda r: r["dr_vs_P1"])
        bestc = max(g3, key=lambda r: r["absbias_cut_vs_P1"])
        ok3 = best["dr_vs_P1"] >= 0.02 or bestc["absbias_cut_vs_P1"] >= 0.5
        gates.append(dict(policy=p, gate1_matches_P1=int(ok1), gate1_worst="%s %s %+.4f" % (worst["scenario"], worst["level"], worst["dr_vs_P1"]),
                          gate2_recovery=int(ok2), gate2_values="; ".join("%s %s r %.2f bias %.2f" % (r["scenario"], r["level"], r["r_recovered"], r["absbias_recovered"]) for r in g2),
                          gate3_improves=int(ok3), gate3_best="dr %s %s %+.4f; |bias| cut %s %s %.2f" % (best["scenario"], best["level"], best["dr_vs_P1"],
                                                                                                        bestc["scenario"], bestc["level"], bestc["absbias_cut_vs_P1"]),
                          adopt=int(ok1 and ok2 and ok3)))
    return rows, rec, gates


def drift(world, rng, nboot):
    """(iv): gain steps from C3 (P1 vs P3, noise seed 0) and a noise step native -> nu 8 (P1 vs P5, static upper bound)."""
    out = []
    c3 = pd.read_csv(os.path.join(RES, "c3_selfcal.csv"))
    for _, r in c3[(c3.test == "scaling") & (pd.to_numeric(c3.step, errors="coerce") == 1)].iterrows():
        out.append(dict(kind="gain step x%s at half time" % r.scale, level=r.level, policy="P3 vs P1 (C3)",
                        r_P1=round(r.r_off, 4), r_policy=round(r.r_on, 4), dr=round(r.r_on - r.r_off, 4),
                        absbias_P1=round(r.absbias_off, 4), absbias_policy=round(r.absbias_on, 4), note="C3, noise seed 0; P4/P5 = P1 (self-calibration dropped)"))
    l8 = LEVELS.index("nu8")
    g = world.pool_exc
    ch = world.choose_gen[l8, world.half[g]]
    a, b = world.R[g, l8, ch], world.R[g, l8, BI["gen8"]]
    d = a - b
    bs = [np.nanmedian(d[rng.integers(0, len(d), len(d))]) for _ in range(nboot)]
    out.append(dict(kind="noise step native -> nu 8 at half time (second half)", level="nu8", policy="P5 vs P1",
                    r_P1=round(float(np.nanmedian(b)), 4), r_policy=round(float(np.nanmedian(a)), 4), dr=round(float(np.nanmedian(d)), 4),
                    dr_lo=round(float(np.percentile(bs, 2.5)), 4), dr_hi=round(float(np.percentile(bs, 97.5)), 4),
                    note="static lookup at nu 8, no switching transient (upper bound); EXC validation; choices %s; needs a shadow slot for the switch"
                    % sorted({BANKS[c] for c in ch})))
    return out


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--drift-only", action="store_true", help="rewrite results/c4_drift.csv only (own seed)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    world = World(rng)
    if a.drift_only:
        write("c4_drift.csv", drift(world, np.random.default_rng(1), 10000))
        return
    th = dict(world.th, choose_generalist={LEVELS[l]: [BANKS[world.choose_gen[l, h]] for h in range(3)] for l in range(len(LEVELS))},
              choose_gcamp8={LEVELS[l]: [BANKS[world.choose_g8[l, h]] for h in range(4)] for l in range(len(LEVELS))},
              pools=dict(exc=len(world.pool_exc), inh=[len(p) for p in world.pool_inh], g8=[len(p) for p in world.pool_g8]))
    with open(os.path.join(RES, "c4_thresholds.json"), "w") as fh:
        json.dump(th, fh, indent=1)
    print(json.dumps(th), flush=True)
    point = one_pass(world, 2000, rng, False)
    boots = []
    for i in range(a.boot):
        boots.append(compact(one_pass(world, 100, rng, True)))
        if (i + 1) % 1000 == 0:
            print("bootstrap %d / %d" % (i + 1, a.boot), flush=True)
    rows, rec, gates = summarize(point, boots)
    write("c4_policy.csv", rows)
    write("c4_recovery.csv", rec)
    write("c4_gates.csv", gates)
    write("c4_drift.csv", drift(world, np.random.default_rng(1), 10000))
    for g in gates:
        print(g)


if __name__ == "__main__":
    main()
