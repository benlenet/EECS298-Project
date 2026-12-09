"""Phase E4 (PROMPT_ENSEMBLE.md section 6): a small second stage over the experts' outputs ("stacking").

Fixed before any E4 result (EXPERIMENTS.md "Fourth round E4: protocol fixed before results"):
  stacker     a GRU with H = 8 and a 8 -> 1 ReLU readout (the deployed model's form, smaller; readout initialized
              as the deployed one, dead-output restarts as the deployed recipe, max 4). At time tau it reads
              every expert's current output y_k(tau) (each expert estimates its own target frame tau - d_k) and, in the
              "+dis" variant, the s.d. and range across experts of their aligned estimates of target tau - D (available
              at tau); it outputs the estimate of target tau - D. D = the largest delay among its experts (the decision
              delay). Parameters and MACs per neuron and frame are reported.
  ensembles   delays_s (SEP 2 / 4 / 6 / 8 / 16, d = 8 = S0 seed s) at matched delays: D = 4 {2, 4}, D = 6 {2, 4, 6},
              D = 8 {2, 4, 6, 8}, D = 16 {2, 4, 6, 8, 16}; groups_s, ncl_l3_s (lambda 0.3 only, chosen a priori for compute) and seeds (as ml/e3_disagree.py;
              all D = 8). Seeds s = 0, 1, 2 (stacker seed = s).
  folds       9 held-out units: 5 folds of the EXC validation cell groups (seed 0) and 4 external categories (GCaMP8
              DS30-32, GCaMP7f / XCaMP-Gf DS28-29, interneurons DS22-27 + DS33, spinal DS40-41; stricter than leaving
              one dataset out; changed from 14 single datasets for compute, before any E4 result); a unit's stacker
              trains on all other units (data no expert trained on; bank experts as in E3: the fold
              model that never saw the neuron's dataset). Out-of-fold predictions cover every EXC validation and
              external neuron.
  training    expert outputs precomputed on a training noise realization (ml/eval.py seed base noise_base(3); native and
              nu 2/4/6/8), chunks of 512 frames sampled with dataset weights ~ sqrt(frames) and a uniform level; loss =
              the deployed loss_fn on the target shifted by D, first 96 + D frames unscored; Adam lr 5e-3, 800
              iterations (1,500 before the compute cut), batch 32, cosine schedule, gradient clip 1.0; the final model.
  evaluation  a separate realization (noise_base(0)), native + nu 2/4/6/8; per cell group r, error, bias, isolated and
              burst counts at the stacker's delay D. Baselines at the same D: the best single expert with delay D (the
              one with the highest median r on that evaluation set), the plain average of the aligned expert estimates,
              and the stacker without disagreement features.
  gate HE4    adopt if the stacker beats the best single expert at matched delay by >= 0.01 at native noise or >= 0.02
              averaged over noise (95% interval excluding 0; paired per cell group, means over seeds, 10,000
              bootstrap), without worsening median |bias| by > 0.1; on EXC validation or the external pooled set.
              Separately: +dis vs plain stack.
-> results/e4_eval.csv.gz; summary by ml/e4_summary.py
usage: python ml/e4_stack.py --ensembles delays_s0 ... [--iters 1500]
"""
import argparse
import csv
import gzip
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import load  # noqa: E402
from e3_disagree import experts as e3_experts, n2_model, run_expert  # noqa: E402
from eval import LEVELS, noise_base  # noqa: E402
from metrics import group_metrics  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from n1_banks import s0  # noqa: E402
from train import loss_fn  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "e4_eval.csv.gz")
FIELDS = ["ensemble", "seed", "variant", "D", "experts", "level", "unit", "set", "group", "ds", "r", "error", "bias", "n_single",
          "single_mean", "burst_true", "burst_inferred"]
T, B, BURN, LR = 512, 32, 96, 5e-3
CATEGORY = {**{d: "ext_gcamp8" for d in ("DS30", "DS31", "DS32")}, **{d: "ext_gcamp7f_xcamp" for d in ("DS28", "DS29")},
            **{d: "ext_interneurons" for d in ("DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS33")},
            **{d: "ext_spinal" for d in ("DS40", "DS41")}}


class Stacker(nn.Module):
    def __init__(self, nin, H=8):
        super().__init__()
        self.gru = nn.GRU(nin, H, batch_first=True)
        self.ro = nn.Linear(H, 1)
        nn.init.normal_(self.ro.weight, std=0.01)            # as the deployed readout (MHGRU / SpecGRU)
        nn.init.constant_(self.ro.bias, 0.018)

    CHUNK = 16384                                            # cuDNN fails on very long sequences (as ml/spec.SpecGRU)

    def forward(self, f):                                    # (B, T, nin) -> (B, T)
        outs, h0 = [], None
        for a in range(0, f.shape[1], self.CHUNK):
            h, h0 = self.gru(f[:, a:a + self.CHUNK].contiguous(), h0)
            outs.append(h)
        return torch.relu(self.ro(torch.cat(outs, 1))[..., 0])


class ConvexStacker(nn.Module):
    """Attempt 2: output = convex combination of the experts' aligned estimates (the last K input columns).
    Gate: a GRU (H = 8) over the other inputs emits K logits per frame; static: K constant logits. Logits start at 0,
    so the untrained model is exactly the plain average; it cannot rescale the experts."""
    CHUNK = 16384

    def __init__(self, nin, K, H=8, static=False):
        super().__init__()
        self.nin, self.K, self.static = nin, K, static
        if static:
            self.logit = nn.Parameter(torch.zeros(K))
        else:
            self.gru = nn.GRU(nin, H, batch_first=True)
            self.ro = nn.Linear(H, K)
            nn.init.zeros_(self.ro.weight)
            nn.init.zeros_(self.ro.bias)

    def forward(self, f):
        x, al = f[..., :self.nin], f[..., self.nin:]
        if self.static:
            w = torch.softmax(self.logit, 0)
            return (al * w).sum(-1)
        outs, h0 = [], None
        for a in range(0, x.shape[1], self.CHUNK):
            h, h0 = self.gru(x[:, a:a + self.CHUNK].contiguous(), h0)
            outs.append(h)
        w = torch.softmax(self.ro(torch.cat(outs, 1)), -1)
        return (al * w).sum(-1)


def aligned(Y, delays, D):
    """(K, n) expert outputs -> (n, K) aligned estimates of target tau - D (0 where not yet available)."""
    K, n = Y.shape
    al = np.zeros((K, n), np.float32)
    for k, d in enumerate(delays):
        sh = D - d
        al[k, sh:] = Y[k, :n - sh] if sh > 0 else Y[k]
    return al.T


def size(nin, H=8):
    params = 3 * H * (nin + H + 2) + H + 1
    macs = 3 * H * (nin + H) + H
    return params, macs


def ensemble_experts(name):
    """[(label, delay, mp)] including SEP d = 6 for the delays ensembles (stacking needs it for '4 vs 6')."""
    if name.startswith("delays_s"):
        s = int(name.rsplit("_s", 1)[1])
        return [("sep%d_s%d" % (d, s), d, {None: s0(s) if d == 8 else n2_model("sep%d" % d, s)}) for d in (2, 4, 6, 8, 16)]
    return e3_experts(name)


def variants(name, ex):
    """[(variant label, D, expert indices)]"""
    if name.startswith("delays_s"):
        ds = [d for _, d, _ in ex]
        return [("D%d" % D, D, [i for i, d in enumerate(ds) if d <= D]) for D in (4, 6, 8, 16)]
    return [("D8", 8, list(range(len(ex))))]


def features(Y, delays, D, dis, arch="gru"):
    """Y: (K, n) expert outputs on one recording -> (n, nin) stacker inputs at each time tau (convex archs: + the K
    aligned estimates as the last columns)."""
    if arch != "gru":
        return np.concatenate([features(Y, delays, D, dis), aligned(Y, delays, D)], 1)
    K, n = Y.shape
    f = [Y]
    if dis:
        al = np.full((K, n), np.nan, np.float32)
        for k, d in enumerate(delays):                       # aligned estimate of target tau - D, available at tau
            sh = D - d
            al[k, sh:] = Y[k, :n - sh] if sh > 0 else Y[k]
        sd = np.nan_to_num(np.nanstd(al, 0))
        rg = np.nan_to_num(np.nanmax(al, 0) - np.nanmin(al, 0))
        f += [sd[None], rg[None]]
    return np.concatenate(f, 0).T.astype(np.float32)


def units(stores):
    rng = np.random.default_rng(0)
    vg = sorted({r.group for r in stores["val"].recs})
    fold = {g: i % 5 for i, g in enumerate(rng.permutation(vg))}
    out = {}
    for k, r in enumerate(stores["val"].recs):
        out[("val", k)] = "val%d" % fold[r.group]
    for k, r in enumerate(stores["external"].recs):
        out[("external", k)] = CATEGORY[r.ds]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensembles", nargs="+", required=True)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--smoke", action="store_true", help="code-path test: 30 iterations, 2 units, native only, *_smoke output")
    ap.add_argument("--arch", choices=["gru", "cvx"], default="gru", help="gru: attempt 1; cvx: attempt 2 (cvx, cvx+dis, cvxs)")
    a = ap.parse_args()
    global LEVELS
    out = OUT if a.arch == "gru" else OUT.replace("e4_eval", "e4b_eval")
    stores = dict(val=load(("val",)), external=load(("external",)))
    U = units(stores)
    unit_names = sorted(set(U.values()))
    if a.smoke:
        LEVELS, a.iters, unit_names, out = [None], 300, ["ext_gcamp8", "val0"], out.replace(".csv.gz", "_smoke.csv.gz")
    new = not os.path.exists(out)
    fh = gzip.open(out, "at", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for name in a.ensembles:
        t0 = time.time()
        s = int(name.rsplit("_s", 1)[1]) if "_s" in name else 0
        ex = ensemble_experts(name)
        delays = [d for _, d, _ in ex]
        # precompute expert outputs: realization "tr" (training) and "ev" (evaluation), every level
        outs = {}
        for real, base in (("tr", noise_base(3)), ("ev", noise_base(0))):
            for nu in LEVELS:
                per = [run_expert(mp, stores, nu) if real == "ev" else run_expert_base(mp, stores, nu, base) for _, _, mp in ex]
                for key in per[0]:
                    outs[(real, nu, key)] = np.stack([p[key] for p in per]).astype(np.float32)
        print("%s: expert outputs ready (%.0f s)" % (name, time.time() - t0), flush=True)
        for vname, D, idx in variants(name, ex):
            dsub = [delays[i] for i in idx]
            if a.arch == "gru":
                runs = [("gru", False, "stack"), ("gru", True, "stack+dis")]
            else:
                runs = [("cvx", False, "cvx"), ("cvx", True, "cvx+dis"), ("cvxs", False, "cvxs")]
            for arch, dis, label in runs:
                for unit in unit_names:
                    torch.manual_seed(1000 + s)
                    np.random.seed(s)
                    model = train_stacker(outs, stores, U, unit, idx, dsub, D, dis, a.iters, s, arch)
                    for nu in LEVELS:
                        lv = "native" if nu is None else "nu%g" % nu
                        for sname, st in stores.items():
                            preds = []
                            for k in range(len(st.recs)):
                                key = (sname, k)
                                if U[key] != unit or ("ev", nu, key) not in outs:
                                    continue
                                Y = outs[("ev", nu, key)][idx]
                                with torch.no_grad():
                                    p = model(torch.from_numpy(features(Y, dsub, D, dis, arch))[None].cuda())[0].cpu().numpy()
                                preds.append((p, tgt(st, k), k))
                            write_rows(w, preds, st, D, dict(ensemble=name, seed=s, variant="%s_%s" % (label, vname), D=D,
                                                              experts="|".join(ex[i][0] for i in idx), level=lv, unit=unit, set=sname))
                fh.flush()
            # baselines at the same D: every expert with delay D alone, and the aligned average (no training)
            for nu in (LEVELS if a.arch == "gru" else []):
                lv = "native" if nu is None else "nu%g" % nu
                for sname, st in stores.items():
                    for i in idx:
                        if delays[i] != D:
                            continue
                        preds = [(outs[("ev", nu, (sname, k))][i], tgt(st, k), k) for k in range(len(st.recs)) if ("ev", nu, (sname, k)) in outs]
                        write_rows(w, preds, st, D, dict(ensemble=name, seed=s, variant="single_%s_%s" % (ex[i][0], vname), D=D, experts=ex[i][0],
                                                          level=lv, unit="", set=sname))
                    preds = []
                    for k in range(len(st.recs)):
                        if ("ev", nu, (sname, k)) not in outs:
                            continue
                        Y = outs[("ev", nu, (sname, k))][idx]
                        n = Y.shape[1]
                        al = np.full((len(idx), n), np.nan, np.float32)
                        for j, d in enumerate(dsub):
                            sh = D - d
                            al[j, sh:] = Y[j, :n - sh] if sh > 0 else Y[j]
                        preds.append((np.nan_to_num(np.nanmean(al, 0)), tgt(st, k), k))
                    write_rows(w, preds, st, D, dict(ensemble=name, seed=s, variant="average_%s" % vname, D=D,
                                                      experts="|".join(ex[i][0] for i in idx), level=lv, unit="", set=sname))
            fh.flush()
        print("%s done (%.0f s)" % (name, time.time() - t0), flush=True)
    fh.close()


_TGT = {}


def tgt(st, k):
    key = (id(st), k)
    if key not in _TGT:
        a0 = int(st.starts[k])
        _TGT[key] = st.targets["gauss"][a0:a0 + st.recs[k].n].cpu().numpy()
    return _TGT[key]


def run_expert_base(mp, stores, nu, base):
    """run_expert with another noise realization (training)."""
    from metrics import predict
    out = {}
    for sname, st in stores.items():
        for key, m in mp.items():
            m = m.cuda().eval()
            with torch.no_grad():
                preds = predict(m, st, nu, "gauss", 0, noise_seed_base=base)
            for y, _, k in preds:
                ds = st.recs[k].ds
                if (ds if ds in mp else None) == key:
                    out[(sname, k)] = y
            m.cpu()
    return out


def train_stacker(outs, stores, U, unit, idx, dsub, D, dis, iters, seed, arch="gru"):
    """Dead-output restarts as the deployed recipe: if the trained stacker's output is constant on a training batch,
    retrain with torch seed + 100 (at most 4 attempts)."""
    for attempt in range(4):
        torch.manual_seed(1000 + seed + 100 * attempt)
        m, xb = _train(outs, stores, U, unit, idx, dsub, D, dis, iters, seed + 100 * attempt, arch)
        with torch.no_grad():
            if float(m(xb).std()) > 1e-6:
                return m
        print("  stacker unit %s D%d dis %d: dead output, restart %d" % (unit, D, dis, attempt + 1), flush=True)
    return m


def _train(outs, stores, U, unit, idx, dsub, D, dis, iters, seed, arch="gru"):
    rng = np.random.default_rng(seed)
    pool = [(real, nu, key) for (real, nu, key) in outs if real == "tr" and U[key] != unit]
    ds_of = {key: stores[key[0]].recs[key[1]].ds for _, _, key in pool}
    frames = {}
    for _, _, key in pool:
        frames[ds_of[key]] = frames.get(ds_of[key], 0) + stores[key[0]].recs[key[1]].n
    wds = {d: np.sqrt(v) for d, v in frames.items()}
    p = np.array([wds[ds_of[key]] * stores[key[0]].recs[key[1]].n / frames[ds_of[key]] for _, _, key in pool])
    p /= p.sum()
    feats = {}
    nin = len(idx) + (2 if dis else 0)
    lr = 0.05 if arch == "cvxs" else LR
    model = (Stacker(nin) if arch == "gru" else ConvexStacker(nin, len(idx), static=(arch == "cvxs"))).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.03)
    var = float(torch.cat([stores[k].targets["gauss"] for k in stores]).var())
    for it in range(iters):
        X = np.zeros((B, T, nin if arch == "gru" else nin + len(idx)), np.float32)
        Y = np.zeros((B, T), np.float32)
        M = np.zeros((B, T), bool)
        for b, j in enumerate(rng.choice(len(pool), B, p=p)):
            key3 = pool[j]
            if key3 not in feats:
                feats[key3] = features(outs[key3][idx], dsub, D, dis, arch)
            f = feats[key3]
            st = stores[key3[2][0]]
            k = key3[2][1]
            n = f.shape[0]
            off = int(rng.integers(0, max(1, n - T + 1)))
            L = min(T, n - off)
            X[b, :L] = f[off:off + L]
            t_abs = np.arange(off, off + L) - D                 # target frame of each output
            ok = t_abs >= 0
            tg = tgt(st, k)
            Y[b, :L][ok] = tg[t_abs[ok]]
            M[b, :L] = ok
            M[b, :BURN + D] = False
        x, y, m = torch.from_numpy(X).cuda(), torch.from_numpy(Y).cuda(), torch.from_numpy(M).cuda()
        loss = loss_fn(model(x), y, m, var, 0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
            sched.step()
    return model.eval(), x


def write_rows(w, preds, st, D, meta):
    if not preds:
        return
    ev = event_stats(preds, st, D)
    for g in group_metrics(preds, st, D):
        e = ev.get(g["group"]) or {}
        w.writerow(dict(meta, group=g["group"], ds=g["ds"], r=round(float(g["r"]), 5) if g["r"] == g["r"] else "",
                        error=round(float(g["error"]), 4), bias=round(float(g["bias"]), 4), n_single=e.get("n_single", ""),
                        single_mean=round(e["single_mean"], 4) if e.get("n_single") else "",
                        burst_true=round(e.get("burst_true", 0.0), 2), burst_inferred=round(e.get("burst_inferred", 0.0), 3)))


if __name__ == "__main__":
    main()
