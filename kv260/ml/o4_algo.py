"""Overnight O4 (PROMPT_OVERNIGHT.md section 8): algorithm experiments, one pre-registered attempt each
(EXPERIMENTS.md "O4: protocols", written before any result). Float [float-sim]; EXC train / validation and the
held-out (external) datasets only; the EXC test split is not touched.

  burst    8.1 burst-undercount diagnostic
           (a) oracle context: the deployed generalist recipe (S0: GRU H = 16, d = 8, relu; from scratch, Adam lr 5e-3,
               12,000 iterations, cosine schedule, batch 32 x 1024 frames, noise nu 0-9 never below native, loss
               ml/train.loss_fn alpha 0.5, selection every 400 iterations on the mean of the median r over native and
               nu 2/4/6/8 on EXC validation, patience 8; ml/spec_run.py) plus ONE extra constant input per neuron
               through the existing conditioning path of ml/spec.py (a second input column): z = (ln A - mu) / sd,
               clipped to +-3, A = the neuron's true single-spike size at 30 Hz (results/e1_truescale.csv: the
               isolated-spike-triggered amplitude where it exists and is positive, else the kernel-regression
               amplitude times the median ratio of the two, else z = 0); mu, sd over the EXC train neurons.
               Seeds 0-2 -> ckpt/o4/oracle_s<seed>.pt. Reference: S0 seeds 0-2 (same seeds, same recipe).
           (b) CNN check: the CASCADE-style CNN of Phase 2 (results/final_test.json "cnn": 32 frames back, 31 ahead,
               delay 0), no training.
  win      8.2 windowed causal CNN at a matched look-ahead: output for target frame t from x[t-48 .. t+d] (49 + d
           frames; emitted at t + d): conv 1->16 (17 + d taps), conv 16->16 (17), conv 16->16 (17), ReLU after each,
           1x1 readout + ReLU (initialised like the deployed readout); the S0 recipe unchanged; d = 8 and 16; seeds 0-2
           -> ckpt/o4/win<d>_s<seed>.pt. Reference at the same delay: S0 (d = 8) and N2's sep16 (d = 16), seeds 0-2.
  summary  tables and gate outcomes -> results/overnight/o4_burst.csv, o4_win.csv, o4_summary.json
Rows per model x set x level x cell group (N1 format, five noise seeds per noisy level) -> results/overnight/o4_eval.csv.gz
usage: python ml/o4_algo.py burst | win | summary
"""
import csv
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import ChunkSampler, load  # noqa: E402
from eval import LEVELS, N_SEEDS, make, noise_base  # noqa: E402
from metrics import group_metrics, predict, summarize  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from spec import SpecGRU  # noqa: E402
from train import loss_fn  # noqa: E402

WORK = r"C:\Users\areeb\sagru-work"
CK = os.path.join(WORK, "ckpt", "o4")
RES = os.path.join(ROOT, "results", "overnight")
OUT = os.path.join(RES, "o4_eval.csv.gz")
FIELDS = ["model", "family", "delay", "seed", "eval_set", "level", "group", "ds", "r", "error", "bias", "rate", "n", "n_single",
          "single_mean", "n_burst", "burst_true", "burst_inferred"]
RECIPE = dict(iters=12000, lr=5e-3, eval_every=400, patience=8)
SELECT = (None, 2.0, 4.0, 6.0, 8.0)
NB = 10000
if os.environ.get("O4_SMOKE"):                                     # code check only: tiny runs, separate outputs
    RECIPE.update(iters=40, eval_every=20)
    CK, OUT = CK + "_smoke", OUT.replace("o4_eval", "o4_smoke")


# ---------------------------------------------------------------------------------------------------------------- models
class OracleGRU(nn.Module):
    """SpecGRU with one extra constant input per neuron (ml/spec.py's conditioning column carries z instead of nu / 8)."""
    needs_nu, needs_rec = False, True

    def __init__(self, zmap):
        super().__init__()
        self.m = SpecGRU(16, 1, "relu", cond=True)
        self.zmap = zmap

    def forward(self, x, recs):
        z = torch.tensor([self.zmap.get(r.group, 0.0) for r in recs], device=x.device, dtype=x.dtype)
        return self.m(x, 8.0 * z)                                   # the conditioning path divides by 8


class WinCNN(nn.Module):
    """Windowed causal CNN: the output at frame j sees x[j - 48 - d .. j] and estimates target frame j - d."""
    needs_nu, needs_rec = False, False

    def __init__(self, d, C=16):
        super().__init__()
        self.d, self.C, self.k1 = d, C, 17 + d
        self.rf = self.k1 + 32
        self.c1, self.c2, self.c3 = nn.Conv1d(1, C, self.k1), nn.Conv1d(C, C, 17), nn.Conv1d(C, C, 17)
        self.o = nn.Conv1d(C, 1, 1)
        nn.init.normal_(self.o.weight, std=0.01)                    # as the deployed relu readout (ml/spec.py)
        nn.init.constant_(self.o.bias, 0.018)

    def forward(self, x):                                           # (B, T) -> (B, T)
        y = nn.functional.pad(x.unsqueeze(1), (self.rf - 1, 0))
        y = torch.relu(self.c3(torch.relu(self.c2(torch.relu(self.c1(y))))))
        return torch.relu(self.o(y)).squeeze(1)

    def cost(self):
        C, k1 = self.C, self.k1
        return dict(params=sum(p.numel() for p in self.parameters()), macs_per_output=C * k1 + 2 * C * C * 17 + C,
                    window_frames=self.rf, input_buffer_words=k1, feature_buffer_words=2 * 17 * C)


def zmap():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "e1_truescale.csv"))) if r["rate"] == "30"]

    def pos(v):
        return float(v) if v not in ("", None) and float(v) > 0 else None
    both = [(pos(r["sta_amp"]), pos(r["kr_amp"])) for r in rows if int(r["n_isolated"]) >= 5]
    ratio = float(np.median([a / b for a, b in both if a and b]))
    A, src = {}, {}
    for r in rows:
        a, k = (pos(r["sta_amp"]) if int(r["n_isolated"]) >= 5 else None), pos(r["kr_amp"])
        if a:
            A[r["group"]], src[r["group"]] = a, "sta"
        elif k:
            A[r["group"]], src[r["group"]] = k * ratio, "kr"
    tr = np.log([A[r["group"]] for r in rows if r["split"] == "train" and r["group"] in A])
    mu, sd = float(tr.mean()), float(tr.std())
    z = {g: float(np.clip((np.log(a) - mu) / sd, -3, 3)) for g, a in A.items()}
    info = dict(n=len(rows), sta=sum(v == "sta" for v in src.values()), kr=sum(v == "kr" for v in src.values()),
                none=len(rows) - len(A), ratio=round(ratio, 4), mu=round(mu, 4), sd=round(sd, 4))
    return z, info


# -------------------------------------------------------------------------------------------------------------- training
def select_score(model, store, delay):
    med = []
    for nu in SELECT:
        with torch.no_grad():
            s = summarize(group_metrics(predict(model, store, nu, "gauss", delay), store, delay))
        if s["n_nan"] or not np.isfinite(s["median_r"]):
            return float("-inf")
        med.append(s["median_r"])
    return float(np.mean(med))


def fit(model, train, val, delay, seed, iters, lr, eval_every, patience):
    """ml/spec_run.fit (band "all": nu 0-9, all parameters) with an explicit delay and the per-recording context hook."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    var = float(train.targets["gauss"].var())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.03)
    samp = ChunkSampler(train, 1024, seed=seed + 1)
    best, state, bad, skipped = -1.0, None, 0, 0
    score0 = select_score(model, val, delay)
    for it in range(1, iters + 1):
        model.train()
        x, y, mask = samp.batch(32, 0.0, 9.0, "gauss", delay)
        mask = mask.clone()
        mask[:, :96] = False
        pred = model(x, [train.recs[i] for i in samp.last_idx.tolist()]) if model.needs_rec else model(x)
        loss = loss_fn(pred, y, mask, var, 0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):
            opt.step()
            sched.step()
        else:
            skipped += 1
            if skipped > max(5, 0.01 * iters):
                raise RuntimeError("%d non-finite gradient steps" % skipped)
        if it % eval_every == 0:
            s = select_score(model, val, delay)
            if s > best + 1e-4:
                best, bad, state = s, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= patience:
                break
    if state is None:
        raise RuntimeError("no finite score")
    model.load_state_dict(state)
    return dict(start_score=score0, best_score=best, iters=it, skipped=skipped)


def train_new(make_model, train, val, delay, seed):
    """Fresh model; a relu output that is dead from the start is retried with another init (as ml/spec_run.py)."""
    for attempt in range(4):
        torch.manual_seed(1000 + seed + 100 * attempt)
        m = make_model().cuda()
        try:
            info = fit(m, train, val, delay, seed, **RECIPE)
        except RuntimeError as e:
            if "no finite score" not in str(e):
                raise
            print("dead output, attempt %d" % attempt, flush=True)
            continue
        return m, dict(info, restarts=attempt)
    raise RuntimeError("dead after 4 restarts")


# ------------------------------------------------------------------------------------------------------------ evaluation
def done_models():
    if not os.path.exists(OUT):
        return set()
    with gzip.open(OUT, "rt", newline="") as f:
        return {r["model"] for r in csv.DictReader(f)}


def evaluate(model, meta, stores, delay):
    """ml/n1_banks.evaluate_all with an explicit delay: every level, five noise seeds, per cell group means over seeds."""
    rows = []
    for sname, store in stores.items():
        for nu in LEVELS:
            acc = {}
            for s in range(1 if nu is None else N_SEEDS):
                with torch.no_grad():
                    preds = predict(model, store, nu, "gauss", delay, noise_seed_base=noise_base(s))
                ev = event_stats(preds, store, delay)
                for g in group_metrics(preds, store, delay):
                    a = acc.setdefault(g["group"], dict(ds=g["ds"], r=[], error=[], bias=[], rate=g["rate"], n=g["n"],
                                                        n_single=0, single_sum=0.0, n_burst=0, burst_true=0.0, burst_inferred=0.0))
                    for k in ("r", "error", "bias"):
                        a[k].append(g[k])
                    e = ev.get(g["group"])
                    if e:
                        a["n_single"] += e["n_single"]
                        a["single_sum"] += e["single_mean"] * e["n_single"] if e["n_single"] else 0.0
                        a["n_burst"] += e["n_burst"]
                        a["burst_true"] += e["burst_true"]
                        a["burst_inferred"] += e["burst_inferred"]
            for g, a in acc.items():
                rows.append(dict(meta, delay=delay, eval_set=sname, level="native" if nu is None else "nu%g" % nu, group=g, ds=a["ds"],
                                 r=round(float(np.nanmean(a["r"])), 5), error=round(float(np.nanmean(a["error"])), 4),
                                 bias=round(float(np.nanmean(a["bias"])), 4), rate=round(a["rate"], 4), n=a["n"],
                                 n_single=a["n_single"], single_mean=round(a["single_sum"] / a["n_single"], 4) if a["n_single"] else "",
                                 n_burst=a["n_burst"], burst_true=round(a["burst_true"], 2), burst_inferred=round(a["burst_inferred"], 3)))
    new = not os.path.exists(OUT)
    with gzip.open(OUT, "at", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def spec_from(path, sep=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = dict(ck["state"])
    if sep:                                                        # N2's single-delay models keep a (H, 1) readout
        st["ro_w"], st["ro_b"] = st["ro_w"][:, 0].clone(), st["ro_b"][:1].clone()
    m = SpecGRU(16, 1, "relu")
    m.load_state_dict(st)
    return m.cuda().eval()


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(ROOT, "results", "logs", "o4_algo.log"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def run(which):
    os.makedirs(CK, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    t0 = time.time()
    train, val = load(("train",)), load(("val",))
    stores = dict(val=val) if os.environ.get("O4_SMOKE") else dict(val=val, external=load(("external",)))
    done = done_models()
    log("== o4 %s started %s" % (which, time.strftime("%Y-%m-%d %H:%M:%S")))
    jobs = []                                                      # (model id, family, delay, seed, loader / trainer)
    if which == "burst":
        z, info = zmap()
        known = sum(r.group in z for st in [train] + list(stores.values()) for r in st.recs)
        total = sum(len(st.recs) for st in [train] + list(stores.values()))
        log("true single-spike size: %s; recordings with a value %d of %d" % (json.dumps(info), known, total))
        cnn_file = json.load(open(os.path.join(ROOT, "results", "final_test.json")))["cnn"]["file"]
        jobs.append(("cnn_exc", "cnn", 0, 0, lambda: make(os.path.join(WORK, "ckpt", "phase2", cnn_file), "cuda")[0]))
        for s in (0, 1, 2):
            jobs.append(("S0_s%d" % s, "S0", 8, s, lambda s=s: spec_from(os.path.join(WORK, "ckpt", "phase3", "S0_s%d.pt" % s))))
        for s in (0, 1, 2):
            jobs.append(("oracle_s%d" % s, "oracle", 8, s, lambda: OracleGRU(z)))
    else:
        for s in (0, 1, 2):
            jobs.append(("sep16_s%d" % s, "sep16", 16, s, lambda s=s: spec_from(os.path.join(WORK, "ckpt", "n2", "sep16_s%d.pt" % s), True)))
        for d in (8, 16):
            for s in (0, 1, 2):
                jobs.append(("win%d_s%d" % (d, s), "win%d" % d, d, s, lambda d=d: WinCNN(d)))
        log("windowed CNN cost: %s" % json.dumps({d: WinCNN(d).cost() for d in (8, 16)}))
    for mid, fam, delay, seed, mk in jobs:
        if mid in done:
            continue
        t1 = time.time()
        if fam in ("oracle", "win8", "win16"):
            path = os.path.join(CK, mid + ".pt")
            if os.path.exists(path):
                m = mk().cuda()
                m.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["state"])
            else:
                m, info = train_new(mk, train, val, delay, seed)
                torch.save(dict(state=m.state_dict(), family=fam, delay=delay, seed=seed, info=info, recipe=RECIPE), path)
                log("%s trained: %d it, val score %.4f -> %.4f, restarts %d (%.0f s)" % (mid, info["iters"], info["start_score"],
                                                                                        info["best_score"], info["restarts"], time.time() - t1))
        else:
            m = mk()
        evaluate(m.eval(), dict(model=mid, family=fam, seed=seed), stores, delay)
        log("%s evaluated (%.0f s; total %.0f s)" % (mid, time.time() - t1, time.time() - t0))
    log("== o4 %s done in %.0f s" % (which, time.time() - t0))


# --------------------------------------------------------------------------------------------------------------- summary
SETS = [("EXC val", "val", None), ("held-out GCaMP6f interneurons (DS24-27)", "external", ("DS24", "DS25", "DS26", "DS27")),
        ("held-out GCaMP6s spinal (DS40-41)", "external", ("DS40", "DS41")), ("held-out GCaMP8 (DS30-32)", "external", ("DS30", "DS31", "DS32")),
        ("held-out, all", "external", None)]
LV = ["native", "nu2", "nu4", "nu6", "nu8"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def family_table(R, fam, eset, dss, level):
    """Per cell group: means over the family's seeds of r and bias; summed event counts."""
    g = {}
    for r in R:
        if r["family"] != fam or r["eval_set"] != eset or r["level"] != level or (dss and r["ds"] not in dss):
            continue
        a = g.setdefault(r["group"], dict(r=[], bias=[], ns=0, ss=0.0, nb=0, bt=0.0, bi=0.0))
        a["r"].append(fnum(r["r"]))
        a["bias"].append(fnum(r["bias"]))
        ns = int(r["n_single"])
        a["ns"] += ns
        a["ss"] += fnum(r["single_mean"]) * ns if ns else 0.0
        a["nb"] += int(r["n_burst"])
        a["bt"] += fnum(r["burst_true"])
        a["bi"] += fnum(r["burst_inferred"])
    return g


def pooled(g, keys):
    ns = sum(g[k]["ns"] for k in keys)
    bt = sum(g[k]["bt"] for k in keys)
    return (sum(g[k]["ss"] for k in keys) / ns if ns else np.nan, (sum(g[k]["bi"] for k in keys) - bt) / bt if bt else np.nan)


def summary():
    with gzip.open(OUT, "rt", newline="") as f:
        R = list(csv.DictReader(f))
    rng = np.random.default_rng(0)
    out, res = [], {}
    fams = sorted({r["family"] for r in R})
    for name, eset, dss in SETS:
        for lv in LV:
            T = {fam: family_table(R, fam, eset, dss, lv) for fam in fams}
            for fam in fams:
                g = T[fam]
                if not g:
                    continue
                keys = sorted(g)
                rr = np.array([np.nanmean(g[k]["r"]) for k in keys])
                bb = np.array([np.nanmean(g[k]["bias"]) for k in keys])
                sm, bu = pooled(g, keys)
                row = dict(set=name, level=lv, family=fam, n=len(keys), median_r=round(float(np.nanmedian(rr)), 4),
                           median_bias=round(float(np.nanmedian(bb)), 4), isolated_count=round(sm, 4), burst_bias=round(bu, 4),
                           n_single=sum(g[k]["ns"] for k in keys), n_burst=sum(g[k]["nb"] for k in keys))
                ref = {"oracle": "S0", "cnn": "S0", "win8": "S0", "win16": "sep16"}.get(fam)
                if ref and T.get(ref):
                    h = T[ref]
                    ks = [k for k in keys if k in h]
                    a = np.array([np.nanmean(g[k]["r"]) for k in ks])
                    b = np.array([np.nanmean(h[k]["r"]) for k in ks])
                    idx = rng.integers(0, len(ks), (NB, len(ks)))
                    dmed = np.nanmedian(a[idx], 1) - np.nanmedian(b[idx], 1)
                    pd_ = np.nanmedian((a - b)[idx], 1)
                    row.update(ref=ref, d_median_r=round(float(np.nanmedian(a) - np.nanmedian(b)), 4),
                               d_median_r_lo=round(float(np.percentile(dmed, 2.5)), 4), d_median_r_hi=round(float(np.percentile(dmed, 97.5)), 4),
                               median_paired_d_r=round(float(np.nanmedian(a - b)), 4), paired_lo=round(float(np.percentile(pd_, 2.5)), 4),
                               paired_hi=round(float(np.percentile(pd_, 97.5)), 4))
                    # burst bias and isolated count: bootstrap over cell groups, both models on the same resample
                    arr = lambda t, f_: np.array([t[k][f_] for k in ks], float)  # noqa: E731
                    bs = []
                    for t in (g, h):
                        bt, bi, ns, ss = arr(t, "bt")[idx].sum(1), arr(t, "bi")[idx].sum(1), arr(t, "ns")[idx].sum(1), arr(t, "ss")[idx].sum(1)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            bs.append(((bi - bt) / bt, ss / ns))
                    row.update(burst_bias_lo=round(float(np.nanpercentile(bs[0][0], 2.5)), 4), burst_bias_hi=round(float(np.nanpercentile(bs[0][0], 97.5)), 4),
                               d_burst_bias=round(float(pooled(g, ks)[1] - pooled(h, ks)[1]), 4),
                               d_burst_lo=round(float(np.nanpercentile(bs[0][0] - bs[1][0], 2.5)), 4),
                               d_burst_hi=round(float(np.nanpercentile(bs[0][0] - bs[1][0], 97.5)), 4))
                out.append(row)
                res[(name, lv, fam)] = row
    keys = []
    for r in out:
        keys += [k for k in r if k not in keys]
    for fn, fset in (("o4_burst.csv", ("S0", "oracle", "cnn")), ("o4_win.csv", ("S0", "sep16", "win8", "win16"))):
        rows = [r for r in out if r["family"] in fset]
        if rows:
            with open(os.path.join(RES, fn), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    verdict = {}
    g = lambda fam, lv="native", s="EXC val": res.get((s, lv, fam))  # noqa: E731
    if g("oracle") and g("cnn") and g("S0"):
        o, c, s = g("oracle"), g("cnn"), g("S0")
        fix_o, fix_c = abs(o["burst_bias"]) <= 0.10, abs(c["burst_bias"]) <= 0.10
        verdict["burst"] = dict(S0=dict(burst_bias=s["burst_bias"], isolated=s["isolated_count"], r=s["median_r"], bias=s["median_bias"]),
                                oracle=dict(burst_bias=o["burst_bias"], ci=[o["burst_bias_lo"], o["burst_bias_hi"]], isolated=o["isolated_count"],
                                            r=o["median_r"], bias=o["median_bias"], within_10pct=bool(fix_o)),
                                cnn=dict(burst_bias=c["burst_bias"], ci=[c["burst_bias_lo"], c["burst_bias_hi"]], isolated=c["isolated_count"],
                                         r=c["median_r"], bias=c["median_bias"], within_10pct=bool(fix_c)),
                                outcome="per-cell context is the missing information" if fix_o else
                                        ("look-ahead or receptive field is the limit" if fix_c else "neither fixes it: an information limit for GCaMP6 at 30 Hz"))
    for d, fam in ((8, "win8"), (16, "win16")):
        if g(fam, "nu6") and g(fam, "nu8"):
            d6, d8 = g(fam, "nu6"), g(fam, "nu8")
            verdict[fam] = dict(d_median_r_nu6=d6["d_median_r"], ci_nu6=[d6["d_median_r_lo"], d6["d_median_r_hi"]],
                                d_median_r_nu8=d8["d_median_r"], ci_nu8=[d8["d_median_r_lo"], d8["d_median_r_hi"]],
                                gate_pass=bool(d6["d_median_r"] >= 0.02 and d8["d_median_r"] >= 0.02), cost=WinCNN(d).cost())
    json.dump(verdict, open(os.path.join(RES, "o4_summary.json"), "w"), indent=1)
    show = ["set", "level", "family", "n", "median_r", "median_bias", "isolated_count", "burst_bias", "d_median_r", "d_median_r_lo",
            "d_median_r_hi", "d_burst_bias", "d_burst_lo", "d_burst_hi"]
    print(" | ".join(show))
    for r in out:
        if r["set"] in ("EXC val", "held-out, all") or r["level"] == "native":
            print(" | ".join(str(r.get(k, "")) for k in show))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run(sys.argv[1])
