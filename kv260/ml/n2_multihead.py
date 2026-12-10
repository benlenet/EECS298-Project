"""Phase N2: one GRU, several output heads at different delays (PROMPT_FOLLOWUP.md section 5).

Model MHGRU: the deployed GRU core (H = 16, input affine, same gate layout as ml/spec.SpecGRU) and K readout heads, each
a 16 -> 1 linear layer + ReLU (as the deployed readout). Head d at frame t estimates the target at frame t - d.

Everything below was fixed before the first N2 run:
  training    EXC train, the deployed recipe: from scratch, Adam lr 5e-3, 12,000 iterations, cosine schedule, batch
              32 x 1024 frames, first 96 frames of a chunk unscored, noise nu uniform in [0, 9] never below native, loss
              per head = ml/train.loss_fn (MSE / var + 0.5 x (1 - r)), early stopping every 400 iterations (patience 8)
              on EXC validation: the loss-weighted mean over heads of the mean median r over native and nu 2/4/6/8;
              init seed 1000 + seed (+100 per dead-relu restart, max 4, as Phase 3); seeds 0, 1, 2.
  variants    mh_eq      heads 2, 4, 8, 16; weights 0.25 each
              mh_short   heads 2, 4, 8, 16; weights 0.4, 0.3, 0.2, 0.1
              mh_d0      heads 0, 2, 4, 8, 16; weights 0.2 each (diagnostic only)
              sep2, sep4, sep16   one head at that delay (SEP controls); d = 8 is the deployed S0 (ml/spec_run.py, same recipe)
              distself_a{3,5,7}   mh_eq + heads 2 and 4 also pulled toward the model's own d = 16 head (detached)
              distsep_a{3,5,7}    the same with the separately trained sep16 of the same seed as teacher (frozen)
                          loss for a short head = a * loss(ground truth) + (1 - a) * loss(teacher estimate of the same
                          frame), a = 0.3 / 0.5 / 0.7
              curr       heads 2, 4, 8, 16, equal weights; iterations 0-30%: only heads 8 and 16 trained,
                         30-60%: + head 4, 60-100%: + head 2
Evaluation: every head on EXC validation and every external dataset (float [float-sim]), native + nu 2/4/6/8, five noise
seeds, per cell group means over seeds -> results/n2_eval.csv.gz; SEP d = 8 = S0 seeds 0-2 evaluated the same way.

usage: python ml/n2_multihead.py --variants mh_eq mh_short ... [--seeds 0 1 2] | --sep8
"""
import argparse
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
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics, predict, summarize  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from spec import SpecGRU  # noqa: E402
from spec_run import CK3  # noqa: E402
from train import loss_fn  # noqa: E402

H, KIND = 16, "gauss"
CK = os.path.join(os.path.dirname(CK3), "n2_smoke" if os.environ.get("N2_SMOKE") else "n2")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "n2_eval_smoke.csv.gz" if os.environ.get("N2_SMOKE") else "n2_eval.csv.gz")
MODELS = os.path.join(RES, "n2_models_smoke.jsonl" if os.environ.get("N2_SMOKE") else "n2_models.jsonl")
RECIPE = dict(iters=12000, lr=5e-3, eval_every=400, patience=8, batch=32, T=1024, burn=96)
if os.environ.get("N2_SMOKE"):                  # code-path test only: tiny run, separate output folder
    RECIPE.update(iters=60, eval_every=20)
SELECT = (None, 2.0, 4.0, 6.0, 8.0)
FIELDS = ["model", "variant", "seed", "head", "eval_set", "level", "group", "ds", "r", "error", "bias", "rate", "n",
          "n_single", "single_mean", "n_burst", "burst_true", "burst_inferred"]


def variant_cfg(v):
    eq4 = dict(delays=[2, 4, 8, 16], weights=[0.25] * 4)
    if v == "mh_eq":
        return eq4
    if v == "mh_short":
        return dict(delays=[2, 4, 8, 16], weights=[0.4, 0.3, 0.2, 0.1])
    if v == "mh_d0":
        return dict(delays=[0, 2, 4, 8, 16], weights=[0.2] * 5)
    if v.startswith("sep"):
        return dict(delays=[int(v[3:])], weights=[1.0])
    if v.startswith("distself_a") or v.startswith("distsep_a"):
        return dict(eq4, distill=dict(teacher="self" if v.startswith("distself") else "sep16", alpha=int(v[-1]) / 10,
                                      heads=[2, 4], teacher_delay=16))
    if v == "curr":
        return dict(eq4, curriculum=[(0.0, [8, 16]), (0.3, [4, 8, 16]), (0.6, [2, 4, 8, 16])])
    raise ValueError(v)


class MHGRU(nn.Module):
    CHUNK = 16384

    def __init__(self, delays):
        super().__init__()
        self.delays, K = list(delays), len(delays)
        self.w_ih = nn.Parameter(torch.empty(3 * H, 1))
        self.w_hh = nn.Parameter(torch.empty(3 * H, H))
        self.b_ih, self.b_hh = nn.Parameter(torch.zeros(3 * H)), nn.Parameter(torch.zeros(3 * H))
        self.in_gain, self.in_off = nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))
        self.ro_w, self.ro_b = nn.Parameter(torch.empty(H, K)), nn.Parameter(torch.empty(K))
        nn.init.xavier_uniform_(self.w_ih)        # as SpecGRU (D = 1: xavier; recurrent: orthogonal)
        nn.init.orthogonal_(self.w_hh)
        nn.init.normal_(self.ro_w, std=0.01)
        nn.init.constant_(self.ro_b, 0.018)

    def forward(self, x, h0=None, ret_state=False):                 # (B, T) -> (B, T, K)
        if x.shape[1] > self.CHUNK:
            outs, h = [], h0
            for a in range(0, x.shape[1], self.CHUNK):
                y, h = self.forward(x[:, a:a + self.CHUNK].contiguous(), h, True)
                outs.append(y)
            y = torch.cat(outs, 1)
            return (y, h) if ret_state else y
        f = (x * self.in_gain + self.in_off).t().unsqueeze(-1)
        h0 = f.new_zeros(1, f.shape[1], H) if h0 is None else h0
        h, _ = torch._VF.gru(f, h0, [self.w_ih, self.w_hh, self.b_ih, self.b_hh], True, 1, 0.0, self.training, False, False)
        y = torch.relu(h @ self.ro_w + self.ro_b).permute(1, 0, 2)
        return (y, h[-1][None]) if ret_state else y


class Head(nn.Module):
    """One head of an MHGRU as a (B, T) -> (B, T) model, for ml/metrics.predict."""

    def __init__(self, m, k):
        super().__init__()
        self.m, self.k = m, k

    def forward(self, x):
        return self.m(x)[..., self.k]


def shift(y, mask, d):
    """Target and mask for a head of delay d from the undelayed target y (B, T)."""
    if d == 0:
        return y, mask
    ys = torch.zeros_like(y)
    ys[:, d:] = y[:, :-d]
    ms = torch.zeros_like(mask)
    ms[:, d:] = mask[:, d:] & mask[:, :-d]
    return ys, ms


def score(m, val):
    """Loss-weighted mean over heads of the mean median r over SELECT levels (early stopping)."""
    tot = 0.0
    for k, (d, w) in enumerate(zip(m.delays, m.weights)):
        med = []
        for nu in SELECT:
            s = summarize(group_metrics(predict(Head(m, k), val, nu, KIND, d), val, d))
            if s["n_nan"] or not np.isfinite(s["median_r"]):
                return float("-inf")
            med.append(s["median_r"])
        tot += w * float(np.mean(med))
    return tot / sum(m.weights)


def train_one(v, seed, train, val, log=print):
    cfg = variant_cfg(v)
    teacher = None
    if cfg.get("distill", {}).get("teacher") == "sep16":
        teacher = MHGRU([16]).cuda()
        teacher.load_state_dict(torch.load(os.path.join(CK, "sep16_s%d.pt" % seed), map_location="cuda", weights_only=False)["state"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    var = float(train.targets[KIND].var())
    for attempt in range(4):
        torch.manual_seed(1000 + seed + 100 * attempt)
        m = MHGRU(cfg["delays"]).cuda()
        m.weights = cfg["weights"]
        torch.manual_seed(seed)
        np.random.seed(seed)
        opt = torch.optim.Adam(m.parameters(), lr=RECIPE["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, RECIPE["iters"], eta_min=RECIPE["lr"] * 0.03)
        samp = ChunkSampler(train, RECIPE["T"], seed=seed + 1)
        best, state, bad, skipped = -1.0, None, 0, 0
        for it in range(1, RECIPE["iters"] + 1):
            m.train()
            x, y0, mask, nu = samp.batch(RECIPE["batch"], 0.0, 9.0, KIND, 0, return_nu=True)
            mask = mask.clone()
            mask[:, :RECIPE["burn"]] = False
            out = m(x)
            active = set(cfg["delays"])
            if "curriculum" in cfg:
                frac = it / RECIPE["iters"]
                active = set(next(h for t, h in reversed(cfg["curriculum"]) if frac >= t))
            dist = cfg.get("distill")
            if dist:
                kt = cfg["delays"].index(dist["teacher_delay"])
                tt = out[..., kt].detach() if dist["teacher"] == "self" else teacher(x)[..., 0]
            loss = 0.0
            for k, (d, w) in enumerate(zip(cfg["delays"], cfg["weights"])):
                if d not in active:
                    continue
                yd, md = shift(y0, mask, d)
                lk = loss_fn(out[..., k], yd, md, var, 0.5)
                if dist and d in dist["heads"]:
                    s = dist["teacher_delay"] - d                    # teacher estimate of frame t - d is at time t - d + 16
                    tg = torch.zeros_like(tt)
                    tg[:, :-s] = tt[:, s:]
                    mt = md.clone()
                    mt[:, -s:] = False
                    lk = dist["alpha"] * lk + (1 - dist["alpha"]) * loss_fn(out[..., k], tg, mt, var, 0.5)
                loss = loss + w * lk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
                sched.step()
            else:
                skipped += 1
                if skipped > max(5, 0.01 * RECIPE["iters"]):
                    raise RuntimeError("%d non-finite gradient steps" % skipped)
            if it % RECIPE["eval_every"] == 0:
                sc = score(m.eval(), val)
                final_phase = "curriculum" not in cfg or it / RECIPE["iters"] >= cfg["curriculum"][-1][0]
                if sc > best + 1e-4:
                    best, bad, state = sc, 0, {k2: t.detach().clone() for k2, t in m.state_dict().items()}
                elif final_phase:                      # curriculum: no early stop before every head is trained
                    bad += 1
                if bad >= RECIPE["patience"]:
                    break
        if state is None:
            log("  %s seed %d: dead output, restart %d" % (v, seed, attempt + 1))
            continue
        m.load_state_dict(state)
        return m, dict(iters=it, best_score=best, restarts=attempt, skipped=skipped, cfg=cfg)
    raise RuntimeError("dead after 4 restarts")


def evaluate_all(m, delays, meta, stores):
    rows = []
    for k, d in enumerate(delays):
        model = Head(m, k).eval() if isinstance(m, MHGRU) else m.eval()
        for sname, store in stores.items():
            for nu in LEVELS:
                acc = {}
                for s in range(1 if nu is None else N_SEEDS):
                    with torch.no_grad():
                        preds = predict(model, store, nu, KIND, d, noise_seed_base=noise_base(s))
                    ev = event_stats(preds, store, d)
                    for g in group_metrics(preds, store, d):
                        a = acc.setdefault(g["group"], dict(ds=g["ds"], r=[], error=[], bias=[], rate=g["rate"], n=g["n"], n_single=0,
                                                            single_sum=0.0, n_burst=0, burst_true=0.0, burst_inferred=0.0))
                        for kk in ("r", "error", "bias"):
                            a[kk].append(g[kk])
                        e = ev.get(g["group"])
                        if e:
                            a["n_single"] += e["n_single"]
                            a["single_sum"] += e["single_mean"] * e["n_single"] if e["n_single"] else 0.0
                            a["n_burst"] += e["n_burst"]
                            a["burst_true"] += e["burst_true"]
                            a["burst_inferred"] += e["burst_inferred"]
                for g, a in acc.items():
                    rows.append(dict(meta, head=d, eval_set=sname, level="native" if nu is None else "nu%g" % nu, group=g, ds=a["ds"],
                                     r=round(float(np.nanmean(a["r"])), 5), error=round(float(np.nanmean(a["error"])), 4),
                                     bias=round(float(np.nanmean(a["bias"])), 4), rate=round(a["rate"], 4), n=a["n"], n_single=a["n_single"],
                                     single_mean=round(a["single_sum"] / a["n_single"], 4) if a["n_single"] else "", n_burst=a["n_burst"],
                                     burst_true=round(a["burst_true"], 2), burst_inferred=round(a["burst_inferred"], 3)))
    new = not os.path.exists(OUT)
    with gzip.open(OUT, "at", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def done_models():
    if not os.path.exists(OUT):
        return set()
    with gzip.open(OUT, "rt", newline="") as fh:
        return {r["model"] for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sep8", action="store_true", help="evaluate the deployed S0 seeds as SEP d = 8")
    ap.add_argument("--no-external", action="store_true")
    a = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    train, val = load(("train",)), load(("val",))
    stores = dict(val=val) if a.no_external else dict(val=val, external=load(("external",)))
    done = done_models()
    t0 = time.time()
    if a.sep8:
        for seed in a.seeds:
            mid = "sep8_s%d" % seed
            if mid in done:
                continue
            s0 = SpecGRU(H, 1, "relu")
            s0.load_state_dict(torch.load(os.path.join(CK3, "S0_s%d.pt" % seed), map_location="cpu", weights_only=False)["state"])
            evaluate_all(s0.cuda(), [8], dict(model=mid, variant="sep8", seed=seed), stores)
            print("%s evaluated (%.0f s)" % (mid, time.time() - t0), flush=True)
    for v in a.variants:
        for seed in a.seeds:
            mid = "%s_s%d" % (v, seed)
            path = os.path.join(CK, mid + ".pt")
            cfg = variant_cfg(v)
            if os.path.exists(path):
                m = MHGRU(cfg["delays"]).cuda()
                m.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["state"])
                m.weights = cfg["weights"]
            else:
                t1 = time.time()
                m, info = train_one(v, seed, train, val)
                torch.save(dict(state=m.state_dict(), delays=cfg["delays"], weights=cfg["weights"], variant=v, seed=seed,
                                recipe=RECIPE, info=info), path)
                with open(MODELS, "a") as fh:
                    fh.write(json.dumps(dict(model=mid, variant=v, seed=seed, recipe=RECIPE, seconds=round(time.time() - t1), **info)) + "\n")
                print("%s trained: %d it, score %.4f, restarts %d (%.0f s)" % (mid, info["iters"], info["best_score"], info["restarts"],
                                                                                time.time() - t1), flush=True)
            if mid not in done:
                evaluate_all(m, cfg["delays"], dict(model=mid, variant=v, seed=seed), stores)
                done.add(mid)
                print("%s evaluated (%.0f s)" % (mid, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
