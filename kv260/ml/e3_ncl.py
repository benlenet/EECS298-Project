"""Phase E3 (PROMPT_ENSEMBLE.md section 5.1): the "Diverse" ensembles, negative-correlation learning (NCL).

Fixed before training: K = 4 experts, each the deployed topology (GRU H = 16, one 16 -> 1 ReLU readout at d = 8;
ml/n2_multihead.MHGRU([8])), trained jointly on EXC train with the deployed recipe (Adam lr 5e-3, 12,000 iterations,
cosine schedule, batch 32 x 1024, first 96 frames unscored, noise nu uniform in [0, 9] never below native, gradient
clip 1.0, early stopping every 400 iterations with patience 8 on EXC validation). Loss
    L = (1/K) sum_i loss_fn(f_i, y) - lambda (1/K) sum_i mean_mask((f_i - fbar)^2) / var(y)
(loss_fn = MSE / var + 0.5 (1 - r), the deployed loss; fbar = mean of the experts; lambda = 1 cancels the experts' MSE
toward the ensemble-mean MSE by the ambiguity decomposition). lambda in {0.1, 0.3, 1}; seeds 0-2; expert i of seed s
initialized with torch seed 1000 + 10 s + i (+100 per dead-relu restart). Early stopping score: the ensemble mean's
mean median r over native and nu 2/4/6/8 on EXC validation (as N2's score). Every expert's own accuracy is evaluated in
E3 (ml/e3_disagree.py), so the cost of diversity is visible.
-> C:/Users/areeb/sagru-work/ckpt/e3/ncl_l<lambda x 10>_s<seed>.pt, results/e3_models.jsonl
usage: python ml/e3_ncl.py --lams 0.1 0.3 1 --seeds 0 1 2
"""
import argparse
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
from metrics import group_metrics, predict, summarize  # noqa: E402
from n2_multihead import MHGRU, RECIPE, SELECT, shift  # noqa: E402
from spec_run import CK3  # noqa: E402
from train import loss_fn  # noqa: E402

K, D, KIND = 4, 8, "gauss"
CK = os.path.join(os.path.dirname(CK3), "e3")
LOG = os.path.join(ROOT, "results", "e3_models.jsonl")


class Ensemble(nn.Module):
    def __init__(self, seed, attempt):
        super().__init__()
        ex = []
        for i in range(K):
            torch.manual_seed(1000 + 10 * seed + i + 100 * attempt)
            ex.append(MHGRU([D]))
        self.experts = nn.ModuleList(ex)

    def forward(self, x):                                       # (B, T) -> (B, T, K)
        return torch.stack([e(x)[..., 0] for e in self.experts], -1)


class Mean(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).mean(-1)


class One(nn.Module):
    def __init__(self, m, i):
        super().__init__()
        self.m, self.i = m, i

    def forward(self, x):
        return self.m.experts[self.i](x)[..., 0]


def score(model, val):
    med = []
    for nu in SELECT:
        s = summarize(group_metrics(predict(model, val, nu, KIND, D), val, D))
        if s["n_nan"] or not np.isfinite(s["median_r"]):
            return float("-inf")
        med.append(s["median_r"])
    return float(np.mean(med))


def train(lam, seed, tr, val, log=print):
    var = float(tr.targets[KIND].var())
    for attempt in range(4):
        m = Ensemble(seed, attempt).cuda()
        torch.manual_seed(seed)
        np.random.seed(seed)
        opt = torch.optim.Adam(m.parameters(), lr=RECIPE["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, RECIPE["iters"], eta_min=RECIPE["lr"] * 0.03)
        samp = ChunkSampler(tr, RECIPE["T"], seed=seed + 1)
        best, state, bad, skipped = -1.0, None, 0, 0
        for it in range(1, RECIPE["iters"] + 1):
            m.train()
            x, y0, mask = samp.batch(RECIPE["batch"], 0.0, 9.0, KIND, 0)
            mask = mask.clone()
            mask[:, :RECIPE["burn"]] = False
            y, md = shift(y0, mask, D)
            out = m(x)
            fbar = out.mean(-1, keepdim=True)
            mf = md.float()
            spread = (((out - fbar) ** 2).mean(-1) * mf).sum() / mf.sum().clamp(min=1) / var
            loss = sum(loss_fn(out[..., i], y, md, var, 0.5) for i in range(K)) / K - lam * spread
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
                sc = score(Mean(m).eval(), val)
                if sc > best + 1e-4:
                    best, bad, state = sc, 0, {k: t.detach().clone() for k, t in m.state_dict().items()}
                else:
                    bad += 1
                if bad >= RECIPE["patience"]:
                    break
        if state is None:
            log("  lambda %g seed %d: dead output, restart %d" % (lam, seed, attempt + 1))
            continue
        m.load_state_dict(state)
        return m, dict(iters=it, best_score=best, restarts=attempt, skipped=skipped)
    raise RuntimeError("dead after 4 restarts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", nargs="+", type=float, default=[0.1, 0.3, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    tr, val = load(("train",)), load(("val",))
    for lam in a.lams:
        for seed in a.seeds:
            mid = "ncl_l%d_s%d" % (round(10 * lam), seed)
            path = os.path.join(CK, mid + ".pt")
            if os.path.exists(path):
                continue
            t0 = time.time()
            m, info = train(lam, seed, tr, val)
            torch.save(dict(state=m.state_dict(), lam=lam, seed=seed, K=K, delay=D, info=info), path)
            ind = [score(One(m, i).eval(), val) for i in range(K)]
            rec = dict(model=mid, lam=lam, seed=seed, seconds=round(time.time() - t0), expert_scores=[round(v, 4) for v in ind], **info)
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("%s: ensemble-mean score %.4f, experts %s, %d it (%.0f s)" % (mid, info["best_score"], rec["expert_scores"], info["iters"],
                                                                             time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
