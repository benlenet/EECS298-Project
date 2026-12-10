"""Train one model. Reusable from sweeps (train_one) and from the command line."""
import argparse
import json
import os
import time

import numpy as np
import torch

from datasets import ChunkSampler, load
from metrics import group_metrics, predict, summarize
from models import build, cost
from models.nets import count_params

NOISE_LEVELS = [None, 2.0, 4.0, 6.0, 8.0]


def loss_fn(pred, y, mask, var, alpha):
    m = mask.float()
    n = m.sum(1).clamp(min=1)
    mse = ((pred - y) ** 2 * m).sum(1) / n / var
    loss = mse.mean()
    if alpha > 0:
        mp = (pred * m).sum(1, keepdim=True) / n[:, None]
        my = (y * m).sum(1, keepdim=True) / n[:, None]
        cp, cy = (pred - mp) * m, (y - my) * m
        # eps inside the sqrt: d sqrt(0) is infinite and would turn constant chunks into NaN gradients
        r = (cp * cy).sum(1) / torch.sqrt((cp ** 2).sum(1) * (cy ** 2).sum(1) + 1e-6)
        keep = (cy ** 2).sum(1) > 1e-8
        loss = loss + alpha * (1 - (r * keep).sum() / keep.sum().clamp(min=1))
    return loss


def val_score(model, store, kind, delay, levels=NOISE_LEVELS):
    """Mean over noise levels of the median r across cell groups (native plus nu 2/4/6/8)."""
    out = {}
    for nu in levels:
        res = group_metrics(predict(model, store, nu, kind, delay), store, delay)
        out["native" if nu is None else "nu%g" % nu] = summarize(res)
    # A constant prediction has no r. Never average over the remaining levels or groups only:
    # that would flatter a model with dead outputs.
    if any(v["n_nan"] or not np.isfinite(v["median_r"]) for v in out.values()):
        return float("-inf"), out
    return float(np.mean([v["median_r"] for v in out.values()])), out


def train_one(cfg, train, val, log=print, device="cuda"):
    """cfg keys: family H layers front out seed kind delay iters lr batch T alpha nu_lo nu_hi"""
    c = dict(family="gru", H=32, layers=1, front="raw", out="softplus", seed=0, kind="gauss", delay=0,
             iters=3000, lr=3e-3, batch=32, T=1024, alpha=0.0, nu_lo=0.0, nu_hi=8.0, eval_every=250,
             patience=8, burnin=96, clip=1.0, wd=0.0)
    c.update(cfg)
    torch.manual_seed(c["seed"])
    np.random.seed(c["seed"])
    model = build(family=c["family"], H=c["H"], layers=c["layers"], front=c["front"], out=c["out"]).to(device)
    var = float(train.targets[c["kind"]].var())
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["iters"], eta_min=c["lr"] * 0.03)
    samp = ChunkSampler(train, c["T"], seed=c["seed"] + 1)
    best, best_state, hist, bad, skipped = -1.0, None, [], 0, 0
    t0 = time.time()
    for it in range(1, c["iters"] + 1):
        model.train()
        x, y, mask = samp.batch(c["batch"], c["nu_lo"], c["nu_hi"], c["kind"], c["delay"])
        mask = mask.clone()
        mask[:, :c["burnin"]] = False
        pred = model(x)
        loss = loss_fn(pred, y, mask, var, c["alpha"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
        if torch.isfinite(gn):
            opt.step()
            sched.step()
        else:
            skipped += 1
            if skipped > max(5, 0.01 * c["iters"]):
                raise RuntimeError("%d non-finite gradient steps by iteration %d" % (skipped, it))
        if it % c["eval_every"] == 0:
            score, _ = val_score(model, val, c["kind"], c["delay"])
            hist.append((it, float(loss.detach()), score))
            if score > best + 1e-4:
                best, bad = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= c["patience"]:
                break
    if best_state is None:
        raise RuntimeError("no evaluation gave a finite r for every cell group (dead output?)")
    model.load_state_dict(best_state)
    score, detail = val_score(model, val, c["kind"], c["delay"])
    res = dict(cfg=c, val_score=score, val_detail=detail, hist=hist, seconds=time.time() - t0, skipped_steps=skipped,
               params=count_params(model), cost=cost(c["family"], c["H"], c["layers"], c["front"]))
    return model, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    train = load(("train",))
    val = load(("val",))
    m, r = train_one(json.loads(a.cfg), train, val)
    print(json.dumps({k: v for k, v in r.items() if k not in ("hist", "val_detail")}))
    print("hist", r["hist"])
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save(dict(state=m.state_dict(), res=r), a.out)
