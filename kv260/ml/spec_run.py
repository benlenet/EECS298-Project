"""Phase 3 training: generalist and noise specialists (validation split only).

usage: python spec_run.py <stage> <seed>       stage: base (S0, S1, S3) | shared (S2; needs S0 from base)
Results: results/phase3_models.jsonl (one row per model); checkpoints in <work>/ckpt/phase3/.

Training noise: nu uniform in the band, never below the recording's native level. Bands (brief):
low [1, 3], mid (3, 5], high (5, 9]; low starts at 0 so clean native traces are included.
Checkpoint selection (one noise realisation): S0, S3: mean of median r over native, 2, 4, 6, 8;
specialists: mean over the levels inside their band. Reported numbers: five other realisations.
"""
import json
import os
import sys
import time

import numpy as np
import torch

from datasets import ChunkSampler, load
from eval import evaluate
from metrics import group_metrics, predict, summarize
from spec import SpecGRU, clone
from sweep import CKPT
from train import loss_fn

BANDS = dict(low=(0.0, 3.0), mid=(3.0, 5.0), high=(5.0, 9.0))
SELECT = dict(low=(None, 2.0), mid=(4.0,), high=(6.0, 8.0), all=(None, 2.0, 4.0, 6.0, 8.0))
ARCH = json.loads(os.environ.get("SAGRU_ARCH", '{"H": 16, "delay": 8, "kind": "gauss", "out": "relu"}'))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase3_models.jsonl")
CK3 = os.path.join(os.path.dirname(CKPT), "phase3")


def select_score(model, store, levels, kind, delay):
    med = []
    for nu in levels:
        s = summarize(group_metrics(predict(model, store, nu, kind, delay), store, delay))
        if s["n_nan"] or not np.isfinite(s["median_r"]):
            return float("-inf")
        med.append(s["median_r"])
    return float(np.mean(med))


def fit(model, train, val, band, spec="all", iters=12000, lr=5e-3, seed=0, eval_every=400, patience=8, log=print,
        sampler=None):
    """Train `model` (parameter groups of `spec`) on nu in `band`, early stopping on SELECT[band].
    sampler: optional object with ChunkSampler's batch() (N1 mixed training); the loss scale stays train's target var."""
    c = ARCH
    lo, hi = BANDS[band] if band in BANDS else (0.0, 9.0)
    torch.manual_seed(seed)          # data order; the initial weights are set by the caller
    np.random.seed(seed)
    model.set_trainable(spec)
    params = [p for p in model.parameters() if p.requires_grad]
    var = float(train.targets[c["kind"]].var())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.03)
    samp = sampler if sampler is not None else ChunkSampler(train, 1024, seed=seed + 1)
    best, state, bad, skipped = -1.0, None, 0, 0
    score0 = select_score(model, val, SELECT[band], c["kind"], c["delay"])
    for it in range(1, iters + 1):
        model.train()
        x, y, mask, nu = samp.batch(32, lo, hi, c["kind"], c["delay"], return_nu=True)
        mask = mask.clone()
        mask[:, :96] = False
        pred = model(x, nu) if model.needs_nu else model(x)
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
            s = select_score(model, val, SELECT[band], c["kind"], c["delay"])
            if s > best + 1e-4:
                best, bad, state = s, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= patience:
                break
    if state is None:
        raise RuntimeError("no finite score")
    model.load_state_dict(state)
    return dict(start_score=score0, best_score=best, iters=it, skipped=skipped, spec=spec, band=band)


def record(name, model, info, seed, val, extra):
    e = evaluate(model, val, ARCH["kind"], ARCH["delay"])
    row = dict(model=name, seed=seed, arch=ARCH, info=info, eval=e, **extra)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    os.makedirs(CK3, exist_ok=True)
    torch.save(dict(state=model.state_dict(), H=model.H, D=model.D, out=model.out, rank=model.rank, cond=model.cond, arch=ARCH),
               os.path.join(CK3, "%s_s%d.pt" % (name, seed)))
    print("%-18s seed %d  score %.4f  native %.4f nu2 %.4f nu4 %.4f nu6 %.4f nu8 %.4f  (%d it, start %.4f best %.4f)" % (
        name, seed, e["score"], e["native"]["median_r"], e["nu2"]["median_r"], e["nu4"]["median_r"], e["nu6"]["median_r"], e["nu8"]["median_r"],
        info["iters"], info["start_score"], info["best_score"]), flush=True)


def main():
    stage, seed = sys.argv[1], int(sys.argv[2])
    t0 = time.time()
    train, val = load(("train",)), load(("val",))
    H, out = ARCH["H"], ARCH["out"]
    def train_new(band, cond=False):
        """Fresh model; a relu output that is dead from the start is retried with another init (counted)."""
        for attempt in range(4):
            torch.manual_seed(1000 + seed + 100 * attempt)
            m = SpecGRU(H, 1, out, 0, cond).cuda()
            try:
                info = fit(m, train, val, band, "all", seed=seed)
            except RuntimeError as e:
                if "no finite score" not in str(e):
                    raise
                print("dead output, attempt %d" % attempt, flush=True)
                continue
            return m, dict(info, restarts=attempt)
        raise RuntimeError("dead after 4 restarts")
    if stage == "base":
        for name, band, cond in [("S0", "all", False)] + [("S1_" + b, b, False) for b in BANDS] + [("S3_cond", "all", True)]:
            m, info = train_new(band, cond)
            record(name, m, info, seed, val, dict(payload_words=m.payload_words("all")))
    elif stage == "shared":
        s0 = SpecGRU(H, 1, out)
        s0.load_state_dict(torch.load(os.path.join(CK3, "S0_s%d.pt" % seed), map_location="cpu", weights_only=False)["state"])
        for b in BANDS:
            for spec, rank in (("s2a", 0), ("s2b", 0), ("readout", 0), ("s2r", 1), ("s2r", 2), ("s2r", 4)):
                m = clone(s0, rank).cuda()
                info = fit(m, train, val, b, spec=spec, iters=4000, lr=2e-3, seed=seed, eval_every=200, patience=6)
                record("S2%s%s_%s" % (spec[2:] if spec.startswith("s2") else "readout", "" if rank == 0 else "%d" % rank, b),
                       m, info, seed, val, dict(payload_words=m.payload_words(spec), rank=rank))
    else:
        raise SystemExit("stage?")
    print("total %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
