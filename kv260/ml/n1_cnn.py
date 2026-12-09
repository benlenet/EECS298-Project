"""Follow-up item 3: the CASCADE-style CNN (non-causal reference of Phase 2) fine-tuned on the GCaMP8
leave-one-dataset-out folds, for a paired comparison with the GCaMP8 bank.

Fairness: the same folds, validation parts and fine-tuning recipe as the bank (ml/n1_banks.py: start from the EXC-trained
model, all parameters, 4,000 iterations, lr 2e-3, batch 32 x 1024 frames, cosine schedule, noise nu 0-9 never below
native, loss ml/train.loss_fn, early stopping every 200 iterations with patience 6 on the fold's validation part, seeds
0-2 for data order). Start: the single EXC CNN of Phase 2 (results/final_test.json "cnn", delay 0: the CNN's window is
32 frames back and 31 ahead). Evaluation: held-out dataset of each fold, native + nu 2/4/6/8, five noise seeds, float,
rows appended to results/n1_eval.csv.gz with bank "cnn_gcamp8" (model cnn_gcamp8_<heldout>_s<seed>) and, for
reference, the EXC CNN without fine-tuning (model "cnn_exc", bank "cnn_exc").

usage: python ml/n1_cnn.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import ChunkSampler, load  # noqa: E402
from eval import make  # noqa: E402
from metrics import group_metrics, predict, summarize  # noqa: E402
import n1_banks  # noqa: E402
from n1_banks import RECIPE, by_groups, done_models, evaluate_all, folds, manifest  # noqa: E402
from train import loss_fn  # noqa: E402

CK2 = r"C:\Users\areeb\sagru-work\ckpt\phase2"
CK = os.path.join(os.path.dirname(CK2), "n1")
SELECT = (None, 2.0, 4.0, 6.0, 8.0)


def score(m, val):
    med = []
    for nu in SELECT:
        s = summarize(group_metrics(predict(m, val, nu, "gauss", 0), val, 0))
        if s["n_nan"] or not np.isfinite(s["median_r"]):
            return float("-inf")
        med.append(s["median_r"])
    return float(np.mean(med))


def fit(m, train, val, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=RECIPE["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, RECIPE["iters"], eta_min=RECIPE["lr"] * 0.03)
    samp = ChunkSampler(train, 1024, seed=seed + 1)
    var = float(train.targets["gauss"].var())
    best, state, bad = score(m.eval(), val), None, 0
    start = best
    for it in range(1, RECIPE["iters"] + 1):
        m.train()
        x, y, mask = samp.batch(32, 0.0, 9.0, "gauss", 0)
        mask = mask.clone()
        mask[:, :96] = False
        loss = loss_fn(m(x), y, mask, var, 0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
            sched.step()
        if it % RECIPE["eval_every"] == 0:
            sc = score(m.eval(), val)
            if sc > best + 1e-4:
                best, bad, state = sc, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
            if bad >= RECIPE["patience"]:
                break
    if state is not None:
        m.load_state_dict(state)
    return dict(iters=it, start_score=start, best_score=best, improved=state is not None)


def main():
    n1_banks.ARCH["delay"] = 0                   # evaluate_all reads the delay from ARCH: the CNN is aligned at 0
    cnn_file = json.load(open(os.path.join(ROOT, "results", "final_test.json")))["cnn"]["file"]
    man = manifest()
    done = done_models()
    ext = load(("external",))
    t0 = time.time()
    if "cnn_exc" not in done:
        m, cfg = make(os.path.join(CK2, cnn_file), "cuda")
        assert cfg["delay"] == 0 and cfg["kind"] == "gauss"
        evaluate_all(m.eval(), dict(model="cnn_exc", bank="cnn_exc", heldout="", variant="", seed=0),
                     dict(external=load(lambda r: r["split"] == "external" and r["ds"] in ("DS29", "DS30", "DS31", "DS32"))))
        print("EXC CNN evaluated on GCaMP7f/8 (%.0f s)" % (time.time() - t0), flush=True)
    for heldout, tr, va, te in folds("gcamp8", man):
        train, val = load(by_groups(tr)), load(by_groups(va))
        test = load(by_groups(te))
        for seed in (0, 1, 2):
            mid = "cnn_gcamp8_%s_s%d" % (heldout, seed)
            path = os.path.join(CK, mid + ".pt")
            m, cfg = make(os.path.join(CK2, cnn_file), "cuda")
            if os.path.exists(path):
                m.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["state"])
            else:
                t1 = time.time()
                info = fit(m, train, val, seed)
                torch.save(dict(state=m.state_dict(), cfg=cfg, heldout=heldout, seed=seed, info=info, recipe=RECIPE), path)
                print("  %s: %d it, val score %.4f -> %.4f (%.0f s)" % (mid, info["iters"], info["start_score"], info["best_score"],
                                                                     time.time() - t1), flush=True)
            if mid not in done:
                evaluate_all(m.eval(), dict(model=mid, bank="cnn_gcamp8", heldout=heldout, variant="cnn", seed=seed), dict(external=test))
                done.add(mid)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
