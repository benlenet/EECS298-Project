"""Leave one dataset out (secondary split): how much does r drop on an unseen dataset?

Held-out datasets were chosen before any result, to span native frame rates:
DS04 (8 Hz), DS08 (30 Hz), DS13 (about 155 Hz), DS19 (10 to 15 Hz).
For each: train without it (train split, early stopping on the val split, both minus the
dataset), then evaluate on its train and val groups. Test groups are never loaded.
The generalist reference was trained on the held-out dataset's train groups, so its r there is
optimistic; its val groups are the fair comparison but there are few (1 to 4 per dataset).
"""
import json
import os
import sys

import numpy as np
import torch

from datasets import load
from eval import noise_base
from metrics import group_metrics, predict, summarize
from models import build
from sweep import CKPT, key
from train import train_one

HELD = ("DS04", "DS08", "DS13", "DS19")
CFG = dict(family="gru", H=16, delay=8, kind="gauss", seed=0, alpha=0.5, lr=5e-3, iters=12000, eval_every=400, patience=8)
LEVELS = (None, 4.0, 8.0)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase2_lodo.json")


def evaluate(model, store, val_groups):
    out = {}
    for nu in LEVELS:
        q = "native" if nu is None else "nu%g" % nu
        runs = [group_metrics(predict(model, store, nu, CFG["kind"], CFG["delay"], noise_seed_base=noise_base(s)), store, CFG["delay"])
                for s in range(1 if nu is None else 3)]          # noise realisations not used for checkpoint selection
        for name, keep in (("all_nontest", None), ("val_only", val_groups)):
            ss = [summarize([r for r in res if keep is None or r["group"] in keep]) for res in runs]
            out["%s_%s" % (q, name)] = dict(n=ss[0]["n"], n_nan=max(x["n_nan"] for x in ss), median_r=float(np.mean([x["median_r"] for x in ss])))
    return out


def main():
    rows = {}
    gen_key = key(dict(CFG, alpha=0.5, lr=5e-3))     # same key as the finalist with seed 0
    gen = torch.load(os.path.join(CKPT, gen_key + ".pt"), map_location="cpu", weights_only=False)
    c = gen["cfg"]
    gm = build(family=c["family"], H=c["H"], layers=c["layers"], front=c["front"], out=c["out"]).cuda()
    gm.load_state_dict(gen["state"])
    for d in HELD:
        is_d = lambda r, d=d: r["ds"] == d and r["part"] == "exc"
        tr = load(lambda r: r["split"] == "train" and not is_d(r))
        va = load(lambda r: r["split"] == "val" and not is_d(r))
        hd = load(lambda r: r["split"] in ("train", "val") and is_d(r))
        val_groups = {r.group for r in hd.recs if r.split == "val"}
        model, res = train_one(CFG, tr, va)
        rows[d] = dict(lodo=evaluate(model, hd, val_groups), generalist=evaluate(gm, hd, val_groups),
                       n_groups=len({r.group for r in hd.recs}), n_val_groups=len(val_groups), lodo_val_score=res["val_score"],
                       frames=int(hd.lens.sum()))
        print(d, json.dumps(rows[d]["lodo"]["native_all_nontest"]), json.dumps(rows[d]["generalist"]["native_all_nontest"]), flush=True)
        torch.cuda.empty_cache()
    json.dump(dict(cfg=CFG, levels=[str(x) for x in LEVELS], rows=rows), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
