"""Physics and Bayesian run, R5 (HR7): clues outside the dF/F trace, on the six datasets that have them (DS28 to DS33).

    python ml/r5_extras.py train        -> checkpoints <ckpt>/r/r5_<variant>_<heldout>_s<seed>.pt
    python ml/r5_extras.py eval         -> results/r_eval_r5.csv.gz (rows as ml/r_eval.py; eval_set = the held-out dataset)

Design (fixed in the pre-registration before any result): for each held-out dataset D in {DS30, DS31, DS32}, train on
the other five of DS28 to DS33 and evaluate on D. Deployed recipe, d = 8, from scratch, seeds 0, 1, 2. Early stopping on
an inner split: 20% of the training datasets' cell groups (drawn once per fold, seed 20261201), never on D.
Variants:
  base   dF/F only (one input)
  f0     second input = the recording's standardised ln F0, constant over time (F0 from data/preprocess_extras.py; mean and
         spread from the fold's training recordings)
  npil   second input = the neuropil trace as it enters the published dF/F: 0.8 * (neuropil - median) / F0 at 30 Hz.
         No noise is added to it (the added noise models photon noise of the cell's own ROI).
Noise on the dF/F input: the recipe's (training) and the five levels x five seeds of ml/eval.py (evaluation).
"""
import argparse
import csv
import gzip
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402
from datasets import load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from r_eval import GroupAcc  # noqa: E402

SIX = ("DS28", "DS29", "DS30", "DS31", "DS32", "DS33")
HELD = ("DS30", "DS31", "DS32")
VARIANTS = ("base", "f0", "npil")
DELAY = 8
EXTRAS = np.load(os.path.join(R.DEFAULT_PROC, "extras.npz"))


def fold_stores(held):
    """(train, inner validation, held-out) stores of one fold."""
    import json
    with open(os.path.join(R.DEFAULT_PROC, "manifest.json")) as f:
        man = json.load(f)
    by = {}
    for r in man["recordings"]:
        if r["ds"] in SIX and r["ds"] != held:
            by.setdefault(r["ds"], set()).add(r["group"])
    rng = np.random.default_rng(R.INNER_SEED)
    inner = set()
    for ds in sorted(by):
        g = sorted(by[ds])
        inner |= set(rng.choice(g, size=max(1, int(round(0.2 * len(g)))), replace=False).tolist())
    tr = load(lambda r: r["ds"] in SIX and r["ds"] != held and r["group"] not in inner)
    va = load(lambda r: r["ds"] in SIX and r["ds"] != held and r["group"] in inner)
    te = load(lambda r: r["ds"] == held)
    return tr, va, te


class Extra:
    """The second input channel of a store's recordings: flat tensor aligned with store.x."""

    def __init__(self, store, kind, mu=None, sd=None):
        dev = store.device
        self.kind = kind
        lf = np.array([np.log(float(EXTRAS["f0_%d" % r.i])) for r in store.recs])
        self.mu, self.sd = (float(lf.mean()), float(lf.std())) if mu is None else (mu, sd)
        if kind == "f0":
            parts = [np.full(r.n, (l - self.mu) / self.sd, np.float32) for r, l in zip(store.recs, lf)]
        else:
            parts = [EXTRAS["npil_%d" % r.i].astype(np.float32) for r in store.recs]
        self.flat = torch.from_numpy(np.concatenate(parts)).to(dev)
        self.by_rec = {r.i: (int(store.starts[k]), r.n) for k, r in enumerate(store.recs)}


class ExtraSampler(R.RSampler):
    def __init__(self, store, T, seed, extra):
        super().__init__(store, T, seed)
        self.extra = extra

    def rbatch(self, B, nu_lo, nu_hi, kind, rho=0.0):
        x, y, valid, nu, idx, pos = super().rbatch(B, nu_lo, nu_hi, kind, rho)
        return torch.stack([x, self.extra.flat[pos] * valid], -1), y, valid, nu, idx, pos


class WithExtra(torch.nn.Module):
    """core over (trace, extra channel), as a model over the trace and its recordings (for r_lib.r_predict)."""
    needs_rec = True

    def __init__(self, core, extra):
        super().__init__()
        self.core, self.extra = core, extra

    def forward(self, x, recs):
        e = torch.zeros_like(x)
        for j, r in enumerate(recs):
            a, n = self.extra.by_rec[r.i]
            e[j, :n] = self.extra.flat[a:a + n]
        return self.core(torch.stack([x, e], -1))


def path(v, held, seed):
    return os.path.join(R.CK, "r5_%s_%s_s%d.pt" % (v, held, seed))


def train():
    t0 = time.time()
    for held in HELD:
        tr, va, _ = fold_stores(held)
        print("fold %s: train %d recordings / %d groups, inner validation %d / %d" % (held, len(tr.recs), len({r.group for r in tr.recs}),
              len(va.recs), len({r.group for r in va.recs})), flush=True)
        for v in VARIANTS:
            ex_tr = Extra(tr, v) if v != "base" else None
            ex_va = Extra(va, v, ex_tr.mu, ex_tr.sd) if v != "base" else None
            for seed in (0, 1, 2):
                if os.path.exists(path(v, held, seed)):
                    continue
                cfg = dict(delay=DELAY, seed=seed)
                if v != "base":
                    cfg.update(n_in=2, sampler=lambda st, s, e=ex_tr: ExtraSampler(st, R.RECIPE["T"], s + 1, e),
                               score_fn=lambda m, e=ex_va: R.score(WithExtra(m, e), va, DELAY))
                m, info = R.train_r(cfg, tr, va)
                ck = dict(cfg=dict(delay=DELAY, seed=seed, n_in=1 if v == "base" else 2, variant=v, held=held,
                                   mu=ex_tr.mu if ex_tr else None, sd=ex_tr.sd if ex_tr else None), info=info,
                          state=R.core_of(m).state_dict(), delays=[DELAY])
                os.makedirs(R.CK, exist_ok=True)
                torch.save(ck, path(v, held, seed))
                print("r5_%s_%s_s%d trained: %d it, score %.4f, restarts %d (total %.0f s)" % (v, held, seed, info["iters"], info["best_score"],
                                                                                           info["restarts"], time.time() - t0), flush=True)
        del tr, va
        torch.cuda.empty_cache()


def evaluate(out):
    rows = []
    t0 = time.time()
    for held in HELD:
        _, _, te = fold_stores(held)
        models = {}
        for v in VARIANTS:
            for seed in (0, 1, 2):
                ck = torch.load(path(v, held, seed), map_location="cpu", weights_only=False)
                core = R.load_core(path(v, held, seed)).cuda().eval()
                models[(v, seed)] = core if v == "base" else WithExtra(core, Extra(te, v, ck["cfg"]["mu"], ck["cfg"]["sd"])).eval()
        for nu in LEVELS:
            level = "native" if nu is None else "nu%g" % nu
            accs = {k: GroupAcc(te, DELAY) for k in models}
            for s in range(1 if nu is None else N_SEEDS):
                for k, m in models.items():
                    accs[k].add(R.r_predict(m, te, nu, noise_seed_base=noise_base(s)))
            for (v, seed), acc in accs.items():
                rows += acc.rows(dict(variant="r5_" + v, seed=seed, eval_set=held, level=level, rho=0.0))
            print("%s %s done (%.0f s)" % (held, level, time.time() - t0), flush=True)
        del te
        torch.cuda.empty_cache()
    with gzip.open(out, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=R.FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote %d rows" % len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "eval"))
    ap.add_argument("--out", default=os.path.join(R.RES, "r_eval_r5.csv.gz"))
    a = ap.parse_args()
    train() if a.cmd == "train" else evaluate(a.out)
