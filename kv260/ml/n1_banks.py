"""Phase N1: indicator and cell-type banks (PROMPT_FOLLOWUP.md section 4).

Groups (from the N0 inventory and ranking; XCaMP-Gf DS28 has 8 cell groups, too few for a bank: evaluation only):
  gcamp8        DS30 GCaMP8f, DS31 GCaMP8m, DS32 GCaMP8s                      leave-one-dataset-out, 3 folds
  interneurons  DS22, DS23 (OGB-1), DS24-27 (GCaMP6f), DS33 (mostly GCaMP8)    leave-one-dataset-out, 7 folds
  spinal        DS40 excitatory, DS41 inhibitory (GCaMP6s, spinal cord)         leave-one-dataset-out, 2 folds
  gcamp7f       DS29 only: split by cell group 70/15/15 (weaker evidence; flagged in every table)

Recipe, fixed before any N1 run (same as the Phase 3 fine-tunes of the deployed model; no per-group tuning):
  start from the deployed generalist S0 of the same seed (seeds 0, 1, 2); ml/spec_run.fit with iters 4000, lr 2e-3,
  batch 32 x 1024 frames, cosine schedule, noise nu uniform in [0, 9] never below native (as S0), early stopping every
  200 iterations (patience 6) on the mean median r over native and nu 2/4/6/8 of a validation part = 15% of the cell
  groups of every training dataset of the fold (never the held-out dataset); split seed 20261129.
Variants:
  a  full fine-tune (all parameters) on the group's training datasets
  b  shared core (`s2b`: biases, input affine, readout; 115 words), same data
  c  mixed: all parameters on EXC train plus the group's training datasets, each batch half EXC, half group
Evaluation (float [float-sim]; fixed point only for kept banks, later): every model on every external dataset and on
EXC validation, native + nu 2/4/6/8 with five noise seeds (ml/eval.py convention), per cell group, metrics averaged over
the noise seeds -> results/n1_eval.csv.gz (one row per model x cell group x level). The generalist S0 seeds 0-2 are
evaluated the same way (bank "generalist").

usage: python ml/n1_banks.py --group gcamp8 [--variants a b c] [--seeds 0 1 2] [--delay 2]
       python ml/n1_banks.py --generalist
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import ChunkSampler, load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics, predict  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from spec import SpecGRU  # noqa: E402
from spec_run import ARCH, CK3, fit  # noqa: E402

GROUPS = dict(gcamp8=["DS30", "DS31", "DS32"], interneurons=["DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS33"],
              spinal=["DS40", "DS41"], gcamp7f=["DS29"])
RECIPE = dict(iters=4000, lr=2e-3, eval_every=200, patience=6)
SPLIT_SEED, VAL_FRAC = 20261129, 0.15
CK = os.path.join(os.path.dirname(CK3), "n1")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "n1_eval.csv.gz")
MODELS = os.path.join(RES, "n1_models.jsonl")
FIELDS = ["model", "bank", "heldout", "variant", "seed", "eval_set", "level", "group", "ds", "r", "error", "bias", "rate",
          "n", "n_single", "single_mean", "n_burst", "burst_true", "burst_inferred"]


def manifest():
    return json.load(open(os.path.join(r"C:\Users\areeb\sagru-work\processed", "manifest.json")))["recordings"]


def split_groups(ds, man, parts):
    """Cell groups of dataset `ds` shuffled with a fixed seed and cut into fractions `parts` (sum 1)."""
    gs = sorted({r["group"] for r in man if r["ds"] == ds and r["split"] == "external"})
    rng = np.random.default_rng(SPLIT_SEED + int(ds[2:]))
    gs = [gs[i] for i in rng.permutation(len(gs))]
    out, a = [], 0
    for k, f in enumerate(parts):
        b = len(gs) if k == len(parts) - 1 else a + max(1, int(round(f * len(gs))))
        out.append(set(gs[a:b]))
        a = b
    return out


def folds(group, man):
    """[(heldout, train_groups, val_groups, test_groups)] as sets of cell-group ids."""
    dss = GROUPS[group]
    res = []
    if len(dss) == 1:
        tr, va, te = split_groups(dss[0], man, (0.70, 0.15, 0.15))
        return [(dss[0], tr, va, te)]
    for h in dss:
        tr, va = set(), set()
        for d in dss:
            if d == h:
                continue
            t, v = split_groups(d, man, (1 - VAL_FRAC, VAL_FRAC))
            tr |= t
            va |= v
        te = {r["group"] for r in man if r["ds"] == h and r["split"] == "external"}
        res.append((h, tr, va, te))
    return res


def by_groups(gs):
    return lambda r: r["split"] == "external" and r["group"] in gs


class MixSampler:
    """Half of every batch from EXC train, half from the group's training data (variant c)."""

    def __init__(self, exc, grp, seed):
        self.a, self.b = ChunkSampler(exc, 1024, seed=seed + 1), ChunkSampler(grp, 1024, seed=seed + 2)

    def batch(self, B, lo, hi, kind, delay=0, return_nu=False):
        x1 = self.a.batch(B // 2, lo, hi, kind, delay, return_nu)
        x2 = self.b.batch(B - B // 2, lo, hi, kind, delay, return_nu)
        return tuple(torch.cat([u, v], 0) for u, v in zip(x1, x2))


def init_model(seed):
    """Starting point of a bank: the EXC generalist at the bank's delay. d = 8: the deployed S0; other delays: the
    separate single-delay model of Phase N2 (ml/n2_multihead.py, sep<d>_s<seed>), converted to a SpecGRU; d = 5 and 7
    were trained later by the physics run with the same recipe (ckpt/r)."""
    if ARCH["delay"] == 8:
        return s0(seed)
    p = os.path.join(os.path.dirname(CK3), "n2", "sep%d_s%d.pt" % (ARCH["delay"], seed))
    if not os.path.exists(p):
        p = os.path.join(os.path.dirname(CK3), "r", "sep%d_s%d.pt" % (ARCH["delay"], seed))
    ck = torch.load(p, map_location="cpu", weights_only=False)
    st = dict(ck["state"])
    st["ro_w"], st["ro_b"] = st["ro_w"][:, 0].clone(), st["ro_b"][:1].clone()
    m = SpecGRU(ARCH["H"], 1, ARCH["out"])
    m.load_state_dict(st)
    return m


def s0(seed):
    m = SpecGRU(ARCH["H"], 1, ARCH["out"])
    m.load_state_dict(torch.load(os.path.join(CK3, "S0_s%d.pt" % seed), map_location="cpu", weights_only=False)["state"])
    return m


def done_models():
    if not os.path.exists(OUT):
        return set()
    with gzip.open(OUT, "rt", newline="") as f:
        return {r["model"] for r in csv.DictReader(f)}


def evaluate_all(model, meta, stores):
    """Every eval set, every level, five noise seeds; per cell group means over seeds; appended to OUT."""
    kind, delay = ARCH["kind"], ARCH["delay"]
    rows = []
    for sname, store in stores.items():
        for nu in LEVELS:
            acc = {}
            for s in range(1 if nu is None else N_SEEDS):
                with torch.no_grad():
                    preds = predict(model, store, nu, kind, delay, noise_seed_base=noise_base(s))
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
                rows.append(dict(meta, eval_set=sname, level="native" if nu is None else "nu%g" % nu, group=g, ds=a["ds"],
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=sorted(GROUPS))
    ap.add_argument("--variants", nargs="+", default=["a", "b", "c"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--generalist", action="store_true")
    ap.add_argument("--final", action="store_true", help="train the deployable bank on all datasets of the group (no evaluation)")
    ap.add_argument("--delay", type=int, default=8, help="output delay of the bank (frames); != 8 starts from N2's SEP model")
    a = ap.parse_args()
    ARCH["delay"] = a.delay                      # fit() and evaluate_all() read the shared ARCH dict
    bank = a.group if a.delay == 8 else "%s_d%d" % (a.group, a.delay)
    if a.final:
        man = manifest()
        tr, va = set(), set()
        for d in GROUPS[a.group]:
            t, v = split_groups(d, man, (1 - VAL_FRAC, VAL_FRAC))
            tr |= t
            va |= v
        train, val = load(by_groups(tr)), load(by_groups(va))
        exc_train = load(("train",)) if "c" in a.variants else None
        for v in a.variants:
            for seed in a.seeds:
                mid = "%s_all_%s_s%d" % (bank, v, seed)          # bank carries the delay suffix when delay != 8
                path = os.path.join(CK, mid + ".pt")
                if os.path.exists(path):
                    continue
                m = init_model(seed).cuda()                      # s0 at d = 8, N2's SEP model at other delays
                samp = MixSampler(exc_train, train, seed) if v == "c" else None
                info = fit(m, train, val, "all", spec="s2b" if v == "b" else "all", seed=seed, sampler=samp, **RECIPE)
                torch.save(dict(state=m.state_dict(), arch=ARCH, group=a.group, heldout="", variant=v, seed=seed,
                                train_groups=sorted(tr), val_groups=sorted(va), info=info), path)
                print("%s trained on all %s datasets: %d it, val score %.4f -> %.4f" % (mid, a.group, info["iters"],
                                                                                        info["start_score"], info["best_score"]))
        return
    os.makedirs(CK, exist_ok=True)
    man = manifest()
    stores = dict(external=load(("external",)), val=load(("val",)))
    done = done_models()
    t0 = time.time()
    if a.generalist:
        for seed in a.seeds:
            mid = "S0_s%d" % seed
            if mid not in done:
                evaluate_all(s0(seed).cuda().eval(), dict(model=mid, bank="generalist", heldout="", variant="", seed=seed), stores)
            print("%s evaluated (%.0f s)" % (mid, time.time() - t0), flush=True)
        return
    exc_train = load(("train",)) if "c" in a.variants else None
    for heldout, tr, va, te in folds(a.group, man):
        train, val = load(by_groups(tr)), load(by_groups(va))
        print("fold %s held out: train %d recs / %d groups, val %d recs / %d groups, test %d groups" % (
            heldout, len(train.recs), len(tr), len(val.recs), len(va), len(te)), flush=True)
        for v in a.variants:
            for seed in a.seeds:
                mid = "%s_%s_%s_s%d" % (bank, heldout, v, seed)
                path = os.path.join(CK, mid + ".pt")
                m = init_model(seed).cuda()
                if os.path.exists(path):
                    m.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["state"])
                else:
                    t1 = time.time()
                    samp = MixSampler(exc_train, train, seed) if v == "c" else None
                    info = fit(m, train, val, "all", spec="s2b" if v == "b" else "all", seed=seed, sampler=samp, **RECIPE)
                    torch.save(dict(state=m.state_dict(), arch=ARCH, group=a.group, heldout=heldout, variant=v, seed=seed,
                                    train_groups=sorted(tr), val_groups=sorted(va), test_groups=sorted(te), info=info), path)
                    with open(MODELS, "a") as f:
                        f.write(json.dumps(dict(model=mid, group=a.group, heldout=heldout, variant=v, seed=seed, recipe=RECIPE,
                                                n_train_groups=len(tr), n_val_groups=len(va), n_test_groups=len(te),
                                                seconds=round(time.time() - t1), **info)) + "\n")
                    print("  %s trained: %d it, val score %.4f -> %.4f (%.0f s)" % (
                        mid, info["iters"], info["start_score"], info["best_score"], time.time() - t1), flush=True)
                if mid not in done:
                    evaluate_all(m.eval(), dict(model=mid, bank=bank, heldout=heldout, variant=v, seed=seed), stores)
                    done.add(mid)
    print("group %s done in %.0f s" % (a.group, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
