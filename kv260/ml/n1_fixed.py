"""Phase N1 step 6: fixed point of candidate banks in the deployed kernel's formats [fixed-sim] against float [float-sim].

The kernel is compiled for one set of formats (hls/src/generated/banks_h16d8relu_w12h12.h): x <16,6>, weights <12,3>,
state <12,2>, gates <12,1> unsigned, p <14,4>, u <16,6>, y <16,4> unsigned, 1024-entry half tables, 40-bit accumulators
(19 fraction bits; the proven bound needs 9 integer bits). A bank must use exactly these (no refit of the weight
integer bits, which would change the kernel's shifts): weights beyond +-4 saturate, and that is counted here.
Every fold model (all seeds) of a candidate (bank, variant) runs in float and in fixed point on its held-out data
(LODO: the held-out dataset; gcamp7f: the test cell groups), native + nu 2/4/6/8, five noise seeds. Drop = float r -
fixed r per cell group (seed means), median over groups with a 95% bootstrap interval; gate: median drop <= 0.01.

usage: python ml/n1_fixed.py gcamp8:a gcamp8:b spinal:b ...  -> results/n1_fixed.csv (appended), printed summary
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
from datasets import load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from final_test import FixedModule  # noqa: E402
from fixed_gru import FixedGRU, Spec  # noqa: E402
from fxp import Fmt  # noqa: E402
from metrics import group_metrics, predict  # noqa: E402
from n1_banks import CK, folds, manifest  # noqa: E402
from spec import SpecGRU  # noqa: E402

SPEC = Spec(x=Fmt(16, 6), w=Fmt(12, 3), h=Fmt(12, 2), g=Fmt(12, 1, False), p=Fmt(14, 4), u=Fmt(16, 6), y=Fmt(16, 4, False),
            n_half=512, out="relu")
OUT = os.path.join(ROOT, "results", "n1_fixed.csv")


def arrays(state):
    """SpecGRU state -> float arrays with the input affine folded in (as ref/export_golden.spec_arrays)."""
    s = {k: v.double().cpu().numpy() for k, v in state.items()}
    g, o = float(s["in_gain"][0]), float(s["in_off"][0])
    return dict(W_ih=s["w_ih"] * g, W_hh=s["w_hh"], b_ih=s["b_ih"] + s["w_ih"][:, 0] * o, b_hh=s["b_hh"], w_o=s["ro_w"], b_o=s["ro_b"])


def clipped(sd):
    lim = (SPEC.w.hi + 0.5) / (1 << SPEC.w.f)
    w = np.concatenate([sd["W_ih"].ravel(), sd["W_hh"].ravel(), sd["w_o"].ravel()])
    return int((np.abs(w) > lim).sum()), float(np.abs(w).max())


def main():
    cands = [tuple(a.split(":")) for a in sys.argv[1:]]
    man = manifest()
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=["model", "bank", "variant", "seed", "heldout", "level", "group", "r_float", "r_fixed",
                                       "bias_float", "bias_fixed", "n_clipped_weights", "max_abs_weight", "acc_int_bits"])
    if new:
        w.writeheader()
    rng = np.random.default_rng(0)
    for bank, variant in cands:
        delay = int(bank.split("_d")[1]) if "_d" in bank else 8        # gcamp8_d4 -> 4-frame output delay
        drops = {"native": {}, "avg": {}}
        nclip, accb = [], []
        for heldout, _, _, te in folds(bank.split("_d")[0], man):     # gcamp8_d4 -> the gcamp8 folds
            store = load(lambda r: r["split"] == "external" and r["group"] in te)
            for seed in (0, 1, 2):
                mid = "%s_%s_%s_s%d" % (bank, heldout, variant, seed)
                ck = torch.load(os.path.join(CK, mid + ".pt"), map_location="cpu", weights_only=False)
                fl = SpecGRU(16, 1, "relu")
                fl.load_state_dict(ck["state"])
                sd = arrays(ck["state"])
                nc, mx = clipped(sd)
                fx = FixedGRU(sd, SPEC)
                ab = fx.acc_report()["integer_bits"]
                nclip.append(nc)
                accb.append(ab)
                res = {}
                for name, model in (("float", fl.cuda().eval()), ("fixed", FixedModule(fx).eval())):
                    for nu in LEVELS:
                        lv = "native" if nu is None else "nu%g" % nu
                        for s in range(1 if nu is None else N_SEEDS):
                            with torch.no_grad():
                                preds = predict(model, store, nu, "gauss", delay, noise_seed_base=noise_base(s))
                            for g in group_metrics(preds, store, delay):
                                res.setdefault((g["group"], lv, name), []).append((g["r"], g["bias"]))
                for (g, lv, name) in list(res):
                    if name != "float" or (g, lv, "fixed") not in res:
                        continue
                    rf = np.nanmean([a for a, _ in res[(g, lv, "float")]])
                    rx = np.nanmean([a for a, _ in res[(g, lv, "fixed")]])
                    w.writerow(dict(model=mid, bank=bank, variant=variant, seed=seed, heldout=heldout, level=lv, group=g,
                                    r_float=round(rf, 5), r_fixed=round(rx, 5),
                                    bias_float=round(np.nanmean([b for _, b in res[(g, lv, "float")]]), 4),
                                    bias_fixed=round(np.nanmean([b for _, b in res[(g, lv, "fixed")]]), 4),
                                    n_clipped_weights=nc, max_abs_weight=round(mx, 4), acc_int_bits=ab))
                    if lv == "native":
                        drops["native"].setdefault(g, []).append(rf - rx)
                    drops["avg"].setdefault(g, {}).setdefault(seed, []).append(rf - rx)
                fh.flush()
                print("  %s: clipped weights %d (max |w| %.3f), acc integer bits %d" % (mid, nc, mx, ab), flush=True)
        dn = np.array([np.mean(v) for v in drops["native"].values()])
        da = np.array([np.mean([np.mean(x) for x in v.values()]) for v in drops["avg"].values()])
        for lab, d in (("native", dn), ("avg over nu", da)):
            d = d[np.isfinite(d)]
            b = np.median(d[rng.integers(0, len(d), (10000, len(d)))], axis=1)
            print("%s %s: float - fixed r, %s: median %+.4f [%+.4f, %+.4f] over %d groups -> %s" % (
                bank, variant, lab, np.median(d), np.percentile(b, 2.5), np.percentile(b, 97.5), len(d),
                "OK (<= 0.01)" if np.median(d) <= 0.01 else "FAIL (> 0.01)"), flush=True)
        print("%s %s: models with clipped weights %d of %d; acc integer bits max %d (kernel has 21)" % (
            bank, variant, sum(1 for c in nclip if c), len(nclip), max(accb)), flush=True)
    fh.close()


if __name__ == "__main__":
    main()
