"""Phase E0 item 2 (PROMPT_ENSEMBLE.md): the C3b candidates re-evaluated in fixed point, no retraining.

Every C3b fine-tune (cnt1, cnt3, bur1, bur3; generalist seeds 0-2 on EXC validation, GCaMP8 fold models on their held-out
dataset) and its paired reference (S0 seeds 0-2; the N1 GCaMP8 bank, variant a, same fold and seed) runs through the
bit-exact integer model in the deployed formats (ml/n1_fixed.SPEC, ref/fixed_gru.FixedGRU), with the same evaluation as
ml/n1_banks.evaluate_all: native + nu 2/4/6/8, five noise seeds, r / error / bias and the N0 event counts per cell group.
The C3b gate is then applied unchanged by `python ml/c3b_summary.py --fixed`.
usage: python ml/e0_c3b_fixed.py --part generalist|DS30|DS31|DS32 [...]  -> results/e0_c3b_fixed_<part>.csv.gz
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
import n1_banks  # noqa: E402
from c3b_counts import CK as CK3B  # noqa: E402
from datasets import load  # noqa: E402
from final_test import FixedModule  # noqa: E402
from fixed_gru import FixedGRU  # noqa: E402
from n1_banks import CK as CKN1, by_groups, evaluate_all, folds, manifest, s0  # noqa: E402
from n1_fixed import SPEC, arrays, clipped  # noqa: E402

TAGS = ("cnt1", "cnt3", "bur1", "bur3")


def fixed(state):
    sd = arrays(state)
    nc, mx = clipped(sd)
    return FixedModule(FixedGRU(sd, SPEC)).eval(), nc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", required=True)
    a = ap.parse_args()
    for part in a.part:
        n1_banks.OUT = os.path.join(ROOT, "results", "e0_c3b_fixed_%s.csv.gz" % part)
        if part == "generalist":
            stores = dict(val=load(("val",)))
            jobs = [("S0_s%d" % s, s0(s).state_dict(), s) for s in (0, 1, 2)]
            jobs += [("c3b_gen_%s_s%d" % (t, s), None, s) for t in TAGS for s in (0, 1, 2)]
        else:
            man = manifest()
            te = [f[3] for f in folds("gcamp8", man) if f[0] == part][0]
            stores = dict(external=load(by_groups(te)))
            jobs = [("gcamp8_%s_a_s%d" % (part, s), torch.load(os.path.join(CKN1, "gcamp8_%s_a_s%d.pt" % (part, s)), map_location="cpu",
                                                               weights_only=False)["state"], s) for s in (0, 1, 2)]
            jobs += [("c3b_gcamp8_%s_%s_s%d" % (part, t, s), None, s) for t in TAGS for s in (0, 1, 2)]
        for mid, state, seed in jobs:
            if state is None:
                state = torch.load(os.path.join(CK3B, mid + ".pt"), map_location="cpu", weights_only=False)["state"]
            model, nc = fixed({k: v.cpu() for k, v in state.items()})
            evaluate_all(model, dict(model=mid, bank="fixed", heldout="" if part == "generalist" else part, variant="fixed", seed=seed), stores)
            print("%s fixed point done (clipped weights %d)" % (mid, nc), flush=True)


if __name__ == "__main__":
    main()
