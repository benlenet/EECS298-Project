"""Phase 4 nonlinearities: lookup tables of 256 / 1024 entries, piecewise-linear (8 / 16 segments) and hard
activations, on one trained model with the chosen formats (weights 12 bit, state <12,2>). Validation split.

Every variant is a half table with the same nearest-node lookup as the kernel (symmetry gives the other half):
  lut1024   512 entries per half (current kernel): sigmoid over |a| < 8, tanh over |a| < 4
  lut256    128 entries per half, same ranges
  pwl16/8   16 or 8 equal-width linear segments over the same ranges, end points exact, sampled on the
            512-entry grid (a PWL unit would see the input at finer resolution, so this slightly overstates its error)
  hard      hard sigmoid clamp(a/4 + 1/2, 0, 1) and hard tanh clamp(a, -1, 1), applied to a model trained with the
            smooth functions (no retraining: shows the cost of swapping the function, not of hard-trained models)
Drop = float model minus fixed model, median r over cell groups, same noise realisation. Label [fixed-sim].
Also: max |table - function| over the table range [analytic] and table bits.

usage: python act_compare.py <checkpoint.pt> --tag NAME   -> results/phase4_act_<tag>.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from datasets import load  # noqa: E402
from fixed_gru import FixedGRU, Spec, from_torch  # noqa: E402
from fxp import Fmt, from_float, to_float  # noqa: E402
from gen_luts import FUNCS, Table  # noqa: E402
from models import build  # noqa: E402
from ptq import LEVELS, evaluate, fixed_preds, float_preds, noisy  # noqa: E402

RES = os.path.join(HERE, "..", "results")


def pwl(f, rng, segs):
    xs = np.linspace(0, rng, segs + 1)
    ys = f(xs)
    return lambda a: np.interp(a, xs, ys)


HARD = {"sigmoid": lambda a: np.clip(a / 4 + 0.5, 0, 1), "tanh": lambda a: np.clip(a, -1, 1)}


class VarTable(Table):
    """A Table whose node values come from `g` instead of the exact function."""

    def __init__(self, func, rng, n_half, fmt, g=None):
        super().__init__(func, rng, n_half, fmt)
        if g is not None:
            self.data = from_float(g(np.arange(n_half) / float(1 << self.step_bits)), fmt)


def variants(spec):
    s_rng, t_rng = spec.sig_range, spec.tanh_range
    fs, ft = FUNCS["sigmoid"], FUNCS["tanh"]
    out = {
        "lut1024": (VarTable("sigmoid", s_rng, 512, spec.g), VarTable("tanh", t_rng, 512, spec.h)),
        "lut256": (VarTable("sigmoid", s_rng, 128, spec.g), VarTable("tanh", t_rng, 128, spec.h)),
    }
    for k in (16, 8):
        out["pwl%d" % k] = (VarTable("sigmoid", s_rng, 512, spec.g, pwl(fs, s_rng, k)), VarTable("tanh", t_rng, 512, spec.h, pwl(ft, t_rng, k)))
    out["hard"] = (VarTable("sigmoid", s_rng, 512, spec.g, HARD["sigmoid"]), VarTable("tanh", t_rng, 512, spec.h, HARD["tanh"]))
    return out


def table_error(tab, fn, fmt, rng):
    """max |lookup(a) - f(a)| for a on a fine grid over [0, rng + 1) (includes clamping beyond the range)."""
    a = np.linspace(0, rng + 1, 20001)
    f_in = 10
    raw = np.rint(a * (1 << f_in)).astype(np.int64)
    v = to_float(tab.data[tab.index(raw, f_in)], fmt.f)
    return float(np.abs(v - fn(a)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    model = build(family=c["family"], H=c["H"], layers=c["layers"], front=c["front"], out=c["out"])
    model.load_state_dict(ck["state"])
    model.eval()
    sd = from_torch(model.state_dict())
    mw = max(np.abs(sd["W_ih"]).max(), np.abs(sd["W_hh"]).max(), np.abs(sd["w_o"]).max())
    iw = max(2, int(np.ceil(np.log2(mw))) + 1)
    spec = Spec(x=Fmt(16, 6), w=Fmt(12, iw), h=Fmt(12, 2), g=Fmt(12, 1, False), p=Fmt(14, 4), u=Fmt(16, 6),
                y=Fmt(16, 4, False), n_half=512, out=c["out"])
    store = load(("val",), device="cpu")
    data = {nu: noisy(store, nu) for nu in LEVELS}
    float_r = {nu: evaluate(store, data[nu], float_preds(model, store, data[nu], c["kind"]), c["delay"]) for nu in LEVELS}
    rows = []
    for name, (sig, tanh) in variants(spec).items():
        fx = FixedGRU(sd, spec)
        fx.sig, fx.tanh = sig, tanh
        row = dict(model=a.tag, variant=name, iw=iw, sig_entries_half=sig.n, tanh_entries_half=tanh.n,
                   table_bits=sig.n * spec.g.W + tanh.n * spec.h.W,
                   sig_max_err=round(table_error(sig, FUNCS["sigmoid"], spec.g, spec.sig_range), 5),
                   tanh_max_err=round(table_error(tanh, FUNCS["tanh"], spec.h, spec.tanh_range), 5))
        for nu in LEVELS:
            q = "native" if nu is None else "nu%g" % nu
            r = evaluate(store, data[nu], fixed_preds(fx, store, data[nu], c["kind"]), c["delay"])
            row["r_" + q] = round(r["median_r"], 5)
            row["drop_" + q] = round(float_r[nu]["median_r"] - r["median_r"], 5)
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(RES, "phase4_act_%s.csv" % a.tag), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
