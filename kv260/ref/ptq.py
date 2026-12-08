"""Phase 4: range analysis and post-training quantization of a trained GRU (validation split).

usage: python ptq.py <checkpoint.pt> [--tag NAME] [--ranges-only]
Writes results/phase4_ranges_<tag>.json and results/phase4_ptq_<tag>.csv.

All comparisons use one CPU evaluation (same noise realisation for the float and the fixed
model), so differences come from quantization only.
Labels: r_float [float-sim], r_fixed [fixed-sim].
"""
import argparse
import csv
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from datasets import add_noise, load  # noqa: E402
from metrics import group_metrics, summarize  # noqa: E402
from models import build  # noqa: E402
from fixed_gru import FixedGRU, Spec, from_torch  # noqa: E402
from fxp import Fmt  # noqa: E402

RES = os.path.join(HERE, "..", "results")
LEVELS = (None, 4.0, 8.0)
DELAY = 8


def noisy(store, nu, seed_base=1234):
    """List of (k, x) per recording, native or with noise added to reach `nu`."""
    out = []
    for k, r in enumerate(store.recs):
        if nu is not None and r.nu >= nu:
            continue
        a = int(store.starts[k])
        x = store.x[a:a + r.n]
        if nu is not None:
            g = torch.Generator().manual_seed(seed_base + 1000 * r.i + int(100 * nu))
            x = add_noise(x[None], torch.tensor([r.nu]), torch.tensor([float(nu)]), torch.randn(1, r.n, generator=g))[0]
        out.append((k, x.numpy()))
    return out


def batches(items, bs=64):
    items = sorted(items, key=lambda t: -len(t[1]))
    for i in range(0, len(items), bs):
        b = items[i:i + bs]
        T = max(len(x) for _, x in b)
        X = np.zeros((len(b), T), np.float32)
        for j, (_, x) in enumerate(b):
            X[j, :len(x)] = x
        yield b, X


def targets(store, k, kind):
    a = int(store.starts[k])
    return store.targets[kind][a:a + store.recs[k].n].numpy()


def float_preds(model, store, items, kind):
    out = []
    with torch.no_grad():
        for b, X in batches(items):
            Y = model(torch.from_numpy(X)).numpy()
            out += [(Y[j, :len(x)], targets(store, k, kind), k) for j, (k, x) in enumerate(b)]
    return out


def fixed_preds(fx, store, items, kind):
    out = []
    for b, X in batches(items):
        y = fx.out_float(fx.run(X))
        out += [(y[j, :len(x)], targets(store, k, kind), k) for j, (k, x) in enumerate(b)]
    return out


def ranges(model, cfg, store, levels=(None, 8.0)):
    """Max / high percentile of every signal the fixed-point formats must hold, per noise level."""
    sd = from_torch(model.state_dict())
    H = sd["W_hh"].shape[1]
    stats = {}
    for nu in levels:
        for b_items, X in batches(noisy(store, nu), 64):
            x = torch.from_numpy(X).double()
            T = x.shape[1]
            lens = torch.tensor([len(v) for _, v in b_items])
            ht = torch.zeros(X.shape[0], H, dtype=torch.float64)
            Wi, Wh = torch.from_numpy(sd["W_ih"]), torch.from_numpy(sd["W_hh"])
            b = torch.from_numpy(np.concatenate([(sd["b_ih"] + sd["b_hh"])[:2 * H], sd["b_ih"][2 * H:]]))
            bhn = torch.from_numpy(sd["b_hh"][2 * H:])
            for t in range(T):
                xh = x[:, t:t + 1] @ Wi.t()
                hh = ht @ Wh.t()
                ar, az = xh[:, :H] + hh[:, :H] + b[:H], xh[:, H:2 * H] + hh[:, H:2 * H] + b[H:2 * H]
                un = hh[:, 2 * H:] + bhn
                r = torch.sigmoid(ar)
                an = xh[:, 2 * H:] + b[2 * H:] + r * un
                n = torch.tanh(an)
                z = torch.sigmoid(az)
                ht = n + z * (ht - n)
                out = ht @ torch.from_numpy(sd["w_o"]) + float(sd["b_o"][0])
                for name, v in (("x", x[:, t]), ("a_r", ar), ("a_z", az), ("a_n", an), ("u", un), ("h", ht), ("o", out),
                                ("y", torch.nn.functional.softplus(out) if cfg["out"] == "softplus" else torch.relu(out))):
                    stats.setdefault(name, []).append(v[lens > t].abs().flatten())      # padded frames excluded
    out = {}
    for name, parts in stats.items():
        v = torch.cat(parts).numpy()
        out[name] = dict(max=float(v.max()), p999=float(np.quantile(v, 0.999)), p9999=float(np.quantile(v, 0.9999)))
    out["W_ih_max"] = float(np.abs(sd["W_ih"]).max())
    out["W_hh_max"] = float(np.abs(sd["W_hh"]).max())
    out["w_o_max"] = float(np.abs(sd["w_o"]).max())
    out["b_o"] = float(sd["b_o"][0])
    out["b_max"] = float(max(np.abs(sd["b_ih"]).max(), np.abs(sd["b_hh"]).max()))
    return out


def evaluate(store, items, preds, delay):
    return summarize(group_metrics(preds, store, delay))


def grid():
    """Weight bits x state bits. x 16 b, p 14 b, u 16 b, y 16 b stay fixed (wires, not memories)."""
    out = []
    for Wb in (16, 12, 10, 8):
        for A in (16, 12, 10, 8):
            G = min(A, 12)
            out.append(dict(w=Wb, h=A, hI=2, g=G, n_half=512))
    for Wb in (10, 8):                       # |h| < 1: one integer bit gives the state one more fraction bit
        for A in (10, 8):
            out.append(dict(w=Wb, h=A, hI=1, g=min(A, 12), n_half=512))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--ranges-only", action="store_true")
    ap.add_argument("--iw", type=int, default=None, help="integer bits of weights (default: fit to max)")
    ap.add_argument("--only", nargs="*", default=None, help="formats to run as w/h/hI, e.g. 12/12/2 10/10/1 (default: whole grid)")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    delay = c["delay"]
    kind = c["kind"]
    model = build(family=c["family"], H=c["H"], layers=c["layers"], front=c["front"], out=c["out"])
    model.load_state_dict(ck["state"])
    model.eval()
    sd = from_torch(model.state_dict())
    store = load(("val",), device="cpu")
    t0 = time.time()
    rg = ranges(model, c, store)
    json.dump(dict(cfg=c, ranges=rg), open(os.path.join(RES, "phase4_ranges_%s.json" % a.tag), "w"), indent=1)
    for k, v in rg.items():
        print("%-8s %s" % (k, ("max %.3f  p99.9 %.3f  p99.99 %.3f" % (v["max"], v["p999"], v["p9999"])) if isinstance(v, dict) else "%.3f" % v))
    print("ranges %.0f s" % (time.time() - t0))
    if a.ranges_only:
        return
    # weight format from the largest weight (saturation is counted by the fixed model anyway)
    mw = max(rg["W_ih_max"], rg["W_hh_max"], rg["w_o_max"])
    iw = a.iw if a.iw is not None else max(2, int(np.ceil(np.log2(mw))) + 1)
    float_r = {}
    data = {nu: noisy(store, nu) for nu in LEVELS}
    for nu in LEVELS:
        float_r[nu] = evaluate(store, data[nu], float_preds(model, store, data[nu], kind), delay)
    rows = []
    sel = grid()
    if a.only:
        want = {tuple(int(v) for v in f.split("/")) for f in a.only}
        sel = [g for g in sel if (g["w"], g["h"], g["hI"]) in want]
        assert len(sel) == len(want), "unknown format in --only"
    for gset in sel:
        s = Spec(x=Fmt(16, 6), w=Fmt(gset["w"], iw), h=Fmt(gset["h"], gset["hI"]), g=Fmt(gset["g"], 1, False), p=Fmt(14, 4), u=Fmt(16, 6),
                 y=Fmt(16, 4, False), n_half=gset["n_half"], out=c["out"])
        try:
            fx = FixedGRU(sd, s)
        except AssertionError as e:
            rows.append(dict(**gset, iw=iw, error=str(e)))
            continue
        row = dict(**gset, iw=iw)
        for nu in LEVELS:
            q = "native" if nu is None else "nu%g" % nu
            r = evaluate(store, data[nu], fixed_preds(fx, store, data[nu], kind), delay)
            row["r_%s" % q] = round(r["median_r"], 5)
            row["drop_%s" % q] = round(float_r[nu]["median_r"] - r["median_r"], 5)
        row.update({"sat_" + k: int(v[0]) for k, v in fx.sat.items()})
        row["acc_int_bits"] = fx.acc_report()["integer_bits"]
        rows.append(row)
        print(row, flush=True)
    print("float:", {("native" if nu is None else "nu%g" % nu): round(v["median_r"], 5) for nu, v in float_r.items()})
    keys = sorted({k for r in rows for k in r}, key=lambda k: ("error" in k, k))
    with open(os.path.join(RES, "phase4_ptq_%s.csv" % a.tag), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RES, "phase4_ptq_%s_float.json" % a.tag), "w") as f:
        json.dump(dict(cfg=c, median_r={("native" if nu is None else "nu%g" % nu): v["median_r"] for nu, v in float_r.items()}, iw=iw), f, indent=1)


if __name__ == "__main__":
    main()
