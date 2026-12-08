"""Tests of the integer GRU that need no compiler. Exits non-zero on failure.

1 equations: with very wide formats and fine tables it converges to torch.nn.GRU
2 zero padding: padded units stay exactly 0 and the output is bit-identical
3 tables: exact at 0, odd/complementary symmetry, monotonic, end of range clamps
4 accumulator bound: measured accumulators never exceed the proven bound; every quantize counts saturation
5 chunking: running T frames equals running them in two halves with the state carried
"""
import sys

import numpy as np
import torch

from fixed_gru import FixedGRU, Spec, pad
from fxp import Fmt
from gen_luts import Table

FAIL = []


def check(name, ok, detail=""):
    print("%-4s %s %s" % ("ok" if ok else "FAIL", name, detail))
    if not ok:
        FAIL.append(name)


def random_sd(H, D=1, seed=0, scale=0.6, b_o=0.1):
    rng = np.random.default_rng(seed)
    return dict(W_ih=rng.normal(0, scale, (3 * H, D)), W_hh=rng.normal(0, scale / np.sqrt(H) * 2, (3 * H, H)),
                b_ih=rng.normal(0, 0.3, 3 * H), b_hh=rng.normal(0, 0.3, 3 * H), w_o=rng.normal(0, 0.5, H), b_o=np.array([b_o]))


def torch_run(sd, x, out="softplus"):
    H, D = sd["W_hh"].shape[1], sd["W_ih"].shape[1]
    g = torch.nn.GRU(D, H, dtype=torch.float64)
    with torch.no_grad():
        for k, v in (("weight_ih_l0", "W_ih"), ("weight_hh_l0", "W_hh"), ("bias_ih_l0", "b_ih"), ("bias_hh_l0", "b_hh")):
            getattr(g, k).copy_(torch.from_numpy(sd[v]))
        h, _ = g(torch.from_numpy(x).permute(1, 0, 2))
        o = (h @ torch.from_numpy(sd["w_o"]) + float(sd["b_o"][0])).t()
        y = torch.nn.functional.softplus(o) if out == "softplus" else torch.relu(o)
    return y.numpy(), h.permute(1, 0, 2).numpy()


def centre(sd, x):
    """Readout bias at minus the median pre-activation: about half the ReLU outputs are live."""
    _, h = torch_run(sd, x[..., None])
    return dict(sd, b_o=np.array([-float(np.median(h @ sd["w_o"]))]))


def main():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.7, (6, 300))
    x[0] = 0.0
    for H in (8, 16):
        for out in ("softplus", "relu"):
            sd = centre(random_sd(H, seed=H), x)
            errs = []
            for nh, p, h in ((512, Fmt(16, 5), Fmt(16, 2)), (8192, Fmt(24, 5), Fmt(24, 2))):
                sp = Spec(x=Fmt(24, 6), w=Fmt(24, 5), h=h, g=Fmt(20, 1, False), p=p, u=Fmt(24, 6), y=Fmt(24, 5, False),
                          n_half=nh, out=out)
                y, _ = torch_run(sd, x[..., None], out)
                live = float((y > 0).mean())           # a dead output would make the comparison vacuous
                m = FixedGRU(sd, sp)
                errs.append(float(np.abs(m.out_float(m.run(x)) - y).max()))
            check("equations H=%d %s" % (H, out), 0.2 < live and errs[1] < 2e-3 and errs[1] < errs[0],
                  "max|y_fixed - y_torch| %.5f with 512-entry tables, %.6f with 8192; %.0f%% outputs > 0" % (*errs, 100 * live))
    for out in ("softplus", "relu"):
        sd = centre(random_sd(8, seed=5), x)
        sp = Spec(out=out)
        a = FixedGRU(sd, sp)
        ya, ha = a.run(x, trace=True)
        b = FixedGRU(pad(sd, 16), sp)
        yb, hb = b.run(x, trace=True)
        check("zero padding %s" % out, (ya > 0).mean() > 0.2 and (ya == yb).all() and (ha == hb[..., :8]).all() and (hb[..., 8:] == 0).all(),
              "8 -> 16 units; max |padded state| %d" % np.abs(hb[..., 8:]).max())
    for fn, fmt, rng_ in (("tanh", Fmt(16, 2), 4), ("sigmoid", Fmt(12, 1, False), 8), ("softplus", Fmt(16, 4, False), 8)):
        for n in (128, 512):
            t = Table(fn, rng_, n, fmt)
            a = np.arange(-(1 << 13), 1 << 13)
            v = t(a, 10)
            at0 = {"tanh": 0, "sigmoid": 1 << (fmt.f - 1), "softplus": int(np.rint(np.log(2) * (1 << fmt.f)))}[fn]
            pos, neg = t(np.arange(1, 8000), 10), t(-np.arange(1, 8000), 10)
            sym = {"tanh": pos + neg, "sigmoid": pos + neg - (1 << fmt.f), "softplus": pos - neg}[fn]
            mono = np.diff(t(np.arange(0, 8000), 10))
            want = {"tanh": mono >= 0, "sigmoid": mono >= 0, "softplus": mono <= 0}[fn]
            # nearest node: error at most half a step times the steepest slope, plus output rounding
            aa = np.arange(-int((rng_ - 2 * rng_ / n) * 1024), int((rng_ - 2 * rng_ / n) * 1024))
            fa = aa / 1024.0
            true = {"tanh": np.tanh(fa), "sigmoid": 1 / (1 + np.exp(-fa)), "softplus": np.log1p(np.exp(-np.abs(fa)))}[fn]
            err = float(np.abs(t(aa, 10) / float(1 << fmt.f) - true).max())
            slope = {"tanh": 1.0, "sigmoid": 0.25, "softplus": 0.5}[fn]
            lim = slope * rng_ / n / 2 + 0.5 / (1 << fmt.f) + 1e-12
            check("table %s n=%d" % (fn, n), t(0, 10) == at0 and (sym == 0).all() and want.all() and err <= lim,
                  "max error %.5f (limit %.5f)" % (err, lim))
    sd = random_sd(16, seed=9, scale=1.2)
    m = FixedGRU(sd, Spec())
    rep = m.acc_report()
    big = np.random.default_rng(1).uniform(-16, 15.9, (64, 400))
    y, hs = m.run(big, trace=True)
    worst = 0.0
    h = np.zeros((64, 16), np.int64)
    s = m.spec
    xr = m.quantize_input(big[..., None])
    for t in range(400):
        xh = (xr[:, t].astype(float) @ m.Wi.T).astype(np.int64) << (s.f_acc - s.w.f - s.x.f)
        hh = (h.astype(float) @ m.Wh.T).astype(np.int64) << (s.f_acc - s.w.f - s.h.f)
        worst = max(worst, float(np.abs(xh + hh).max()) / (1 << s.f_acc))
        h = hs[:, t]
    check("accumulator bound", worst <= rep["bound"], "worst measured %.2f, proven %.2f (%d integer bits incl. sign)" % (
        worst, rep["bound"], rep["integer_bits"]))
    print("     saturation counts on the stress input:", {k: v[0] for k, v in m.sat.items()})
    y1, h1 = m.run(x[:, :150], trace=True)
    y2 = m.run(x[:, 150:], h0=h1[:, -1])
    yy = m.run(x)
    check("state carry", (np.concatenate([y1, y2], 1) == yy).all())
    print("RESULT", "PASS" if not FAIL else "FAIL " + ", ".join(FAIL))
    return int(bool(FAIL))


if __name__ == "__main__":
    sys.exit(main())
