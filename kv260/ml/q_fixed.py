"""d = 5 run, Q3: number formats by range analysis, and fixed point [fixed-sim] against float on EXC validation.

    python ml/q_fixed.py ranges <base> [<base> ...]          e.g. g32d5 g48d5   -> results/q_fixed_formats.json
    python ml/q_fixed.py eval <base> [<base> ...] [--avg3 <base>] [--procs 3] [--noise-seeds 5] [--delay 5] [--out <file>]
                                                                              -> results/q_fixed.csv.gz

ranges: the pre-registered rule. For the three seeds of a model (<base>_s0..2) the float model runs on the EXC training
recordings at native noise and nu = 8 (noise seed 0). Integer bits (word lengths stay as deployed: w 12, p 14, u 16,
y 16 unsigned) = the smallest number such that at most 0.1% of the weights (W_ih with the input affine folded in, W_hh,
w_o; pooled over the seeds) and at most 0.01% of the values of p (the r, z and n pre-activations and the readout's
pre-activation), u (W_hn h + b_hn) and y (the output) fall outside the format's range. x <16,6>, state <12,2>, gates
<12,1> unsigned and the 512-entry half tables are as deployed.
eval: every model runs in float and through ref/fixed_gru.FixedGRU (its width's formats; the 16-unit models with the
deployed ml/n1_fixed.SPEC) on EXC validation, native + nu 2/4/6/8 with `--noise-seeds` noise seeds, same noise for both.
Rows as ml/r_eval.py, variant "<base>@float" / "<base>@fixed"; --avg3 adds the three seeds of <base> averaged.
Clipped weights are printed per model. Each finished job is kept in <work>/q_fixed_parts (a restart skips it).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
FORMATS = os.path.join(ROOT, "results", "q_fixed_formats.json")
W_FRAC, A_FRAC = 1e-3, 1e-4
IBITS = range(1, 12)


def folded(core):
    s = {k: v.double().cpu().numpy() for k, v in core.state_dict().items()}
    g, o = s["in_gain"], s["in_off"]
    return dict(W_ih=s["w_ih"] * g[None, :], W_hh=s["w_hh"], b_ih=s["b_ih"] + s["w_ih"] @ o, b_hh=s["b_hh"], w_o=s["ro_w"][:, 0], b_o=s["ro_b"])


def spec_for(base):
    from fxp import Fmt
    from fixed_gru import Spec
    from n1_fixed import SPEC
    if base.startswith("sep") or base.startswith("g16"):
        return SPEC
    f = json.load(open(FORMATS))[base]
    return Spec(x=Fmt(16, 6), w=Fmt(12, f["w"]), h=Fmt(12, 2), g=Fmt(12, 1, False), p=Fmt(14, f["p"]), u=Fmt(16, f["u"]),
                y=Fmt(16, f["y"], False), n_half=512, out="relu")


@torch.no_grad()
def internals(core, store, nu, noise_seed_base):
    """Counts of |value| >= 2^(I - 1) (signed p, u) and y >= 2^I (unsigned), and the totals."""
    import r_lib as R
    cnt = {k: np.zeros(len(IBITS), np.int64) for k in ("p", "u", "y")}
    tot = {k: 0 for k in cnt}
    order = sorted(range(len(store.recs)), key=lambda k: -store.recs[k].n)
    dev = store.device
    H = core.H
    for i in range(0, len(order), 32):
        ids = order[i:i + 32]
        if nu is not None:
            ids = [k for k in ids if store.recs[k].nu < nu]
            if not ids:
                continue
        L = [store.recs[k].n for k in ids]
        T = max(L)
        x = torch.zeros(len(ids), T, device=dev)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            x[j, :L[j]] = store.x[a:a + L[j]]
        valid = torch.arange(T, device=dev)[None] < torch.tensor(L, device=dev)[:, None]
        if nu is not None:
            base = torch.tensor([store.recs[k].nu for k in ids], device=dev)
            eps = torch.zeros(len(ids), T, device=dev)
            for j, k in enumerate(ids):
                g = torch.Generator(device=dev).manual_seed(noise_seed_base + 1000 * store.recs[k].i + int(100 * nu))
                eps[j, :L[j]] = torch.randn(L[j], generator=g, device=dev)
            x = R.add_noise_rho(x, base, torch.full_like(base, float(nu)), eps, valid, getattr(store, "fs", 30.0), 0.0)
        for a in range(0, T, 8192):
            xs = x[:, a:a + 8192]
            vs = valid[:, a:a + 8192].t()                                  # (t, B)
            f = (xs[..., None] * core.in_gain + core.in_off).permute(1, 0, 2).contiguous()
            h0 = core._h if a else f.new_zeros(1, f.shape[1], H)
            hs, _ = torch._VF.gru(f, h0, [core.w_ih, core.w_hh, core.b_ih, core.b_hh], True, 1, 0.0, False, False, False)
            hp = torch.cat([h0, hs[:-1]], 0)                                # h_{t-1}
            core._h = hs[-1:].contiguous()
            gi = f @ core.w_ih.t() + core.b_ih
            gh = hp @ core.w_hh.t() + core.b_hh
            a_rz = gi[..., :2 * H] + gh[..., :2 * H]
            u = gh[..., 2 * H:]
            r = torch.sigmoid(a_rz[..., :H])
            a_n = gi[..., 2 * H:] + r * u
            o = (hs @ core.ro_w + core.ro_b)[..., 0]
            y = torch.relu(o)
            m = vs[..., None]
            vals = {"p": [a_rz[m.expand_as(a_rz)], a_n[m.expand_as(a_n)], o[vs]], "u": [u[m.expand_as(u)]], "y": [y[vs]]}
            for k, lst in vals.items():
                v = torch.cat([z.reshape(-1) for z in lst]).abs()
                tot[k] += v.numel()
                for j, I in enumerate(IBITS):
                    thr = 2.0 ** (I - 1) if k != "y" else 2.0 ** I
                    cnt[k][j] += int((v >= thr).sum())
    return cnt, tot


def ranges(bases):
    import r_lib as R
    from datasets import load
    from eval import noise_base
    from q_lib import load as qload, model_path
    out = json.load(open(FORMATS)) if os.path.exists(FORMATS) else {}
    store = load(("train",))
    for base in bases:
        w = []
        cnt = {k: np.zeros(len(IBITS), np.int64) for k in ("p", "u", "y")}
        tot = {k: 0 for k in cnt}
        for s in (0, 1, 2):
            core = qload(model_path("%s_s%d" % (base, s)))[0].cuda().eval()
            sd = folded(core)
            w.append(np.concatenate([sd["W_ih"].ravel(), sd["W_hh"].ravel(), sd["w_o"].ravel()]))
            for nu in (None, 8.0):
                c, t = internals(core, store, nu, noise_base(0))
                for k in cnt:
                    cnt[k] += c[k]
                    tot[k] += t[k]
        w = np.abs(np.concatenate(w))
        res = {}
        frac_w = [float((w >= 2.0 ** (I - 1)).mean()) for I in IBITS]
        res["w"] = next(I for I, f in zip(IBITS, frac_w) if f <= W_FRAC)
        for k in ("p", "u", "y"):
            fr = cnt[k] / max(tot[k], 1)
            res[k] = next(I for I, f in zip(IBITS, fr) if f <= A_FRAC)
            res["frac_" + k] = {str(I): float(f) for I, f in zip(IBITS, fr)}
        res["frac_w"] = {str(I): f for I, f in zip(IBITS, frac_w)}
        res["max_abs_w"] = float(w.max())
        out[base] = res
        print("%s: integer bits w %d, p %d, u %d, y %d (max |w| %.3f); deployed: w 3, p 4, u 6, y 4"
              % (base, res["w"], res["p"], res["u"], res["y"], res["max_abs_w"]), flush=True)
    with open(FORMATS, "w") as f:
        json.dump(out, f, indent=1)


def build(bases):
    import r_lib as R
    from final_test import FixedModule
    from fixed_gru import FixedGRU
    from q_lib import load as qload, model_path
    out = {}
    for base in bases:
        spec = spec_for(base)
        for s in (0, 1, 2):
            n = "%s_s%d" % (base, s)
            core = qload(model_path(n))[0].cpu().eval()
            sd = folded(core)
            lim = (spec.w.hi + 0.5) / (1 << spec.w.f)
            w = np.concatenate([sd["W_ih"].ravel(), sd["W_hh"].ravel(), sd["w_o"].ravel()])
            out[n] = (core, FixedModule(FixedGRU(sd, spec)).eval(), int((np.abs(w) > lim).sum()), float(np.abs(w).max()))
    return out


def job(arg):
    nu, s, bases, avg, D = arg
    torch.set_num_threads(1)
    import r_lib as R
    from datasets import load
    from eval import noise_base
    from r_eval import GroupAcc
    ms = build(bases)
    st = load(("val",), device="cpu")
    tg = {k: st.targets[R.KIND][int(st.starts[k]):int(st.starts[k]) + st.recs[k].n].numpy() for k in range(len(st.recs))}
    rows = []
    for fi, fmt in enumerate(("float", "fixed")):
        P = {}
        for m in ms:
            with torch.no_grad():
                P[m] = {k: y for y, _, k in R.r_predict(ms[m][fi], st, nu, noise_seed_base=noise_base(s))}
        lev = "native" if nu is None else "nu%g" % nu
        for base in bases:
            for sd in (0, 1, 2):
                acc = GroupAcc(st, D)
                pr = P["%s_s%d" % (base, sd)]
                acc.add([(pr[k], tg[k], k) for k in sorted(pr)])
                rows += acc.rows(dict(variant="%s@%s" % (base, fmt), seed=sd, eval_set="val", level=lev, rho=0.0))
        for base in avg:
            al = R.align(P, [("%s_s%d" % (base, k), D, 1.0) for k in (0, 1, 2)], D)
            acc = GroupAcc(st, D)
            acc.add([(al[k], tg[k], k) for k in sorted(al)])
            rows += acc.rows(dict(variant="avg3_%s@%s" % (base, fmt), seed=0, eval_set="val", level=lev, rho=0.0))
    print("level %s noise seed %d done" % (nu, s), flush=True)
    return arg, rows


def evaluate(bases, avg, procs, n_seeds, D=5, out=None):
    import pandas as pd
    import r_lib as R
    for n, (_, _, nc, mx) in build(bases).items():
        print("%s: clipped weights %d (max |w| %.3f)" % (n, nc, mx), flush=True)
    jobs = [(None, 0, tuple(bases), tuple(avg), D)] + [(nu, s, tuple(bases), tuple(avg), D) for nu in (2.0, 4.0, 6.0, 8.0) for s in range(n_seeds)]
    parts = os.path.join(os.path.dirname(R.CKROOT), "q_fixed_parts")
    os.makedirs(parts, exist_ok=True)
    part = lambda j: os.path.join(parts, "%s_%s_%s_s%d%s.pkl" % ("-".join(j[2]), "-".join(j[3]) or "none", j[0], j[1], "" if j[4] == 5 else "_d%d" % j[4]))
    rows, todo = [], []
    for j in jobs:
        if os.path.exists(part(j)):
            rows += pd.read_pickle(part(j)).to_dict("records")
        else:
            todo.append(j)
    with Pool(procs) as p:
        for j, r in p.imap_unordered(job, todo):
            pd.DataFrame(r).to_pickle(part(j))
            rows += r
    d = pd.DataFrame(rows)
    d["single_mean"] = pd.to_numeric(d["single_mean"], errors="coerce")
    keys = ["variant", "seed", "eval_set", "level", "rho", "group", "ds"]
    g = d.groupby(keys).agg(r=("r", "mean"), error=("error", "mean"), bias=("bias", "mean"), rate=("rate", "first"), n=("n", "first"),
                            n_single=("n_single", "sum"), single_mean=("single_mean", "mean"), n_burst=("n_burst", "sum"),
                            burst_true=("burst_true", "sum"), burst_inferred=("burst_inferred", "sum")).reset_index()
    out = out or os.path.join(ROOT, "results", "q_fixed.csv.gz")
    g[R.FIELDS].to_csv(out, index=False)
    print("wrote %d rows -> %s" % (len(g), out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("ranges", "eval"))
    ap.add_argument("bases", nargs="+")
    ap.add_argument("--avg3", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--noise-seeds", type=int, default=5)
    ap.add_argument("--delay", type=int, default=5, help="output delay of every model given (frames)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.what == "ranges":
        ranges(a.bases)
    else:
        evaluate(a.bases, a.avg3, a.procs, a.noise_seeds, a.delay, a.out)


if __name__ == "__main__":
    main()
