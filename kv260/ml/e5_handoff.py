"""Phase E5, hand-off after a switch to fast sampling (PROMPT_ENSEMBLE.md 7.1 step 3, hypothesis HE5).

Fixed before any result (EXPERIMENTS.md "Fourth round E5: hand-off protocol fixed before results"):
  data        GCaMP8 (DS30-32), leave one dataset out (ml/n1_banks.folds("gcamp8"): train / val / test cell groups),
              120 Hz files (data/preprocess_rates.py) paired with the 30 Hz files of the same recordings
  models      every variant: GRU H = 16 + 16 -> 1 ReLU readout (readout init N(0, 0.01), bias 0.018), output delay
              267 ms (32 frames at 120 Hz, 8 at 30 Hz), targets = Gaussian (sigma 50 ms) rate in spikes per 1/30 s
              (120 Hz targets x 4, so all variants share units)
    cold      input: dF/F at 120 Hz; zero state at the switch
    context   inputs: dF/F at 120 Hz + the 30 Hz experts' latest outputs held at 120 Hz (GCaMP8 bank of the fold,
              variant a, and the generalist S0, both run continuously on the 30 Hz trace of the same recording with
              their own noise draw at the same nu) + |bank - generalist|; zero state at the switch
    rate      inputs: dF/F at the current rate + the frame interval (1 at 30 Hz, 0.25 at 120 Hz); one model trained on
              sequences that switch from 30 Hz to 120 Hz at a random time (and on pure 30 / 120 Hz sequences, a
              quarter each); keeps its state across the switch (runs at 30 Hz for the 10 s before it)
  training    from scratch, Adam lr 5e-3, cosine schedule, 6,000 iterations, batch 32 sequences of 17 s, noise nu
              uniform in [0, 9] never below native (per-sqrt(Hz) rule at each rate), unscored = the first 267 ms of
              outputs, gradient clip 1.0, deployed loss_fn; early stopping every 500 iterations (patience 4) on the
              fold's validation groups with the evaluation metric below (native, nu 2, nu 4); dead-output restarts
              (max 4); seeds 0-2 (bank and generalist of the same seed as context)
  evaluation  the fold's held-out dataset; switches every 10 s from 10 s on (while 2.27 s of data remain); for each,
              the outputs in the first 2 s after the switch (each estimating the target 267 ms earlier); r per neuron
              over its pooled windows; native, nu 2, nu 4 (noise seed 0); references: the cold model run
              continuously on 120 Hz (warm, no switch) and the 30 Hz GCaMP8 bank on the same target times
  gate HE5    context forwarding beats cold start by >= 0.01 in median paired r (per neuron, mean over seeds; 95%
              bootstrap) in the first 2 s at native noise; the rate-aware model reported the same way
-> results/e5_handoff.csv.gz (per neuron x variant x level x seed), results/e5_handoff_summary.csv
usage: python ml/e5_handoff.py [--seeds 0 1 2] [--iters 6000]; python ml/e5_handoff.py --summary
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import add_noise, load  # noqa: E402
from eval import noise_base  # noqa: E402
from n1_banks import CK as CKN1, by_groups, folds, manifest, s0  # noqa: E402
from spec import SpecGRU  # noqa: E402
from train import loss_fn  # noqa: E402

RES = os.path.join(ROOT, "results")
P120 = r"C:\Users\areeb\sagru-work\processed_120"
CK = os.path.join(r"C:\Users\areeb\sagru-work\ckpt", "e5")
D120, D30, SEQ_S, PRE_S, WIN_S, EVERY_S = 32, 8, 17.0, 10.0, 2.0, 10.0
B, LR = 32, 5e-3
LEVELS = [None, 2.0, 4.0]


class FastGRU(nn.Module):
    CHUNK = 16384

    def __init__(self, nin, H=16):
        super().__init__()
        self.gru = nn.GRU(nin, H, batch_first=True)
        self.ro = nn.Linear(H, 1)
        nn.init.normal_(self.ro.weight, std=0.01)
        nn.init.constant_(self.ro.bias, 0.018)

    def forward(self, f, h0=None, ret_state=False):        # (B, T, nin) -> (B, T)
        outs = []
        for a in range(0, f.shape[1], self.CHUNK):
            h, h0 = self.gru(f[:, a:a + self.CHUNK].contiguous(), h0)
            outs.append(h)
        y = torch.relu(self.ro(torch.cat(outs, 1))[..., 0])
        return (y, h0) if ret_state else y


def bank30(h, seed):
    m = SpecGRU(16, 1, "relu")
    m.load_state_dict(torch.load(os.path.join(CKN1, "gcamp8_%s_a_s%d.pt" % (h, seed)), map_location="cpu", weights_only=False)["state"])
    return m.cuda().eval()


class Pair:
    """A 120 Hz store and the 30 Hz store of the same recordings, with the index map between them."""

    def __init__(self, groups):
        self.s120 = load(lambda r: r["split"] == "external" and r["group"] in groups, proc=P120, kinds=("gauss",))
        self.s30 = load(lambda r: r["split"] == "external" and r["group"] in groups, kinds=("gauss",))
        man = json.load(open(os.path.join(P120, "manifest.json")))["recordings"]
        i30 = {r["i"]: r["i30"] for r in man}
        k30 = {r.i: k for k, r in enumerate(self.s30.recs)}
        self.map = [k30[i30[r.i]] for r in self.s120.recs]

    def x(self, which, k):
        st = self.s120 if which == 120 else self.s30
        a = int(st.starts[k])
        return st.x[a:a + st.recs[k].n]

    def y(self, which, k):
        st = self.s120 if which == 120 else self.s30
        a = int(st.starts[k])
        return st.targets["gauss"][a:a + st.recs[k].n]


def noisy(x, nu0, nu, fs, gen):
    """x: (L,) on GPU -> noisy copy at level nu (unchanged if nu <= native)."""
    if nu is None or nu <= nu0:
        return x
    eps = torch.randn(len(x), generator=gen, device=x.device)
    return add_noise(x[None], torch.tensor([nu0], device=x.device), torch.tensor([float(nu)], device=x.device), eps[None], None, fs)[0]


def held_feats(ys, i0, n, r, j0):
    """ys: list of 30 Hz expert outputs covering 30 Hz frames [j0, j0 + len); -> (n, 3) context features for the
    120 Hz frames [i0, i0 + n): each expert's latest completed output (frame j usable once j <= i r - 1), and the
    absolute difference of the two."""
    jrel = np.floor((i0 + np.arange(n)) * r).astype(int) - 1 - j0
    out = []
    for y in ys:
        o = torch.zeros(n, device=y.device)
        ok = (jrel >= 0) & (jrel < len(y))
        idx = torch.from_numpy(np.nonzero(ok)[0]).to(y.device)
        o[idx] = y[torch.from_numpy(jrel[ok]).to(y.device)]
        out.append(o)
    return torch.stack([out[0], out[1], (out[0] - out[1]).abs()], -1)


def ratio(pair, k):
    k30 = pair.map[k]
    return (pair.s30.recs[k30].n - 1) / max(1, pair.s120.recs[k].n - 1)


def batch(pair, rng, variant, experts, gen, n_seq=B, nu_rng=(0.0, 9.0)):
    """n_seq training sequences -> (F (n, L, nin), Y (n, L), M (n, L)); the 30 Hz experts of 'context' run once on the
    padded batch of their 30 Hz windows (10 s of pre-roll before each 120 Hz window)."""
    seqs = [sample(pair, rng, variant, gen, nu_rng) for _ in range(n_seq)]
    if variant == "context":
        L30 = max(len(q["x30"]) for q in seqs)
        X30 = torch.zeros(n_seq, L30, device="cuda")
        for b_, q in enumerate(seqs):
            X30[b_, :len(q["x30"])] = q["x30"]
        with torch.no_grad():
            Ys = [m(X30) for m in experts]
        for b_, q in enumerate(seqs):
            cf = held_feats([Ys[0][b_, :len(q["x30"])], Ys[1][b_, :len(q["x30"])]], q["i0"], len(q["f"]), q["r"], q["j0"])
            q["f"] = torch.cat([q["f"], cf], -1)
    L = max(len(q["f"]) for q in seqs)
    nin = seqs[0]["f"].shape[1]
    F = torch.zeros(n_seq, L, nin, device="cuda")
    Y = torch.zeros(n_seq, L, device="cuda")
    M = torch.zeros(n_seq, L, dtype=torch.bool, device="cuda")
    for b_, q in enumerate(seqs):
        n = len(q["f"])
        F[b_, :n], Y[b_, :n], M[b_, :n] = q["f"], q["y"], q["m"]
    return F, Y, M


def sample(pair, rng, variant, gen, nu_rng=(0.0, 9.0)):
    """One training sequence -> dict(f (L, nin without context), y (L,), m (L,), and the 30 Hz window for context)."""
    st = pair.s120
    lens = np.array([r.n for r in st.recs])
    k = int(rng.choice(len(st.recs), p=lens / lens.sum()))
    rec = st.recs[k]
    nu = float(rng.uniform(*nu_rng))
    n = int(SEQ_S * 120)
    if variant != "rate":
        i0 = int(rng.integers(0, max(1, rec.n - n)))
        L = min(n, rec.n - i0)
        x = noisy(pair.x(120, k)[i0:i0 + L], rec.nu, nu, 120.0, gen)
        y = pair.y(120, k)[i0:i0 + L] * 4.0
        yt = torch.zeros(L, device=x.device)
        yt[D120:] = y[:L - D120]
        m = torch.zeros(L, dtype=torch.bool, device=x.device)
        m[D120:] = True
        q = dict(f=x[:, None], y=yt, m=m)
        if variant == "context":
            k30, r = pair.map[k], ratio(pair, k)
            j0 = max(0, int(np.floor(i0 * r)) - int(PRE_S * 30))
            j1 = min(pair.s30.recs[k30].n, int(np.ceil((i0 + L) * r)) + 1)
            q.update(x30=noisy(pair.x(30, k30)[j0:j1], pair.s30.recs[k30].nu, nu, 30.0, gen), i0=i0, j0=j0, r=r)
        return q
    # rate-aware: 30 Hz part then 120 Hz part (or pure), targets in 30 Hz units at the delay in time
    k30 = pair.map[k]
    n30 = pair.s30.recs[k30].n
    r = (n30 - 1) / max(1, rec.n - 1)
    u = rng.random()
    t_sw = 0.0 if u < 0.25 else (SEQ_S if u < 0.5 else float(rng.uniform(2.0, SEQ_S - 2.0)))
    i_start = int(rng.integers(0, max(1, rec.n - n)))
    j_start = int(np.floor(i_start * r))
    j_sw = j_start + int(round(t_sw * 30))
    i_sw = i_start + int(round(t_sw * 120))
    i_end = min(rec.n, i_start + n)
    j_sw = min(j_sw, n30)
    x30 = noisy(pair.x(30, k30)[j_start:j_sw], pair.s30.recs[k30].nu, nu, 30.0, gen) if j_sw > j_start else pair.x(30, k30)[:0]
    x120 = noisy(pair.x(120, k)[i_sw:i_end], rec.nu, nu, 120.0, gen) if i_end > i_sw else pair.x(120, k)[:0]
    f = torch.cat([torch.stack([x30, torch.ones_like(x30)], -1), torch.stack([x120, torch.full_like(x120, 0.25)], -1)], 0)
    y30, y120 = pair.y(30, k30), pair.y(120, k) * 4.0
    t30 = torch.arange(j_start, j_sw, device=f.device) - D30
    t120 = torch.arange(i_sw, i_end, device=f.device) - D120
    yt = torch.cat([torch.where(t30 >= 0, y30[t30.clamp(min=0)], torch.zeros_like(t30, dtype=torch.float32)),
                    torch.where(t120 >= 0, y120[t120.clamp(min=0)], torch.zeros_like(t120, dtype=torch.float32))])
    m = torch.cat([t30 >= j_start, t120 >= i_start])                 # delay-covered only
    return dict(f=f, y=yt, m=m)


def switch_r(model, pair, variant, nu, experts, seed_base):
    """{group: (preds, targets)} over the first 2 s after every switch."""
    res = {}
    for k, rec in enumerate(pair.s120.recs):
        gen = torch.Generator(device="cuda").manual_seed(seed_base + 1000 * rec.i + int(100 * (nu or 0)))
        x120 = noisy(pair.x(120, k), rec.nu, nu, 120.0, gen)          # same draws for every variant: x120, then x30
        k30 = pair.map[k]
        x30 = noisy(pair.x(30, k30), pair.s30.recs[k30].nu, nu, 30.0, gen)
        r = ratio(pair, k)
        y120 = pair.y(120, k) * 4.0
        n_w = int(WIN_S * 120)
        ts = [int(s * 120) for s in np.arange(EVERY_S, rec.n / 120 - WIN_S - 0.3, EVERY_S)]
        if not ts:
            continue
        P, T = [], []
        if variant == "warm":
            with torch.no_grad():
                y = model(x120[None, :, None])[0]
            for t in ts:
                P.append(y[t:t + n_w])
                T.append(y120[t - D120:t + n_w - D120])
        elif variant in ("cold", "context"):
            feats = []
            for t in ts:
                f = x120[t:t + n_w, None]
                if variant == "context":
                    if t == ts[0]:
                        with torch.no_grad():
                            ys_full = [m_(x30[None])[0] for m_ in experts]      # continuous, warm 30 Hz experts
                    f = torch.cat([f, held_feats(ys_full, t, n_w, r, 0)], -1)
                feats.append(f)
            with torch.no_grad():
                y = model(torch.stack(feats))
            for j, t in enumerate(ts):
                P.append(y[j])
                T.append(y120[t - D120:t + n_w - D120])
        elif variant == "rate":
            for t in ts:
                js = int(np.floor(t * r))
                j0 = max(0, js - int(PRE_S * 30))
                f = torch.cat([torch.stack([x30[j0:js], torch.ones(js - j0, device=x30.device)], -1),
                               torch.stack([x120[t:t + n_w], torch.full((n_w,), 0.25, device=x30.device)], -1)], 0)
                with torch.no_grad():
                    y = model(f[None])[0]
                P.append(y[js - j0:])
                T.append(y120[t - D120:t + n_w - D120])
        elif variant == "bank30":
            with torch.no_grad():
                y = experts[0](x30[None])[0]
            y30 = pair.y(30, k30)
            for t in ts:
                js = int(np.ceil(t * r))
                P.append(y[js:js + int(WIN_S * 30)])
                T.append(y30[js - D30:js + int(WIN_S * 30) - D30])
        g = res.setdefault(rec.group, ([], []))
        g[0].extend(p.cpu().numpy() for p in P)
        g[1].extend(t_.cpu().numpy() for t_ in T)
    out = {}
    for g, (P, T) in res.items():
        p, t = np.concatenate(P), np.concatenate(T)
        out[g] = float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else np.nan
    return out


def train(variant, pair_tr, pair_va, experts, seed, iters, log=print):
    nin = {"cold": 1, "context": 4, "rate": 2}[variant]
    var = float((pair_tr.s120.targets["gauss"] * 4.0).var())
    for attempt in range(4):
        torch.manual_seed(1000 + seed + 100 * attempt)
        m = FastGRU(nin).cuda()
        rng = np.random.default_rng(seed + 100 * attempt)
        gen = torch.Generator(device="cuda").manual_seed(seed + 100 * attempt)
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=LR * 0.03)
        best, state, bad = -1.0, None, 0
        for it in range(1, iters + 1):
            m.train()
            F, Y, M = batch(pair_tr, rng, variant, experts, gen)
            loss = loss_fn(m(F), Y, M, var, 0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
                sched.step()
            if it % min(500, iters) == 0:
                m.eval()
                sc = float(np.mean([np.nanmedian(list(switch_r(m, pair_va, variant, nu, experts, 777).values())) for nu in LEVELS]))
                if sc > best + 1e-4:
                    best, bad, state = sc, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
                else:
                    bad += 1
                if bad >= 4:
                    break
        if state is None or not np.isfinite(best):
            log("  %s seed %d: dead output, restart %d" % (variant, seed, attempt + 1))
            continue
        m.load_state_dict(state)
        return m.eval(), dict(iters=it, best=best, restarts=attempt)
    raise RuntimeError("dead after 4 restarts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.makedirs(CK, exist_ok=True)
    out = os.path.join(RES, "e5_handoff.csv.gz")
    new = not os.path.exists(out)
    fh = gzip.open(out, "at", newline="")
    w = csv.DictWriter(fh, fieldnames=["heldout", "seed", "variant", "level", "group", "r", "train_info"])
    if new:
        w.writeheader()
    man = manifest()
    for h, tr, va, te in folds("gcamp8", man):
        p_tr, p_va, p_te = Pair(tr), Pair(va), Pair(te)
        for seed in a.seeds:
            experts = [bank30(h, seed), s0(seed).cuda().eval()]
            models = {}
            for variant in ("cold", "context", "rate"):
                path = os.path.join(CK, "%s_%s_s%d.pt" % (variant, h, seed))
                t0 = time.time()
                if os.path.exists(path):
                    ck = torch.load(path, map_location="cuda", weights_only=False)
                    m = FastGRU({"cold": 1, "context": 4, "rate": 2}[variant]).cuda()
                    m.load_state_dict(ck["state"])
                    info = ck["info"]
                else:
                    m, info = train(variant, p_tr, p_va, experts, seed, a.iters)
                    torch.save(dict(state=m.state_dict(), info=info), path)
                models[variant] = (m.eval(), info)
                print("%s %s seed %d: %s (%.0f s)" % (h, variant, seed, info, time.time() - t0), flush=True)
            for nu in LEVELS:
                lv = "native" if nu is None else "nu%g" % nu
                runs = [("cold", models["cold"][0]), ("context", models["context"][0]), ("rate", models["rate"][0]),
                        ("warm", models["cold"][0]), ("bank30", None)]
                for variant, m in runs:
                    rs = switch_r(m, p_te, variant, nu, experts, noise_base(0))
                    info = json.dumps(models[variant][1]) if variant in models else ""
                    for g, r in rs.items():
                        w.writerow(dict(heldout=h, seed=seed, variant=variant, level=lv, group=g, r=round(r, 5) if r == r else "", train_info=info))
                fh.flush()
            print("%s seed %d evaluated" % (h, seed), flush=True)
    fh.close()
    summary()


def summary():
    d = pd.read_csv(os.path.join(RES, "e5_handoff.csv.gz"))
    g = d.groupby(["variant", "level", "group"]).r.mean().unstack("variant")
    rng = np.random.default_rng(0)
    rows = []
    for lv in ["native", "nu2", "nu4"]:
        x = g.xs(lv, level="level")
        for v in ("context", "rate", "warm", "bank30"):
            if v not in x:
                continue
            dd = (x[v] - x["cold"]).dropna().values
            bs = np.median(dd[rng.integers(0, len(dd), (10000, len(dd)))], axis=1)
            rows.append(dict(level=lv, variant=v, vs="cold", n=len(dd), r_cold=round(float(x["cold"].median()), 4), r=round(float(x[v].median()), 4),
                             dr=round(float(np.median(dd)), 4), lo=round(float(np.percentile(bs, 2.5)), 4), hi=round(float(np.percentile(bs, 97.5)), 4),
                             gate=("PASS" if np.median(dd) >= 0.01 else "FAIL") if (v == "context" and lv == "native") else ""))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "e5_handoff_summary.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
