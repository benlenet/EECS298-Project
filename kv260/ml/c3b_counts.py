"""Phase C3b (user addition to PROMPT_META.md): burst calibration with a count-preserving loss.

Fixed before any run:
  loss     ml/train.loss_fn (MSE / var + 0.5 (1 - r)) + lambda * count term; count term = mean over window lengths
           3, 10, 30 frames (100, 333, 1000 ms) of the MSE between predicted and target sums over non-overlapping
           windows that lie fully inside the scored mask, each divided by the variance of target window sums on the
           training data (so the three scales weigh alike). The target is the smoothed spike train (sums ~ counts).
           lambda in {1, 3} (variants cnt1, cnt3).
  training fine-tune from the deployed model of the same seed (generalist: S0 seed s on EXC train, early-stopping-free;
           GCaMP8: from S0 seed s on each leave-one-dataset-out fold's training data, as the N1 bank), Phase 3
           fine-tune settings (Adam lr 2e-3, cosine schedule, batch 32 x 1024, noise nu 0-9 never below native), a FIXED
           4,000 iterations and the final model (early stopping on r could discard the calibration the term is for);
           seeds 0, 1, 2; deployed topology and formats (H = 16, d = 8, ReLU).
  evaluation  generalist: EXC validation; GCaMP8: each fold's held-out dataset; native + nu 2/4/6/8, five noise seeds,
           float, rows -> results/c3b_eval.csv.gz (N1 format: r, error, bias, isolated-spike and burst counts).
           Paired against the deployed bank of the same seed: S0 (generalist) and gcamp8 a (results/n1_eval.csv.gz).
  gate     burst count bias within +-10% and isolated-spike count within +-10% (i.e. 0.9 to 1.1), median r loss
           <= 0.005 at native noise and <= 0.01 averaged over noise; then export and fixed-point check (<= 0.01).
Variant "bur" (--loss bur, added after the cnt variant failed to move the burst bias, defined before its run): the
           count term is replaced by (sum inferred / sum true over bursts - the same over isolated single spikes)^2 per
           batch, events found on the batch's ground-truth spikes with the N0 definitions, inferred = delay-aligned
           prediction summed over +-10 frames; zero when a batch has no burst or no isolated spike; lambda 1 and 3.
usage: python ml/c3b_counts.py --target generalist|gcamp8 --lam 1 3 [--loss cnt|bur]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import n1_banks  # noqa: E402
from datasets import ChunkSampler, load  # noqa: E402
from n1_banks import by_groups, done_models, evaluate_all, folds, manifest, s0  # noqa: E402
from train import loss_fn  # noqa: E402

CK = os.path.join(r"C:\Users\areeb\sagru-work\ckpt", "c3b")
WINS = (3, 10, 30)
ITERS, LR, B, T = 4000, 2e-3, 32, 1024
n1_banks.OUT = os.path.join(ROOT, "results", "c3b_eval.csv.gz")


def win_sums(z, mask, w):
    """Sums over non-overlapping windows of length w that lie fully inside the mask: (B, T) -> (B, T // w), valid."""
    n = (z.shape[1] // w) * w
    s = (z[:, :n] * mask[:, :n]).reshape(z.shape[0], -1, w).sum(-1)
    full = mask[:, :n].reshape(z.shape[0], -1, w).all(-1)
    return s, full


def count_var(store, kind="gauss"):
    """Variance of target window sums per scale on the training data (fixed normalizers)."""
    y = store.targets[kind].cpu().numpy()
    return {w: float(np.var(y[:(len(y) // w) * w].reshape(-1, w).sum(1))) for w in WINS}


def spans(spk, lo, hi):
    """Isolated single spikes and bursts in one row of binned spikes (N0 definitions, ml/n0_eval.events):
    -> list of (first frame, last frame, true count, is_burst)."""
    f = np.nonzero(spk > 0)[0]
    out = []
    if len(f) == 0:
        return out
    cl, cur = [], [f[0]]
    for a in f[1:]:
        if a - cur[-1] <= 3:
            cur.append(a)
        else:
            cl.append(cur)
            cur = [a]
    cl.append(cur)
    for i, c in enumerate(cl):
        a, b = c[0], c[-1]
        if a - 15 < lo or b + 15 >= hi:
            continue
        if (i > 0 and a - cl[i - 1][-1] <= 15) or (i + 1 < len(cl) and cl[i + 1][0] - b <= 15):
            continue
        true = float(spk[a:b + 1].sum())
        if len(c) == 1 and true == 1:
            out.append((a, b, 1.0, False))
        else:
            cs = np.concatenate([[0.0], np.cumsum(spk[a:b + 1])])
            w3 = max(cs[j + 3] - cs[j] for j in range(0, max(1, b - a - 1))) if b - a + 1 >= 3 else cs[-1]
            if w3 >= 3:
                out.append((a, b, true, True))
    return out


class SpikeSampler(ChunkSampler):
    """ChunkSampler.batch that also returns the binned spikes at the input frames (undelayed)."""

    def batch_spikes(self, B, lo, hi, kind, delay=0):
        st, T = self.st, self.T
        idx = torch.from_numpy(self.cpu.choice(len(st.recs), size=B, p=self.p)).to(st.device)
        L = st.lens[idx]
        maxoff = torch.clamp(L - T, min=0).float()
        off = (torch.rand(B, generator=self.g, device=st.device) * (maxoff + 1)).long()
        t = torch.arange(T, device=st.device)[None] + off[:, None]
        valid = t < L[:, None]
        pos = st.starts[idx][:, None] + torch.minimum(t, L[:, None] - 1)
        x = st.x[pos] * valid
        tp = st.starts[idx][:, None] + torch.clamp(t - delay, min=0)
        y = torch.where(valid & (t >= delay), st.targets[kind][tp], torch.zeros((), device=st.device))
        mask = valid & (t >= delay)
        spk = st.s[pos] * valid
        lo_t = torch.full((B,), float(lo), device=st.device)
        tgt_nu = lo_t + torch.rand(B, generator=self.g, device=st.device) * (hi - lo)
        base = st.nu[idx]
        eps = torch.randn(B, T, generator=self.g, device=st.device)
        from datasets import add_noise
        x = add_noise(x, base, torch.maximum(tgt_nu, base), eps, valid)
        return x, y, mask, spk


def burst_term(pred, spk, delay=8):
    """(sum inferred / sum true over bursts - same over isolated spikes)^2 for one batch; 0 if either is absent."""
    sk = spk.detach().cpu().numpy()
    T = pred.shape[1]
    rows, lo_i, hi_i, true, kind = [], [], [], [], []
    for r in range(pred.shape[0]):
        for a, b, tr, burst in spans(sk[r], 96, T - delay - 11):
            rows.append(r)
            lo_i.append(a + delay - 10)
            hi_i.append(b + delay + 11)          # exclusive
            true.append(tr)
            kind.append(burst)
    kind = np.array(kind, bool)
    if not kind.any() or kind.all():
        return pred.sum() * 0.0
    cp = torch.nn.functional.pad(torch.cumsum(pred, 1), (1, 0))
    rr = torch.tensor(rows, device=pred.device)
    v = cp[rr, torch.tensor(hi_i, device=pred.device)] - cp[rr, torch.tensor(lo_i, device=pred.device)]
    kt = torch.tensor(kind, device=pred.device)
    true = np.array(true)
    rb = v[kt].sum() / float(true[kind].sum())
    ri = v[~kt].sum() / float(true[~kind].sum())
    return (rb - ri) ** 2


def train(m, train_store, seed, lam, log, loss_kind="cnt"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m.set_trainable("all")
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR * 0.03)
    samp = (SpikeSampler if loss_kind == "bur" else ChunkSampler)(train_store, T, seed=seed + 1)
    var = float(train_store.targets["gauss"].var())
    cvar = count_var(train_store)
    hist = []
    for it in range(1, ITERS + 1):
        m.train()
        if loss_kind == "bur":
            x, y, mask, spk = samp.batch_spikes(B, 0.0, 9.0, "gauss", 8)
        else:
            x, y, mask = samp.batch(B, 0.0, 9.0, "gauss", 8)
        mask = mask.clone()
        mask[:, :96] = False
        pred = m(x)
        base = loss_fn(pred, y, mask, var, 0.5)
        if loss_kind == "bur":
            cnt = burst_term(pred, spk) * len(WINS)
        else:
            cnt = 0.0
            mf = mask.float()
            for w in WINS:
                sp, full = win_sums(pred, mf, w)
                st, _ = win_sums(y, mf, w)
                cnt = cnt + (((sp - st) ** 2) * full).sum() / full.sum().clamp(min=1) / cvar[w]
        loss = base + lam * cnt / len(WINS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):
            opt.step()
            sched.step()
        if it % 500 == 0:
            hist.append((it, float(base), float(cnt / len(WINS))))
    log("    loss trace (it, base, count): %s" % ["%d %.3f %.3f" % h for h in hist])
    return dict(iters=ITERS, lam=lam, trace=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["generalist", "gcamp8"], required=True)
    ap.add_argument("--lam", nargs="+", type=float, default=[1.0, 3.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--loss", choices=["cnt", "bur"], default="cnt", help="cnt: window-count MSE; bur: burst-vs-isolated ratio term")
    a = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    done = done_models()
    t0 = time.time()
    if a.target == "generalist":
        jobs = [("", load(("train",)), dict(val=load(("val",))))]
    else:
        man = manifest()
        jobs = []
        for h, tr, va, te in folds("gcamp8", man):
            jobs.append((h, load(by_groups(tr)), dict(external=load(by_groups(te)))))   # same training data as the N1 bank
    for heldout, train_store, stores in jobs:
        for lam in a.lam:
            for seed in a.seeds:
                tag = "%s%d" % (a.loss, lam)
                mid = ("c3b_gen_%s_s%d" % (tag, seed)) if a.target == "generalist" else ("c3b_gcamp8_%s_%s_s%d" % (heldout, tag, seed))
                path = os.path.join(CK, mid + ".pt")
                m = s0(seed).cuda()
                if os.path.exists(path):
                    m.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["state"])
                else:
                    t1 = time.time()
                    info = train(m, train_store, seed, lam, print, a.loss)
                    torch.save(dict(state=m.state_dict(), arch=n1_banks.ARCH, target=a.target, heldout=heldout, lam=lam, seed=seed,
                                    info=info), path)
                    print("  %s trained (%.0f s)" % (mid, time.time() - t1), flush=True)
                if mid not in done:
                    evaluate_all(m.eval(), dict(model=mid, bank="c3b_%s_%s" % (a.target, tag), heldout=heldout, variant=tag, seed=seed), stores)
                    done.add(mid)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
