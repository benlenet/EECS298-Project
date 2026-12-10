"""Physics and Bayesian run (PROMPT_PHYSICS.md): the shared harness.

The deployed recipe of ml/n2_multihead.py (single head) with the hooks this run needs:
  H, n_in      hidden size and number of inputs per neuron (the kernel formula takes any; the built kernels have one)
  rho          share of the added noise variance that does not depend on the signal:
               sd(t) proportional to sqrt(rho + (1 - rho) * (1 + dF/F)), normalised to its median over the recording.
               rho = 0 is the project's noise (ml/datasets.add_noise, identical numbers), rho = 1 is constant noise
  feat         extra input channels computed from the (noisy) trace inside the model: "diff" (first and second frame
               differences), or a module mapping (B, T) -> (B, T, n_in)
  aux          an extra loss term aux(out, x, mask, idx, delay), weight aux_w
  sampler, score_fn   replacements for the batch source and the early-stopping score (R4: prepared smoother estimates)
With H = 16, n_in = 1, rho = 0 and no hooks the model, its initialisation, the batches and the loss are those of
n2_multihead.train_one for a "sep<d>" variant, so checkpoints are interchangeable (same state keys).

Also here: prediction with a chosen noise type (same seeding as ml/metrics.predict), evaluation rows per cell group, and
the inner split of the EXC training cell groups used by Stage A.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import DEFAULT_PROC, FS, MAD_DIFF, ChunkSampler, load  # noqa: E402
from eval import LEVELS, N_SEEDS, noise_base  # noqa: E402
from metrics import group_metrics, summarize  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from train import loss_fn  # noqa: E402

KIND = "gauss"
RES = os.path.join(ROOT, "results")
CKROOT = os.path.join(os.path.dirname(DEFAULT_PROC), "ckpt")
CK = os.path.join(CKROOT, "r")
RECIPE = dict(iters=12000, lr=5e-3, eval_every=400, patience=8, batch=32, T=1024, burn=96)
SELECT = (None, 2.0, 4.0, 6.0, 8.0)
INNER_SEED = 20261201


# ------------------------------------------------------------------------------------------------------------------
# model
class RGRU(nn.Module):
    """GRU core + relu readout, (B, T) or (B, T, n_in) -> (B, T). Parameters and their order as n2_multihead.MHGRU with
    one head, so that the same torch seed gives the same initial weights when n_in = 1."""
    CHUNK = 16384

    def __init__(self, H=16, n_in=1):
        super().__init__()
        self.H, self.n_in = H, n_in
        self.w_ih = nn.Parameter(torch.empty(3 * H, n_in))
        self.w_hh = nn.Parameter(torch.empty(3 * H, H))
        self.b_ih, self.b_hh = nn.Parameter(torch.zeros(3 * H)), nn.Parameter(torch.zeros(3 * H))
        self.in_gain, self.in_off = nn.Parameter(torch.ones(n_in)), nn.Parameter(torch.zeros(n_in))
        self.ro_w, self.ro_b = nn.Parameter(torch.empty(H, 1)), nn.Parameter(torch.empty(1))
        nn.init.xavier_uniform_(self.w_ih)
        nn.init.orthogonal_(self.w_hh)
        nn.init.normal_(self.ro_w, std=0.01)
        nn.init.constant_(self.ro_b, 0.018)

    def forward(self, x, h0=None, ret_state=False):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        if x.shape[1] > self.CHUNK:
            outs, h = [], h0
            for a in range(0, x.shape[1], self.CHUNK):
                y, h = self.forward(x[:, a:a + self.CHUNK].contiguous(), h, True)
                outs.append(y)
            y = torch.cat(outs, 1)
            return (y, h) if ret_state else y
        f = (x * self.in_gain + self.in_off).permute(1, 0, 2).contiguous()
        h0 = f.new_zeros(1, f.shape[1], self.H) if h0 is None else h0
        h, _ = torch._VF.gru(f, h0, [self.w_ih, self.w_hh, self.b_ih, self.b_hh], True, 1, 0.0, self.training, False, False)
        y = torch.relu(h @ self.ro_w + self.ro_b)[..., 0].t()
        return (y, h[-1][None]) if ret_state else y


class Diff(nn.Module):
    """The trace with its first and second frame differences as extra channels (R3c)."""
    n_in = 3

    def forward(self, x):
        d1 = torch.zeros_like(x)
        d1[:, 1:] = x[:, 1:] - x[:, :-1]
        d2 = torch.zeros_like(x)
        d2[:, 1:] = d1[:, 1:] - d1[:, :-1]
        return torch.stack([x, d1, d2], -1)


class Featured(nn.Module):
    """core(feat(x)): a model over the trace alone, for ml/metrics.predict and r_predict."""

    def __init__(self, core, feat):
        super().__init__()
        self.core, self.feat = core, feat

    def forward(self, x):
        return self.core(self.feat(x))


def build(cfg):
    feat = cfg.get("feat")
    feat = Diff() if feat == "diff" else feat
    core = RGRU(cfg.get("H", 16), feat.n_in if feat is not None else cfg.get("n_in", 1))
    return core if feat is None else Featured(core, feat)


def core_of(m):
    return m.core if isinstance(m, Featured) else m


# ------------------------------------------------------------------------------------------------------------------
# noise and batches
def add_noise_rho(x, base_nu, target_nu, eps, valid=None, fs=FS, rho=0.0):
    """ml/datasets.add_noise with a constant share rho of the variance (rho = 0: the same numbers)."""
    add = torch.clamp(target_nu ** 2 - base_nu ** 2, min=0.0).sqrt()
    sd = add * np.sqrt(fs) / (100.0 * MAD_DIFF)
    lvl = torch.sqrt(torch.clamp(torch.abs(x + 1.0), min=1e-6)) if rho == 0 else \
        torch.sqrt(rho + (1.0 - rho) * torch.clamp(torch.abs(x + 1.0), min=1e-6))
    med = lvl if valid is None else torch.where(valid, lvl, torch.full_like(lvl, float("nan")))
    lvl = lvl / med.nanmedian(dim=1, keepdim=True).values
    return x + sd[:, None] * lvl * eps


class RSampler(ChunkSampler):
    """ChunkSampler.batch with the noise share rho; also returns the recordings and offsets of the batch.
    The random draws are made in the same order as in ChunkSampler.batch, so rho = 0 gives the same batches."""

    def rbatch(self, B, nu_lo, nu_hi, kind, rho=0.0):
        st, T = self.st, self.T
        idx = torch.from_numpy(self.cpu.choice(len(st.recs), size=B, p=self.p)).to(st.device)
        L = st.lens[idx]
        maxoff = torch.clamp(L - T, min=0).float()
        off = (torch.rand(B, generator=self.g, device=st.device) * (maxoff + 1)).long()
        t = torch.arange(T, device=st.device)[None] + off[:, None]
        valid = t < L[:, None]
        pos = st.starts[idx][:, None] + torch.minimum(t, L[:, None] - 1)
        x = st.x[pos] * valid
        y = torch.where(valid, st.targets[kind][pos], torch.zeros((), device=st.device))
        lo = torch.full((B,), float(nu_lo), device=st.device)
        tgt_nu = lo + torch.rand(B, generator=self.g, device=st.device) * (nu_hi - nu_lo)
        base = st.nu[idx]
        eps = torch.randn(B, T, generator=self.g, device=st.device)
        nu = torch.maximum(tgt_nu, base)
        x = add_noise_rho(x, base, nu, eps, valid, getattr(st, "fs", FS), rho)
        return x, y, valid, nu, idx, pos


def shift(y, mask, d):
    """Target and mask for output delay d from the undelayed target (as n2_multihead.shift)."""
    if d == 0:
        return y, mask
    ys = torch.zeros_like(y)
    ys[:, d:] = y[:, :-d]
    ms = torch.zeros_like(mask)
    ms[:, d:] = mask[:, d:] & mask[:, :-d]
    return ys, ms


# ------------------------------------------------------------------------------------------------------------------
# prediction and scoring
@torch.no_grad()
def r_predict(model, store, target_nu=None, batch=64, noise_seed_base=1234, rho=0.0):
    """ml/metrics.predict with the noise share rho (same order, same seeds, same rule for leaving recordings out).
    Returns a list of (prediction, target, recording index)."""
    model.eval()
    out = []
    order = sorted(range(len(store.recs)), key=lambda k: -store.recs[k].n)
    dev = store.device
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        if target_nu is not None:
            ids = [k for k in ids if store.recs[k].nu < target_nu]
            if not ids:
                continue
        L = [store.recs[k].n for k in ids]
        T = max(L)
        x = torch.zeros(len(ids), T, device=dev)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            x[j, :L[j]] = store.x[a:a + L[j]]
        if target_nu is not None:
            base = torch.tensor([store.recs[k].nu for k in ids], device=dev)
            eps = torch.zeros(len(ids), T, device=dev)
            for j, k in enumerate(ids):
                g = torch.Generator(device=dev).manual_seed(noise_seed_base + 1000 * store.recs[k].i + int(100 * target_nu))
                eps[j, :L[j]] = torch.randn(L[j], generator=g, device=dev)
            valid = torch.arange(T, device=dev)[None] < torch.tensor(L, device=dev)[:, None]
            x = add_noise_rho(x, base, torch.full_like(base, float(target_nu)), eps, valid, getattr(store, "fs", 30.0), rho)
        y = model(x, [store.recs[k] for k in ids]) if getattr(model, "needs_rec", False) else model(x)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            out.append((y[j, :L[j]].float().cpu().numpy(), store.targets[KIND][a:a + L[j]].cpu().numpy(), k))
    return out


def score(model, val, delay, rho=0.0):
    """Mean over native and nu 2/4/6/8 of the median r over cell groups (the recipe's early-stopping score)."""
    med = []
    for nu in SELECT:
        s = summarize(group_metrics(r_predict(model, val, nu, rho=rho), val, delay))
        if s["n_nan"] or not np.isfinite(s["median_r"]):
            return float("-inf")
        med.append(s["median_r"])
    return float(np.mean(med))


# ------------------------------------------------------------------------------------------------------------------
# training
def train_r(cfg, train, val, log=print):
    """cfg: delay, seed, and optionally H, n_in, rho, feat, aux, aux_w, iters. Returns (model, info)."""
    d, seed, rho = cfg["delay"], cfg["seed"], cfg.get("rho", 0.0)
    aux, aux_w = cfg.get("aux"), cfg.get("aux_w", 0.0)
    iters = cfg.get("iters", RECIPE["iters"])
    var = float(train.targets[KIND].var())
    for attempt in range(4):
        torch.manual_seed(1000 + seed + 100 * attempt)
        m = build(cfg).cuda()
        torch.manual_seed(seed)
        np.random.seed(seed)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=RECIPE["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=RECIPE["lr"] * 0.03)
        samp = cfg["sampler"](train, seed) if cfg.get("sampler") else RSampler(train, RECIPE["T"], seed=seed + 1)
        best, state, bad, skipped, last_aux = -1.0, None, 0, 0, 0.0
        for it in range(1, iters + 1):
            m.train()
            x, y0, mask, nu, idx, pos = samp.rbatch(RECIPE["batch"], 0.0, 9.0, KIND, rho)
            mask = mask.clone()
            mask[:, :RECIPE["burn"]] = False
            out = m(x)
            yd, md = shift(y0, mask, d)
            loss = loss_fn(out, yd, md, var, 0.5)
            if aux is not None and aux_w > 0:
                la = aux(out, x, mask, idx, d)
                loss = loss + aux_w * la
                last_aux = float(la.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            if torch.isfinite(gn):
                opt.step()
                sched.step()
            else:
                skipped += 1
                if skipped > max(5, 0.01 * iters):
                    raise RuntimeError("%d non-finite gradient steps" % skipped)
            if it % RECIPE["eval_every"] == 0:
                sc = cfg["score_fn"](m.eval()) if cfg.get("score_fn") else score(m.eval(), val, d, cfg.get("select_rho", 0.0))
                if sc > best + 1e-4:
                    best, bad, state = sc, 0, {k2: t.detach().clone() for k2, t in m.state_dict().items()}
                else:
                    bad += 1
                if bad >= RECIPE["patience"]:
                    break
        if state is None:
            log("  seed %d: dead output, restart %d" % (seed, attempt + 1))
            continue
        m.load_state_dict(state)
        return m.eval(), dict(iters=it, best_score=best, restarts=attempt, skipped=skipped, last_aux=last_aux)
    raise RuntimeError("dead after 4 restarts")


def save(m, cfg, info, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, type(None)))}
    torch.save(dict(state=core_of(m).state_dict(), cfg=c, info=info, delays=[cfg["delay"]]), path)


def load_core(path, H=None, n_in=None):
    """A checkpoint of this run, of ml/n2_multihead.py (one head) or of the deployed model class (SpecGRU)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = dict(ck["state"])
    if st["ro_w"].dim() == 1:                                   # SpecGRU: (H,) readout
        st["ro_w"] = st["ro_w"][:, None]
    m = RGRU(st["w_hh"].shape[1], st["w_ih"].shape[1])
    m.load_state_dict(st)
    return m.eval()


# ------------------------------------------------------------------------------------------------------------------
# evaluation rows
FIELDS = ["variant", "seed", "eval_set", "level", "rho", "group", "ds", "r", "error", "bias", "rate", "n", "n_single", "single_mean",
          "n_burst", "burst_true", "burst_inferred"]


def rows_from(preds_by_seed, store, delay, meta):
    """preds_by_seed: list over noise seeds of prediction lists for one level. Per cell group: means over the seeds."""
    acc = {}
    for preds in preds_by_seed:
        ev = event_stats(preds, store, delay)
        for g in group_metrics(preds, store, delay):
            a = acc.setdefault(g["group"], dict(ds=g["ds"], r=[], error=[], bias=[], rate=g["rate"], n=g["n"], n_single=0, single_sum=0.0,
                                                n_burst=0, burst_true=0.0, burst_inferred=0.0))
            for kk in ("r", "error", "bias"):
                a[kk].append(g[kk])
            e = ev.get(g["group"])
            if e:
                a["n_single"] += e["n_single"]
                a["single_sum"] += e["single_mean"] * e["n_single"] if e["n_single"] else 0.0
                a["n_burst"] += e["n_burst"]
                a["burst_true"] += e["burst_true"]
                a["burst_inferred"] += e["burst_inferred"]
    out = []
    for g, a in acc.items():
        out.append(dict(meta, group=g, ds=a["ds"], r=round(float(np.nanmean(a["r"])), 5), error=round(float(np.nanmean(a["error"])), 4),
                        bias=round(float(np.nanmean(a["bias"])), 4), rate=round(a["rate"], 4), n=a["n"], n_single=a["n_single"],
                        single_mean=round(a["single_sum"] / a["n_single"], 4) if a["n_single"] else "", n_burst=a["n_burst"],
                        burst_true=round(a["burst_true"], 2), burst_inferred=round(a["burst_inferred"], 3)))
    return out


def align(preds, members, D):
    """Weighted average of member predictions, each shifted to the common delay D.
    preds: {member name: {recording: array}}, members: [(name, delay, weight)]."""
    keys = sorted(preds[members[0][0]])
    wsum = float(sum(w for _, _, w in members))
    out = {}
    for k in keys:
        n = len(preds[members[0][0]][k])
        acc = np.zeros(n, np.float64)
        for name, d, w in members:
            sh = D - d
            p = preds[name][k]
            if sh > 0:
                acc[sh:] += w * p[:n - sh]
            else:
                acc += w * p
        out[k] = (acc / wsum).astype(np.float32)
    return out


# ------------------------------------------------------------------------------------------------------------------
# splits
def inner_groups():
    """The inner validation cell groups of Stage A: about 20% of each dataset's EXC training groups (at least one
    where a dataset has two or more), drawn once."""
    with open(os.path.join(DEFAULT_PROC, "manifest.json")) as f:
        man = json.load(f)
    by = {}
    for r in man["recordings"]:
        if r["split"] == "train":
            by.setdefault(r["ds"], set()).add(r["group"])
    rng = np.random.default_rng(INNER_SEED)
    inner = set()
    for ds in sorted(by):
        g = sorted(by[ds])
        k = max(1, int(round(0.2 * len(g)))) if len(g) >= 2 else 0
        inner |= set(rng.choice(g, size=k, replace=False).tolist()) if k else set()
    return inner


def stores(stage="B", external=True, device="cuda"):
    """Stage B: (EXC train, EXC validation). Stage A: (inner train, inner validation)."""
    if stage == "A":
        inner = inner_groups()
        return (load(lambda r: r["split"] == "train" and r["group"] not in inner, device=device),
                load(lambda r: r["split"] == "train" and r["group"] in inner, device=device))
    return load(("train",), device=device), load(("val",), device=device)
