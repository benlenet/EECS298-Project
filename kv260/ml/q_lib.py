"""d = 5 run (PROMPT_D5.md): models, the training loop and prediction.

Models (all map a (B, T) trace to a (B, T) rate through the recipe's input affine and a ReLU readout):
  gru     r_lib.RGRU, any hidden size (H = 16 is the deployed class; same parameters and initialisation)
  gru2    two stacked GRU layers (torch's multi-layer GRU), sizes H1 = H2 = H
  tcn     dilated causal CNN: 1 x 1 input convolution to c channels, `blocks` residual blocks (causal convolution, kernel
          3, dilation 2^i; ReLU; 1 x 1 convolution; residual sum), ReLU readout. Receptive field 1 + 2 (2^blocks - 1).

Training: `train_q` is r_lib.train_r (the deployed recipe) with these hooks, each off by default:
  arch, H, c, blocks   the model (default: gru, H 16)
  lr                   learning rate (default: the recipe's 5e-3)
  hi_weight            (nu_min, w): chunks whose noise level is >= nu_min count w times in the loss (Q4 weighted)
  nu_choice            training noise levels drawn from this tuple instead of uniform [0, 9] (Q4 specialist)
  score_levels         levels of the early-stopping score (default: native and 2, 4, 6, 8)
  teacher, t_delay, alpha   distillation (Q5): target = (1 - alpha) ground truth + alpha teacher output for the same
                       moment (teacher output shifted by t_delay - delay frames); frames without it leave the loss
With none of the hooks set, train_q makes the same random draws and steps as r_lib.train_r and gives the same model
(checked in Q0 on the 16-unit d = 5 model).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402
from metrics import group_metrics, summarize  # noqa: E402

CK = os.path.join(R.CKROOT, "q")


# ------------------------------------------------------------------------------------------------------------------
# models
class GRU2(nn.Module):
    """Two stacked GRU layers + ReLU readout."""
    CHUNK = 16384

    def __init__(self, H=128, layers=2, n_in=1):
        super().__init__()
        self.H, self.L, self.n_in = H, layers, n_in
        self.in_gain, self.in_off = nn.Parameter(torch.ones(n_in)), nn.Parameter(torch.zeros(n_in))
        self.rnn = nn.GRU(n_in, H, num_layers=layers, batch_first=False)
        for name, p in self.rnn.named_parameters():
            if name.startswith("weight_ih"):
                nn.init.xavier_uniform_(p)
            elif name.startswith("weight_hh"):
                nn.init.orthogonal_(p)
            else:
                nn.init.zeros_(p)
        self.ro_w, self.ro_b = nn.Parameter(torch.empty(H, 1)), nn.Parameter(torch.empty(1))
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
        h, hn = self.rnn(f, h0)
        y = torch.relu(h @ self.ro_w + self.ro_b)[..., 0].t()
        return (y, hn) if ret_state else y


class TCN(nn.Module):
    """Dilated causal CNN, (B, T) -> (B, T)."""
    CHUNK = 8192

    def __init__(self, c=64, blocks=7, k=3):
        super().__init__()
        self.c, self.blocks, self.k = c, blocks, k
        self.rf = 1 + (k - 1) * (2 ** blocks - 1)
        self.in_gain, self.in_off = nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))
        self.inp = nn.Conv1d(1, c, 1)
        self.dil = nn.ModuleList([nn.Conv1d(c, c, k, dilation=2 ** i) for i in range(blocks)])
        self.mix = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(blocks)])
        self.out = nn.Conv1d(c, 1, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, 0.018)

    def _run(self, x):
        z = self.inp((x * self.in_gain + self.in_off)[:, None])
        for i, (d, m) in enumerate(zip(self.dil, self.mix)):
            z = z + m(torch.relu(d(F.pad(z, ((self.k - 1) * 2 ** i, 0)))))
        return torch.relu(self.out(torch.relu(z)))[:, 0]

    def forward(self, x):
        T = x.shape[1]
        if T <= self.CHUNK:
            return self._run(x)
        ctx = self.rf - 1
        outs = []
        for a in range(0, T, self.CHUNK):
            s = max(0, a - ctx)
            outs.append(self._run(x[:, s:a + self.CHUNK])[:, a - s:])
        return torch.cat(outs, 1)


def build(cfg):
    arch = cfg.get("arch", "gru")
    if arch == "gru":
        return R.RGRU(cfg.get("H", 16), 1)
    if arch == "gru2":
        return GRU2(cfg.get("H", 128), 2)
    if arch == "tcn":
        return TCN(cfg.get("c", 64), cfg.get("blocks", 7))
    raise ValueError(arch)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------------------------------------------
# loss and noise
def loss_w(pred, y, mask, var, alpha, w):
    """train.loss_fn with chunk weights w (B,); w = 1 gives the same value."""
    m = mask.float()
    n = m.sum(1).clamp(min=1)
    mse = ((pred - y) ** 2 * m).sum(1) / n / var
    loss = (w * mse).sum() / w.sum()
    if alpha > 0:
        mp = (pred * m).sum(1, keepdim=True) / n[:, None]
        my = (y * m).sum(1, keepdim=True) / n[:, None]
        cp, cy = (pred - mp) * m, (y - my) * m
        r = (cp * cy).sum(1) / torch.sqrt((cp ** 2).sum(1) * (cy ** 2).sum(1) + 1e-6)
        keep = ((cy ** 2).sum(1) > 1e-8).float() * w
        loss = loss + alpha * (1 - (r * keep).sum() / keep.sum().clamp(min=1))
    return loss


class ChoiceSampler(R.RSampler):
    """RSampler whose target noise level is drawn from a set of values (never below native)."""

    def __init__(self, store, T, seed, choices):
        super().__init__(store, T, seed=seed)
        self.choices = torch.tensor(choices, dtype=torch.float32, device=store.device)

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
        pick = torch.randint(len(self.choices), (B,), generator=self.g, device=st.device)
        tgt_nu = self.choices[pick]
        base = st.nu[idx]
        eps = torch.randn(B, T, generator=self.g, device=st.device)
        nu = torch.maximum(tgt_nu, base)
        x = R.add_noise_rho(x, base, nu, eps, valid, getattr(st, "fs", R.FS), rho)
        return x, y, valid, nu, idx, pos


def score_levels(model, val, delay, levels):
    med = []
    for nu in levels:
        s = summarize(group_metrics(R.r_predict(model, val, nu), val, delay))
        if s["n_nan"] or not np.isfinite(s["median_r"]):
            return float("-inf")
        med.append(s["median_r"])
    return float(np.mean(med))


# ------------------------------------------------------------------------------------------------------------------
# training (r_lib.train_r with hooks)
def train_q(cfg, train, val, log=print):
    d, seed = cfg["delay"], cfg["seed"]
    lr = cfg.get("lr", R.RECIPE["lr"])
    iters = cfg.get("iters", R.RECIPE["iters"])
    levels = cfg.get("score_levels", R.SELECT)
    teacher, alpha = cfg.get("teacher"), cfg.get("alpha", 0.0)
    var = float(train.targets[R.KIND].var())
    for attempt in range(4):
        torch.manual_seed(1000 + seed + 100 * attempt)
        m = build(cfg).cuda()
        torch.manual_seed(seed)
        np.random.seed(seed)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.03)
        if cfg.get("nu_choice"):
            samp = ChoiceSampler(train, R.RECIPE["T"], seed + 1, cfg["nu_choice"])
        else:
            samp = R.RSampler(train, R.RECIPE["T"], seed=seed + 1)
        best, state, bad, skipped = -1.0, None, 0, 0
        for it in range(1, iters + 1):
            m.train()
            x, y0, mask, nu, idx, pos = samp.rbatch(R.RECIPE["batch"], 0.0, 9.0, R.KIND, 0.0)
            mask = mask.clone()
            mask[:, :R.RECIPE["burn"]] = False
            out = m(x)
            yd, md = R.shift(y0, mask, d)
            if teacher is not None:
                sh = cfg["t_delay"] - d                          # teacher output at t + sh estimates the moment t - d
                with torch.no_grad():
                    to = teacher(x)
                tt = torch.zeros_like(yd)
                tt[:, :-sh] = to[:, sh:]
                ok = torch.zeros_like(md)
                ok[:, :-sh] = mask[:, sh:]
                md = md & ok
                yd = (1 - alpha) * yd + alpha * tt
            if cfg.get("hi_weight"):
                lo, wv = cfg["hi_weight"]
                w = torch.where(nu >= lo, torch.full_like(nu, wv), torch.ones_like(nu))
                loss = loss_w(out, yd, md, var, 0.5, w)
            else:
                loss = R.loss_fn(out, yd, md, var, 0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
                sched.step()
            else:
                skipped += 1
                if skipped > max(5, 0.01 * iters):
                    raise RuntimeError("%d non-finite gradient steps" % skipped)
            if it % R.RECIPE["eval_every"] == 0:
                sc = R.score(m.eval(), val, d) if tuple(levels) == tuple(R.SELECT) else score_levels(m.eval(), val, d, levels)
                if sc > best + 1e-4:
                    best, bad, state = sc, 0, {k2: t.detach().clone() for k2, t in m.state_dict().items()}
                else:
                    bad += 1
                if bad >= R.RECIPE["patience"]:
                    break
        if state is None:
            log("  seed %d: dead output, restart %d" % (seed, attempt + 1))
            continue
        m.load_state_dict(state)
        return m.eval(), dict(iters=it, best_score=best, restarts=attempt, skipped=skipped, n_params=n_params(m))
    raise RuntimeError("dead after 4 restarts")


def save(m, cfg, info, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, tuple, list, type(None)))}
    torch.save(dict(state=m.state_dict(), cfg=c, info=info, delays=[cfg["delay"]]), path)


def load(path):
    """A checkpoint of this run, or of the physics run / N2 / Phase 3 (16-unit GRU)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or {}
    if cfg.get("arch") in ("gru2", "tcn") or (cfg.get("arch") == "gru" and os.path.dirname(path) == CK):
        m = build(cfg)
        m.load_state_dict(ck["state"])
        return m.eval(), cfg
    return R.load_core(path), dict(cfg, arch="gru")


def model_path(name):
    for sub in ("q", "r", "n2", "phase3"):
        p = os.path.join(R.CKROOT, sub, name + ".pt")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


# ------------------------------------------------------------------------------------------------------------------
# prediction that also returns the noisy input (for the noise router)
@torch.no_grad()
def predict_x(model, store, target_nu=None, batch=64, noise_seed_base=1234, keep_x=1800):
    """r_lib.r_predict (same noise, same order) -> list of (prediction, target, recording index, first keep_x frames of
    the input the model saw). model None: inputs only."""
    if model is not None:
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
            x = R.add_noise_rho(x, base, torch.full_like(base, float(target_nu)), eps, valid, getattr(store, "fs", 30.0), 0.0)
        y = model(x) if model is not None else torch.zeros_like(x)
        for j, k in enumerate(ids):
            a = int(store.starts[k])
            out.append((y[j, :L[j]].float().cpu().numpy(), store.targets[R.KIND][a:a + L[j]].cpu().numpy(), k,
                        x[j, :min(L[j], keep_x)].cpu().numpy()))
    return out


def nu_hat(x, fs=30.0):
    """CASCADE's noise level of a trace: 100 x median |frame difference| / sqrt(fs)."""
    return float(100.0 * np.median(np.abs(np.diff(np.asarray(x, np.float64)))) / np.sqrt(fs))
