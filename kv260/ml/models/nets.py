"""Candidate networks: one new sample in, one output per frame, bounded state.

Families
  gru     standard GRU, PyTorch formulation (reset applied after W_hn*h), cuDNN
  gru2    two stacked GRUs of size H
  mgu     minimal gated unit (one gate)
  ligru   light GRU without reset gate (tanh candidate instead of ReLU + batch norm)
  mingru  input-only gates, `layers` stacked (Feng et al. 2024 style recurrence)
Front ends: raw (x), dx (x, x_t - x_{t-1}), fir8 (learned causal conv 8 taps, 4 channels)
"""
import math

import torch
import torch.nn as nn

FAMILIES = ("gru", "gruh", "gru2", "mgu", "ligru", "mingru", "cnn")


class FrontEnd(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.dim = {"raw": 1, "dx": 2, "fir8": 4}[kind]
        if kind == "fir8":
            self.conv = nn.Conv1d(1, 4, 8)

    def forward(self, x):                      # x: (B, T) -> (T, B, D)
        if self.kind == "raw":
            return x.t().unsqueeze(-1)
        if self.kind == "dx":
            d = torch.zeros_like(x)
            d[:, 1:] = x[:, 1:] - x[:, :-1]
            return torch.stack([x, d], -1).transpose(0, 1)
        y = self.conv(nn.functional.pad(x.unsqueeze(1), (7, 0)))
        return y.permute(2, 0, 1)


class LoopCell(nn.Module):
    """One recurrent layer driven by a Python loop (mgu / ligru)."""

    def __init__(self, D, H, kind):
        super().__init__()
        self.H, self.kind = H, kind
        self.lin_x = nn.Linear(D, H * 2)           # update/forget gate, candidate
        self.lin_h = nn.Linear(H, H * 2, bias=False)

    def forward(self, x):                      # (T, B, D) -> (T, B, H)
        T, B, _ = x.shape
        h = x.new_zeros(B, self.H)
        xz, xc = self.lin_x(x).chunk(2, -1)
        Uz, Uc = self.lin_h.weight.chunk(2, 0)
        out = []
        for t in range(T):
            z = torch.sigmoid(xz[t] + torch.matmul(h, Uz.t()))
            if self.kind == "mgu":
                c = torch.tanh(xc[t] + torch.matmul(z * h, Uc.t()))
            else:                               # ligru: no reset gate
                c = torch.tanh(xc[t] + torch.matmul(h, Uc.t()))
            h = (1.0 - z) * h + z * c
            out.append(h)
        return torch.stack(out)


class HardGRU(nn.Module):
    """GRU (reset after W_hn*h) with hardware activations: hard sigmoid clamp(x/4 + 1/2, 0, 1)
    (a shift and an add) and hard tanh clamp(x, -1, 1)."""

    def __init__(self, D, H):
        super().__init__()
        self.H = H
        self.lin_x = nn.Linear(D, 3 * H)
        self.lin_h = nn.Linear(H, 3 * H, bias=False)

    def forward(self, x):
        T, B, _ = x.shape
        h = x.new_zeros(B, self.H)
        xs = self.lin_x(x)
        W = self.lin_h.weight.t()
        out = []
        for t in range(T):
            u = torch.matmul(h, W)
            xr, xz, xn = xs[t].chunk(3, -1)
            ur, uz, un = u.chunk(3, -1)
            r = torch.clamp(0.25 * (xr + ur) + 0.5, 0.0, 1.0)
            z = torch.clamp(0.25 * (xz + uz) + 0.5, 0.0, 1.0)
            n = torch.clamp(xn + r * un, -1.0, 1.0)
            h = (1.0 - z) * n + z * h
            out.append(h)
        return torch.stack(out)


class MinGRU(nn.Module):
    """h_t = (1-z_t) h_{t-1} + z_t * c_t with z, c linear/sigmoid in the input only.
    The recurrence is linear in h, so training uses a parallel prefix scan (log2 T rounds)."""

    def __init__(self, D, H):
        super().__init__()
        self.H = H
        self.lin = nn.Linear(D, 2 * H)

    def forward(self, x):
        z, c = self.lin(x).chunk(2, -1)
        z = torch.sigmoid(z)
        a, b = 1.0 - z, z * c                    # h_t = a_t h_{t-1} + b_t
        T = x.shape[0]
        s = 1
        while s < T:                              # (A,B) over windows of length 2s ending at t
            A = a.clone(); B = b.clone()
            A[s:] = a[s:] * a[:-s]
            B[s:] = b[s:] + a[s:] * b[:-s]
            a, b = A, B
            s *= 2
        return b


class CascadeCNN(nn.Module):
    """PyTorch version of CASCADE's network (conv 31/19/5, 30/40/50 filters, 2 poolings,
    dense 30): 64-frame window, 32 frames before and 31 after the predicted frame. NOT causal:
    an accuracy reference only. Differences from CASCADE: one generalist network instead of an
    ensemble of 5 per noise level, Adam instead of Adagrad, softplus output."""

    def __init__(self, win=64, before=32, n=(30, 40, 50), k=(31, 19, 5), dense=30, bias0=-4.0):
        super().__init__()
        self.win, self.before = win, before
        self.c1, self.c2, self.c3 = nn.Conv1d(1, n[0], k[0]), nn.Conv1d(n[0], n[1], k[1]), nn.Conv1d(n[1], n[2], k[2])
        L = ((win - k[0] + 1 - k[1] + 1) // 2 - k[2] + 1) // 2
        self.d = nn.Linear(n[2], dense)
        self.o = nn.Linear(dense * L, 1)
        nn.init.constant_(self.o.bias, bias0)

    def windows(self, w):                       # (N, win) -> (N,)
        y = torch.relu(self.c2(torch.relu(self.c1(w.unsqueeze(1)))))
        y = nn.functional.max_pool1d(y, 2)
        y = nn.functional.max_pool1d(torch.relu(self.c3(y)), 2)
        y = torch.relu(self.d(y.transpose(1, 2))).flatten(1)
        return nn.functional.softplus(self.o(y).squeeze(-1))

    def forward(self, x):                       # (B, T) -> (B, T)
        B, T = x.shape
        w = nn.functional.pad(x, (self.before, self.win - 1 - self.before)).unfold(1, self.win, 1)
        w = w.reshape(B * T, self.win)
        step = 65536
        return torch.cat([self.windows(w[i:i + step]) for i in range(0, len(w), step)]).view(B, T)


class Net(nn.Module):
    def __init__(self, family="gru", H=32, layers=1, front="raw", out="softplus", bias0=None):
        super().__init__()
        self.cfg = dict(family=family, H=H, layers=layers, front=front, out=out)
        self.front = FrontEnd(front)
        D = self.front.dim
        self.family = family
        if family == "gru":
            self.rnn = nn.GRU(D, H)
        elif family == "gru2":
            self.rnn = nn.GRU(D, H, num_layers=2)
        elif family == "gruh":
            self.rnn = nn.ModuleList([HardGRU(D, H)])
        elif family in ("mgu", "ligru"):
            self.rnn = nn.ModuleList([LoopCell(D if i == 0 else H, H, family) for i in range(layers)])
        elif family == "mingru":
            self.rnn = nn.ModuleList([MinGRU(D if i == 0 else H, H) for i in range(layers)])
        else:
            raise ValueError(family)
        self.readout = nn.Linear(H, 1)
        if bias0 is None:       # same initial rate for both outputs: softplus(-4) = 0.018 spikes/frame
            bias0 = -4.0 if out == "softplus" else 0.018   # relu(-4) = 0 has no gradient: dead output
        nn.init.constant_(self.readout.bias, bias0)
        # ReLU: small weights so the bias sets the initial rate; with std 0.1 most outputs start negative
        nn.init.normal_(self.readout.weight, std=0.1 if out == "softplus" else 0.01)
        self.out = out

    def forward(self, x):                      # (B, T) -> (B, T) rate in spikes/frame
        y = self.front(x)
        if self.family in ("gru", "gru2"):
            y, _ = self.rnn(y)
        else:
            for layer in self.rnn:
                y = layer(y)
        y = self.readout(y).squeeze(-1).t()
        return nn.functional.softplus(y) if self.out == "softplus" else torch.relu(y)


def build(**kw):
    if kw.get("family") == "cnn":
        return CascadeCNN()
    return Net(**kw)


def cost(family="gru", H=32, layers=1, front="raw", **_):
    """Analytic per-neuron-step cost: MACs, parameters, state words (hidden words only)."""
    if family == "cnn":                          # dense per-frame evaluation of one window
        m = 30 * 31 * 34 + 30 * 40 * 19 * 16 + 40 * 50 * 5 * 4 + 50 * 30 * 2 + 60
        return dict(params=count_params(CascadeCNN()), macs=m, state_words=64)
    D = {"raw": 1, "dx": 2, "fir8": 4}[front]
    fir = (4 * (8 + 1), 8 * 4) if front == "fir8" else (0, 0)      # params, MACs of the conv
    if family in ("gru", "gruh"):
        p, m, state = 3 * H * (H + D) + (6 if family == "gru" else 3) * H, 3 * H * (H + D), H
    elif family == "gru2":
        p = 3 * H * (H + D) + 6 * H + 3 * H * 2 * H + 6 * H
        m = 3 * H * (H + D) + 3 * H * 2 * H
        state = 2 * H
    elif family in ("mgu", "ligru"):
        p = m = state = 0
        for i in range(layers):
            d = D if i == 0 else H
            p += 2 * H * (d + H) + 2 * H
            m += 2 * H * (d + H)
            state += H
    elif family == "mingru":
        p = m = state = 0
        for i in range(layers):
            d = D if i == 0 else H
            p += 2 * H * d + 2 * H
            m += 2 * H * d + 3 * H           # H multiplies for (1-z)h, zc, etc. (approx.)
            state += H
    else:
        raise ValueError(family)
    p += H + 1 + fir[0]
    m += H + fir[1]
    fir_state = 7 if front == "fir8" else (1 if front == "dx" else 0)
    return dict(params=p, macs=m, state_words=state + fir_state)


def count_params(net):
    return sum(q.numel() for q in net.parameters())
