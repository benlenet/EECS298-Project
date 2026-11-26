"""Compact causal recurrent models: dF/F in, spike rate out (research guide, Steps 2.5 and 3).

Every Step 2.5 cell sits behind one interface, SpikeRNN(hidden, cell=...):

    gru     PyTorch nn.GRU (baseline; keeps PyTorch's state_dict names)
    mgu     Minimal gated unit (Zhou et al. 2016): one forget gate f.
                f = sig(W_f x + U_f h + b_f); n = tanh(W_n x + U_n (f * h) + b_n); h' = (1 - f) h + f n
    ligru   Light GRU (Ravanelli et al. 2018) with a clipped-ReLU candidate, BatchNorm omitted
            (input is one scalar, so it would fold into W and b anyway).
                z = sig(W_z x + U_z h + b_z); n = clip(W_n x + U_n h + b_n, 0, c); h' = z h + (1 - z) n
    mingru  Two stacked minGRU layers (Feng et al. 2024). Gates see only the layer input, never h,
            so the recurrence is element-wise. Layer 1 input is x, layer 2 input is layer 1's h.
                z = sig(W_z u + b_z); n = W_n u + b_n; h' = (1 - z) h + z n
    miru    MiRU-2 (Zyarah & Kudithipudi 2025): no gates, fixed or learned per-unit lambda, beta in (0, 1).
                n = tanh(W x + U (beta * h) + b); h' = lambda h + (1 - lambda) n

conv_taps=K (GRU only) puts a causal convolution in front of the GRU: CONV_CHANNELS filters of
K taps over the last K input samples, ReLU, as the GRU's input (Vinooooos's native-rate CNN-GRU,
tested here on the 30 Hz protocol). Its state per neuron is the GRU's H words plus the last
K - 1 samples.

freeze_recurrent=True keeps every h -> gate matrix at its random init (the RGRU ablation,
Hameed & Zyarah 2026). Unidirectional is mandatory: each step sees only current and past frames,
which is what the hardware sees at run time.
"""

import math

import numpy as np
import torch
from torch import nn

from quant.cells_numpy import cell_of

CELLS = ("gru", "mgu", "ligru", "mingru", "miru")
CONV_CHANNELS = 8


def n_state_layers(cell):
    """Hidden-state vectors kept per neuron (state memory is n_state_layers * H words)."""
    return 2 if cell == "mingru" else 1


def _uniform(k, *shape):
    return nn.Parameter(torch.empty(*shape).uniform_(-k, k))


def _logit(p):
    return math.log(p / (1.0 - p))


class _InputGatedCell(nn.Module):
    """Shared plumbing for cells with G input projections, one recurrent matrix U (G*H x H) and one bias."""

    n_gates = 1

    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        k = 1.0 / math.sqrt(hidden)
        G = self.n_gates
        self.w_ih = _uniform(k, G * hidden, 1)
        self.w_hh = _uniform(k, G * hidden, hidden)
        self.b = _uniform(k, G * hidden)

    def recurrent_weight_names(self):
        return ["w_hh"]

    def forward(self, x, h0):
        """x: (B, T); h0: (1, B, H). Returns all states (B, T, H) and the last state (1, B, H)."""
        gi = x.unsqueeze(-1) * self.w_ih[:, 0] + self.b   # input projections for every frame at once
        h, hs = h0[0], []
        for t in range(x.shape[1]):
            h = self.step(gi[:, t], h)
            hs.append(h)
        return torch.stack(hs, dim=1), h.unsqueeze(0)


class MGUCell(_InputGatedCell):
    n_gates = 2   # rows: f, n

    def step(self, gi, h):
        H = self.hidden
        f = torch.sigmoid(gi[:, :H] + h @ self.w_hh[:H].T)
        n = torch.tanh(gi[:, H:] + (f * h) @ self.w_hh[H:].T)
        return (1 - f) * h + f * n


class LiGRUCell(_InputGatedCell):
    n_gates = 2   # rows: z, n

    def __init__(self, hidden, clip=1.0):
        super().__init__(hidden)
        self.clip = float(clip)

    def step(self, gi, h):
        H = self.hidden
        g = gi + h @ self.w_hh.T
        z = torch.sigmoid(g[:, :H])
        n = torch.clamp(g[:, H:], 0.0, self.clip)
        return z * h + (1 - z) * n


class MiRUCell(_InputGatedCell):
    n_gates = 1

    def __init__(self, hidden, lam=0.7, beta=0.55, learn=False):
        super().__init__(hidden)
        self.learn = bool(learn)
        if learn:   # sigmoid keeps both in (0, 1); start at the fixed values
            self.lam_logit = nn.Parameter(torch.full((hidden,), _logit(lam)))
            self.beta_logit = nn.Parameter(torch.full((hidden,), _logit(beta)))
        else:
            self.register_buffer("lam", torch.full((hidden,), float(lam)))
            self.register_buffer("beta", torch.full((hidden,), float(beta)))

    def lam_beta(self):
        if self.learn:
            return torch.sigmoid(self.lam_logit), torch.sigmoid(self.beta_logit)
        return self.lam, self.beta

    def step(self, gi, h):
        lam, beta = self.lam_beta()
        n = torch.tanh(gi + (beta * h) @ self.w_hh.T)
        return lam * h + (1 - lam) * n


class MinGRUStack(nn.Module):
    """Two minGRU layers. Gate pre-activations are computed for all frames first; only the
    element-wise scan h' = (1 - z) h + z n runs frame by frame."""

    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        self.w0 = _uniform(1.0, 2 * hidden, 1)   # fan-in 1
        self.b0 = _uniform(1.0, 2 * hidden)
        k = 1.0 / math.sqrt(hidden)
        self.w1 = _uniform(k, 2 * hidden, hidden)
        self.b1 = _uniform(k, 2 * hidden)

    def recurrent_weight_names(self):
        return []   # no h -> gate matrices: gates see only the layer input

    def _scan(self, g, h):
        H = self.hidden
        z, n = torch.sigmoid(g[..., :H]), g[..., H:]
        hs = []
        for t in range(g.shape[1]):
            h = (1 - z[:, t]) * h + z[:, t] * n[:, t]
            hs.append(h)
        return torch.stack(hs, dim=1), h

    def forward(self, x, h0):
        """x: (B, T); h0: (2, B, H)."""
        h1s, h1 = self._scan(x.unsqueeze(-1) * self.w0[:, 0] + self.b0, h0[0])
        h2s, h2 = self._scan(h1s @ self.w1.T + self.b1, h0[1])
        return h2s, torch.stack([h1, h2])


class SpikeRNN(nn.Module):
    """Input 1 -> one recurrent cell (H) -> Linear(H, 1) -> ReLU/Softplus."""

    def __init__(self, hidden=32, out_act="relu", cell="gru", freeze_recurrent=False,
                 clip=1.0, miru_lambda=0.7, miru_beta=0.55, miru_learn=False, layers=1, conv_taps=0):
        super().__init__()
        if cell not in CELLS:
            raise ValueError(f"unknown cell {cell!r}; choose from {CELLS}")
        if layers != 1 and cell != "gru":
            raise ValueError("layers > 1 is only supported for the GRU")
        if conv_taps and (cell != "gru" or conv_taps < 2):
            raise ValueError("conv_taps needs the GRU and at least 2 taps")
        self.conv_taps = int(conv_taps)
        self.front = nn.Conv1d(1, CONV_CHANNELS, conv_taps) if conv_taps else None
        self.hidden = hidden
        self.out_act = out_act
        self.cell_name = cell
        self.clip = float(clip)
        # layers > 1 is for accuracy-headroom probes only: quant/ and the HLS kernel handle one layer.
        self.layers = int(layers)
        if cell == "gru":
            self.gru = nn.GRU(input_size=CONV_CHANNELS if conv_taps else 1, hidden_size=hidden,
                              num_layers=layers, batch_first=True)
        elif cell == "mgu":
            self.cell = MGUCell(hidden)
        elif cell == "ligru":
            self.cell = LiGRUCell(hidden, clip)
        elif cell == "mingru":
            self.cell = MinGRUStack(hidden)
        else:
            self.cell = MiRUCell(hidden, miru_lambda, miru_beta, miru_learn)
        self.out = nn.Linear(hidden, 1)
        # Start the output positive so a ReLU head is not dead (all-zero, no gradient) from step one.
        nn.init.constant_(self.out.bias, 1.0)
        if freeze_recurrent:
            if not self.recurrent_weight_names():
                raise ValueError(f"{cell}: no recurrent (h -> gate) weights to freeze")
            for name in self.recurrent_weight_names():
                self.get_parameter(name).requires_grad_(False)

    def recurrent_weight_names(self):
        if self.cell_name == "gru":
            return ["gru.weight_hh_l0"]
        return [f"cell.{n}" for n in self.cell.recurrent_weight_names()]

    def forward(self, x, h0=None):
        """x: (batch, time) normalized dF/F. Returns rates (batch, time) and the last state (layers, batch, H);
        with a conv front end the state is (h, last conv_taps - 1 samples), so chunks can follow each other."""
        if self.front is not None:
            h0, hist = h0 if h0 is not None else (None, x.new_zeros(x.shape[0], self.conv_taps - 1))
            samples = torch.cat([hist, x], dim=1)
            u = torch.relu(self.front(samples.unsqueeze(1))).transpose(1, 2)   # (batch, time, channels)
            hs, h = self.gru(u, h0)
            y = self.out(hs).squeeze(-1)
            y = torch.relu(y) if self.out_act == "relu" else nn.functional.softplus(y)
            return y, (h, samples[:, -(self.conv_taps - 1):])
        if self.cell_name == "gru":
            hs, h = self.gru(x.unsqueeze(-1), h0)
        else:
            if h0 is None:
                h0 = x.new_zeros(n_state_layers(self.cell_name), x.shape[0], self.hidden)
            hs, h = self.cell(x, h0)
        y = self.out(hs).squeeze(-1)
        y = torch.relu(y) if self.out_act == "relu" else nn.functional.softplus(y)
        return y, h

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def weights_dict(self, **extra):
        """Every tensor under its state_dict name, plus the config needed to rebuild the model."""
        arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        config = {"hidden": np.array(self.hidden), "out_act": np.array(self.out_act),
                  "cell": np.array(self.cell_name), "clip": np.float32(self.clip)}
        if self.layers != 1:
            config["layers"] = np.array(self.layers)
        if self.conv_taps:
            config["conv_taps"] = np.array(self.conv_taps)
        return config | arrays | extra

    def export_npz(self, path, **extra):
        """quant/ and bench/ read this file."""
        np.savez(path, **self.weights_dict(**extra))

    @classmethod
    def from_weights(cls, w):
        """Rebuild a model from weights_dict() / an exported npz (older GRU files have no 'cell' key)."""
        cell = cell_of(w)
        model = cls(int(w["hidden"]), str(w["out_act"]), cell=cell,
                    clip=float(w["clip"]) if "clip" in w else 1.0,
                    miru_learn="cell.lam_logit" in w, layers=int(w["layers"]) if "layers" in w else 1,
                    conv_taps=int(w["conv_taps"]) if "conv_taps" in w else 0)
        model.load_state_dict({k: torch.from_numpy(np.asarray(w[k])) for k in model.state_dict()})
        return model.eval()


class SpikeGRU(SpikeRNN):
    """The Step 3 baseline: SpikeRNN with a GRU cell."""

    def __init__(self, hidden=32, out_act="relu"):
        super().__init__(hidden, out_act, cell="gru")
