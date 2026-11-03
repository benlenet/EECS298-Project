"""Compact causal GRU: dF/F in, spike rate out (research guide, Step 3)."""

import numpy as np
import torch
from torch import nn


class SpikeGRU(nn.Module):
    """Input 1 -> one unidirectional GRU layer (H) -> Linear(H, 1) -> ReLU/Softplus.

    Unidirectional is mandatory: each step may only see the current and past
    frames, which is what the hardware sees at run time.
    """

    def __init__(self, hidden=32, out_act="relu"):
        super().__init__()
        self.hidden = hidden
        self.out_act = out_act
        self.gru = nn.GRU(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.out = nn.Linear(hidden, 1)
        # Start the output positive so a ReLU head is not dead (all-zero, no gradient) from step one.
        nn.init.constant_(self.out.bias, 1.0)

    def forward(self, x, h0=None):
        """x: (batch, time) normalized dF/F. Returns rates (batch, time) and last hidden state."""
        y, h = self.gru(x.unsqueeze(-1), h0)
        y = self.out(y).squeeze(-1)
        y = torch.relu(y) if self.out_act == "relu" else nn.functional.softplus(y)
        return y, h

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def export_npz(self, path, **extra):
        """Save weights under PyTorch's names; quant/export_hls.py reads this file."""
        arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        np.savez(path, hidden=self.hidden, out_act=self.out_act, **arrays, **extra)
