"""Stateful GRU and causal CNN-GRU for native-rate fluorescence."""

import torch
from torch import nn


CELLS = ("gru", "cnn-gru")
TAPS = 5
CHANNELS = 8


class NativeSpikeRNN(nn.Module):
    """Predict spike rate from the current sample and carried state."""

    def __init__(self, cell, hidden, taps=TAPS, channels=CHANNELS):
        super().__init__()
        if cell not in CELLS or min(hidden, taps, channels) < 1:
            raise ValueError("expected a supported cell and positive sizes")
        self.cell_name = cell
        self.hidden = hidden
        self.taps, self.channels = taps, channels
        self.frontend = nn.Conv1d(1, channels, taps) if cell == "cnn-gru" else None
        self.recurrent = nn.GRU(channels if self.frontend is not None else 1, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, 1)
        nn.init.constant_(self.readout.bias, 1.0)

    def forward(self, x, state=None):
        history = None
        if self.frontend is not None:
            if state is None:
                history = x.new_zeros((x.shape[0], 1, self.taps - 1))
            else:
                state, history = state
            samples = torch.cat((history, x.transpose(1, 2)), dim=2)
            x = self.frontend(samples).relu().transpose(1, 2)
            history = samples[..., samples.shape[-1] - (self.taps - 1):].clone()
        if state is None:
            state = x.new_zeros((1, x.shape[0], self.hidden))
        outputs, state = self.recurrent(x, state)
        return self.readout(outputs).relu(), (state, history) if history is not None else state


def model_cost(model):
    """Analytical operation and state counts, before FPGA synthesis."""
    hidden = model.hidden
    cnn = model.frontend is not None
    matrix_macs = 3 * hidden * hidden
    taps, channels = model.taps, model.channels
    state_words = hidden + (taps - 1 if cnn else 0)
    extra_macs = channels * taps + 3 * hidden * (channels - 1) if cnn else 0
    return {
        "parameter_count": sum(weight.numel() for weight in model.parameters()),
        "state_words_per_neuron": state_words,
        "state_bits_per_neuron": 16 * state_words,
        "matrix_macs_per_neuron_frame": matrix_macs,
        "estimated_macs_per_neuron_frame": matrix_macs + 6 * hidden + extra_macs,
        "activation_lookups_per_neuron_frame": 3 * hidden,
    }
