"""NumPy float references (quant/cells_numpy.py) must match the PyTorch models exactly."""

import numpy as np
import pytest
import torch

from quant.cells_numpy import forward
from train.model import CELLS, SpikeRNN

H, T, N = 8, 40, 5


def model_and_weights(cell, **kw):
    torch.manual_seed(1)
    m = SpikeRNN(H, cell=cell, **kw).eval()
    return m, m.weights_dict()


def torch_rates(m, x):
    with torch.no_grad():
        y, _ = m(torch.from_numpy(x.T.astype(np.float32)))
    return y.numpy().T


VARIANTS = [(c, {}) for c in CELLS] + [
    ("gru", {"out_act": "softplus"}),
    ("ligru", {"clip": 0.3}),
    ("miru", {"miru_learn": True, "miru_lambda": 0.9, "miru_beta": 0.4}),
]


@pytest.mark.parametrize("cell,kw", VARIANTS, ids=[f"{c}-{'-'.join(kw) or 'default'}" for c, kw in VARIANTS])
def test_matches_torch(cell, kw):
    m, w = model_and_weights(cell, **kw)
    x = np.random.default_rng(0).standard_normal((T, N))
    np.testing.assert_allclose(forward(w, x), torch_rates(m, x), atol=1e-5)


def test_old_gru_files_without_cell_key():
    m, w = model_and_weights("gru")
    for k in ("cell", "clip"):
        del w[k]
    x = np.random.default_rng(0).standard_normal((T, N))
    np.testing.assert_allclose(forward(w, x), torch_rates(m, x), atol=1e-5)


@pytest.mark.parametrize("cell", CELLS)
def test_records_ranges(cell):
    _, w = model_and_weights(cell)
    rec = {}
    forward(w, np.random.default_rng(0).standard_normal((T, N)), record=rec)
    assert "h" in rec and "pre_y" in rec
    for lo, hi in rec.values():
        assert lo <= hi
