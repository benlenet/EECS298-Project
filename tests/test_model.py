"""SpikeRNN: every Step 2.5 cell behind one interface (train/model.py)."""

import pytest
import torch

from train.model import CELLS, SpikeGRU, SpikeRNN, n_state_layers

H = 8


def make(cell, **kw):
    torch.manual_seed(0)
    return SpikeRNN(H, cell=cell, **kw)


# Parameter counts, output head (H + 1) included.
EXPECTED_PARAMS = {
    "gru": 3 * H * H + 9 * H + H + 1,
    "mgu": 2 * H * H + 4 * H + H + 1,
    "ligru": 2 * H * H + 4 * H + H + 1,
    "mingru": 2 * H * H + 6 * H + H + 1,
    "miru": H * H + 2 * H + H + 1,
}


def test_cell_list():
    assert set(CELLS) == {"gru", "mgu", "ligru", "mingru", "miru"}


@pytest.mark.parametrize("cell", CELLS)
def test_shapes_and_state(cell):
    m = make(cell)
    y, h = m(torch.randn(3, 20))
    assert y.shape == (3, 20)
    assert h.shape == (n_state_layers(cell), 3, H)
    assert (y >= 0).all()


@pytest.mark.parametrize("cell", CELLS)
def test_param_count(cell):
    assert make(cell).n_params() == EXPECTED_PARAMS[cell]


def test_miru_learned_adds_lambda_and_beta():
    assert make("miru", miru_learn=True).n_params() == EXPECTED_PARAMS["miru"] + 2 * H


@pytest.mark.parametrize("cell", CELLS)
def test_causal(cell):
    """Changing future inputs must not change past outputs: the hardware only sees the past."""
    m = make(cell)
    x = torch.randn(2, 30)
    x2 = x.clone()
    x2[:, 15:] = torch.randn(2, 15)
    with torch.no_grad():
        y, _ = m(x)
        y2, _ = m(x2)
    assert torch.allclose(y[:, :15], y2[:, :15])
    assert not torch.allclose(y[:, 15:], y2[:, 15:])


@pytest.mark.parametrize("cell", CELLS)
def test_streaming_equals_whole_sequence(cell):
    """Frame-by-frame with carried state (what the board does) == one pass over the sequence."""
    m = make(cell)
    x = torch.randn(4, 12)
    with torch.no_grad():
        y_all, h_all = m(x)
        h, ys = None, []
        for t in range(x.shape[1]):
            y_t, h = m(x[:, t:t + 1], h)
            ys.append(y_t)
    assert torch.allclose(torch.cat(ys, dim=1), y_all, atol=1e-6)
    assert torch.allclose(h, h_all, atol=1e-6)


def test_gru_keeps_pytorch_names():
    """quant/export_hls.py and older runs read these keys."""
    keys = set(make("gru").state_dict())
    assert {"gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "out.weight", "out.bias"} <= keys


def test_spikegru_alias():
    m = SpikeGRU(H)
    assert isinstance(m, SpikeRNN) and m.cell_name == "gru"


@pytest.mark.parametrize("cell", [c for c in CELLS if c != "mingru"])
def test_freeze_recurrent(cell):
    """RGRU-style ablation: recurrent (h -> gate) matrices stay at their random init."""
    m = make(cell, freeze_recurrent=True)
    frozen = {k for k, p in m.named_parameters() if not p.requires_grad}
    assert frozen == set(m.recurrent_weight_names())
    trainable = {k for k, p in m.named_parameters() if p.requires_grad}
    assert "out.weight" in trainable


def test_ligru_state_bounded_by_clip():
    m = make("ligru", clip=0.5)
    with torch.no_grad():
        m.cell.w_ih.mul_(50)   # drive the candidate far past the clip
        _, h = m(torch.randn(2, 50) * 5)
    assert h.min() >= 0 and h.max() <= 0.5 + 1e-6


def test_miru_fixed_constants():
    m = make("miru", miru_lambda=0.7, miru_beta=0.55)
    lam, beta = m.cell.lam_beta()
    assert torch.allclose(lam, torch.full((H,), 0.7))
    assert torch.allclose(beta, torch.full((H,), 0.55))


def test_unknown_cell():
    with pytest.raises(ValueError):
        SpikeRNN(H, cell="lstm")


@pytest.mark.parametrize("cell", CELLS)
def test_weights_dict_has_config(cell):
    w = make(cell).weights_dict()
    assert str(w["cell"]) == cell and int(w["hidden"]) == H


def test_freeze_recurrent_refused_when_cell_has_no_recurrent_weights():
    """minGRU's gates never see h: a 'frozen' run would silently duplicate the plain one."""
    with pytest.raises(ValueError, match="mingru"):
        SpikeRNN(H, cell="mingru", freeze_recurrent=True)
