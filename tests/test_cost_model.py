"""Step 2.5 screens S1 (op counts) and S2 (bounds): screen/cost_model.py."""

import math

import pytest

from screen.cost_model import SCREEN_CELLS, Hardware, costs, frame_cycles, max_neurons, neuron_step_bounds, speedup
from train.model import CELLS, SpikeRNN


def test_cells_cover_model_plus_rgru():
    assert set(SCREEN_CELLS) == set(CELLS) | {"rgru"}


def test_gru_counts_h32():
    c = costs("gru", 32)
    assert (c.mat_macs, c.vec_macs, c.nonlin, c.state_words) == (3 * 32 * 32, 6 * 32, 3 * 32, 32)


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("H", [8, 16])
def test_weight_count_matches_model(cell, H):
    assert costs(cell, H).n_weights == SpikeRNN(H, cell=cell).n_params()


def test_rgru_stores_no_recurrent_weights():
    assert costs("rgru", 32).stored_weights == costs("gru", 32).n_weights - 3 * 32 * 32
    assert costs("rgru", 32).mat_macs == costs("gru", 32).mat_macs


def test_mingru_keeps_two_state_vectors():
    assert costs("mingru", 16).state_words == 32


@pytest.mark.parametrize("H", [8, 16, 32, 64])
def test_gru_calibrated_to_one_row_per_cycle(H):
    """With the default hardware the GRU runs one gate row per cycle, like the current kernel's ROW loop."""
    hw = Hardware.calibrated(H)
    assert math.ceil(max(neuron_step_bounds("gru", H, hw, 1024).values())) == H


def test_equal_h_ranking():
    hw = Hardware.calibrated(32)
    s = {c: speedup(c, 32, 32, hw, n_neurons=10_000) for c in SCREEN_CELLS}
    assert s["gru"] == pytest.approx(1.0) and s["rgru"] == pytest.approx(1.0)
    assert 2.5 < s["miru"] < 3.2
    for c in ("mgu", "ligru", "mingru"):
        assert 1.3 < s[c] < 1.7
    assert s["miru"] == max(s.values())


def test_fixed_overhead_shrinks_speedup_when_neurons_are_sequential():
    hw = Hardware.calibrated(32)
    inter = speedup("miru", 32, 32, hw, 1024, interleaved=True)
    seq = speedup("miru", 32, 32, hw, 1024, interleaved=False)
    assert seq < inter
    assert seq == pytest.approx((32 + hw.depth) / (11 + hw.depth))


def test_smaller_h_is_lookup_bound_until_tables_are_replicated():
    """Halving H cuts MACs ~4x, but with the GRU's 3 LUT ports the sigmoid/tanh lookups only halve."""
    hw = Hardware.calibrated(32)
    assert max(neuron_step_bounds("gru", 16, hw, 10_000).items(), key=lambda kv: kv[1])[0] == "nonlinear"
    assert speedup("gru", 16, 32, hw, 10_000) == pytest.approx(2.0, rel=1e-3)
    assert speedup("gru", 16, 32, hw.replace(nl_ports=12), 10_000) > 3


def test_state_port_bound_can_bind():
    """With unlimited multipliers, a small state memory's ports set the pace."""
    hw = Hardware.calibrated(32).replace(lanes=10_000, nl_ports=10_000)
    b = neuron_step_bounds("mingru", 32, hw, 1024)
    assert max(b, key=b.get) == "state_port"
    bits = 1024 * 64 * hw.state_bits                      # N x state words x W
    banks = math.ceil(bits / hw.block_bits)
    assert b["state_port"] == pytest.approx(64 * hw.state_bits / (banks * hw.port_bits))


def test_frame_cycles():
    hw = Hardware.calibrated(32)
    assert frame_cycles("gru", 32, hw, 100, interleaved=True) == 100 * 32 + hw.depth
    assert frame_cycles("gru", 32, hw, 100, interleaved=False) == 100 * (32 + hw.depth)


def test_max_neurons_memory_limited_gru_h32():
    hw = Hardware.calibrated(32)
    free = (hw.bram36 - hw.bram36_used) * 36864 + hw.uram * 294912
    assert max_neurons("gru", 32, hw) == int(hw.state_fraction * free // (32 * hw.state_bits))


def test_max_neurons_time_limited_when_slow():
    hw = Hardware.calibrated(32).replace(clock_mhz=1)   # 33,333 cycles per frame
    assert max_neurons("gru", 32, hw) == (1_000_000 // 30 - hw.depth) // 32


def test_table_equal_h_rows_compare_against_gru_at_same_h():
    """Equal-H rows: GRU at H vs cell at H. Accuracy-matched rows: GRU at the knee vs cell at its H."""
    from screen.cost_model import table
    hw = Hardware.calibrated(32)
    rows = table([8, 16, 32], 32, {"miru": 16}, hw, 1024)
    for r in rows:
        if r["cell"] == "gru" and not r["accuracy_matched"]:
            assert r["speedup"] == pytest.approx(1.0)
    matched = next(r for r in rows if r["accuracy_matched"])
    assert matched["speedup"] == pytest.approx(speedup("miru", 16, 32, hw, 1024), abs=1e-3)


def test_weight_port_bound_counts_each_weight_once():
    hw = Hardware.calibrated(32).replace(weight_bw_bits=1000)
    b = neuron_step_bounds("miru", 32, hw, 1024)
    assert b["weight_port"] == pytest.approx(costs("miru", 32).stored_weights * hw.weight_bits / 1000)
