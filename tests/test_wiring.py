"""--cell through training, the sweep, export and the CPU baseline, on a tiny synthetic dataset."""

import json

import numpy as np
import pytest
import torch

from bench.cpu_baseline import build_model, time_frames
from quant.cells_numpy import forward
from train.model import CELLS, SpikeRNN
from train.sweep import main as sweep_main
from train.sweep import sweep_hidden
from train.train import parser, run, run_name


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """12 neurons x 300 frames in data/pipeline.py's processed format."""
    d = tmp_path_factory.mktemp("processed")
    rng = np.random.default_rng(0)
    n, T = 12, 300
    spikes = rng.random((n, T)) < 0.03
    kernel = np.exp(-np.arange(40) / 10.0)
    dff = np.stack([np.convolve(s, kernel)[:T] for s in spikes]) + 0.05 * rng.standard_normal((n, T))
    np.savez_compressed(
        d / "cascade_30hz.npz",
        dff=dff.ravel().astype(np.float32), rate=spikes.ravel().astype(np.float32),
        offsets=np.arange(n + 1) * T,
        neuron_id=np.array([f"n{i}" for i in range(n)]), dataset=np.array(["synth"] * n),
        noise_level=np.full(n, 1.0, dtype=np.float32),
        noise_bin=np.array(["low", "medium", "high"] * 4),
        split=np.array(["train"] * 6 + ["val"] * 3 + ["test"] * 3),
    )
    (d / "meta.json").write_text(json.dumps({"input_scale": float(dff.std())}))
    return d / "cascade_30hz.npz"


def tiny(data, out, *extra):
    return parser().parse_args([
        "--data", str(data), "--out", str(out), "--hidden", "4", "--epochs", "2", "--steps-per-epoch", "2",
        "--batch", "4", "--length", "32", "--warmup", "8", *extra])


@pytest.mark.parametrize("cell", CELLS)
def test_train_exports_every_cell(data, tmp_path, cell):
    metrics = run(tiny(data, tmp_path, "--cell", cell))
    assert metrics["config"]["cell"] == cell
    w = dict(np.load(tmp_path / run_name(tiny(data, tmp_path, "--cell", cell)) / "weights.npz"))
    assert str(w["cell"]) == cell
    model = SpikeRNN.from_weights(w)
    x = np.random.default_rng(0).standard_normal((20, 3))
    with torch.no_grad():
        y, _ = model(torch.from_numpy(x.T.astype(np.float32)))
    np.testing.assert_allclose(forward(w, x), y.numpy().T, atol=1e-5)


def test_run_names(data, tmp_path):
    name = lambda *a: run_name(tiny(data, tmp_path, *a))
    assert name() == "H4_all_s0"                                   # unchanged for the GRU baseline
    assert name("--cell", "mgu") == "mgu_H4_all_s0"
    assert name("--freeze-recurrent") == "rgru_H4_all_s0"
    assert name("--cell", "miru", "--miru-learn") == "miru-learn_H4_all_s0"
    assert name("--cell", "ligru", "--freeze-recurrent") == "ligru-frozen_H4_all_s0"
    assert name("--cell", "ligru") == "ligru_H4_all_s0"                 # clipped (default c = 1)
    assert name("--cell", "ligru", "--clip", "inf") == "ligru-relu_H4_all_s0"
    assert name("--target-delay", "8") == "H4_all_s0_D8"            # never overwrites the D = 3 runs


def test_frozen_recurrent_weights_do_not_train(data, tmp_path):
    args = tiny(data, tmp_path, "--freeze-recurrent")
    torch.manual_seed(args.seed)
    init = SpikeRNN(4, cell="gru").state_dict()["gru.weight_hh_l0"].clone()   # same seed, same init
    run(args)
    w = np.load(tmp_path / run_name(args) / "weights.npz")
    np.testing.assert_array_equal(w["gru.weight_hh_l0"], init.numpy())


def test_sweep_hidden_matches_state_bits():
    assert sweep_hidden("gru", 32, match_state=True) == 32
    assert sweep_hidden("mingru", 32, match_state=True) == 16   # two state vectors
    assert sweep_hidden("mingru", 32, match_state=False) == 32


def test_sweep_writes_cell_column(data, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "sweep", "--cells", "gru", "mingru", "--hidden", "4", "--seeds", "0", "--noise-bins", "all", "--match-state",
        "--data", str(data), "--out", str(tmp_path), "--epochs", "1", "--steps-per-epoch", "1",
        "--batch", "2", "--length", "16", "--warmup", "4"])
    sweep_main()
    lines = (tmp_path / "sweep_results.csv").read_text().splitlines()
    assert lines[0].startswith("cell,hidden,state_words,")
    assert any(l.startswith("mingru,2,4,") for l in lines)


@pytest.mark.parametrize("cell", CELLS)
def test_cpu_baseline_runs_every_cell(cell):
    model = build_model(SpikeRNN(4, cell=cell).weights_dict())
    assert time_frames(model, n_neurons=3, frames=2, warmup=1).shape == (2,)


def test_export_refuses_cells_without_a_kernel(tmp_path):
    from quant.export_hls import main as export_main
    path = tmp_path / "w.npz"
    SpikeRNN(4, cell="mgu").export_npz(path)
    with pytest.raises(SystemExit, match="GRU"):
        export_main(["--weights", str(path), "--out", str(tmp_path / "gen")])


@pytest.mark.parametrize("state_words", [9, 1])
def test_sweep_hidden_refuses_state_that_does_not_split(state_words):
    with pytest.raises(SystemExit, match="mingru"):
        sweep_hidden("mingru", state_words, match_state=True)


def test_conv_front_end_streams_and_matches_numpy(data, tmp_path):
    """The conv front end carries its last K - 1 samples across chunks and matches the NumPy reference."""
    args = tiny(data, tmp_path, "--conv-taps", "5")
    assert run_name(args) == "H4_all_s0_conv5"
    run(args)
    w = dict(np.load(tmp_path / run_name(args) / "weights.npz"))
    model = SpikeRNN.from_weights(w)
    x = np.random.default_rng(0).standard_normal((40, 3)).astype(np.float32)
    with torch.no_grad():
        whole, _ = model(torch.from_numpy(x.T))
        a, state = model(torch.from_numpy(x.T[:, :13]))
        b, _ = model(torch.from_numpy(x.T[:, 13:]), state)
    np.testing.assert_allclose(torch.cat([a, b], 1).numpy(), whole.numpy(), atol=1e-6)
    np.testing.assert_allclose(forward(w, x.astype(np.float64)), whole.numpy().T, atol=1e-5)
    x2 = x.copy()
    x2[20] += 3.0                                          # causal: frames before 20 are unchanged
    with torch.no_grad():
        moved, _ = model(torch.from_numpy(x2.T))
    np.testing.assert_array_equal(moved.numpy()[:, :20], whole.numpy()[:, :20])
