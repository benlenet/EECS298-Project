"""quant/accuracy.py: the pass rule, the widening ladder, and one end-to-end run on the C++ reference."""

import json
import shutil

import numpy as np
import pytest

from quant.accuracy import find_include, fixed_predict, ladder, passes
from quant.export_hls import FORMATS
from quant.fixed import parse_fmt
from quant.gru_numpy import load_weights
from train.model import SpikeRNN
from train.train import load_scored, parser, predict, run, run_name

BASE = {k: parse_fmt(v) for k, v in FORMATS.items()}


def summary(**medians):
    return {b: {"median": v} for b, v in medians.items()}


def test_pass_needs_every_noise_bin_under_the_tolerance():
    fl = summary(all=0.70, low=0.80, medium=0.70, high=0.60)
    assert passes(fl, summary(all=0.69, low=0.795, medium=0.695, high=0.591))
    assert not passes(fl, summary(all=0.699, low=0.80, medium=0.70, high=0.589))   # high drops 0.011


def test_ladder_widens_weights_then_free_operands_then_state():
    steps = ladder(BASE)
    assert [s[0] for s in steps] == ["given", "weights-18", "data-act-out+2", "state+2", "state+4"]
    f = dict(steps)
    assert f["weights-18"]["weight"] == (18, 4) and f["weights-18"]["state"] == BASE["state"]
    assert f["data-act-out+2"]["data"] == (18, 6) and f["data-act-out+2"]["act"] == (18, 2)
    assert f["data-act-out+2"]["state"] == BASE["state"]
    assert f["state+2"]["state"] == (18, 2) and f["state+4"]["state"] == (20, 2)


def test_ladder_skips_steps_that_change_nothing():
    wide = BASE | {"weight": (18, 4)}
    assert [s[0] for s in ladder(wide)][:2] == ["given", "data-act-out+2"]


def _toolchain():
    try:
        return shutil.which("g++") and find_include()
    except SystemExit:
        return None


@pytest.mark.skipif(not _toolchain(), reason="needs g++ and the Vitis HLS headers")
@pytest.mark.parametrize("conv_taps", [0, 5])
def test_reference_matches_float_and_writes_val_and_test_rows(tmp_path, conv_taps):
    rng = np.random.default_rng(0)
    n, T = 12, 300
    spikes = rng.random((n, T)) < 0.03
    dff = np.stack([np.convolve(s, np.exp(-np.arange(40) / 10.0))[:T] for s in spikes])
    d = tmp_path / "data"
    d.mkdir()
    np.savez_compressed(
        d / "cascade_30hz.npz", dff=dff.ravel().astype(np.float32), rate=spikes.ravel().astype(np.float32),
        offsets=np.arange(n + 1) * T, neuron_id=np.array([f"n{i}" for i in range(n)]),
        dataset=np.array(["synth"] * n), noise_level=np.ones(n, np.float32),
        noise_bin=np.array(["low", "medium", "high"] * 4), split=np.array(["train"] * 6 + ["val"] * 3 + ["test"] * 3))
    (d / "meta.json").write_text(json.dumps({"input_scale": float(dff.std())}))
    args = parser().parse_args(["--data", str(d / "cascade_30hz.npz"), "--out", str(tmp_path / "runs"), "--hidden", "4",
                                "--epochs", "2", "--steps-per-epoch", "5", "--batch", "4", "--length", "32", "--warmup", "8",
                                "--conv-taps", str(conv_taps)])
    run(args)
    folder = tmp_path / "runs" / run_name(args)
    # Plumbing: the C++ reference at 16 bits tracks the float model to within the LUT's resolution.
    w = load_weights(folder / "weights.npz")
    split, _ = load_scored(str(d / "cascade_30hz.npz"), 3, 40)
    model = SpikeRNN.from_weights(w).eval()
    fixed = fixed_predict(folder / "weights.npz", BASE, split["val"], float(w["input_scale"]), tmp_path / "fx", "g++",
                          find_include())
    for r, y in zip(split["val"], fixed):
        np.testing.assert_allclose(y, predict(model, r["dff"], float(w["input_scale"]), "cpu"), atol=0.01)

    from quant.accuracy import main
    main(["--run", str(folder)])
    rows = (tmp_path / "runs" / run_name(args) / "fixed_accuracy.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 4
