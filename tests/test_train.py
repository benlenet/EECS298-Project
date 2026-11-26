"""Target delay, median scoring, neuron weighting and R^2 in train.train / train.sweep, on tiny synthetic data."""

import json

import numpy as np
import pytest
import torch

from train.metrics import r2
from train.model import SpikeRNN
from train.sweep import main as sweep_main
from train.train import delay_target, neuron_weights, parser, predict, predict_many, run, window_probs

LAG = 3   # frames by which dF/F trails the rate in the synthetic data


@pytest.fixture(scope="module")
def lagged(tmp_path_factory):
    """dF/F is the rate delayed by LAG frames, so a delay of LAG makes the raw baseline exact."""
    d = tmp_path_factory.mktemp("lagged")
    rng = np.random.default_rng(0)
    n, T = 12, 200
    rate = rng.random((n, T)).astype(np.float32)
    dff = np.concatenate([np.zeros((n, LAG), np.float32), rate[:, :-LAG]], axis=1)
    np.savez_compressed(
        d / "cascade_30hz.npz",
        dff=dff.ravel(), rate=rate.ravel(), offsets=np.arange(n + 1) * T,
        neuron_id=np.array([f"n{i}" for i in range(n)]), dataset=np.array(["synth"] * n),
        noise_level=np.ones(n, np.float32), noise_bin=np.array(["low", "medium", "high"] * 4),
        split=np.array(["train"] * 6 + ["val"] * 3 + ["test"] * 3),
    )
    (d / "meta.json").write_text(json.dumps({"input_scale": float(dff.std())}))
    return d / "cascade_30hz.npz"


def tiny(data, out, *extra):
    return parser().parse_args([
        "--data", str(data), "--out", str(out), "--hidden", "4", "--epochs", "1", "--steps-per-epoch", "1",
        "--batch", "4", "--length", "32", "--warmup", "8", *extra])


def test_delay_target_shifts_rate_later():
    np.testing.assert_array_equal(delay_target(np.array([1., 2, 3, 4, 5]), 2), [0, 0, 1, 2, 3])
    np.testing.assert_array_equal(delay_target(np.array([1., 2, 3]), 0), [1, 2, 3])


def test_default_delay_is_three_frames(lagged, tmp_path):
    assert tiny(lagged, tmp_path).target_delay == 3


def test_baseline_scored_against_delayed_rate(lagged, tmp_path):
    test = run(tiny(lagged, tmp_path, "--target-delay", str(LAG)))["test"]
    assert test["raw_dff_baseline"]["median"] == pytest.approx(1.0)
    undelayed = run(tiny(lagged, tmp_path, "--target-delay", "0", "--name", "d0"))["test"]
    assert undelayed["raw_dff_baseline"]["median"] < 0.5


def test_delay_longer_than_warmup_is_refused(lagged, tmp_path):
    with pytest.raises(SystemExit, match="warmup"):
        run(tiny(lagged, tmp_path, "--target-delay", "9"))


def test_sweep_reports_median_per_noise_bin(lagged, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "sweep", "--hidden", "4", "--seeds", "0", "--data", str(lagged), "--out", str(tmp_path),
        "--epochs", "1", "--steps-per-epoch", "1", "--batch", "2", "--length", "16", "--warmup", "4"])
    sweep_main()
    rows = (tmp_path / "sweep_results.csv").read_text().splitlines()
    assert rows[0] == "cell,hidden,state_words,trained_on,split,eval_on,median_corr_mean,median_corr_std,n_seeds"
    cols = [r.split(",") for r in rows[1:]]
    assert {c[3] for c in cols} == {"all"}                            # Step 9 dropped: no per-bin training
    assert {c[4] for c in cols} == {"val", "test"}                    # H is chosen on val, test is only reported
    assert {c[5] for c in cols} == {"all", "low", "medium", "high"}


def test_sweeps_of_different_cells_add_up(lagged, tmp_path, monkeypatch):
    """A second sweep keeps the first one's rows, and variant flags get their own label."""
    common = ["--hidden", "4", "--seeds", "0", "--data", str(lagged), "--out", str(tmp_path),
              "--epochs", "1", "--steps-per-epoch", "1", "--batch", "2", "--length", "16", "--warmup", "4"]
    for extra in ([], ["--freeze-recurrent"], ["--cells", "miru", "--miru-learn"], ["--loss", "nmse"]):
        monkeypatch.setattr("sys.argv", ["sweep", *common, *extra])
        sweep_main()
    rows = (tmp_path / "sweep_results.csv").read_text().splitlines()[1:]
    assert {r.split(",")[0] for r in rows} == {"gru", "rgru", "miru-learn", "gru+nmse"}   # never pooled with gru
    monkeypatch.setattr("sys.argv", ["sweep", "--tabulate", "--out", str(tmp_path)])
    sweep_main()                                                      # rebuild only: same table
    assert (tmp_path / "sweep_results.csv").read_text().splitlines()[1:] == rows


def test_neuron_weights_equalize_rate_variance():
    rng = np.random.default_rng(0)
    recs = [{"neuron_id": f"n{i}", "rate": rng.standard_normal(500).astype(np.float32) * s}
            for i, s in enumerate([1.0, 1.0, 2.0, 10.0])]
    recs.append({"neuron_id": "n3", "rate": rng.standard_normal(500).astype(np.float32) * 10.0})
    w = neuron_weights(recs)
    assert w[3] == w[4]                                 # one weight per neuron, not per recording
    assert w[3] < w[2] < w[0]                           # louder neurons weigh less
    assert w[3] == pytest.approx(w[0] / 100, rel=0.3)   # 1 / variance


def test_window_probs_by_neuron_gives_each_neuron_equal_share():
    recs = [{"neuron_id": "a", "dff": np.zeros(1000)}, {"neuron_id": "a", "dff": np.zeros(3000)},
            {"neuron_id": "b", "dff": np.zeros(500)}]
    p = window_probs(recs, 100, by="neuron")
    assert p[0] + p[1] == pytest.approx(0.5) and p[2] == pytest.approx(0.5)
    assert p[1] > p[0]                                  # within a neuron, by length
    assert window_probs(recs, 100)[1] > 0.6             # by length, neuron a dominates


def test_chunked_predict_matches_one_pass():
    torch.manual_seed(0)
    model = SpikeRNN(8).eval()
    dff = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    whole = predict(model, dff, 1.0, torch.device("cpu"), chunk=10**6)
    np.testing.assert_allclose(predict(model, dff, 1.0, torch.device("cpu"), chunk=97), whole, atol=1e-5)


def test_r2_is_one_for_exact_and_zero_for_the_mean():
    t = np.array([1.0, 3.0, 2.0, 5.0])
    assert r2(t, t) == pytest.approx(1.0)
    assert r2(np.full(4, t.mean()), t) == pytest.approx(0.0)
    assert r2(2 * t, t) < 0.5                           # correlation 1, wrong scale


def test_neuron_weighted_run_reports_r2(lagged, tmp_path):
    m = run(tiny(lagged, tmp_path, "--loss", "nmse", "--sample", "neuron"))
    assert m["config"]["name"] == "H4_all_s0_nmse_byneuron"
    assert {"r2", "r2_low", "r2_medium", "r2_high"} <= set(m["val"])


def test_noise_training_runs_and_reports_noisy_scores(lagged, tmp_path):
    m = run(tiny(lagged, tmp_path, "--aug-noise", "0,6", "--val-noise", "0,4", "--eval-noise", "0,4"))
    assert m["config"]["name"] == "H4_all_s0_aug0-6"
    assert set(m["val_noise"]) == set(m["test_noise"]) == {"0.0", "4.0"}
    assert m["val_noise"]["0.0"]["all"] == m["val"]["all"]           # level 0 is the clean set


def test_batched_chunked_predict_matches_predict():
    torch.manual_seed(0)
    model = SpikeRNN(8, cell="mgu").eval()
    rng = np.random.default_rng(1)
    recs = [{"dff": rng.standard_normal(n).astype(np.float32)} for n in (300, 1000, 50)]
    many = predict_many(model, recs, 2.0, torch.device("cpu"), batch=2, chunk=97)
    for r, y in zip(recs, many):
        np.testing.assert_allclose(y, predict(model, r["dff"], 2.0, torch.device("cpu")), atol=1e-5)
