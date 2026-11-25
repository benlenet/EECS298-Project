"""Target delay and median scoring in train.train / train.sweep, on a tiny synthetic dataset."""

import json

import numpy as np
import pytest

from train.sweep import main as sweep_main
from train.train import delay_target, parser, run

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
    for extra in ([], ["--freeze-recurrent"], ["--cells", "miru", "--miru-learn"]):
        monkeypatch.setattr("sys.argv", ["sweep", *common, *extra])
        sweep_main()
    rows = (tmp_path / "sweep_results.csv").read_text().splitlines()[1:]
    assert {r.split(",")[0] for r in rows} == {"gru", "rgru", "miru-learn"}
    monkeypatch.setattr("sys.argv", ["sweep", "--tabulate", "--out", str(tmp_path)])
    sweep_main()                                                      # rebuild only: same table
    assert (tmp_path / "sweep_results.csv").read_text().splitlines()[1:] == rows
