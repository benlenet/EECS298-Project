import numpy as np
import pytest
import torch

from bench.native_cv import make_folds
from bench.native_latency import DELAYS_MS, timing_indices
from train.native import Trial
from train.native_model import NativeSpikeRNN


@pytest.mark.parametrize("cell", ["gru", "cnn-gru"])
def test_native_predictions_match_streaming_and_ignore_future_samples(cell):
    torch.manual_seed(0)
    model = NativeSpikeRNN(cell, 8).eval()
    inputs = torch.randn(2, 40, 1)
    with torch.inference_mode():
        all_rates, _ = model(inputs)
        state = None
        chunks = []
        for chunk in inputs.split([1, 3, 14, 22], dim=1):
            rates, state = model(chunk, state)
            chunks.append(rates)
        torch.testing.assert_close(torch.cat(chunks, dim=1), all_rates)
        updated = inputs.clone()
        updated[:, 18:] += 10
        updated_rates, _ = model(updated)
        torch.testing.assert_close(updated_rates[:, :18], all_rates[:, :18])


def test_native_deadlines_use_the_latest_available_sample():
    time = np.array([0.0, 0.03, 0.11, 0.17, 0.27, 0.32, 0.53, 0.77])
    targets, observed = timing_indices(time, warmup=1)
    for delay, indices in zip(DELAYS_MS, observed, strict=True):
        deadlines = time[targets] + delay / 1000
        assert (indices >= targets).all()
        assert (time[indices] <= deadlines).all()
        assert (time[indices + 1] > deadlines).all()


def test_native_neuron_folds_cover_each_neuron_once():
    time = np.arange(3, dtype=float)
    groups = {str(i): [Trial(str(i), "low", time, time, time)] for i in range(11)}
    folds = make_folds(groups, 5, 73)
    assert sorted(neuron for fold in folds for neuron in fold["test"]) == sorted(groups)
    for fold in folds:
        assert set(fold["train"]).isdisjoint(fold["test"])


def test_delayed_rate_uses_the_last_sample_at_or_before_the_delay():
    from train.native import delayed_rate
    time = np.array([0.0, 0.04, 0.08, 0.12, 0.16, 0.20])
    trial = Trial("n", "low", time, np.arange(6, dtype=np.float32), time)
    np.testing.assert_array_equal(delayed_rate(trial, 0), trial.rate)
    # 100 ms back from 0.12 is 0.02 -> sample 0; from 0.20 is 0.10 -> sample 2
    np.testing.assert_array_equal(delayed_rate(trial, 100), [0, 0, 0, 0, 1, 2])


def test_neuron_sampling_gives_each_source_neuron_equal_weight():
    from train.native import sampling_probabilities
    t = np.zeros(3)
    trials = [Trial("a", "low", t, t, t), Trial("a", "low", t, t, t), Trial("b", "low", t, t, t)]
    starts = np.array([30, 10, 5])
    p = sampling_probabilities(trials, starts, "neuron")
    np.testing.assert_allclose([p[0] + p[1], p[2]], [0.5, 0.5])
    np.testing.assert_allclose(sampling_probabilities(trials, starts, "length"), starts / starts.sum())


def test_conv_size_changes_cost_and_stays_causal():
    from train.native_model import model_cost
    model = NativeSpikeRNN("cnn-gru", 8, taps=9, channels=4).eval()
    assert model_cost(model)["state_words_per_neuron"] == 8 + 8
    inputs = torch.randn(1, 30, 1)
    with torch.inference_mode():
        whole, _ = model(inputs)
        first, state = model(inputs[:, :11])
        rest, _ = model(inputs[:, 11:], state)
    torch.testing.assert_close(torch.cat((first, rest), dim=1), whole)


def test_grid_config_names_round_trip():
    from bench.native_grid import Config
    for c in (Config("gru", 16, "mse", 2500, 0), Config("cnn-gru", 32, "neuron", 10000, 100, 9, 16, 2)):
        assert Config.parse(c.name, c.seed) == c


def test_bootstrap_paired_difference():
    import numpy as np
    from bench.native_ci import bootstrap
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 50)
    d, (lo, hi) = bootstrap(x, x, 500, rng)
    assert d == 0 and lo == 0 and hi == 0
    d, (lo, hi) = bootstrap(x + 0.1, x, 500, rng)
    assert abs(d - 0.1) < 1e-12 and lo <= 0.1 + 1e-12 <= hi + 2e-12
