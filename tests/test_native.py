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
