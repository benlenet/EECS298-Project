"""train/noise.py: CASCADE-style artificial noise."""

import numpy as np

from data.pipeline import noise_level
from train.noise import add_noise, noisy_copy


def test_reaches_target_noise_level():
    rng = np.random.default_rng(0)
    t = np.arange(30_000) / 30.0
    clean = (0.2 * np.sin(2 * np.pi * 0.1 * t)).astype(np.float32)   # slow signal, ~zero own noise
    for target in (2.0, 5.0, 8.0):
        nu = noise_level(add_noise(clean, 0.0, target, rng), 30.0)
        assert abs(nu - target) / target < 0.05


def test_levels_add_in_quadrature():
    rng = np.random.default_rng(1)
    base = add_noise(np.zeros(30_000, np.float32), 0.0, 3.0, rng)
    nu = noise_level(add_noise(base, 3.0, 5.0, rng), 30.0)
    assert abs(nu - 5.0) / 5.0 < 0.05


def test_noisier_traces_are_left_alone():
    x = np.random.default_rng(2).standard_normal(500).astype(np.float32)
    assert np.array_equal(add_noise(x, 6.0, 4.0, np.random.default_rng(3)), x)


def test_batch_matches_per_trace_scale():
    rng = np.random.default_rng(4)
    x = np.zeros((2, 20_000), np.float32)
    y = add_noise(x, np.array([0.0, 0.0]), np.array([2.0, 8.0]), rng)
    assert abs(noise_level(y[0], 30.0) - 2.0) < 0.1 and abs(noise_level(y[1], 30.0) - 8.0) < 0.4


def test_noisy_copy_is_deterministic_and_keeps_originals():
    recs = [{"dff": np.zeros(1000, np.float32), "noise_level": 0.5, "rate": np.zeros(1000, np.float32)}]
    a, b = noisy_copy(recs, 4.0), noisy_copy(recs, 4.0)
    assert np.array_equal(a[0]["dff"], b[0]["dff"]) and not np.array_equal(a[0]["dff"], recs[0]["dff"])
    assert noisy_copy(recs, 0) is recs
