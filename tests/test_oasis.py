"""bench/oasis_baseline.py: online OASIS AR(1) read causally with the target delay."""

import numpy as np
import pytest

from bench.oasis_baseline import OnlineOasis, oasis_causal, rate_kernel

GAMMA = 0.9


def calcium(spikes, gamma=GAMMA):
    c = np.zeros(len(spikes))
    for t, s in enumerate(spikes):
        c[t] = (gamma * c[t - 1] if t else 0.0) + s
    return c


def spike_train(T=300, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(T)
    s[rng.choice(np.arange(5, T), size=15, replace=False)] = rng.uniform(1.0, 3.0, size=15)
    return s


def test_recovers_spikes_from_noise_free_calcium():
    s = spike_train()
    o = OnlineOasis(GAMMA, s_min=0.5)
    for y in calcium(s):
        o.step(y)
    np.testing.assert_allclose(o.recent_spikes(len(s)), s, atol=1e-9)


def test_each_spike_is_known_on_its_own_frame_when_data_is_clean():
    s = spike_train()
    o = OnlineOasis(GAMMA, s_min=0.5)
    for t, y in enumerate(calcium(s)):
        o.step(y)
        assert o.recent_spikes(1)[0] == pytest.approx(s[t])


def test_output_never_uses_future_frames():
    rng = np.random.default_rng(1)
    y = calcium(spike_train()) + 0.2 * rng.standard_normal(300)
    y2 = y.copy()
    y2[150:] = rng.standard_normal(150) * 5
    k = rate_kernel(delay=3, sigma_frames=6)
    np.testing.assert_array_equal(oasis_causal(y, GAMMA, 0.3, k)[:150], oasis_causal(y2, GAMMA, 0.3, k)[:150])


def test_matches_the_official_compiled_package():
    oasis_methods = pytest.importorskip("oasis.oasis_methods")
    rng = np.random.default_rng(2)
    y = calcium(spike_train()) + 0.3 * rng.standard_normal(300)
    for s_min in (0.0, 0.5):
        _, s = oasis_methods.oasisAR1(y, GAMMA, 0.0, s_min)
        o = OnlineOasis(GAMMA, s_min)
        for v in y:
            o.step(v)
        np.testing.assert_allclose(o.recent_spikes(len(y))[1:], s[1:], atol=1e-9)


def test_output_is_the_target_kernel_over_known_spikes():
    s = np.zeros(80)
    s[20] = 2.0
    k = rate_kernel(delay=3, sigma_frames=6)
    out = oasis_causal(calcium(s), GAMMA, 0.5, k)
    np.testing.assert_allclose(out[20:20 + len(k)], 2.0 * k, atol=1e-9)
    assert np.all(out[:20] == 0)
    assert np.argmax(k) == 3   # weight peaks on the frame the delayed target is centred on
