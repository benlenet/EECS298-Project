"""train/baselines.py: the causal linear-filter baseline."""

import numpy as np

from train.baselines import fit, lagged, predict
from train.train import delay_target


def test_lagged_is_causal_with_zero_history():
    X = lagged(np.array([1.0, 2.0, 3.0]), taps=2)
    assert X.tolist() == [[1, 0, 1], [2, 1, 1], [3, 2, 1]]


def test_fit_recovers_a_known_delayed_filter():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(4):
        x = rng.standard_normal(3000)
        y = 2.0 + np.convolve(x, [0.5, 1.0, 0.25])[:len(x)]        # y[t] from x[t], x[t-1], x[t-2]
        rate = np.concatenate([y[2:], [0, 0]])                       # the rate leads dF/F by 2 frames
        recs.append({"neuron_id": f"n{i}", "dff": x.astype(np.float32),
                     "rate": delay_target(rate, 2).astype(np.float32)})   # as train.load_scored delays it
    coef = fit(recs, scale=1.0, taps=6, warmup=8, ridge=0.0)
    # delayed rate[t] = y[t] = 2 + 0.5 x[t] + x[t-1] + 0.25 x[t-2]
    assert np.allclose(coef, [0.5, 1.0, 0.25, 0, 0, 0, 2.0], atol=1e-3)
    assert np.all(predict(coef, recs[0]["dff"], 1.0) >= 0)
