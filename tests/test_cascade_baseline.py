"""bench/cascade_baseline.py: CASCADE's network, centred windows and frame alignment."""

import numpy as np
import torch

from bench.cascade_baseline import BEFORE, WINDOW, CascadeNet, predict, train_windows


def test_network_shape_and_size():
    torch.manual_seed(0)
    net = CascadeNet()
    assert net(torch.zeros(7, WINDOW)).shape == (7,)
    # Conv 31*30+30, 19*30*40+40, 5*40*50+50; Dense 50*10+10; out 20+1
    assert sum(p.numel() for p in net.parameters()) == 960 + 22840 + 10050 + 510 + 21


def test_estimate_for_frame_t_sees_frames_t_minus_32_to_t_plus_31():
    torch.manual_seed(0)
    net = CascadeNet()
    dff = np.random.default_rng(0).normal(size=200).astype(np.float32)
    base = predict(net, dff, 1.0)
    assert base.shape == (200,)
    t = 100
    for k in (t - BEFORE, t + WINDOW - BEFORE - 1):   # window edges: change the output
        x = dff.copy()
        x[k] += 5.0
        assert predict(net, x, 1.0)[t] != base[t]
    for k in (t - BEFORE - 1, t + WINDOW - BEFORE):   # just outside: no effect
        x = dff.copy()
        x[k] += 5.0
        assert predict(net, x, 1.0)[t] == base[t]


def test_predict_matches_a_full_window_by_hand():
    torch.manual_seed(0)
    net = CascadeNet().eval()
    dff = np.random.default_rng(1).normal(size=150).astype(np.float32)
    t = 70
    with torch.no_grad():
        direct = net(torch.from_numpy(dff[t - BEFORE:t - BEFORE + WINDOW] / 2.0)[None]).item()
    assert np.isclose(predict(net, dff, 2.0)[t], direct, rtol=1e-5)


def test_training_targets_are_the_window_centres():
    recs = [{"dff": np.arange(100, dtype=np.float32), "rate": np.arange(100, dtype=np.float32) * 10},
            {"dff": np.arange(80, dtype=np.float32) + 1000, "rate": np.arange(80, dtype=np.float32) * 10 + 5}]
    trace, starts, targets = train_windows(recs, 1.0)
    assert len(starts) == (100 - WINDOW + 1) + (80 - WINDOW + 1)   # full windows only, none across recordings
    for i in (0, 20, len(starts) - 1):
        w = trace[starts[i]:starts[i] + WINDOW].numpy()
        rec = recs[0] if w[0] < 1000 else recs[1]
        centre = int(w[BEFORE] - (1000 if rec is recs[1] else 0))
        assert targets[i] == rec["rate"][centre]
