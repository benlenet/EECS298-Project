"""Float GRU forward pass in NumPy, matching torch.nn.GRU's gate order (r, z, n).

Used to export expected float outputs and to profile value ranges without
needing PyTorch on the machine that runs HLS.
"""

import numpy as np


def load_weights(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def random_weights(hidden, seed=0):
    """PyTorch-style uniform(-1/sqrt(H), 1/sqrt(H)) init, for HLS work before a trained model exists."""
    rng = np.random.default_rng(seed)
    k = 1.0 / np.sqrt(hidden)
    u = lambda *shape: rng.uniform(-k, k, size=shape).astype(np.float32)
    return {
        "hidden": np.array(hidden), "out_act": np.array("relu"), "input_scale": np.float32(1.0),
        "gru.weight_ih_l0": u(3 * hidden, 1), "gru.weight_hh_l0": u(3 * hidden, hidden),
        "gru.bias_ih_l0": u(3 * hidden), "gru.bias_hh_l0": u(3 * hidden),
        "out.weight": u(1, hidden), "out.bias": u(1),
    }


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward(w, x, record=None):
    """x: (time, neurons) normalized dF/F. Returns rates (time, neurons).

    If `record` is a dict, min/max of every intermediate value is accumulated into it.
    """
    H = int(w["hidden"])
    W_ih = w["gru.weight_ih_l0"]                  # (3H, inputs): 1, or the conv front end's channels
    W_hh, b_ih, b_hh = w["gru.weight_hh_l0"], w["gru.bias_ih_l0"], w["gru.bias_hh_l0"]
    W_out, b_out = w["out.weight"][0], w["out.bias"][0]
    T, N = x.shape
    h = np.zeros((N, H), dtype=np.float64)
    y = np.empty((T, N), dtype=np.float64)

    def track(name, v):
        if record is not None:
            lo, hi = record.get(name, (np.inf, -np.inf))
            record[name] = (min(lo, float(v.min())), max(hi, float(v.max())))

    if "front.weight" in w:                       # causal conv front end: K taps over the last K samples
        Wf, bf = w["front.weight"][:, 0, :], w["front.bias"]   # (C, K)
        K = Wf.shape[1]
        xp = np.concatenate([np.zeros((K - 1, N)), x], axis=0)
        u = np.maximum(np.stack([xp[t:t + K].T @ Wf.T + bf for t in range(T)]), 0)   # (T, N, C)
        track("conv", u)
    else:
        u = x[:, :, None]
    for t in range(T):
        gi = u[t] @ W_ih.T + b_ih                 # (N, 3H)
        gh = h @ W_hh.T + b_hh                    # (N, 3H)
        pre_r = gi[:, :H] + gh[:, :H]
        pre_z = gi[:, H:2 * H] + gh[:, H:2 * H]
        r, z = sigmoid(pre_r), sigmoid(pre_z)
        pre_n = gi[:, 2 * H:] + r * gh[:, 2 * H:]
        n = np.tanh(pre_n)
        h = (1 - z) * n + z * h
        pre_y = h @ W_out + b_out
        y[t] = np.maximum(pre_y, 0) if str(w["out_act"]) == "relu" else np.logaddexp(0, pre_y)
        for name, v in (("pre_r", pre_r), ("pre_z", pre_z), ("pre_n", pre_n), ("hh_n", gh[:, 2 * H:]),
                        ("h", h), ("pre_y", pre_y)):
            track(name, v)
    return y
