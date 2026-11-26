"""Float forward pass in NumPy for every Step 2.5 cell (equations in train/model.py).

Same interface as quant/gru_numpy.forward, dispatching on the weights' 'cell' entry
(files without one are GRUs). Used to profile ranges and to produce expected outputs
without PyTorch on the machine that runs HLS.
"""

import numpy as np

from quant import gru_numpy
from quant.gru_numpy import sigmoid


def cell_of(w):
    return str(w["cell"]) if "cell" in w else "gru"


def _miru_lam_beta(w):
    if "cell.lam_logit" in w:
        return sigmoid(w["cell.lam_logit"]), sigmoid(w["cell.beta_logit"])
    return w["cell.lam"], w["cell.beta"]


def forward(w, x, record=None):
    """x: (time, neurons) normalized dF/F. Returns rates (time, neurons).

    If `record` is a dict, min/max of every intermediate value is accumulated into it.
    """
    cell = cell_of(w)
    if cell == "gru":
        return gru_numpy.forward(w, x, record)

    H = int(w["hidden"])
    T, N = x.shape
    W_out, b_out = w["out.weight"][0], w["out.bias"][0]
    relu_out = str(w["out_act"]) == "relu"
    layers = 2 if cell == "mingru" else 1
    h = [np.zeros((N, H)) for _ in range(layers)]
    y = np.empty((T, N))

    def track(name, v):
        if record is not None:
            lo, hi = record.get(name, (np.inf, -np.inf))
            record[name] = (min(lo, float(v.min())), max(hi, float(v.max())))

    if cell == "mingru":
        W_in, b_in = w["cell.w0"][:, 0], w["cell.b0"]
    else:
        W_in, b_in, U = w["cell.w_ih"][:, 0], w["cell.b"], w["cell.w_hh"]
    if cell == "miru":
        lam, beta = _miru_lam_beta(w)

    for t in range(T):
        gi = x[t][:, None] * W_in + b_in          # input projections (N, G*H)
        if cell == "mgu":
            pre_f = gi[:, :H] + h[0] @ U[:H].T
            f = sigmoid(pre_f)
            pre_n = gi[:, H:] + (f * h[0]) @ U[H:].T
            h[0] = (1 - f) * h[0] + f * np.tanh(pre_n)
            track("pre_f", pre_f)
        elif cell == "ligru":
            g = gi + h[0] @ U.T
            pre_z, pre_n = g[:, :H], g[:, H:]
            z = sigmoid(pre_z)
            h[0] = z * h[0] + (1 - z) * np.clip(pre_n, 0.0, float(w["clip"]))
            track("pre_z", pre_z)
        elif cell == "miru":
            pre_n = gi + (beta * h[0]) @ U.T
            h[0] = lam * h[0] + (1 - lam) * np.tanh(pre_n)
        else:   # mingru: gates see only the layer input
            z1 = sigmoid(gi[:, :H])
            h[0] = (1 - z1) * h[0] + z1 * gi[:, H:]
            g2 = h[0] @ w["cell.w1"].T + w["cell.b1"]
            z2 = sigmoid(g2[:, :H])
            h[1] = (1 - z2) * h[1] + z2 * g2[:, H:]
            pre_n = np.concatenate([gi[:, H:], g2[:, H:]], axis=1)
            track("h1", h[0])
        track("pre_n", pre_n)
        track("h", h[-1])
        pre_y = h[-1] @ W_out + b_out
        y[t] = np.maximum(pre_y, 0) if relu_out else np.logaddexp(0, pre_y)
        track("pre_y", pre_y)
    return y
