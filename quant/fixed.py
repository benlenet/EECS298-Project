"""ap_fixed<W, I, AP_RND, AP_SAT> quantization in NumPy.

Only used where Python must produce the same raw bits as the C++ types (weights
and inputs sent to the board). Everything computed inside the kernel is checked
against the C++ reference, not against Python.
"""

import numpy as np


def to_raw(x, fmt):
    """Float -> raw two's-complement integer, rounding half up and saturating like AP_RND/AP_SAT."""
    w, i = fmt
    q = np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** (w - i) + 0.5)
    return np.clip(q, -(2 ** (w - 1)), 2 ** (w - 1) - 1).astype(np.int64)


def from_raw(raw, fmt):
    w, i = fmt
    raw = np.asarray(raw, dtype=np.int64)
    raw = np.where(raw >= 2 ** (w - 1), raw - 2 ** w, raw)   # accept unsigned bit patterns too
    return raw.astype(np.float64) / 2.0 ** (w - i)


def quantize(x, fmt):
    return from_raw(to_raw(x, fmt), fmt)


def parse_fmt(s):
    w, i = (int(v) for v in s.split(","))
    return w, i
