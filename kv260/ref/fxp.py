"""Integer-only fixed point that reproduces ap_fixed<W, I, AP_RND_CONV, AP_SAT> semantics.

A value is an int64 array `v` plus a number of fraction bits `f` (value = v * 2**-f).
Products and sums are kept exact; rounding happens only in `quant`, as in the C++ code,
where every intermediate type is wide enough and only assignments to narrow types round.

Tested against the real ap_fixed (ref/test_fxp.py).
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fmt:
    W: int                 # total bits
    I: int                 # integer bits, including the sign bit when signed
    signed: bool = True

    @property
    def f(self):
        return self.W - self.I

    @property
    def lo(self):
        return -(1 << (self.W - 1)) if self.signed else 0

    @property
    def hi(self):
        return (1 << (self.W - 1)) - 1 if self.signed else (1 << self.W) - 1

    def cpp(self):
        return "ap_%sfixed<%d,%d,AP_RND_CONV,AP_SAT>" % ("" if self.signed else "u", self.W, self.I)


def quant(v, f_src, fmt, sat_count=None):
    """Convert integers with f_src fraction bits to raw integers of `fmt`:
    round half to even (AP_RND_CONV), then saturate (AP_SAT)."""
    v = np.asarray(v, dtype=np.int64)
    sh = f_src - fmt.f
    if sh > 0:
        q = v >> sh                                  # floor, also for negatives
        rem = v - (q << sh)
        half = np.int64(1) << (sh - 1)
        q = q + ((rem > half) | ((rem == half) & ((q & 1) == 1)))
    else:
        lim = np.int64(1) << (62 + sh)               # the left shift must not wrap
        assert np.all(np.abs(v) < lim), "int64 overflow in quant"
        q = v << (-sh)
    if sat_count is not None:
        sat_count[0] += int(((q < fmt.lo) | (q > fmt.hi)).sum())
    return np.clip(q, fmt.lo, fmt.hi)


def from_float(x, fmt):
    """Float to raw: round half to even on the float grid, then saturate."""
    return np.clip(np.rint(np.asarray(x, dtype=np.float64) * (1 << fmt.f)), fmt.lo, fmt.hi).astype(np.int64)


def to_float(v, f):
    return np.asarray(v, dtype=np.float64) / (1 << f)


def acc_bits(max_abs_w_rowsum, max_abs_h, f):
    """Signed bits needed so that a sum bounded by rowsum(|W|) * max|h| cannot overflow."""
    return int(np.ceil(np.log2(max_abs_w_rowsum * max_abs_h * (1 << f) + 1))) + 1
