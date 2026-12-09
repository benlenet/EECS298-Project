"""Regression test: evaluation noise must not depend on batch padding. Exits non-zero on failure.

Until 2026-11-24 add_noise normalised by a median over zero-padded rows, which inflated the noise of
short recordings (up to 1.9 times) in metrics.predict and in short training chunks.
"""
import sys

import numpy as np
import torch

from datasets import FS, ChunkSampler, add_noise, load
from metrics import predict


class Identity(torch.nn.Module):
    """Returns its input, so predict() exposes the noisy traces."""

    def forward(self, x):
        return x


def main():
    st = load(("val",), device="cpu")
    bad = 0
    for nu in (2.0, 8.0):
        ref = {}
        for k, r in enumerate(st.recs):              # each recording alone: no padding at all
            if r.nu < nu:
                a = int(st.starts[k])
                g = torch.Generator().manual_seed(1234 + 1000 * r.i + int(100 * nu))
                ref[k] = add_noise(st.x[a:a + r.n][None], torch.tensor([r.nu]), torch.tensor([nu]), torch.randn(1, r.n, generator=g))[0].numpy()
        for bs in (64, 5, 1):
            got = {k: p for p, _, k in predict(Identity(), st, nu, batch=bs)}
            assert set(got) == set(ref)
            worst = max(float(np.abs(got[k] - ref[k]).max()) for k in ref)
            ok = worst < 1e-5
            bad += not ok
            print("%-4s nu %g batch %-2d: max |padded - alone| %.2e over %d recordings" % ("ok" if ok else "FAIL", nu, bs, worst, len(ref)))
    # training sampler: short recordings are padded too
    s = ChunkSampler(st, 4096, seed=0)
    x, _, mask = s.batch(64, 8.0, 8.0, "gauss")
    sd = [float((torch.diff(x[i][mask[i]])).abs().median() * 100 / np.sqrt(FS)) for i in range(64)]
    short = [v for i, v in enumerate(sd) if int(mask[i].sum()) < 4096]
    full = [v for i, v in enumerate(sd) if int(mask[i].sum()) == 4096]
    print("     sampler at nu 8: median measured nu, padded rows %.2f (%d), full rows %s" % (
        np.median(short), len(short), "%.2f (%d)" % (np.median(full), len(full)) if full else "none"))
    print("RESULT", "FAIL" if bad else "PASS")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
