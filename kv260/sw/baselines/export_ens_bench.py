"""Float weights of the three delay banks (d = 2, 4, 6) for the GPU ensemble benchmark -> sw/baselines/bench_ens.npz.
Same checkpoints as the board's ensemble golden stream (ref/export_ensemble_stream.py); arrays as in bench_model.npz."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ref"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ml"))
from export_delay_ensemble import state  # noqa: E402
from n1_fixed import arrays  # noqa: E402

out = {}
for d in (2, 4, 6):
    a = arrays({k: v.cpu() for k, v in state(d).items()})
    for k, v in a.items():
        out["d%d_%s" % (d, k)] = np.asarray(v, np.float64)
np.savez(os.path.join(HERE, "bench_ens.npz"), **out)
print({k: v.shape for k, v in out.items() if k.startswith("d2_")})
