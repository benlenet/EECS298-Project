"""One real example for the algorithm figure: a VALIDATION recording (never the test split), native noise,
run through the bit-exact fixed-point model that is deployed as bank 0. Picks a recording whose r is close to
the median over validation recordings, then a 24 s window with isolated spikes and a burst (fixed rule below)."""
import json
import os
import sys

import numpy as np
import torch

ROOT = r"C:\Users\areeb\OneDrive\Desktop\CalciumSpike SpikNN\sagru-kv260"
sys.path.insert(0, os.path.join(ROOT, "ref"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
from datasets import load  # noqa: E402
from export_golden import payload, spec_arrays  # noqa: E402
from fixed_gru import FixedGRU, Spec  # noqa: E402
from fxp import Fmt  # noqa: E402
from metrics import BURN, pearson, predict  # noqa: E402

CK3 = r"C:\Users\areeb\sagru-work\ckpt\phase3"
D = 8
W = 720            # 24 s at 30 Hz


class FixedModule(torch.nn.Module):
    def __init__(self, fx):
        super().__init__()
        self.fx = fx

    def forward(self, x):
        y = self.fx.out_float(self.fx.run(x.detach().cpu().numpy().astype(np.float64)))
        return torch.from_numpy(np.asarray(y, np.float32))


sd, arch = spec_arrays(os.path.join(CK3, "S0_s0.pt"))
spec = Spec(x=Fmt(16, 6), w=Fmt(12, 3), h=Fmt(12, 2), g=Fmt(12, 1, False), p=Fmt(14, 4), u=Fmt(16, 6), y=Fmt(16, 4, False),
            n_half=512, out=arch["out"])
fx = FixedGRU(sd, spec)
golden = np.loadtxt(os.path.join(ROOT, "ref", "golden", "txt_h16d8relu_w12h12", "h16d8relu_w12h12_payload.txt"), dtype=np.int64)
assert np.array_equal(payload(fx), golden[0]), "not the deployed bank 0"

store = load(("val",), device="cpu")
assert all(r.split == "val" for r in store.recs)
preds = predict(FixedModule(fx).eval(), store, None, "gauss", D)
rows = []
for p, t, k in preds:
    idx = np.arange(BURN + D, len(p))
    if len(idx) < 2 * W:
        continue
    rows.append((pearson(p[idx], t[idx - D]), k, p, t))
rs = np.array([r[0] for r in rows])
med = float(np.nanmedian(rs))
print("validation recordings:", len(rows), "median r per recording:", round(med, 4))

best = None
for r, k, p, t in rows:
    if not abs(r - med) <= 0.03:
        continue
    a = int(store.starts[k])
    s = store.s[a:a + len(p)].numpy()
    for w0 in range(BURN + D, len(p) - W, 30):
        sw = s[w0:w0 + W]
        ns = sw.sum()
        if not 10 <= ns <= 45:
            continue
        ts = np.repeat(np.arange(W), sw.astype(int))
        if len(ts) < 3:
            continue
        gaps_prev = np.diff(ts, prepend=-10 ** 6)
        gaps_next = np.diff(ts, append=10 ** 6)
        isolated = int(((gaps_prev > 30) & (gaps_next > 30)).sum())
        burst = any((ts[i + 2] - ts[i]) <= 10 for i in range(len(ts) - 2))
        if isolated < 3 or not burst:
            continue
        idx = np.arange(w0, w0 + W)
        rw = pearson(p[idx], t[idx - D])
        score = abs(rw - r)                       # the window should look like the recording as a whole
        if best is None or score < best[0]:
            best = (score, r, rw, k, w0, isolated, int(ns))
assert best is not None
score, r, rw, k, w0, isolated, ns = best
rec = store.recs[k]
a = int(store.starts[k])
sl = slice(a + w0, a + w0 + W)
p, t = [(pp, tt) for pp, tt, kk in preds if kk == k][0]
out = dict(fs=30, delay_frames=D, ds=rec.ds, split=rec.split, nu=round(float(rec.nu), 3), r_recording=round(float(r), 4),
           r_window=round(float(rw), 4), median_r_val_recordings=round(med, 4), n_val_recordings=len(rows),
           n_spikes=ns, n_isolated=isolated, w0=w0,
           x=[round(float(v), 4) for v in store.x[sl].numpy()],
           spikes=[int(v) for v in store.s[sl].numpy()],
           target=[round(float(v), 5) for v in t[w0:w0 + W]],
           pred=[round(float(v), 5) for v in p[w0:w0 + W]])
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_trace.json")  # report/figures/example_trace.json
json.dump(out, open(dst, "w"))
print({k: v for k, v in out.items() if not isinstance(v, list)})
