"""Check exported banks against their float SpecGRU models.

usage: python check_export.py <fmt> <bank ckpt> [<bank ckpt> ...]
1 fold: the integer model with very wide formats equals the float SpecGRU (max |dy| below 2e-3)
2 accuracy: median r (validation, native / nu 4 / nu 8) of the fixed model in <fmt> against the float one
Exits non-zero if 1 fails.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from datasets import load  # noqa: E402
from fixed_gru import FixedGRU, Spec  # noqa: E402
from fxp import Fmt  # noqa: E402
from export_golden import fit_iw, spec_arrays  # noqa: E402
import ptq  # noqa: E402
from spec import SpecGRU  # noqa: E402
from spec_run import ARCH  # noqa: E402


def main():
    fmt, paths = sys.argv[1], sys.argv[2:]
    wb, hb = (int(v[1:]) for v in fmt.split(","))
    bad = 0
    rng = np.random.default_rng(0)
    x = rng.normal(0.3, 0.6, (4, 400)).astype(np.float32)
    models, sds = [], []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = SpecGRU(ck["H"], ck["D"], ck["out"], ck["rank"], ck["cond"])
        m.load_state_dict(ck["state"])
        models.append(m.eval())
        sds.append(spec_arrays(p)[0])
        wide = Spec(x=Fmt(24, 6), w=Fmt(24, 5), h=Fmt(24, 2), g=Fmt(20, 1, False), p=Fmt(24, 5), u=Fmt(24, 6), y=Fmt(24, 4, False), n_half=8192, out=ck["out"])
        fx = FixedGRU(sds[-1], wide)
        y = fx.out_float(fx.run(x))
        with torch.no_grad():
            yf = m(torch.from_numpy(x)).numpy()
        d = float(np.abs(y - yf).max())
        bad += d > 2e-3
        print("%-14s fold check: max |fixed wide - float| %.2e %s" % (os.path.basename(p), d, "ok" if d <= 2e-3 else "FAIL"))
    store = load(("val",), device="cpu")
    data = {nu: ptq.noisy(store, nu) for nu in (None, 4.0, 8.0)}
    iw = fit_iw(sds)
    rows = []
    for p, sd, m in zip(paths, sds, models):
        spec = Spec(x=Fmt(16, 6), w=Fmt(wb, iw), h=Fmt(hb, 2), g=Fmt(min(hb, 12), 1, False), p=Fmt(14, 4), u=Fmt(16, 6), y=Fmt(16, 4, False), n_half=512, out=m.out)
        fx = FixedGRU(sd, spec)
        row = dict(bank=os.path.basename(p))
        for nu in (None, 4.0, 8.0):
            q = "native" if nu is None else "nu%g" % nu
            rf = ptq.evaluate(store, data[nu], ptq.float_preds(m, store, data[nu], ARCH["kind"]), ARCH["delay"])["median_r"]
            ri = ptq.evaluate(store, data[nu], ptq.fixed_preds(fx, store, data[nu], ARCH["kind"]), ARCH["delay"])["median_r"]
            row["float_%s" % q], row["drop_%s" % q] = round(rf, 4), round(rf - ri, 4)
        print(row, flush=True)
        rows.append(row)
    json.dump(rows, open(os.path.join(HERE, "..", "results", "phase4_bank_check_%s.json" % fmt.replace(",", "_")), "w"), indent=1)
    sys.exit(int(bad > 0))


if __name__ == "__main__":
    main()
