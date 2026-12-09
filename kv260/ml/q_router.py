"""d = 5 run, Q4: threshold of the noise router (pre-registered rule) -> results/q_router.json

    python ml/q_router.py

nu-hat = 100 x median |frame difference| / sqrt(30) over the first 1,800 frames (60 s) of the noisy trace (CASCADE's
noise level, ml/q_lib.nu_hat). On the EXC training recordings at native noise and nu = 2, 4, 6, 8 (noise seed 0; a
recording whose native level is at or above a level is left out of it, as in every evaluation), a recording "should be
flagged" when its evaluated level is >= 6. The threshold is the midpoint of the interval of cut points that misroutes
the fewest recordings. Also reported: the same rule's misroutes on EXC validation (description only).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q_lib as Q  # noqa: E402
from datasets import load  # noqa: E402
from eval import LEVELS, noise_base  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "q_router.json")


def nu_hats(store):
    out = []
    for nu in LEVELS:
        for _, _, k, x in Q.predict_x(None, store, nu, noise_seed_base=noise_base(0)):
            out.append((Q.nu_hat(x), nu is not None and nu >= 6, "native" if nu is None else "nu%g" % nu, k))
    return out


def main():
    tr = nu_hats(load(("train",)))
    v = np.array([a for a, _, _, _ in tr])
    lab = np.array([b for _, b, _, _ in tr])
    xs = np.sort(np.unique(v))
    cuts = np.concatenate([[xs[0] - 1], (xs[1:] + xs[:-1]) / 2, [xs[-1] + 1]])
    err = np.array([int(((v > c) != lab).sum()) for c in cuts])
    best = err.min()
    ok = cuts[err == best]
    theta = float((ok.min() + ok.max()) / 2)
    va = nu_hats(load(("val",)))
    vv = np.array([a for a, _, _, _ in va])
    vl = np.array([b for _, b, _, _ in va])
    res = dict(theta=round(theta, 4), train_recordings=len(v), train_misrouted=int(best), best_interval=[float(ok.min()), float(ok.max())],
               val_recordings=len(vv), val_misrouted=int(((vv > theta) != vl).sum()),
               val_flagged_by_level={lv: [int((vv[[x[2] == lv for x in va]] > theta).sum()), int(sum(x[2] == lv for x in va))]
                                     for lv in ("native", "nu2", "nu4", "nu6", "nu8")},
               train_nu_hat_by_level={lv: [round(float(np.percentile(v[[x[2] == lv for x in tr]], q)), 3) for q in (5, 50, 95)]
                                      for lv in ("native", "nu2", "nu4", "nu6", "nu8")})
    print(json.dumps(res, indent=1))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
