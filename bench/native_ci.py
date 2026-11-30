"""Bootstrap confidence intervals over test neurons: model vs. raw dF/F on the native-rate test fold.

    python -m bench.native_ci --config gru_H64_wnmse_s10000_d0

Reads runs/native-grid/<config>/seed*/test/scores.json, averages the model's per-neuron correlation over
seeds, and resamples neurons with replacement within each group (noise bin, sample-rate band). Reports
the median for model and raw dF/F and the difference of the two medians, with a 95% percentile interval
for that difference. Both medians are taken on the same resample (paired), so the interval reflects
which neurons happened to land in the test fold, not training noise (that is the seed std).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.native_grid import BUDGETS_MS, DEFAULT_DATA, DEFAULT_OUT, _load

GROUPS = ("all", "low", "medium", "high")
SLOW_HZ = 40.0


def neuron_scores(out, config, budget_ms):
    b = BUDGETS_MS.index(budget_ms)
    per = {}
    for path in sorted((out / config).glob("seed*/test/scores.json")):
        for name, v in json.loads(path.read_text())["per_neuron"].items():
            entry = per.setdefault(name, {"bin": v["noise_bin"], "model": [], "raw": v["raw"][b]})
            entry["model"].append(v["model"][b])
    return {n: {**e, "model": float(np.mean(e["model"])), "seeds": len(e["model"])} for n, e in per.items()}


def bootstrap(model, raw, reps, rng):
    idx = rng.integers(0, len(model), size=(reps, len(model)))
    diff = np.median(model[idx], axis=1) - np.median(raw[idx], axis=1)
    return float(np.median(model) - np.median(raw)), np.percentile(diff, [2.5, 97.5])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--budget-ms", type=int, default=100)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    a = p.parse_args(argv)

    scores = neuron_scores(a.out, a.config, a.budget_ms)
    groups, _, _ = _load(a.data)
    rate = {n: float(np.median([1 / np.median(np.diff(t.time)) for t in groups[n]])) for n in scores}
    rng = np.random.default_rng(a.seed)
    rows = []
    for band, keep in (("any", lambda f: True), (f"< {SLOW_HZ:g} Hz", lambda f: f < SLOW_HZ),
                       (f">= {SLOW_HZ:g} Hz", lambda f: f >= SLOW_HZ)):
        for g in GROUPS:
            names = [n for n, e in scores.items() if keep(rate[n]) and (g == "all" or e["bin"] == g)]
            if len(names) < 5:
                continue
            m = np.array([scores[n]["model"] for n in names])
            r = np.array([scores[n]["raw"] for n in names])
            d, (lo, hi) = bootstrap(m, r, a.reps, rng)
            rows.append({"band": band, "group": g, "neurons": len(names), "model": float(np.median(m)),
                         "raw": float(np.median(r)), "diff": d, "lo": float(lo), "hi": float(hi)})
            print(f"{band:9s} {g:6s} n={len(names):3d}  model {np.median(m):.3f}  raw {np.median(r):.3f}  "
                  f"diff {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    return rows


if __name__ == "__main__":
    main()
