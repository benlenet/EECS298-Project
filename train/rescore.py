"""Re-score finished runs on the current processed data, without retraining.

    python -m train.rescore runs/*/                 # every run folder with weights.npz
    python -m train.rescore runs/H16_all_s1

For when the data's labels change but its traces do not, e.g. the noise bins after the
pipeline started measuring noise at each recording's original frame rate. The model, its
target delay, warmup and recording-length cut come from the run's own metrics.json; val and
test are scored again (correlation, R^2, raw-dF/F baseline) and written back with a
"rescored" note. Training never looks at the bins (models train on all of them and stop on
the overall validation median), so a rescored run is what retraining on the new data gives,
as long as the traces are unchanged. The tool refuses runs whose overall medians move, since
that means the traces did change.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from train.model import SpikeRNN
from train.train import evaluate, load_scored

TOL = 1e-6


def rescore(run_dir, data=None):
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "metrics.json").read_text())
    cfg = m["config"]
    data = data or cfg["data"]
    split, meta = load_scored(data, cfg["target_delay"], cfg["warmup"] + cfg["length"])
    model = SpikeRNN.from_weights(dict(np.load(run_dir / "weights.npz"))).eval()
    new = {s: evaluate(model, split[s], meta["input_scale"], cfg["warmup"], "cpu") for s in ("val", "test")}
    for s in new:
        old, now = m[s]["all"]["median"], new[s]["all"]["median"]
        if abs(old - now) > TOL:
            raise SystemExit(f"{run_dir}: {s} overall median moved {old:.6f} -> {now:.6f}; the traces changed, retrain instead")
    stale = [k for k in ("val_noise", "test_noise") if k in m]
    m.update(new)
    m["data_meta"] = meta
    m["rescored"] = {"date": time.strftime("%Y-%m-%d"), "data": str(data), "not_rescored": stale}
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    return m


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders (those without weights.npz are skipped)")
    p.add_argument("--data", default=None, help="processed data (default: the one each run trained on)")
    a = p.parse_args(argv)
    for r in a.runs:
        if not (Path(r) / "weights.npz").exists():
            continue
        m = rescore(r, a.data)
        print(f"{Path(r).name:28s} val " + " ".join(f"{b} {m['val'][b]['median']:.4f}" for b in ("all", "low", "medium", "high")))


if __name__ == "__main__":
    main()
