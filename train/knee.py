"""Choose H from the sweep with the knee rule, and each Step 2.5 cell's smallest passing H.

    python -m train.knee                                  # reads runs/sweep_results.csv
    python -m train.knee runs/sweep_results.csv --cell gru

Knee rule (ROADMAP, decided Nov 23): the smallest H whose median validation correlation
(mean over seeds) is within TOL of the best H's in every noise bin. TOL is 0.01, widened in
a bin to the best H's seed std when that is larger, so the rule never picks on seed noise.
If the best H is the largest swept and still clearly above the next one, that H is taken
and flagged as still climbing.

Guardrail (Step 2.5 winner rule 1): a cell passes at H if its median validation correlation
is within 0.01 of the knee-chosen GRU in every noise bin. Only general models (trained on
all bins) and validation rows are read; test rows are only reported.

Writes knee.json next to the sweep CSV.
"""

import argparse
import csv
import json
from pathlib import Path

from data.pipeline import NOISE_BINS

TOL = 0.01


def _table(rows, cell):
    """{H: {bin: (mean, std)}} for one cell's general models on validation."""
    t = {}
    for r in rows:
        if r["cell"] == cell and r["trained_on"] == "all" and r["split"] == "val" and r["eval_on"] in NOISE_BINS:
            t.setdefault(int(r["hidden"]), {})[r["eval_on"]] = (float(r["median_corr_mean"]), float(r["median_corr_std"]))
    return {h: v for h, v in t.items() if set(v) == set(NOISE_BINS)}


def knee(rows, cell="gru", tol=TOL):
    t = _table(rows, cell)
    if not t:
        raise SystemExit(f"no validation rows for cell {cell!r} trained on all bins")
    hs = sorted(t)
    best = {b: max(hs, key=lambda h: t[h][b][0]) for b in NOISE_BINS}
    tolerance = {b: max(tol, t[best[b]][b][1]) for b in NOISE_BINS}
    passing = [h for h in hs if all(t[h][b][0] >= t[best[b]][b][0] - tolerance[b] for b in NOISE_BINS)]
    climbing = len(hs) > 1 and any(
        best[b] == hs[-1] and t[hs[-1]][b][0] - t[hs[-2]][b][0] > tolerance[b] for b in NOISE_BINS)
    h = hs[-1] if climbing else passing[0]
    return {"cell": cell, "hidden": h, "still_climbing": climbing, "best_hidden": best, "tolerance": tolerance,
            "val_median": {b: t[h][b][0] for b in NOISE_BINS}}


def guardrail(rows, gru_knee, tol=TOL):
    """Smallest H per other cell within tol of the knee-chosen GRU in every bin (None if no H passes)."""
    out = {}
    for cell in sorted({r["cell"] for r in rows} - {gru_knee["cell"]}):
        t = _table(rows, cell)
        ok = [h for h in sorted(t) if all(t[h][b][0] >= gru_knee["val_median"][b] - tol for b in NOISE_BINS)]
        out[cell] = ok[0] if ok else None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="?", default="runs/sweep_results.csv")
    p.add_argument("--cell", default="gru", help="cell whose H the knee rule picks; the others get the guardrail")
    a = p.parse_args(argv)
    if not Path(a.csv).exists():
        raise SystemExit(f"{a.csv} not found: train.sweep writes it only after its last run finishes "
                         "(finished runs are in runs/H*_all_s*/metrics.json)")
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    k = knee(rows, a.cell)
    result = {"knee": k, "guardrail": guardrail(rows, k)}
    test = {r["eval_on"]: float(r["median_corr_mean"]) for r in rows
            if r["cell"] == a.cell and int(r["hidden"]) == k["hidden"] and r["trained_on"] == "all" and r["split"] == "test"}
    result["test_median_at_knee"] = test

    print(f"{a.cell}: H = {k['hidden']}" + ("  (still climbing at the largest H: say so in the paper)" if k["still_climbing"] else ""))
    for b in NOISE_BINS:
        print(f"  {b:6s} val {k['val_median'][b]:.4f}  best H {k['best_hidden'][b]}  tolerance {k['tolerance'][b]:.4f}"
              + (f"  test {test[b]:.4f}" if b in test else ""))
    for cell, h in result["guardrail"].items():
        print(f"  {cell}: " + (f"passes from H = {h}" if h else "fails the guardrail at every H"))
    out = Path(a.csv).with_name("knee.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    return result


if __name__ == "__main__":
    main()
