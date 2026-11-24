"""train/knee.py: the knee rule for H and the Step 2.5 accuracy guardrail, on hand-made sweep rows."""

import pytest

from train.knee import guardrail, knee

BINS = ("low", "medium", "high")


def rows(cell, curve, std=0.002, split="val", per_bin=None):
    """Sweep rows for one cell: curve maps H -> median corr (same in every bin unless per_bin overrides)."""
    out = []
    for h, v in curve.items():
        for b in ("all", *BINS):
            val = (per_bin or {}).get(b, {}).get(h, v)
            out.append({"cell": cell, "hidden": h, "trained_on": "all", "split": split, "eval_on": b,
                        "median_corr_mean": val, "median_corr_std": std})
    return out


def test_smallest_h_within_tolerance_of_best_in_every_bin():
    r = knee(rows("gru", {8: 0.60, 16: 0.68, 32: 0.70, 64: 0.705}))
    assert r["hidden"] == 32
    assert not r["still_climbing"]


def test_one_bin_can_force_a_larger_h():
    r = knee(rows("gru", {8: 0.60, 16: 0.70, 32: 0.70, 64: 0.70}, per_bin={"high": {16: 0.65, 32: 0.695}}))
    assert r["hidden"] == 32


def test_tolerance_widens_to_the_seed_spread_of_the_best_h():
    r = knee(rows("gru", {8: 0.60, 16: 0.68, 32: 0.70, 64: 0.705}, std=0.03))
    assert r["hidden"] == 16
    assert r["tolerance"]["low"] == pytest.approx(0.03)


def test_still_climbing_at_the_largest_h_is_flagged():
    r = knee(rows("gru", {8: 0.50, 16: 0.55, 32: 0.60, 64: 0.70}))
    assert r["hidden"] == 64
    assert r["still_climbing"]


def test_only_validation_rows_are_used():
    r = knee(rows("gru", {16: 0.70, 32: 0.70}) + rows("gru", {16: 0.10, 32: 0.90}, split="test"))
    assert r["hidden"] == 16


def test_guardrail_gives_each_cell_its_smallest_passing_h():
    sweep = (rows("gru", {16: 0.68, 32: 0.70, 64: 0.70})
             + rows("mgu", {8: 0.65, 16: 0.692, 32: 0.70})
             + rows("miru", {8: 0.60, 16: 0.62, 32: 0.65}))
    g = guardrail(sweep, knee(sweep, cell="gru"))
    assert g == {"mgu": 16, "miru": None}
