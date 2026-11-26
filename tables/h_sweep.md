# GRU accuracy vs. hidden size H (Step 3)

GRU trained on all noise bins, 3 seeds per H. Median correlation, mean over seeds ± seed std. Source: `runs/sweep_results.csv`, `runs/knee.json` (`python -m train.sweep`, `python -m train.knee`). Noise bins: the rebuilt pipeline's (noise measured at each recording's original frame rate; see [README.md](README.md)).

## Validation

| H | all | low | medium | high |
|---|---|---|---|---|
| 8 | 0.784 ± 0.005 | 0.728 ± 0.015 | 0.864 ± 0.006 | 0.849 ± 0.012 |
| **16** | **0.795 ± 0.008** | **0.748 ± 0.008** | **0.878 ± 0.000** | **0.866 ± 0.001** |
| 32 | 0.793 ± 0.005 | 0.743 ± 0.003 | 0.875 ± 0.002 | 0.869 ± 0.001 |
| 64 | 0.797 ± 0.001 | 0.746 ± 0.001 | 0.875 ± 0.002 | 0.865 ± 0.003 |

## Test (reported only, not used for choices)

| H | all | low | medium | high |
|---|---|---|---|---|
| 8 | 0.844 ± 0.007 | 0.807 ± 0.006 | 0.853 ± 0.009 | 0.856 ± 0.007 |
| **16** | **0.848 ± 0.008** | **0.811 ± 0.006** | **0.857 ± 0.005** | **0.862 ± 0.003** |
| 32 | 0.857 ± 0.001 | 0.822 ± 0.003 | 0.863 ± 0.002 | 0.870 ± 0.002 |
| 64 | 0.858 ± 0.002 | 0.824 ± 0.004 | 0.861 ± 0.001 | 0.872 ± 0.001 |

## Choice

Knee rule ([train/knee.py](../train/knee.py)): the smallest H within the tolerance of the best H in every validation bin. The tolerance is 0.01, widened to the best H's seed std where that is larger.

| Bin | Best H | Tolerance | H = 16 |
|---|---|---|---|
| low | 16 | 0.010 | 0.748 (best) |
| medium | 16 | 0.010 | 0.878 (best) |
| high | 32 | 0.010 | 0.866, 0.003 below |

**H = 16**, not still climbing. On test, H = 32 and 64 are about 0.01 higher overall. The rule does not look at test, but the paper should state this cost of the smaller model.

Deployed seed: s1 (`runs/H16_all_s1`), the best validation median of the three (val 0.804, test 0.859). Quote the seed mean above for model quality, and s1 only for results measured on the board.

The bins were redefined on Nov 25 (the rebuilt data have identical traces, so the models and the "all" column are unchanged; models were rescored with `python -m train.rescore`). Under the earlier bins the knee also picked H = 16.
