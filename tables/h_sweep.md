# GRU accuracy vs. hidden size H (Step 3)

GRU trained on all noise bins, 3 seeds per H. Median correlation, mean over seeds ± seed std. Source: `runs/sweep_results.csv`, `runs/knee.json` (`python -m train.sweep`, `python -m train.knee`).

## Validation

| H | all | low | medium | high |
|---|---|---|---|---|
| 8 | 0.784 ± 0.005 | 0.706 ± 0.021 | 0.809 ± 0.008 | 0.852 ± 0.007 |
| **16** | **0.795 ± 0.008** | **0.725 ± 0.012** | **0.824 ± 0.002** | **0.866 ± 0.001** |
| 32 | 0.793 ± 0.005 | 0.719 ± 0.010 | 0.829 ± 0.004 | 0.869 ± 0.001 |
| 64 | 0.797 ± 0.001 | 0.719 ± 0.005 | 0.827 ± 0.003 | 0.865 ± 0.003 |

## Test (reported only, not used for choices)

| H | all | low | medium | high |
|---|---|---|---|---|
| 8 | 0.844 ± 0.008 | 0.821 ± 0.012 | 0.849 ± 0.008 | 0.856 ± 0.007 |
| **16** | **0.848 ± 0.008** | **0.824 ± 0.004** | **0.852 ± 0.006** | **0.862 ± 0.003** |
| 32 | 0.857 ± 0.001 | 0.826 ± 0.005 | 0.860 ± 0.002 | 0.870 ± 0.002 |
| 64 | 0.858 ± 0.002 | 0.827 ± 0.004 | 0.859 ± 0.002 | 0.872 ± 0.001 |

## Choice

Knee rule ([train/knee.py](../train/knee.py)): the smallest H within the tolerance of the best H in every validation bin. The tolerance is 0.01, widened to the best H's seed std where that is larger.

| Bin | Best H | Tolerance | H = 16 |
|---|---|---|---|
| low | 16 | 0.012 | 0.725 (best) |
| medium | 32 | 0.010 | 0.824, 0.005 below |
| high | 32 | 0.010 | 0.866, 0.002 below |

**H = 16**, not still climbing. On test, H = 32 and 64 are about 0.01 higher overall. The rule does not look at test, but the paper should state this cost of the smaller model.

Deployed seed: s1 (`runs/H16_all_s1`), the best validation median of the three (val 0.804, test 0.859). Quote the seed mean above for model quality, and s1 only for results measured on the board.
