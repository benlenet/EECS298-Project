# Native-rate held-out test (fold 5)

`gru_H64_wnmse_s10000_d0` trained on folds 1–4 with 3 seeds (0, 1, 2) and scored once on fold 5 (100 neurons: low 33 / medium 34 / high 33). Nothing was chosen on these numbers. Mean over seeds per neuron, then median per bin. Source: `runs/native-grid/summary_test.csv` (`python -m bench.native_grid --final`, then `--summary --part test`).

## Per noise bin

| Output due | Method | all | low | medium | high |
|---|---|---|---|---|---|
| 0 ms | GRU, H = 64 | 0.590 | 0.405 | 0.614 | 0.725 |
| 0 ms | raw ΔF/F | 0.498 | 0.411 | 0.445 | 0.609 |
| 100 ms | GRU, H = 64 | 0.708 | 0.457 | 0.737 | 0.839 |
| 100 ms | raw ΔF/F | 0.552 | 0.505 | 0.541 | 0.680 |
| 200 ms | GRU, H = 64 | 0.771 | 0.529 | 0.785 | 0.844 |
| 200 ms | raw ΔF/F | 0.629 | 0.572 | 0.625 | 0.700 |

Seed std of the overall median at 100 ms: 0.009.

## By sample rate (100 ms)

Each neuron's sample rate is the median over its recordings. Most low-noise neurons are sampled below 40 Hz, where a 100 ms budget holds one or two new samples.

| Sample rate | Bin | Neurons | GRU, H = 64 | raw ΔF/F |
|---|---|---|---|---|
| < 40 Hz | all | 40 | 0.424 | 0.438 |
| < 40 Hz | low | 26 | 0.370 | 0.438 |
| < 40 Hz | medium | 11 | 0.462 | 0.379 |
| < 40 Hz | high | 3 | 0.640 | 0.533 |
| ≥ 40 Hz | all | 60 | 0.811 | 0.644 |
| ≥ 40 Hz | low | 7 | 0.753 | 0.645 |
| ≥ 40 Hz | medium | 23 | 0.764 | 0.559 |
| ≥ 40 Hz | high | 30 | 0.839 | 0.695 |

## Bootstrap 95% intervals (100 ms)

Paired bootstrap over test neurons (10,000 resamples within each group, seed 0): the difference of the model's and raw ΔF/F's medians on the same resample. The interval reflects which neurons fell into the test fold; the seed std above reflects training noise. Source: `python -m bench.native_ci --config gru_H64_wnmse_s10000_d0`.

| Sample rate | Bin | Neurons | Model − raw | 95% interval |
|---|---|---|---|---|
| any | all | 100 | +0.156 | +0.066 to +0.205 |
| any | low | 33 | −0.048 | −0.149 to +0.037 |
| any | medium | 34 | +0.196 | +0.079 to +0.245 |
| any | high | 33 | +0.159 | +0.101 to +0.203 |
| < 40 Hz | all | 40 | −0.014 | −0.106 to +0.057 |
| < 40 Hz | low | 26 | −0.067 | −0.169 to +0.023 |
| ≥ 40 Hz | all | 60 | +0.167 | +0.130 to +0.204 |
| ≥ 40 Hz | medium | 23 | +0.205 | +0.129 to +0.258 |
| ≥ 40 Hz | high | 30 | +0.144 | +0.100 to +0.200 |

The low-noise bin and the < 40 Hz band are ties: their intervals include zero. (Groups under 12 neurons are left out; their intervals are too wide to read.)
## Reported-only: GRU H = 16 and H = 32 on test

Declared in ROADMAP.md before running: these scores are reported for the accuracy-vs-hardware trade-off and changed no choice. Same training and scoring as above.

| Output due | GRU | all | low | medium | high | seed std (all) |
|---|---|---|---|---|---|---|
| 100 ms | H = 16 | 0.654 | 0.374 | 0.698 | 0.799 | 0.020 |
| 100 ms | H = 32 | 0.660 | 0.375 | 0.709 | 0.818 | 0.005 |
| 100 ms | H = 64 (chosen) | 0.708 | 0.457 | 0.737 | 0.839 | 0.009 |
| 0 ms | H = 16 | 0.557 | 0.362 | 0.601 | 0.709 | |
| 0 ms | H = 32 | 0.565 | 0.350 | 0.604 | 0.715 | |
| 200 ms | H = 16 | 0.730 | 0.460 | 0.768 | 0.810 | |
| 200 ms | H = 32 | 0.739 | 0.451 | 0.769 | 0.833 | |

H = 16 minus raw ΔF/F at 100 ms: +0.101 overall (95% interval +0.012 to +0.160); low bin −0.131 (−0.210 to 0.000).