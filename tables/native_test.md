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
