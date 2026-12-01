# Native-rate model selection grid (4-fold CV)

All 503 CASCADE neurons at their native sample rate; Yue's noise-stratified folds (seed 73). Fold 5 is the test fold and is not used here: each config is trained on three of folds 1–4 and scored on the fourth, and the 402 held-out neurons are pooled. Score: Pearson correlation per recording, averaged per neuron, median per noise bin, with the output due 100 ms after the target. A neuron whose prediction is constant scores 0. Source: `runs/native-grid/summary_cv.csv` (`python -m bench.native_grid`, then `--summary`).

Config names: cell (`gru`, or `cnn-gru_k5c8` with a 5-tap, 8-channel causal conv), hidden size, loss recipe (`mse`; `wnmse` = normalized MSE; `neuron` = per-neuron weighted MSE with neuron-balanced sampling), training steps, training target delay in ms. MACs per neuron per sample, output head included.

## Seed 0, every config

Shortfall = largest gap to the best config in any noise bin (the selection fallback in ROADMAP.md).

| Config | MACs | all | low | medium | high | shortfall |
|---|---|---|---|---|---|---|
| **gru_H64_wnmse_s10000_d0** | **12,672** | **0.729** | **0.405** | **0.709** | **0.820** | **0.013** |
| cnn-gru_k5c8_H64_wnmse_s10000_d0 | 14,056 | 0.727 | 0.404 | 0.714 | 0.815 | 0.015 |
| cnn-gru_k5c8_H32_wnmse_s10000_d0 | 3,976 | 0.722 | 0.381 | 0.712 | 0.816 | 0.033 |
| cnn-gru_k5c8_H64_wnmse_s10000_d100 | 14,056 | 0.721 | 0.380 | 0.722 | 0.812 | 0.034 |
| gru_H64_wnmse_s10000_d100 | 12,672 | 0.721 | 0.390 | 0.721 | 0.830 | 0.024 |
| cnn-gru_k5c8_H32_wnmse_s10000_d100 | 3,976 | 0.717 | 0.355 | 0.707 | 0.823 | 0.059 |
| gru_H32_wnmse_s10000_d0 | 3,264 | 0.712 | 0.371 | 0.711 | 0.812 | 0.043 |
| cnn-gru_k5c8_H16_wnmse_s10000_d0 | 1,240 | 0.709 | 0.382 | 0.714 | 0.808 | 0.032 |
| gru_H16_wnmse_s10000_d0 | 864 | 0.707 | 0.349 | 0.701 | 0.810 | 0.065 |
| gru_H32_wnmse_s10000_d100 | 3,264 | 0.697 | 0.355 | 0.685 | 0.821 | 0.059 |
| gru_H16_wnmse_s10000_d100 | 864 | 0.697 | 0.315 | 0.691 | 0.812 | 0.099 |
| cnn-gru_k5c8_H64_wnmse_s2500_d0 | 14,056 | 0.696 | 0.350 | 0.678 | 0.805 | 0.064 |
| cnn-gru_k5c8_H16_wnmse_s10000_d100 | 1,240 | 0.687 | 0.337 | 0.687 | 0.805 | 0.076 |
| cnn-gru_k5c8_H32_wnmse_s2500_d0 | 3,976 | 0.685 | 0.352 | 0.673 | 0.793 | 0.062 |
| gru_H64_wnmse_s2500_d0 | 12,672 | 0.676 | 0.351 | 0.651 | 0.804 | 0.071 |
| cnn-gru_k5c8_H16_mse_s10000_d100 | 1,240 | 0.672 | 0.387 | 0.665 | 0.789 | 0.057 |
| cnn-gru_k5c8_H32_mse_s2500_d100 | 3,976 | 0.666 | 0.338 | 0.653 | 0.755 | 0.076 |
| cnn-gru_k5c8_H64_wnmse_s2500_d100 | 14,056 | 0.661 | 0.330 | 0.645 | 0.775 | 0.084 |
| cnn-gru_k5c8_H64_mse_s2500_d100 | 14,056 | 0.661 | 0.348 | 0.640 | 0.759 | 0.082 |
| cnn-gru_k5c8_H32_wnmse_s2500_d100 | 3,976 | 0.660 | 0.331 | 0.636 | 0.770 | 0.086 |
| gru_H64_wnmse_s2500_d100 | 12,672 | 0.660 | 0.341 | 0.656 | 0.752 | 0.078 |
| cnn-gru_k5c8_H32_mse_s10000_d100 | 3,976 | 0.656 | 0.373 | 0.654 | 0.778 | 0.068 |
| cnn-gru_k5c8_H32_mse_s2500_d0 | 3,976 | 0.651 | 0.352 | 0.634 | 0.740 | 0.090 |
| cnn-gru_k5c8_H64_mse_s2500_d0 | 14,056 | 0.651 | 0.354 | 0.631 | 0.728 | 0.102 |
| cnn-gru_k5c8_H16_mse_s10000_d0 | 1,240 | 0.649 | 0.408 | 0.638 | 0.772 | 0.083 |
| gru_H32_mse_s10000_d100 | 3,264 | 0.648 | 0.414 | 0.647 | 0.762 | 0.074 |
| cnn-gru_k5c8_H16_wnmse_s2500_d100 | 1,240 | 0.646 | 0.296 | 0.634 | 0.753 | 0.118 |
| cnn-gru_k5c8_H32_mse_s10000_d0 | 3,976 | 0.646 | 0.330 | 0.638 | 0.781 | 0.084 |
| cnn-gru_k5c8_H16_wnmse_s2500_d0 | 1,240 | 0.644 | 0.309 | 0.627 | 0.756 | 0.105 |
| gru_H16_wnmse_s2500_d0 | 864 | 0.637 | 0.332 | 0.631 | 0.768 | 0.090 |
| cnn-gru_k5c8_H16_mse_s2500_d100 | 1,240 | 0.634 | 0.326 | 0.636 | 0.725 | 0.104 |
| cnn-gru_k5c8_H64_mse_s10000_d0 | 14,056 | 0.630 | 0.380 | 0.629 | 0.750 | 0.092 |
| cnn-gru_k5c8_H64_mse_s10000_d100 | 14,056 | 0.629 | 0.379 | 0.637 | 0.771 | 0.085 |
| gru_H16_wnmse_s2500_d100 | 864 | 0.628 | 0.302 | 0.621 | 0.766 | 0.112 |
| cnn-gru_k5c8_H16_mse_s2500_d0 | 1,240 | 0.621 | 0.343 | 0.620 | 0.714 | 0.116 |
| gru_H32_mse_s10000_d0 | 3,264 | 0.611 | 0.393 | 0.612 | 0.734 | 0.110 |
| gru_H64_mse_s2500_d0 | 12,672 | 0.608 | 0.376 | 0.614 | 0.700 | 0.129 |
| gru_H16_mse_s10000_d100 | 864 | 0.595 | 0.366 | 0.588 | 0.715 | 0.134 |
| gru_H64_mse_s2500_d100 | 12,672 | 0.586 | 0.328 | 0.588 | 0.705 | 0.133 |
| gru_H16_mse_s10000_d0 | 864 | 0.581 | 0.367 | 0.581 | 0.662 | 0.168 |
| gru_H32_mse_s2500_d100 | 3,264 | 0.561 | 0.330 | 0.538 | 0.691 | 0.183 |
| gru_H16_mse_s2500_d100 | 864 | 0.555 | 0.355 | 0.580 | 0.625 | 0.205 |
| gru_H32_mse_s2500_d0 | 3,264 | 0.553 | 0.364 | 0.544 | 0.662 | 0.177 |
| gru_H16_mse_s2500_d0 | 864 | 0.545 | 0.378 | 0.581 | 0.603 | 0.226 |
| gru_H64_mse_s10000_d100 | 12,672 | 0.538 | 0.344 | 0.559 | 0.700 | 0.163 |
| cnn-gru_k5c8_H16_neuron_s10000_d100 | 1,240 | 0.525 | 0.216 | 0.485 | 0.695 | 0.236 |
| cnn-gru_k5c8_H32_neuron_s2500_d0 | 3,976 | 0.521 | 0.208 | 0.505 | 0.714 | 0.216 |
| cnn-gru_k5c8_H16_neuron_s2500_d0 | 1,240 | 0.519 | 0.220 | 0.501 | 0.703 | 0.221 |
| cnn-gru_k5c8_H64_neuron_s2500_d100 | 14,056 | 0.511 | 0.171 | 0.478 | 0.709 | 0.243 |
| cnn-gru_k5c8_H16_neuron_s2500_d100 | 1,240 | 0.506 | 0.200 | 0.473 | 0.696 | 0.248 |
| cnn-gru_k5c8_H32_neuron_s2500_d100 | 3,976 | 0.500 | 0.172 | 0.469 | 0.711 | 0.253 |
| cnn-gru_k5c8_H16_neuron_s10000_d0 | 1,240 | 0.499 | 0.099 | 0.475 | 0.709 | 0.315 |
| cnn-gru_k5c8_H32_neuron_s10000_d100 | 3,976 | 0.487 | 0.103 | 0.480 | 0.711 | 0.311 |
| gru_H64_mse_s10000_d0 | 12,672 | 0.466 | 0.276 | 0.463 | 0.592 | 0.259 |
| cnn-gru_k5c8_H32_neuron_s10000_d0 | 3,976 | 0.461 | 0.130 | 0.426 | 0.663 | 0.296 |
| cnn-gru_k5c8_H64_neuron_s2500_d0 | 14,056 | 0.455 | 0.117 | 0.428 | 0.686 | 0.297 |
| cnn-gru_k5c8_H64_neuron_s10000_d0 | 14,056 | 0.359 | 0.031 | 0.327 | 0.568 | 0.395 |
| cnn-gru_k5c8_H64_neuron_s10000_d100 | 14,056 | 0.348 | 0.006 | 0.304 | 0.580 | 0.418 |
| gru_H16_neuron_s10000_d100 | 864 | 0.066 | 0.000 | 0.049 | 0.301 | 0.672 |
| gru_H64_neuron_s2500_d100 | 12,672 | 0.039 | 0.000 | 0.032 | 0.356 | 0.690 |
| gru_H64_neuron_s10000_d100 | 12,672 | 0.020 | 0.000 | 0.009 | 0.326 | 0.712 |
| gru_H16_neuron_s10000_d0 | 864 | 0.009 | 0.000 | 0.012 | 0.193 | 0.710 |
| gru_H16_neuron_s2500_d0 | 864 | 0.000 | 0.000 | 0.000 | -0.006 | 0.836 |
| gru_H16_neuron_s2500_d100 | 864 | 0.000 | 0.000 | 0.000 | -0.006 | 0.836 |
| gru_H32_neuron_s10000_d0 | 3,264 | 0.000 | 0.000 | 0.000 | 0.000 | 0.830 |
| gru_H32_neuron_s10000_d100 | 3,264 | 0.000 | 0.000 | 0.000 | 0.000 | 0.830 |
| gru_H32_neuron_s2500_d0 | 3,264 | 0.000 | 0.000 | 0.000 | 0.000 | 0.830 |
| gru_H32_neuron_s2500_d100 | 3,264 | 0.000 | 0.000 | 0.000 | 0.000 | 0.830 |
| gru_H32_wnmse_s2500_d0 | 3,264 | 0.000 | 0.000 | 0.000 | 0.006 | 0.824 |
| gru_H32_wnmse_s2500_d100 | 3,264 | 0.000 | 0.000 | 0.000 | 0.006 | 0.824 |
| gru_H64_neuron_s10000_d0 | 12,672 | 0.000 | 0.000 | 0.000 | 0.162 | 0.722 |
| gru_H64_neuron_s2500_d0 | 12,672 | 0.000 | 0.000 | 0.000 | 0.100 | 0.730 |
| raw ΔF/F | 0 | 0.549 | 0.459 | 0.550 | 0.654 | |

## Top 2, 3 seeds

Mean over seeds per neuron, then median. ± is the std of the three seeds' overall medians.

| Config | all | low | medium | high | all @ 0 ms | all @ 200 ms |
|---|---|---|---|---|---|---|
| gru_H64_wnmse_s10000_d0 | 0.726 ± 0.006 | 0.397 | 0.716 | 0.825 | 0.614 | 0.776 |
| cnn-gru_k5c8_H64_wnmse_s10000_d0 | 0.442 ± 0.318 | 0.253 | 0.465 | 0.547 | 0.371 | 0.492 |

## Follow-ups, 3 seeds (declared in ROADMAP.md before running)

Same columns. H = 16 and H = 32 give the size trade-off; 20k and 40k steps are the winner trained longer, CV only, and do not change the choice.

| Config | all | low | medium | high | all @ 0 ms | all @ 200 ms |
|---|---|---|---|---|---|---|
| gru_H64_wnmse_s40000_d0 | 0.722 ± 0.004 | 0.488 | 0.706 | 0.827 | 0.618 | 0.758 |
| gru_H64_wnmse_s20000_d0 | 0.722 ± 0.002 | 0.439 | 0.709 | 0.822 | 0.619 | 0.765 |
| gru_H32_wnmse_s10000_d0 | 0.714 ± 0.012 | 0.355 | 0.713 | 0.810 | 0.585 | 0.758 |
| gru_H16_wnmse_s10000_d0 | 0.699 ± 0.011 | 0.357 | 0.693 | 0.804 | 0.589 | 0.757 |

Longer training moves the low-noise bin from 0.397 (10k) to 0.439 (20k) to 0.488 (40k), past raw ΔF/F (0.459), while the overall median stays flat and medium drops by about 0.01. Not scored on test.

The CNN-GRU collapsed to a constant output in 4 of its 12 runs (seed 1 on fold 2, seed 2 on folds 2–4). **Chosen: `gru_H64_wnmse_s10000_d0`.** Conv size was not swept, because the winner has no conv.
