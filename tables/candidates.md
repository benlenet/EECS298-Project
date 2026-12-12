# Step 2.5 candidate cells: validation accuracy

Every candidate cell from [ROADMAP.md](../ROADMAP.md) Step 2.5, trained like the GRU: all noise bins, D = 3, 3 seeds, at 8, 16 and 32 words of hidden state per neuron. Median correlation on validation, mean over seeds ± seed std. Source: `runs/sweep_results.csv` and `runs/knee.json`, built from `runs/<cell>_H<H>_all_s<seed>/metrics.json` (`python -m train.sweep --tabulate`, `python -m train.knee`). Trained Nov 24–25, 2026; rescored Nov 25 on the rebuilt data's noise bins (identical traces, so the models and the "all" column are unchanged; `python -m train.rescore`).

**Guardrail** (winner rule 1): within 0.01 of the knee-chosen GRU (H = 16) in every validation bin, so at least **0.738 low, 0.868 medium, 0.856 high**.

## Validation

| Cell | H | State words | all | low | medium | high | Guardrail | Test all (reported only) |
|---|---|---|---|---|---|---|---|---|
| **GRU (reference)** | 16 | 16 | 0.795 ± 0.008 | 0.748 ± 0.008 | 0.878 ± 0.000 | 0.866 ± 0.001 | — | 0.848 |
| RGRU (recurrent weights frozen) | 8 | 8 | 0.648 ± 0.001 | 0.535 ± 0.005 | 0.774 ± 0.017 | 0.749 ± 0.012 | fails low, medium, high | 0.726 |
| | 16 | 16 | 0.739 ± 0.008 | 0.658 ± 0.010 | 0.865 ± 0.008 | 0.835 ± 0.008 | fails low, medium, high | 0.821 |
| | 32 | 32 | 0.745 ± 0.006 | 0.664 ± 0.014 | 0.860 ± 0.010 | 0.834 ± 0.013 | fails low, medium, high | 0.823 |
| MGU | 8 | 8 | 0.750 ± 0.007 | 0.676 ± 0.003 | 0.838 ± 0.003 | 0.794 ± 0.004 | fails low, medium, high | 0.807 |
| | 16 | 16 | 0.745 ± 0.009 | 0.667 ± 0.016 | 0.846 ± 0.008 | 0.808 ± 0.017 | fails low, medium, high | 0.816 |
| | 32 | 32 | 0.793 ± 0.008 | 0.741 ± 0.017 | 0.872 ± 0.006 | 0.865 ± 0.002 | **passes** | 0.859 |
| Li-GRU, clip c = 1 | 8 | 8 | 0.742 ± 0.004 | 0.658 ± 0.009 | 0.845 ± 0.007 | 0.804 ± 0.014 | fails low, medium, high | 0.811 |
| | 16 | 16 | 0.775 ± 0.005 | 0.693 ± 0.011 | 0.860 ± 0.007 | 0.848 ± 0.007 | fails low, medium, high | 0.832 |
| | 32 | 32 | 0.802 ± 0.002 | 0.742 ± 0.015 | 0.881 ± 0.002 | 0.872 ± 0.002 | **passes** (low by 0.004) | 0.859 |
| Li-GRU, plain ReLU (no clip) | 8 | 8 | 0.736 ± 0.030 | 0.661 ± 0.035 | 0.830 ± 0.024 | 0.823 ± 0.021 | fails low, medium, high | 0.817 |
| | 16 | 16 | 0.744 ± 0.038 | 0.657 ± 0.063 | 0.836 ± 0.021 | 0.843 ± 0.026 | fails low, medium, high | 0.818 |
| | 32 | 32 | 0.789 ± 0.006 | 0.728 ± 0.007 | 0.875 ± 0.006 | 0.866 ± 0.009 | fails low (by 0.010) | 0.849 |
| minGRU, 2 layers | 4 | 8 | 0.683 ± 0.042 | 0.583 ± 0.066 | 0.815 ± 0.047 | 0.786 ± 0.061 | fails low, medium, high | 0.780 |
| | 8 | 16 | 0.710 ± 0.003 | 0.633 ± 0.004 | 0.841 ± 0.002 | 0.806 ± 0.003 | fails low, medium, high | 0.823 |
| | 16 | 32 | 0.729 ± 0.017 | 0.652 ± 0.020 | 0.851 ± 0.017 | 0.822 ± 0.022 | fails low, medium, high | 0.829 |
| MiRU-2, fixed λ, β | 8 | 8 | 0.728 ± 0.010 | 0.647 ± 0.018 | 0.852 ± 0.004 | 0.803 ± 0.013 | fails low, medium, high | 0.794 |
| | 16 | 16 | 0.744 ± 0.005 | 0.671 ± 0.009 | 0.843 ± 0.001 | 0.798 ± 0.007 | fails low, medium, high | 0.810 |
| | 32 | 32 | 0.766 ± 0.005 | 0.704 ± 0.015 | 0.847 ± 0.008 | 0.823 ± 0.006 | fails low, medium, high | 0.819 |
| MiRU-2, learned λ, β | 8 | 8 | 0.744 ± 0.001 | 0.661 ± 0.013 | 0.854 ± 0.015 | 0.812 ± 0.019 | fails low, medium, high | 0.817 |
| | 16 | 16 | 0.759 ± 0.019 | 0.682 ± 0.021 | 0.860 ± 0.013 | 0.830 ± 0.025 | fails low, medium, high | 0.833 |
| | 32 | 32 | 0.787 ± 0.007 | 0.737 ± 0.008 | 0.854 ± 0.004 | 0.842 ± 0.008 | fails low, medium, high | 0.846 |

The GRU's own sweep (H = 8 to 64) is in [h_sweep.md](h_sweep.md).

## Result

- **No candidate passes at 16 words of state or fewer.** At 16 words every cell is 0.055–0.115 below the GRU in the low-noise bin.
- **Two pass at H = 32: MGU and the clipped Li-GRU.** The unclipped Li-GRU misses by 0.010 in the low bin, and would not be a hardware option anyway: its state reaches 2.7–69 at the 99th percentile depending on the seed (training data, H = 8–32), far outside the 16-bit state format's ±2.
- **Margins this small depend on the bins.** Under the earlier noise bins (noise measured at 30 Hz) the verdicts at H = 32 were the other way round: the unclipped Li-GRU passed and the clipped one missed by 0.007. Each validation bin holds 9–14 neurons, so differences under about 0.01 are not meaningful; the decision below does not rest on them.
- **Passing at H = 32 means no speed-up.** S5 of the cost model (`python -m screen.cost_model --gru-hidden 16 --cell-hidden mgu=32 ligru=32`) predicts S = 0.39 for both, interleaved at the GRU's DSP budget: 2,208 MACs per neuron-step for MGU at H = 32 against 864 for the GRU at H = 16. By the same model, MGU and Li-GRU cost more MACs than the GRU at H = 16 from H = 20 on, and MiRU-2 (the cheapest) from H = 28, so sweeping H = 64 cannot change this.
- **So the GRU stays** (winner rule 2: no passing cell has S > 1).

## Notes

- **Li-GRU clip.** The plan sets c from range profiling. The unclipped models' ranges are seed-dependent and far beyond the 16-bit state format, so c = 1 was set by the format instead (state in [0, 1]). The clip costs nothing: c = 1 beats the unclipped cell at every H (validation all 0.742 / 0.775 / 0.802 against 0.736 / 0.744 / 0.789), so Li-GRU is not dropped under the "> 0.01 clipping cost" rule.
- **minGRU** is compared at equal state words (`--match-state`): two layers of H/2.
- **RGRU** is a training ablation only (no HLS). Freezing the recurrent weights costs 0.056 overall at H = 16 (0.090 in the low bin).
- **Unstable or capped runs.** `rgru_H8_all_s0` peaked at epoch 0 and `mingru_H4_all_s2` at epoch 5. `mingru_H4_all_s0`, `miru-learn_H32_all_s0`, `ligru-relu_H8_all_s2`, `rgru_H32_all_s0` and `rgru_H16_all_s2` peaked at epoch 90 or later of the 100-epoch cap, so they may still have been improving. None of these is close enough to the guardrail for a longer run to change the result, except perhaps MiRU-2 learned at H = 32, which would gain no speed-up even if it passed.
- **Training settings:** the GRU's (Adam 1e-3, 64 windows of 288 frames, 200 steps per epoch, early stopping on validation with patience 10, at most 100 epochs). The candidates' evaluation is batched (`train.train.predict_many`); it reproduces the GRU's stored scores to 6 decimals.
