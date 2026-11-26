# Training options: neuron weighting and a convolutional front end

Two changes to how the H = 16 GRU is trained or built, both from the other branches:

- **Neuron-weighted training** (`--loss nmse --sample neuron`, from `aidan/training-improvements`): each training window's error is normalized by its neuron's target variance, and windows are drawn so every neuron is equally likely, instead of in proportion to recording length.
- **Convolutional front end** (`--conv-taps 5`, after the CNN-GRU on `Vinooooos/training-improvements`): a causal 5-tap, 8-channel convolution with ReLU feeds the GRU 8 features per frame instead of the raw sample. It adds no lookahead; the output at frame t still depends only on frames up to t.

A third set of runs uses both. Everything else is the Step 3 recipe: D = 3, all noise bins, warmup 32, early stopping on the overall validation median, 100-epoch cap. Median correlation per noise bin. Trained Nov 25–26, 2026.

## 1. Main split (validation; 3 seeds, mean ± seed std)

Source: `runs/sweep_results.csv` (`python -m train.sweep --tabulate`), knee from `python -m train.knee --cell <variant>`.

| Model | H | all | low | medium | high |
|---|---|---|---|---|---|
| GRU (Step 3 settings) | 16 | 0.795 ± 0.008 | 0.748 ± 0.008 | 0.878 ± 0.000 | 0.866 ± 0.001 |
| GRU, neuron-weighted | 8 | 0.798 ± 0.005 | 0.754 ± 0.021 | 0.824 ± 0.006 | 0.843 ± 0.013 |
| GRU, neuron-weighted | 16 | 0.808 ± 0.003 | 0.782 ± 0.010 | 0.850 ± 0.006 | 0.868 ± 0.005 |
| GRU, neuron-weighted | 32 | 0.810 ± 0.002 | 0.782 ± 0.005 | 0.865 ± 0.009 | 0.871 ± 0.003 |
| GRU, neuron-weighted | 64 | 0.811 ± 0.000 | 0.779 ± 0.013 | 0.886 ± 0.003 | 0.878 ± 0.001 |
| GRU + 5-tap conv | 16 | 0.805 ± 0.002 | 0.759 ± 0.010 | 0.882 ± 0.003 | 0.870 ± 0.000 |
| GRU + 5-tap conv | 32 | 0.803 ± 0.001 | 0.743 ± 0.003 | 0.884 ± 0.005 | 0.867 ± 0.003 |
| GRU + conv, neuron-weighted | 16 | 0.812 ± 0.004 | 0.783 ± 0.005 | 0.870 ± 0.005 | 0.873 ± 0.004 |
| GRU + conv, neuron-weighted | 32 | 0.815 ± 0.004 | 0.790 ± 0.005 | 0.876 ± 0.004 | 0.879 ± 0.005 |
| GRU + conv, neuron-weighted | 64 | 0.818 ± 0.003 | 0.791 ± 0.005 | 0.887 ± 0.001 | 0.878 ± 0.003 |

Test (reported only): GRU 0.848 ± 0.008, neuron-weighted H = 16 0.855 ± 0.004, conv H = 16 0.863 ± 0.003, both H = 16 0.861 ± 0.002 (all neurons).

- **Neuron weighting at H = 16** gains 0.034 in the low bin and loses 0.028 in the medium bin. With it, the knee rule picks **H = 64, still climbing**: the medium bin keeps improving with H (0.850 → 0.865 → 0.886).
- **The conv front end at H = 16** is at or above the GRU in every bin (+0.010 overall, +0.011 low, +0.004 medium and high), and the knee rule keeps H = 16.
- **Both together at H = 16** repeat neuron weighting's pattern on top of the conv: +0.024 low, −0.012 medium, +0.003 high against the conv alone. The knee rule again picks **H = 64, still climbing** (H = 32 is 0.011 short in the medium bin).
- The validation bins hold 9–14 neurons each, so a single bin's change of 0.03 rests on a handful of neurons. Section 2 checks the options on about six times as many held-out neurons.

## 2. Dataset-fold cross-validation (193 held-out neurons)

The 10 gcamp-cortex datasets other than the official test datasets (DS10, DS32) are split into 5 folds by dataset (`python -m data.pipeline --datasets DS09,DS11,DS12,DS13,DS14,DS15,DS16,DS29,DS30,DS31 --fold k`, into `data/processed/cv_fold{k}/`). Each model is trained on 4 folds and scored on the held-out fold's datasets, so every neuron is scored by a model that never saw its dataset. The official test split is not touched. H = 16, 2 seeds per fold and option (`runs/cv/fold{k}/`). Per-neuron correlations from the 5 folds are pooled and binned with the main build's cut-offs (`data/processed/meta.json`): low 67, medium 62, high 64 neurons.

| Model (H = 16) | all | low | medium | high |
|---|---|---|---|---|
| GRU (Step 3 settings) | 0.782 ± 0.004 | 0.731 ± 0.010 | 0.809 ± 0.016 | 0.819 ± 0.009 |
| GRU, neuron-weighted | 0.800 ± 0.002 | 0.758 ± 0.002 | 0.821 ± 0.004 | 0.838 ± 0.001 |
| GRU + 5-tap conv | 0.808 ± 0.002 | 0.772 ± 0.001 | 0.832 ± 0.001 | 0.836 ± 0.000 |
| GRU + conv, neuron-weighted | 0.810 ± 0.006 | 0.777 ± 0.001 | 0.831 ± 0.008 | 0.836 ± 0.005 |

Median over the pooled neurons, mean over the 2 seeds ± seed std.

Paired by neuron (each neuron's correlation averaged over seeds):

| Option, against | Median gain, all / low / medium / high | Neurons improved | Median gain per held-out fold (0–4) |
|---|---|---|---|
| Neuron-weighted, against Step 3 GRU | +0.016 / +0.015 / +0.017 / +0.016 | 78% | +0.013 / +0.017 / +0.045 / +0.004 / +0.007 |
| 5-tap conv, against Step 3 GRU | +0.021 / +0.027 / +0.024 / +0.014 | 92% | +0.019 / +0.014 / +0.066 / +0.020 / +0.007 |
| Both, against Step 3 GRU | +0.020 / +0.021 / +0.024 / +0.017 | 82% | +0.018 / +0.018 / +0.063 / +0.016 / +0.006 |
| Both, against conv alone | +0.000 / +0.000 / +0.001 / +0.000 | 53% (p = 0.41) | −0.004 / +0.003 / +0.004 / +0.003 / −0.001 |
| Both, against neuron-weighted alone | +0.006 / +0.015 / +0.008 / +0.001 | 72% | +0.006 / +0.000 / +0.025 / +0.016 / +0.001 |

- **Both options help in every bin and every fold.** The conv front end helps more and more consistently: 92% of neurons improve against 78%.
- **The gains do not add.** With the conv front end, neuron weighting changes nothing: the combination ties the conv alone in every bin, and as many neurons get worse as better. The conv appears to supply what neuron weighting did (more accuracy on the neurons that length-weighted MSE training neglected), so stacking them buys nothing.
- **Neuron weighting does not lose in the medium bin here** (+0.017 on 62 neurons), so the main split's −0.028 on 9 validation neurons is most likely the small bin, not a real cost.
- Wilcoxon signed-rank p-values against the Step 3 GRU are below 1e-5 in every bin for all three, but neurons from the same dataset are not independent, so they overstate the evidence. The fold column is the safer read: positive in all 5 held-out folds for each option against the Step 3 GRU, though fold 4 is small (+0.006 to +0.007).

## Cost of the conv front end at H = 16

| | GRU | GRU + 5-tap conv |
|---|---|---|
| MACs per neuron-step | 864 | 1,240 (+40 conv, +336 for the 8-wide input projection) |
| State words per neuron | 16 | 20 (h plus the last 4 input samples) |
| Kernel | as synthesized | needs a new input stage and re-synthesis |
| Fixed point | passes, 16-bit | passes at the same 16-bit formats plus feat 16,8 for the conv output; largest drop 0.0003 ([fixed_point.md](fixed_point.md)) |

Neuron weighting changes only training, so it costs nothing on the board.

## Recommendation (for the team to decide)

1. **Without a kernel change: adopt neuron-weighted training.** It costs nothing on the board and gains +0.016 per neuron across held-out datasets, in every bin and fold.
2. **With a kernel change: the conv front end alone.** It is the larger gain (+0.021, 92% of neurons), it passes in 16-bit fixed point, and the knee rule keeps H = 16 for it. Adding neuron weighting to it gains nothing on cross-validation and moves the knee rule to H = 64, so leave it out.
3. **What the conv still needs:** the kernel's input stage (8-channel convolution, 4 past samples per neuron, an 8-wide input projection) and re-synthesis, then the C-sim match against `gru_ref_step_conv`.

No option closes much of the gap to CASCADE (0.13 on validation): that gap is lookahead ([lookahead.md](lookahead.md)).
