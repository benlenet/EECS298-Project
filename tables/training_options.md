# Training options: neuron weighting and a convolutional front end

Two changes to how the H = 16 GRU is trained or built, both from the other branches:

- **Neuron-weighted training** (`--loss nmse --sample neuron`, from `aidan/training-improvements`): each training window's error is normalized by its neuron's target variance, and windows are drawn so every neuron is equally likely, instead of in proportion to recording length.
- **Convolutional front end** (`--conv-taps 5`, after the CNN-GRU on `Vinooooos/training-improvements`): a causal 5-tap, 8-channel convolution with ReLU feeds the GRU 8 features per frame instead of the raw sample. It adds no lookahead; the output at frame t still depends only on frames up to t.

Everything else is the Step 3 recipe: D = 3, all noise bins, warmup 32, early stopping on the overall validation median, 100-epoch cap. Median correlation per noise bin. Trained Nov 25, 2026.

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

Test (reported only): GRU 0.848 ± 0.008, neuron-weighted H = 16 0.855 ± 0.004, conv H = 16 0.863 ± 0.003 (all neurons).

- **Neuron weighting at H = 16** gains 0.034 in the low bin and loses 0.028 in the medium bin. With it, the knee rule picks **H = 64, still climbing**: the medium bin keeps improving with H (0.850 → 0.865 → 0.886).
- **The conv front end at H = 16** is at or above the GRU in every bin (+0.010 overall, +0.011 low, +0.004 medium and high), and the knee rule keeps H = 16.
- The validation bins hold 9–14 neurons each, so a single bin's change of 0.03 rests on a handful of neurons. Section 2 checks both options on about six times as many held-out neurons.

## 2. Dataset-fold cross-validation (193 held-out neurons)

The 10 gcamp-cortex datasets other than the official test datasets (DS10, DS32) are split into 5 folds by dataset (`python -m data.pipeline --datasets DS09,DS11,DS12,DS13,DS14,DS15,DS16,DS29,DS30,DS31 --fold k`, into `data/processed/cv_fold{k}/`). Each model is trained on 4 folds and scored on the held-out fold's datasets, so every neuron is scored by a model that never saw its dataset. The official test split is not touched. H = 16, 2 seeds per fold and option (`runs/cv/fold{k}/`). Per-neuron correlations from the 5 folds are pooled and binned with the main build's cut-offs (`data/processed/meta.json`): low 67, medium 62, high 64 neurons.

| Model (H = 16) | all | low | medium | high |
|---|---|---|---|---|
| GRU (Step 3 settings) | 0.782 ± 0.004 | 0.731 ± 0.010 | 0.809 ± 0.016 | 0.819 ± 0.009 |
| GRU, neuron-weighted | 0.800 ± 0.002 | 0.758 ± 0.002 | 0.821 ± 0.004 | 0.838 ± 0.001 |
| **GRU + 5-tap conv** | **0.808 ± 0.002** | **0.772 ± 0.001** | **0.832 ± 0.001** | 0.836 ± 0.000 |

Median over the pooled neurons, mean over the 2 seeds ± seed std.

Paired by neuron against the Step 3 GRU (each neuron's correlation averaged over seeds):

| Option | Median gain, all / low / medium / high | Neurons improved | Median gain per held-out fold (0–4) |
|---|---|---|---|
| Neuron-weighted | +0.016 / +0.015 / +0.017 / +0.016 | 78% | +0.013 / +0.017 / +0.045 / +0.004 / +0.007 |
| 5-tap conv | +0.021 / +0.027 / +0.024 / +0.014 | 92% | +0.019 / +0.014 / +0.066 / +0.020 / +0.007 |

- **Both options help in every bin and every fold.** The conv front end helps more and more consistently: 92% of neurons improve against 78%.
- **Neuron weighting does not lose in the medium bin here** (+0.017 on 62 neurons), so the main split's −0.028 on 9 validation neurons is most likely the small bin, not a real cost.
- Wilcoxon signed-rank p-values are below 1e-7 in every bin for both options, but neurons from the same dataset are not independent, so they overstate the evidence. The fold column is the safer read: positive in all 5 held-out folds for both options, though fold 4 is small (+0.007).

## Cost of the conv front end at H = 16

| | GRU | GRU + 5-tap conv |
|---|---|---|
| MACs per neuron-step | 864 | 1,240 (+40 conv, +336 for the 8-wide input projection) |
| State words per neuron | 16 | 20 (h plus the last 4 input samples) |
| Kernel | as synthesized | needs a new input stage and re-synthesis; fixed-point formats not yet checked |

Neuron weighting changes only training, so it costs nothing on the board.

## Recommendation (for the team to decide)

1. **Adopt neuron-weighted training** for the next model: no hardware cost, and it helps in every bin across held-out datasets. The deployed H = 16 can stay, since at H = 16 it already beats the Step 3 GRU on cross-validation.
2. **The conv front end is the larger gain** (+0.021 median per neuron), for 44% more MACs and 25% more state at H = 16. Whether that is worth a kernel change depends on the throughput margin (the kernel currently uses 56 of 1,248 DSPs, so the extra MACs fit).
3. **Not yet tested:** the two together (`--conv-taps 5 --loss nmse --sample neuron`), and the conv model in fixed point. Run both before committing the hardware to the conv design.

Neither option closes much of the gap to CASCADE (0.13 on validation): that gap is lookahead ([lookahead.md](lookahead.md)).
