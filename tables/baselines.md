# GRU vs. baselines

Median correlation per noise bin, all scored with `train.metrics.score` on the same recordings, frames and target (the rate D = 3 frames back).

- **GRU H = 16:** mean over 3 seeds ± seed std (`runs/sweep_results.csv`).
- **OASIS:** online AR(1) OASIS, read causally with the same delay and smoothing as the target; τ = 2.0 s and s_min = 0 chosen on validation (`runs/oasis_D3/metrics.json`, `python -m bench.oasis_baseline`).
- **Raw ΔF/F:** the input trace itself, no model (`raw_dff_baseline` in `runs/H16_all_s*/metrics.json`).
- **CASCADE (non-causal ceiling):** CASCADE's network and training recipe, retrained on our training split; the average of a 5-model ensemble, as CASCADE predicts (`runs/cascade_D3/metrics.json`, `python -m bench.cascade_baseline`). It sees a 64-frame window centred on each frame, about 1 s of future frames, so it is a reference for what lookahead is worth, not a competitor.

## Validation

| Method | Causal | all | low | medium | high |
|---|---|---|---|---|---|
| **GRU H = 16** | yes | **0.795 ± 0.008** | **0.748 ± 0.008** | **0.878 ± 0.000** | **0.866 ± 0.001** |
| OASIS | yes | 0.754 | 0.689 | 0.798 | 0.813 |
| Raw ΔF/F | yes | 0.640 | 0.517 | 0.707 | 0.764 |
| *CASCADE (ceiling)* | *no* | *0.923* | *0.891* | *0.972* | *0.951* |

## Test

| Method | Causal | all | low | medium | high |
|---|---|---|---|---|---|
| **GRU H = 16** | yes | **0.848 ± 0.008** | **0.811 ± 0.006** | 0.857 ± 0.005 | **0.862 ± 0.003** |
| OASIS | yes | 0.843 | 0.695 | **0.862** | 0.854 |
| Raw ΔF/F | yes | 0.764 | 0.675 | 0.775 | 0.805 |
| *CASCADE (ceiling)* | *no* | *0.933* | *0.918* | *0.952* | *0.945* |

Bold marks the best causal method in each column.

**Among causal methods**, the GRU beats OASIS in every validation bin and in the test low and high bins. Its lead is largest at low noise: +0.06 on validation, +0.12 on test (+0.08 and +0.05 in the validation medium and high bins). On test medium it is 0.005 behind OASIS, within seed spread, so a tie. Both are well above raw ΔF/F.

**Against the non-causal ceiling**, the GRU is 0.13 below on validation and 0.09 below on test. The gap is widest on validation low noise (0.14); elsewhere it is 0.08–0.11. Retraining the GRU with CASCADE's lookahead (D = 31) recovers most of it: 0.899 validation at H = 16, 0.910 at H = 32 ([lookahead.md](lookahead.md)). Causal methods score 0.05–0.12 lower on validation than on test, CASCADE only 0.01 lower, so the validation neurons are mainly harder when the model cannot look ahead.

## CASCADE details

Single models (mean ± std over the 5 ensemble members), to compare with the GRU's single-model rows:

| Split | all | low | medium | high |
|---|---|---|---|---|
| val | 0.912 ± 0.003 | 0.871 ± 0.009 | 0.961 ± 0.006 | 0.945 ± 0.007 |
| test | 0.925 ± 0.005 | 0.908 ± 0.002 | 0.938 ± 0.007 | 0.932 ± 0.009 |

How it differs from published CASCADE (full list in [bench/cascade_baseline.py](../bench/cascade_baseline.py)):

- **Same recipe:** network (3 convolutions, 2 max-pools, dense 10, linear output), Keras initialization, MSE, Adagrad at learning rate 0.05, batch 1,024, 20 epochs with no early stopping, ensemble of 5, negative outputs set to 0. Rewritten in PyTorch because TensorFlow has no build for Python 3.14.
- **Different data:** trained on our training split (2.2M windows from 434 recordings), with the GRU's input scaling and target. No noise-matched resampling and no per-noise-level models. CASCADE's published pretrained models were not used, because they were trained on the CASCADE ground truth that our validation and test neurons come from.
- **Edges:** zero-padded so every frame gets an estimate; CASCADE leaves the last 32 frames undefined. Scoring skips the first 32 frames, so only the end of each recording is affected.
- **Checks:** its correlation with the target peaks at zero time shift (validation, ±4 frames), and no neuron is in both the training split and validation or test.

## Data version

Regenerated Nov 25, 2026 on the rebuilt data, whose noise bins are measured at each recording's original frame rate (see [README.md](README.md)). The traces are unchanged, so the GRU, OASIS and raw ΔF/F rows were rescored, not retrained; only their per-bin numbers moved. CASCADE was retrained (and its 5 models saved, so `--rescore` can re-score them without training). Its training is not bit-reproducible across runs (multithreaded), and the retrain moved the ensemble's overall medians by +0.002 (validation) and 0.000 (test), and the single-model means by +0.006 and +0.002.
