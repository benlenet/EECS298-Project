# GRU vs. baselines

Median correlation per noise bin, all scored with `train.metrics.score` on the same recordings, frames and target (the rate D = 3 frames back).

- **GRU H = 16:** mean over 3 seeds ± seed std (`runs/sweep_results.csv`).
- **OASIS:** online AR(1) OASIS, read causally with the same delay and smoothing as the target; τ = 2.0 s and s_min = 0 chosen on validation (`runs/oasis_D3/metrics.json`, `python -m bench.oasis_baseline`).
- **Raw ΔF/F:** the input trace itself, no model (`raw_dff_baseline` in `runs/H16_all_s*/metrics.json`).
- **CASCADE (non-causal ceiling):** CASCADE's network and training recipe, retrained on our training split; the average of a 5-model ensemble, as CASCADE predicts (`runs/cascade_D3/metrics.json`, `python -m bench.cascade_baseline`). It sees a 64-frame window centred on each frame, about 1 s of future frames, so it is a reference for what lookahead is worth, not a competitor.

## Validation

| Method | Causal | all | low | medium | high |
|---|---|---|---|---|---|
| **GRU H = 16** | yes | **0.795 ± 0.008** | **0.725 ± 0.012** | **0.824 ± 0.002** | **0.866 ± 0.001** |
| OASIS | yes | 0.754 | 0.689 | 0.758 | 0.810 |
| Raw ΔF/F | yes | 0.641 | 0.527 | 0.673 | 0.763 |
| *CASCADE (ceiling)* | *no* | *0.921* | *0.896* | *0.933* | *0.948* |

## Test

| Method | Causal | all | low | medium | high |
|---|---|---|---|---|---|
| **GRU H = 16** | yes | **0.848 ± 0.008** | **0.824 ± 0.004** | 0.852 ± 0.006 | **0.862 ± 0.003** |
| OASIS | yes | 0.843 | 0.702 | **0.857** | 0.854 |
| Raw ΔF/F | yes | 0.764 | 0.689 | 0.765 | 0.805 |
| *CASCADE (ceiling)* | *no* | *0.933* | *0.919* | *0.924* | *0.945* |

Bold marks the best causal method in each column.

**Among causal methods**, the GRU beats OASIS in every validation bin and in the test low and high bins. Its lead is largest at low noise: +0.04 on validation, +0.12 on test. On test medium it is 0.005 behind OASIS, within seed spread, so a tie. Both are well above raw ΔF/F.

**Against the non-causal ceiling**, the GRU is 0.13 below on validation and 0.09 below on test. The gap is widest on validation low noise (0.17); elsewhere it is 0.07–0.11. Retraining the GRU with CASCADE's lookahead (D = 31) recovers most of it: 0.899 validation at H = 16, 0.910 at H = 32 ([lookahead.md](lookahead.md)). Causal methods score 0.05–0.12 lower on validation than on test, CASCADE only 0.01 lower, so the validation neurons are mainly harder when the model cannot look ahead.

## CASCADE details

Single models (mean ± std over the 5 ensemble members), to compare with the GRU's single-model rows:

| Split | all | low | medium | high |
|---|---|---|---|---|
| val | 0.906 ± 0.004 | 0.876 ± 0.003 | 0.926 ± 0.004 | 0.941 ± 0.003 |
| test | 0.923 ± 0.004 | 0.915 ± 0.006 | 0.914 ± 0.007 | 0.930 ± 0.003 |

How it differs from published CASCADE (full list in [bench/cascade_baseline.py](../bench/cascade_baseline.py)):

- **Same recipe:** network (3 convolutions, 2 max-pools, dense 10, linear output), Keras initialization, MSE, Adagrad at learning rate 0.05, batch 1,024, 20 epochs with no early stopping, ensemble of 5, negative outputs set to 0. Rewritten in PyTorch because TensorFlow has no build for Python 3.14.
- **Different data:** trained on our training split (2.2M windows from 434 recordings), with the GRU's input scaling and target. No noise-matched resampling and no per-noise-level models. CASCADE's published pretrained models were not used, because they were trained on the CASCADE ground truth that our validation and test neurons come from.
- **Edges:** zero-padded so every frame gets an estimate; CASCADE leaves the last 32 frames undefined. Scoring skips the first 32 frames, so only the end of each recording is affected.
- **Checks:** its correlation with the target peaks at zero time shift (validation, ±4 frames), and no neuron is in both the training split and validation or test.
