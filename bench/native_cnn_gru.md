# Native-Rate CNN-GRU Benchmark

This software benchmark predicts a Gaussian-smoothed spike rate (200 ms standard deviation) from CASCADE fluorescence at its original sample times. It retains 503 real source neurons and assigns every recording of a neuron to the same fold. The benchmark uses five noise-stratified neuron folds and an H32 model trained for 25 epochs per fold with training seed 0. The 30 Hz dataset-holdout experiment has a separate cohort and scoring protocol.

## Reproduce the comparison

Run from the repository root with Python 3.11 or later. The download step retrieves the pinned CASCADE snapshot and is needed once. The 30 Hz preparation step supplies the reference cohort and noise groups. The subsequent native preparation reads the original fluorescence samples, timing, and amplitudes.

```bash
python -m pip install -r requirements.txt
python -m data.download_cascade
python -m data.native --sampling 30hz
python -m data.native --split-from data/processed/cascade_real_grouped.npz
python -m bench.native_cv --device auto
python -m bench.native_latency
```

`bench.native_cv` trains the GRU baseline and both CNN-GRU variants. Normalized MSE divides each window's squared error by one plus the mean squared target in that window. The runner writes the fold plan, checkpoints, and `results.json` to `runs/native-cv/`. The latency replay uses those checkpoints and writes `latency.json` to the same directory. Rerun the same cross-validation command to reuse completed folds. See `python -m train.native --help` for single-run options.

## Recorded results

The [CSV](results/native_cnn_gru.csv) includes out-of-fold scores and fold-level results from the native-rate archive with SHA-256 `6c2fd4d74cb0dce6e8f69a88cf84e7862f75632ee39a258391ed66ccb0537d57`. On the 502 jointly scoreable neurons, immediate Pearson correlation was 0.4642 for the H32 GRU, 0.4830 for CNN-GRU with standard MSE, and 0.4910 for CNN-GRU with normalized MSE. Normalized MSE improved four of five folds over standard MSE with the same inference weight layout and operation count.

| Method | 0 ms | 100 ms | 200 ms |
|---|---:|---:|---:|
| Raw ΔF/F | 0.4522 | 0.5253 | 0.5743 |
| H32 GRU | 0.4630 | 0.5351 | 0.5802 |
| H32 CNN-GRU, standard MSE | 0.4817 | 0.5562 | 0.6024 |
| H32 CNN-GRU, normalized MSE | 0.4896 | 0.5758 | 0.6334 |

The table uses identical target times at all reporting delays and excludes the last 200 ms of each recording. At each deadline `t + d`, replay uses the last available prediction and compares it with the target at `t`. The delay is a reporting budget measured from the target timestamp. Hardware runtime and I/O latency are outside this software evaluation.

Normalized MSE improved correlation and had higher absolute-rate MSE than standard MSE (44.20 versus 37.77 across 503 neurons). The estimates in the training results describe model operations and state size. The team FPGA flow uses its own GRU kernels.
