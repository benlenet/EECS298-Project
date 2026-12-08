# EECS298-Project
Hardware Accelerator Project for UCI's EECS298 Class. 

**GRU-Based FPGA Acceleration for Calcium-Imaging Spike Inference**: Aidan Fernandez, Areeb Sheik, Ben Le, Yue Yu.

A compact causal GRU reads one ΔF/F sample per neuron per imaging frame and outputs that neuron's spike rate. A fixed-point HLS kernel on the AMD Kria KR260 interleaves many neurons, keeping every neuron's hidden state and all weights on chip. The research question: can it return every neuron's spike rate within **[L] µs of each frame** (p99, end to end, at 1,000 neurons), with a correlation of **[Y]** against ground truth: lower latency than the same model on a desktop CPU and on the board's Arm cores, and more accurate than OASIS at the same output delay?

The step-by-step plan, exit checks and owners are in [ROADMAP.md](ROADMAP.md). Tool versions are pinned in [VERSIONS.md](VERSIONS.md).

## Layout

| Folder | Step | What it holds |
|---|---|---|
| [data/](data/) | 2 | CASCADE ground truth → 30 Hz (ΔF/F, spike rate) sequences, noise bins, split by neuron |
| [train/](train/) | 2.5, 3 | `SpikeRNN` with every candidate cell (`--cell`), training with early stopping and a 3-frame target delay, cell × H × seed sweep scored per noise bin, knee rule for H (`train.knee`) |
| [screen/](screen/) | 2.5 | Cost model: op counts (S1) and cycle bounds (S2) → predicted HLS speed-up of each cell over the GRU |
| [quant/](quant/) | 4 | Float NumPy reference per cell, range profiling, `ap_fixed` emulation, export of weights, LUTs and test vectors for HLS, float → fixed accuracy on the bit-exact reference (`quant.accuracy`) |
| [hls/](hls/) | 5–6 | HLS kernel, bit-exact C++ reference, testbench, Vitis HLS config |
| [hw/](hw/) | 7 | Vivado block design for the KR260 (Zynq MPSoC + AXI DMA + kernel) |
| [host/](host/) | 7 | PYNQ host code on the Arm cores: load weights, stream frames, verify, time |
| [bench/](bench/) | 8 | CPU / Arm software baselines, OASIS accuracy (`bench.oasis_baseline`) and throughput (`bench.oasis_throughput`), benchmark logs |
| [paper/](paper/) | 10 | Bibliography and notes for the Overleaf paper |
| [tests/](tests/) | — | `python -m pytest`: cells, NumPy references vs. PyTorch, cost model, CLI wiring |
| [submissions/](submissions/) | — | Links to submitted assignments |

## Native-rate CNN-GRU

The [native-rate benchmark](bench/native_cnn_gru.md) compares an H32 GRU with a causal CNN-GRU on five source-neuron folds. It covers standard and normalized MSE training and software replay at fixed reporting delays. See the [recorded benchmark results](bench/results/native_cnn_gru.csv). Run the quick start below for the 30 Hz FPGA workflow.

The [CNN-GRU KV260 hardware handoff](hw/scripts/kv260_cnn_gru/README.md) includes the routed bitstream, HLS fixtures, and Vivado rebuild instructions.

## Quick start

All Python commands run from the repository root.

```bash
pip install -r requirements.txt
```

1. Get the data (see [data/README.md](data/README.md)), then build the 30 Hz dataset (the `gcamp-cortex` preset, DS10 and DS32 held out as test):

```bash
python -m data.pipeline
```

2. Train a float model (one GRU layer, H = 32):

```bash
python -m train.train --hidden 32 --seed 0
```

   Step 2.5 candidates use the same command with `--cell {mgu,ligru,mingru,miru}` (or `--freeze-recurrent` for the RGRU ablation). Predicted HLS speed-up of every cell over the GRU, without training:

```bash
python -m screen.cost_model --gru-hidden 32
```

3. Export it for HLS. `--random-hidden 32` instead of `--weights` lets HLS work start before training finishes:

```bash
python -m quant.export_hls --weights runs/H32_all_s0/weights.npz --data data/processed/cascade_30hz.npz
```

4. C simulation, synthesis and co-simulation (see [hls/README.md](hls/README.md)):

```bash
vitis-run --mode hls --csim --config hls/hls_config.cfg --work_dir hls/build
```

## Status

| Piece | State |
|---|---|
| Data pipeline, training, sweep | Pipeline run on the `gcamp-cortex` preset (254 neurons: 159 / 34 / 61, test = DS10 + DS32); Step 2 plot made. Training smoke-tested (~28 s per epoch at H = 32 on CPU); sweep not yet run |
| Step 2.5 cells + cost model | All five cells train, export and match their NumPy references (`python -m pytest`); S1–S2 cost model written; S3 HLS micro-kernels not started |
| Export + HLS kernel + bit-exact reference | C-sim and C/RTL co-sim pass (0 mismatches) with random H = 32 weights; synthesizes for `xck26-sfvc784-2LV-c` |
| Vivado block design, PYNQ host | Host skeleton only; block design not started |
| Baselines | PyTorch frame-by-frame CPU benchmark written; OASIS accuracy run (test median 0.843 at D = 3); OASIS throughput ≈ 900k neurons per frame on one core (official package); PyTorch GRU at the chosen H = 16 (8 threads): 0.28 ms p50 / 0.49 ms p99 at 1,000 neurons, 100k neurons in 6.2 ms per frame |
