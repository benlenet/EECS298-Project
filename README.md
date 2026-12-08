# EECS298-Project
Hardware Accelerator Project for UCI's EECS298 Class. 

**GRU-Based FPGA Acceleration for Calcium-Imaging Spike Inference**: Aidan Fernandez, Areeb Sheik, Ben Le, Yue Yu.

A compact causal GRU reads one ΔF/F sample per neuron per imaging frame and outputs that neuron's spike rate. A fixed-point HLS kernel on the AMD Kria KV260 interleaves many neurons, keeping every neuron's hidden state and all weights on chip. The research question: can it return every neuron's spike rate within **[L] µs of each frame** (p99, end to end, at 1,000 neurons), with a correlation of **[Y]** against ground truth: lower latency than the same model on a desktop CPU and on the board's Arm cores, and more accurate than OASIS at the same output delay?

The step-by-step plan, exit checks and owners are in [ROADMAP.md](ROADMAP.md). Tool versions are pinned in [VERSIONS.md](VERSIONS.md).

## Layout

| Folder | Step | What it holds |
|---|---|---|
| [data/](data/) | 2 | CASCADE ground truth → 30 Hz (ΔF/F, spike rate) sequences, noise bins, split by neuron |
| [train/](train/) | 2.5, 3 | `SpikeRNN` with every candidate cell (`--cell`), training with early stopping and a 3-frame target delay, cell × H × seed sweep scored per noise bin, knee rule for H (`train.knee`) |
| [screen/](screen/) | 2.5 | Cost model: op counts (S1) and cycle bounds (S2) → predicted HLS speed-up of each cell over the GRU |
| [quant/](quant/) | 4 | Float NumPy reference per cell, range profiling, `ap_fixed` emulation, export of weights, LUTs and test vectors for HLS, float → fixed accuracy on the bit-exact reference (`quant.accuracy`) |
| [hls/](hls/) | 5–6 | HLS kernel, bit-exact C++ reference, testbench, Vitis HLS config |
| [hls/cnn_gru/](hls/cnn_gru/) | 5 | Native-rate CNN-GRU H = 32 kernel, quantized weights and replay vectors ([handoff](hw/scripts/kv260_cnn_gru/README.md)) |
| [hw/](hw/) | 7 | Vivado block design for the KV260 (Zynq MPSoC + AXI DMA + kernel); CNN-GRU block design in `hw/scripts/kv260_cnn_gru/` |
| [kv260/](kv260/) | 5–8 | SA-GRU: a separate H = 16 kernel, block design, board host and measurements on the KV260, with its own model and protocol ([kv260/README.md](kv260/README.md)) |
| [host/](host/) | 7 | PYNQ host code on the Arm cores: load weights, stream frames, verify, time |
| [bench/](bench/) | 8 | CPU / Arm software baselines, OASIS accuracy (`bench.oasis_baseline`) and throughput (`bench.oasis_throughput`), benchmark logs |
| [paper/](paper/) | 10 | Bibliography and notes for the Overleaf paper |
| [tests/](tests/) | — | `python -m pytest`: cells, NumPy references vs. PyTorch, cost model, CLI wiring |
| [submissions/](submissions/) | — | Links to submitted assignments |

## Native-rate CNN-GRU

The [native-rate benchmark](bench/native_cnn_gru.md) compares an H32 GRU with a causal CNN-GRU on five source-neuron folds. It covers standard and normalized MSE training and software replay at fixed reporting delays. See the [recorded benchmark results](bench/results/native_cnn_gru.csv). Run the quick start below for the 30 Hz FPGA workflow.

Model selection on this protocol chose a plain **GRU, H = 64**. Its test fold scores 0.708 at the 100 ms budget, against 0.552 for raw ΔF/F ([tables/native_test.md](tables/native_test.md), [ROADMAP.md](ROADMAP.md#fixed-choices-change-only-with-a-note-here)).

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
| Data pipeline, training, sweep | 30 Hz: `gcamp-cortex` preset (254 neurons: 159 / 34 / 61, test = DS10 + DS32), Step 3 sweep done, knee rule gives H = 16 (test 0.848). Native rate (current protocol): all 503 CASCADE neurons, 4-fold CV + test fold, GRU H = 64 chosen (test 0.708 at 100 ms) |
| Step 2.5 cells + cost model | Done: no candidate cell passes the accuracy guardrail at a speed-up above 1, so the GRU stays |
| Export + HLS kernel + bit-exact reference | 30 Hz GRU H = 16, neurons interleaved: bit-exact in C-sim, 16 cycles per neuron, out-of-context place and route meets 250 MHz. RTL co-sim of this build not run. 16-bit fixed point also passes for the native-rate H = 64 model (reference only, no kernel build) |
| Vivado block design, PYNQ host ([hw/](hw/), [host/](host/)) | Not built for the kernel in [hls/](hls/); host skeleton only |
| Board work from other branches | [kv260/](kv260/): SA-GRU (H = 16, 267 ms output delay, 12-bit weights, its own 30 Hz split) runs bit-exact on the KV260, 57,344 neurons at 0.61 ms p99 per frame. Its model, data and score are not this repository's, so its numbers are not comparable with the tables here. [hls/cnn_gru/](hls/cnn_gru/): native-rate CNN-GRU H = 32, bitstream built, never run on a board, ≈ 66 ms per frame estimated at 100 MHz |
| Baselines | PyTorch frame-by-frame CPU benchmark written; OASIS accuracy run (test median 0.843 at D = 3); OASIS throughput ≈ 900k neurons per frame on one core (official package); PyTorch GRU at the chosen H = 16 (8 threads): 0.28 ms p50 / 0.49 ms p99 at 1,000 neurons, 100k neurons in 6.2 ms per frame |
