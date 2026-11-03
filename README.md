# EECS298-Project
Hardware Accelerator Project for UCI's EECS298 Class. 

**GRU-Based FPGA Acceleration for Calcium-Imaging Spike Inference**: Aidan Fernandez, Areeb Sheik, Ben Le, Yue Yu.

A compact causal GRU reads one ΔF/F sample per neuron per imaging frame and outputs that neuron's spike rate. A fixed-point HLS kernel on the AMD Kria KR260 interleaves many neurons, keeping every neuron's hidden state and all weights on chip. The research question: can it serve **[X] neurons in real time at 30 Hz** with a correlation of **[Y]** against ground truth, faster than the same model on a desktop CPU and on the board's Arm cores?

The step-by-step plan, exit checks and owners are in [ROADMAP.md](ROADMAP.md). Tool versions are pinned in [VERSIONS.md](VERSIONS.md).

## Layout

| Folder | Step | What it holds |
|---|---|---|
| [data/](data/) | 2 | CASCADE ground truth → 30 Hz (ΔF/F, spike rate) sequences, noise bins, split by neuron |
| [train/](train/) | 3 | `SpikeGRU` model, training with early stopping, H × noise-bin × seed sweep |
| [quant/](quant/) | 4 | Range profiling, `ap_fixed` emulation, export of weights, LUTs and test vectors for HLS |
| [hls/](hls/) | 5–6 | HLS kernel, bit-exact C++ reference, testbench, Vitis HLS config |
| [hw/](hw/) | 7 | Vivado block design for the KR260 (Zynq MPSoC + AXI DMA + kernel) |
| [host/](host/) | 7 | PYNQ host code on the Arm cores: load weights, stream frames, verify, time |
| [bench/](bench/) | 8 | CPU / Arm software baselines and benchmark logs |
| [paper/](paper/) | 10 | Bibliography for the Overleaf paper |
| [submissions/](submissions/) | — | Links to submitted assignments |

## Quick start

All Python commands run from the repository root.

```bash
pip install -r requirements.txt
```

1. Get the data (see [data/README.md](data/README.md)), then build the 30 Hz dataset:

```bash
python -m data.pipeline --raw data/raw/Ground_truth --out data/processed
```

2. Train a float model (one GRU layer, H = 32):

```bash
python -m train.train --hidden 32 --seed 0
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
| Data pipeline, training, sweep | Written and run end to end on synthetic CASCADE-format files; not yet run on the real data |
| Export + HLS kernel + bit-exact reference | C-sim and C/RTL co-sim pass (0 mismatches) with random H = 32 weights; synthesizes for `xck26-sfvc784-2LV-c` |
| Vivado block design, PYNQ host | Host skeleton only; block design not started |
| CPU baseline | PyTorch frame-by-frame benchmark written; C++ baseline not started |
