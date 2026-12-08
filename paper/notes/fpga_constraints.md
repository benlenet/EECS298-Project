# FPGA inference constraints vs. CPU / GPU

Feeds the paper's motivation and design sections. Device numbers are for the K26 SOM (`xck26-sfvc784-2LV-c`) on the KV260 and match the utilization percentages in [hls/README.md](../../hls/README.md).

| Constraint | K26 FPGA | CPU / GPU | Consequence for the model | Cite |
|---|---|---|---|---|
| On-chip memory | 144 BRAM36 (≈ 5.2 Mb) + 64 URAM (≈ 18.4 Mb) ≈ 23.6 Mb | MB of cache, GB of DRAM | Hidden state (N × H × W bits) caps N. Weights are shared by all neurons and barely matter. | nurvitadhi2016rnn |
| Arithmetic | 1,248 DSP48E2; floating point is costly | Floating point is free | Fixed-point quantization; float → fixed accuracy check per model | jacob2018quant |
| Nonlinearities | σ, tanh, exp, division need LUTs or piecewise-linear approximations | Library calls | Prefer ReLU / clipped ReLU; fold BatchNorm; avoid softplus, LayerNorm, division. 3-segment PWL σ/tanh costs < 2% MSE in RGRU | hameed2026rgru |
| Recurrence | One neuron's step t+1 waits for step t; throughput comes from interleaving neurons | GPU needs large batches; CPU handles one stream | With many interleaved neurons, total MACs per step set the cost, not the recurrent critical path | khoda2022hls4ml |
| Static shapes | H, N_MAX, formats fixed at synthesis; each change is a long rebuild | Shapes change at run time | Choose H early; switching models means a weight reload or reconfiguration | zhang2025pdswap |
| Memory ports | 2 ports per BRAM; arrays must be partitioned for parallel access | Caches hide this | Wide H needs partitioning (BRAM, LUT cost); state ports can cap speed-up | — |
| Clock | ≈ 250 MHz target | GHz cores | FPGA wins by parallelism and fixed latency, not per-op speed | — |
| Host I/O | AXI DMA every frame; Arm Cortex-A53 host is slow | Data already in memory | Per-frame overhead can exceed kernel time; time kernel and end-to-end separately | wasef2023socrnn |
| Toolchain | HLS C++ subset; C-sim + co-sim verification | Any code | Each new cell needs its own bit-exact reference: a real per-model cost | li2019nmtgru |
| Power, determinism | A few W; cycle-exact latency | GPU 100+ W; variable latency | FPGA strengths: claim them with board measurements | gao2020edgedrnn |

Prior FPGA RNN accelerators (hameed2026rgru Table 1: K-LSTM, L-GRU, Z-GRU, EdgeDRNN, M-GRU, RGRU) each serve **one stream**; most report synthesis-only numbers (RGRU explicitly has no board validation). This design serves **N streams** and reports board measurements. The paper's comparison table should copy that table's rows and add a "streams served" row.
