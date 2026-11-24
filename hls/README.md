# HLS kernel (Steps 4–6)

One call processes one frame: the kernel reads one ΔF/F sample per neuron from an AXI-Stream, updates that neuron's hidden state in on-chip memory, and writes one spike rate per neuron (TLAST on the last). Weights are copied once from DDR over `m_axi`; `n_neurons` and `ctrl` are AXI-Lite registers.

```
in  (AXIS, 32-bit words: data_t raw bits)  ─┐
weights (m_axi, GRU_N_WEIGHTS × int32) ─────┼─► gru_kernel ─► out (AXIS: out_t raw bits)
n_neurons, ctrl (s_axilite) ────────────────┘    h_state[GRU_N_MAX][H] stays on chip
```

`ctrl` bit 0 loads weights, bit 1 zeroes every hidden state. Call with `n_neurons = 0` to do only that.

## Files

| File | Role |
|---|---|
| [include/gru_types.h](include/gru_types.h) | `ap_fixed` types (from the generated formats) and the flat weight layout |
| [include/gru_math.h](include/gru_math.h) | LUT sigmoid/tanh and the per-row GRU update, shared so kernel and reference round identically |
| [include/gru_ref.h](include/gru_ref.h) | Bit-exact reference: plain loops, the single source of truth for every hardware output |
| [src/gru_kernel.cpp](src/gru_kernel.cpp) | The kernel |
| [tb/gru_tb.cpp](tb/gru_tb.cpp) | Streams the test vectors frame by frame; fails on any kernel ≠ reference bit, or if Python's quantized weights differ from C++'s |
| [hls_config.cfg](hls_config.cfg) | Vitis 2026.2 unified-flow config, part `xck26-sfvc784-2LV-c`, 4 ns clock |
| `generated/` | Written by `quant/export_hls.py` (git-ignored): `gru_config.h`, `gru_tables.h`, weights and test vectors |

## Run

Export first; `--random-hidden 32` works before a trained model exists.

```bash
python -m quant.export_hls --random-hidden 32
```

```bash
vitis-run --mode hls --csim --config hls/hls_config.cfg --work_dir hls/build
```

```bash
v++ -c --mode hls --config hls/hls_config.cfg --work_dir hls/build
```

```bash
vitis-run --mode hls --cosim --config hls/hls_config.cfg --work_dir hls/build
```

Without Vitis on the path, C-sim also builds with plain g++ against the Vitis headers:

```bash
g++ -std=c++14 -O2 -Wno-unknown-pragmas -I<Vitis>/include -Ihls/include -Ihls/generated hls/tb/gru_tb.cpp hls/src/gru_kernel.cpp -o gru_csim && ./gru_csim hls/generated
```

## Baseline synthesis (HLS estimates, Vitis 2025.1)

Both runs are on Vitis 2025.1. 2026.2 refuses the K26 part on a machine without the free Basic license (see [VERSIONS.md](../VERSIONS.md)); rerun on 2026.2 once it is installed.

| Metric | H = 32, random weights (Nov 2) | H = 16, deployed model `runs/H16_all_s1` (Nov 24) |
|---|---|---|
| ROW loop | II = 1, depth 15 | II = 1, depth 14 |
| Cycles per neuron-step | 57 | 40 |
| Estimated Fmax | 342 MHz (target 250 MHz) | 342 MHz (2.92 ns at a 4 ns target) |
| DSP / BRAM / LUT / FF | 135 (10%) / 36 (12%) / 15.4k (13%) / 14.0k (5%) | 71 (5%) / 20 (6%) / 9.4k (8%) / 8.4k (3%) |

At H = 16 and 250 MHz the kernel alone takes 40 × 1,000 / 250 MHz = 160 µs per frame at the 1,000-neuron reference N, against 0.28 ms p50 for the desktop PyTorch GRU end to end; DMA and host time must fit in the difference. Of the 40 cycles, 16 are the ROW loop's iterations and the rest is pipeline fill and per-neuron overhead, which interleaving neurons (Step 6) would hide. Compute alone allows 250e6 × 0.0333 / 40 ≈ 208k neurons per frame, so the 1,024-neuron state memory (`--n-max`) is the current limit. Use post-implementation numbers from Vivado for the paper.

## Design-space knobs (Step 6)

| Knob | Where |
|---|---|
| Hidden size H | train a model with `--hidden`, re-export |
| Word widths W, I | `--data-fmt`, `--weight-fmt`, `--state-fmt`, `--act-fmt`, `--out-fmt`, `--acc-fmt` on export |
| Activation LUT size / range | `--lut-size`, `--lut-range` on export |
| Neurons stored | `--n-max` on export |
| Unroll of the H × H product | `COL` loop in `gru_step` (fully unrolled by the ROW pipeline today) |
| Clock | `clock=` in `hls_config.cfg` |
| Neuron interleaving | pipeline the `NEURON` loop so one neuron's ROW latency overlaps the next |
