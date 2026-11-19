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

## Baseline synthesis (H = 32, random weights, HLS estimates)

These numbers are from Vitis 2025.1. Rerun synthesis on 2026.2 (see [VERSIONS.md](../VERSIONS.md)) before comparing new results against them.

| Metric | Value |
|---|---|
| ROW loop | II = 1, depth 15 |
| Cycles per neuron-step | 57 |
| Estimated Fmax | 342 MHz (target 250 MHz) |
| DSP / BRAM / LUT / FF | 135 (10%) / 36 (12%) / 15.4k (13%) / 14.0k (5%) |

At 250 MHz that is 250e6 × 0.0333 / 57 ≈ 146k neurons per frame in compute, so the 1,024-neuron state memory (`--n-max`), not compute, is the current limit. Use post-implementation numbers from Vivado for the paper.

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
