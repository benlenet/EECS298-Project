# HLS kernel (Steps 4–6)

One call processes one frame: the kernel reads one ΔF/F sample per neuron from an AXI-Stream, updates that neuron's hidden state in on-chip memory, and writes one spike rate per neuron (TLAST on the last). Neurons are interleaved: a single II = 1 pipeline walks every (neuron, gate row) pair, so a frame costs about N × H cycles plus one pipeline fill. Weights are copied once from DDR over `m_axi`; `n_neurons` and `ctrl` are AXI-Lite registers.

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

Without Vitis on the path, C-sim also builds with plain g++ against the Vitis headers. Vitis ships one: `<install>/2026.2/tps/mingw/10.0.0/win64.o/nt/bin/g++.exe` on Windows (put it on `PATH` and `tests/test_kernel_csim.py` and `tests/test_quant_accuracy.py` run too). Use C++17; the 2026.2 `ap_axi_sdata.h` uses `if constexpr`.

```bash
g++ -std=c++17 -O2 -Wno-unknown-pragmas -I<Vitis>/include -Ihls/include -Ihls/generated hls/tb/gru_tb.cpp hls/src/gru_kernel.cpp -o gru_csim && ./gru_csim hls/generated
```

## Synthesis (HLS estimates)

Deployed model `runs/H16_all_s1`, `--n-max 1024`, 4 ns target clock, Vitis 2026.2 (Nov 24):

| Metric | Sequential neurons (before) | **Interleaved neurons (current)** |
|---|---|---|
| Pipelined loop | ROW: II = 1, 16 trips, run once per neuron | STEP: II = 1, N × H trips, depth 19 |
| Cycles per neuron | 42 | **16** (16,401 cycles for 1,024 neurons) |
| Kernel time per frame, 1,000 neurons at 250 MHz | 168 µs | **64 µs** |
| Estimated clock | 3.39 ns (295 MHz) | 3.39 ns (295 MHz) |
| DSP / BRAM / LUT / FF | 71 (5%) / 20 (6%) / 9.3k (7%) / 8.5k (3%) | 56 (4%) / 20 (6%) / 9.8k (8%) / 9.3k (3%) |

Both versions are flagged for timing: 3.39 ns plus HLS's 1.08 ns clock uncertainty exceeds the 4 ns target by 0.47 ns. The critical path is the `(1 - z) * n` term in `gru_row` ([include/gru_math.h](include/gru_math.h)), where HLS puts the subtraction in the DSP pre-adder in the same cycle as the multiply. Post-implementation timing (below) meets 250 MHz. The interleaved kernel uses fewer DSPs because the output layer now takes one product per row instead of H at once.

At 64 µs per frame for 1,000 neurons, the kernel leaves ≈ 215 µs of the desktop PyTorch GRU's 0.28 ms p50 for DMA and the host. Compute alone allows 250e6 × 0.0333 / 16 ≈ 520k neurons per frame, so the 1,024-neuron state memory (`--n-max`) is the limit. The next lever is processing several gate rows of a neuron per cycle: H / U cycles per neuron for about U times the DSPs. Use post-implementation numbers from Vivado for the paper.

Post-implementation (Vivado 2026.2 out-of-context place and route of the interleaved kernel alone, `vitis-run --mode hls --impl`, Nov 24):

| Metric | Value |
|---|---|
| Timing at 4 ns (250 MHz) | **met**: WNS +0.147 ns, hold WHS +0.053 ns; post-route period 3.853 ns (≈ 260 MHz), post-synthesis 3.105 ns |
| Worst path | a single-cycle 16 × 16 multiply in the `STEP` pipeline into an 11-level carry chain (2.1 ns logic, 1.7 ns route) |
| LUT / FF / DSP / BRAM / URAM | 3,601 / 4,051 / 55 / 19 / 0 |

So the HLS timing flag was pessimistic, but the margin is thin (0.15 ns). Out of context means without the DMA, interconnect and PS of the block design; recheck timing in the full Vivado build ([hw/](../hw/)).

Earlier estimates on Vitis 2025.1 (not comparable across releases): sequential H = 32 with random weights, 57 cycles per neuron and 135 DSPs; sequential H = 16, 40 cycles per neuron and 71 DSPs; both at 2.92 ns estimated.

## Design-space knobs (Step 6)

| Knob | Where |
|---|---|
| Hidden size H | train a model with `--hidden`, re-export |
| Word widths W, I | `--data-fmt`, `--weight-fmt`, `--state-fmt`, `--act-fmt`, `--out-fmt`, `--acc-fmt` on export |
| Activation LUT size / range | `--lut-size`, `--lut-range` on export |
| Neurons stored | `--n-max` on export |
| `w_hh` storage | `BIND_STORAGE` on `w_hh` in `gru_kernel.cpp`: LUTRAM (from `aidan/resource-fit`; keeps H = 64 from spending ~190 BRAMs on weights, see [paper/notes/resource_fit.md](../paper/notes/resource_fit.md)) |
| Unroll of the H × H product | `COL` loop in the `STEP` pipeline (fully unrolled today: one gate row per cycle) |
| Clock | `clock=` in `hls_config.cfg` |
| Rows per cycle | process U gate rows of a neuron per `STEP` iteration (not yet a knob): H / U cycles per neuron, about U times the DSPs |
