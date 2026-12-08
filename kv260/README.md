# Systolic Array GRU (SA-GRU) on the Kria KV260

An HLS kernel that runs a small GRU spike-inference model for every imaged neuron, every frame, on the AMD Kria KV260. The model has 16 hidden units, a ReLU readout and a 267 ms output delay. The neurons stream through a pipeline that accepts a new neuron every 2 cycles. The kernel on the board computes 8 columns of the recurrent product per cycle and sums them with an adder tree. The two-lane variant (`sagru_lanes.cpp`) instead arranges the multiplies as systolic chains of DSP multiply-add blocks and takes one neuron per cycle; it met timing but has not run on the board yet (see below). This folder holds the hardware side of the work: kernel, block design, board software, the bit-exact fixed-point reference with its golden vectors, the reports and the measurements. It is separate from the kernel in the repository's top-level `hls/`.

Every number in the reports carries an evidence label:

| Label | Meaning |
|---|---|
| [board] | measured on the KV260 |
| [post-impl] | Vivado report |
| [HLS-est] | C-synthesis estimate |
| [fixed-sim] | bit-exact fixed-point reference or C-simulation |
| [float-sim] | floating-point model |
| [desktop] | measured on the development laptop |
| [analytic] | from a formula or model |

## Headline results

| | Value | Evidence |
|---|---|---|
| Neurons in real time at 30 Hz | **57,344.** A frame takes **0.61 ms** p99 end to end, under 2% of the 33.3 ms budget; the kernel alone takes 0.46 ms. The first board version took 2.32 ms. | [board], 250 MHz, kernel v3 with 8 columns per cycle |
| Accuracy | Median r **0.827** at native noise on the test split. Every board output is identical to the fixed-point model's (22.4 million outputs). | [board] |
| What limits N | Hidden-state memory: 42 of the 64 URAM blocks. | [post-impl] |
| Power | **3.29 W** for the whole SOM with the PL clock at 250 MHz only while a frame runs, at the same 0.62 ms latency. At a fixed 250 MHz it is 3.78 W. | [board] |
| Against the laptop GPU, streaming | With inputs arriving in chunks over the frame, the FPGA answers **12.1 µs** after the last chunk at 57,344 neurons; the tuned GPU needs 44.7 µs. | [board], [desktop] |
| Against the laptop GPU, whole frames | At full capacity the GPU wins: 72 µs back to back against 488 µs for the FPGA. | [board], [desktop] |
| Against the A53 | 54× faster than all four cores at N = 10,000, about 35× less energy per neuron-step. Measured on the first board version. | [board] |
| Algorithm tests (physics run) | Parallel delays, physics-informed training and Bayesian inputs: none passed its pre-registered gate, so the deployed model is unchanged. | [float-sim] |

## Reports

| File | What it covers |
|---|---|
| [`report/DESIGN_REPORT.md`](report/DESIGN_REPORT.md) | The full design report: model, quantization, kernel, reconfiguration, board results and every later round (sections 1 to 17) |
| [`report/OVERNIGHT_REPORT.md`](report/OVERNIGHT_REPORT.md) | Host data path, kernel v3 (8 columns per cycle), run-time clock scaling and power (design report section 13) |
| [`report/GPU_REPORT.md`](report/GPU_REPORT.md) | FPGA against a tuned laptop GPU: batch, streaming, energy, jitter, frame-to-decision |
| [`report/PHYSICS_REPORT.md`](report/PHYSICS_REPORT.md) | Parallel delays, physics-informed training and a Bayesian smoother baseline, with per-seed numbers and intervals (design report section 14) |
| [`report/figures/`](report/figures/) | Figures (SVG and PNG), including the kernel and fabric architecture; `visuals.html` shows them all on one page |

The reports mention `EXPERIMENTS.md`, `PLAN.md`, the run briefs (`PROMPT_*.md`) and `ml/` scripts. Those belong to the author's full project and are not in this folder.

## Layout

| Folder | Contents |
|---|---|
| `hls/src/` | Kernel core (`sagru_kernel.h`, `sagru_core.h`); memory-mapped top with burst interface (`sagru_top.cpp`, the one on the board); AXI4-Stream variant (`sagru_axis.cpp`); two-lane variant (`sagru_lanes.cpp`); generated bank headers |
| `hls/tb/` | Testbenches: golden-vector C-sim, bank switching, shadow-bank prefetch, per-neuron reset, the v3 checks |
| `hls/scripts/` | Synthesis (`synth_kernel.py`), local C-sim (`board_csim.py`), planted-bug tests (`board_mutants.py`), design-space and reconfiguration models, plots |
| `hw/` | Vivado block design (`vivado/create_bd.tcl`, 250 MHz, KV260 preset) and the device-tree overlays |
| `sw/board/` | Host programs (`sagru_host.cpp`; `sagru_host2.cpp` is the current one), deployment, benchmarks, power, reconfiguration measurements |
| `sw/baselines/` | CPU baselines (A53 C++ and numpy, desktop PyTorch) and the tuned GPU benchmark (`gpu_bench.py`, `gpu_tables.py`) |
| `ref/` | Bit-exact integer reference (`fixed_gru.py`, `fxp.py`) with tests; golden vectors and bank payloads (`golden/`); bank library with per-bank output delays |
| `docs/` | Weight-bank assignment guide, the delay-ensemble hardware design, microscope requirements, a precompute analysis and the physics-run data audit |
| `results/` | Board benchmarks, power, reconfiguration timings, C-sim and mutant results, HLS sweep, post-implementation reports, CPU baselines, logs; `overnight/` and `gpu/` for those runs; `r_summary_*.txt` and related tables for the physics run |

## Built but never run on the board

The GPU run built three designs that met timing at 250 MHz [post-impl] but have never run on the board:

- **The two-lane kernel**, one neuron per cycle (`sagru_lanes.cpp`, `SG_LANES=2`).
- **The configuration accelerator**, with doorbell, clock gate and fused readout (`SG_V4_*` flags).
- **A DDR state cache without the clock gate.**

All three pass C-sim [fixed-sim]. The first build of the configuration accelerator froze the board because one reset input was left unconnected. The block-design script now connects every reset and stops on any open clock or reset input, but read the critical warnings in a build log before loading any bitstream built from these flags. Details are in `report/GPU_REPORT.md`, section 12.

## Verifying the kernel

```
python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_v3 --defines SG_C=8 SG_NMAX=64 SG_V3_OFFSET SG_V3_WIDEMAP   # the configuration on the board
python hls/scripts/board_csim.py --local --kernel top --defines SG_C=4 SG_NMAX=64                                                    # first board version, deployed bank set
python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_n1 --defines SG_C=4 SG_NMAX=64                          # 4 indicator and cell-type banks
python hls/scripts/board_mutants.py --local --config a                                                                              # planted bugs, kernel v3
python ref/test_fixed_gru.py; python ref/test_fxp.py                                                                                # integer reference
```

C-sim needs a local Vitis install: the script copies AMD's `ap_int` headers into a temporary build folder. They are not in this repository. Building the bitstream uses `hls/scripts/synth_kernel.py` and then `hw/vivado/create_bd.tcl`; the design report's section 17 has the exact commands. Board scripts read the board password from the `KRIA_PW` environment variable; it is not stored anywhere.

## Not included

- **The training and evaluation code (`ml/`), the datasets and the lab notebook.** They live in the author's full project. Scripts in `ref/` that export banks or run the test split import that code and will not run on their own. The integer reference, its tests, the golden vectors and the kernel do run on their own.
- **Bitstreams and AMD headers.**
- **Per-cell-group evaluation tables.** Only their summaries are here.
- **Absolute paths.** Some scripts point to local working folders (`C:/Users/areeb/sagru-work/...`) for checkpoints, data and build output; adjust them before running. Kernel C-sim (`hls/scripts/board_csim.py`, also used by `board_mutants.py`) reads the ap_int header folder from `SAGRU_AP_INC`, and `ref/board_test.py` its working folder from `SAGRU_BOARD_TEST_WORK`; both fall back to the original paths.

## Naming

The project was developed under an earlier internal name. For publication every file name, identifier, path and log line was changed to SA-GRU (`sagru` in code) by plain text substitution. Logs and Vivado reports were produced under the earlier name; nothing else in them was changed, except that the host name in Vivado reports is redacted. The renamed sources were checked again with C-sim and the reference tests. They were not rebuilt in Vivado.

## Data and licence notes

- **Golden-vector inputs** are short ΔF/F snippets derived from the CASCADE ground-truth database (Rupprecht et al., GPL-3.0). The datasets themselves are not redistributed here.
- **Models** were trained on the same ground truth (see the design report, section 2).
