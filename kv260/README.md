# SA-GRU on the Kria KV260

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
| Neurons in real time at 30 Hz | **57,344.** A frame takes **0.61 ms** p99 end to end, under 2% of the 33.3 ms budget; the kernel alone takes 0.46 ms. Kernel v2 (C = 4, the first with burst memory access) took 2.32 ms. | [board], 250 MHz, kernel v3 with 8 columns per cycle |
| Accuracy | Median r **0.827** at native noise on the test split. Every board output is identical to the fixed-point model's (22.4 million outputs). | [board] |
| What limits N | Hidden-state memory: 42 of the 64 URAM blocks. | [post-impl] |
| Power | **3.29 W** for the whole SOM with the PL clock at 250 MHz only while a frame runs, at the same 0.62 ms latency. At a fixed 250 MHz it is 3.78 W. | [board] |
| Against the laptop GPU, streaming | With inputs arriving in chunks over the frame, the FPGA answers **12.1 µs** after the last chunk at 57,344 neurons; the tuned GPU needs 44.7 µs. | [board], [desktop] |
| Against the laptop GPU, whole frames | At full capacity the GPU wins: 72 µs back to back against 488 µs for the FPGA. | [board], [desktop] |
| Against the A53 | 54× faster than all four cores at N = 10,000, about 35× less energy per neuron-step. Measured on kernel v2 (C = 4). | [board] |
| Algorithm tests (physics run) | Parallel delays, physics-informed training and Bayesian inputs: none passed its pre-registered gate, so the deployed model is unchanged. | [float-sim] |
| Shorter output delay | At 167 ms (d = 5) no model of any size reaches 90% of the maximum at the highest noise; at 200 ms (d = 6) a 48-unit GRU reaches it in fixed point, at the line rather than clearly over it. | [float-sim], [fixed-sim] |

**To reproduce these numbers, start with [`REPRODUCE.md`](REPRODUCE.md).** It covers the data pipeline, the test split, scoring, the two measured bitstreams, board set-up and the timing runs.

## Reports

| File | What it covers |
|---|---|
| [`report/DESIGN_REPORT.md`](report/DESIGN_REPORT.md) | The full design report: model, quantization, kernel, reconfiguration, board results and every later round (sections 1 to 17) |
| [`report/OVERNIGHT_REPORT.md`](report/OVERNIGHT_REPORT.md) | Host data path, kernel v3 (8 columns per cycle), run-time clock scaling and power (design report section 13) |
| [`report/GPU_REPORT.md`](report/GPU_REPORT.md) | FPGA against a tuned laptop GPU: batch, streaming, energy, jitter, frame-to-decision |
| [`report/PHYSICS_REPORT.md`](report/PHYSICS_REPORT.md) | Parallel delays, physics-informed training and a Bayesian smoother baseline, with per-seed numbers and intervals (design report section 14) |
| [`report/D5_REPORT.md`](report/D5_REPORT.md) | Can a 167 ms or 200 ms output delay reach 90% of the maximum at the highest noise (design report, end of section 14) |
| [`report/figures/`](report/figures/) | Figures (SVG and PNG), including the kernel and fabric architecture; `visuals.html` shows them all on one page |
| [`REPRODUCE.md`](REPRODUCE.md) | Step by step: from the CASCADE ground truth to the headline numbers |
| [`hw/builds/README.md`](hw/builds/README.md) | The two measured bitstreams: md5, exact sources, build commands, overlays |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | The lab notebook: every command, result file and decision, with the pre-registrations, in order |
| [`env/BOARD_SETUP.md`](env/BOARD_SETUP.md), [`env/TOOLCHAIN_REPORT.md`](env/TOOLCHAIN_REPORT.md) | Board image, kernel and u-dma-buf; AMD tools and licence |

The reports mention `PLAN.md` and the run briefs (`PROMPT_*.md`). Those are not in this folder (see "Not included").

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
| `hw/builds/` | The two measured bitstreams (`sagru.bit.bin`), their overlays (`sagru.dtbo`) and `shell.json`, with the exact kernel sources, scripts and golden vectors each was built from |
| `ml/` | Training, evaluation and analysis code of every round: data loading and noise (`datasets.py`), metrics (`metrics.py`), evaluation (`eval.py`), Phase 2 search (`sweep.py`), Phase 3 banks (`spec_run.py`, `switch.py`, `policy.py`), and the later rounds (`n*`, `c*`, `e*`, `o*`, `r*`, `q*`) |
| `data/` | Preprocessing from the CASCADE ground truth (`preprocess.py`; later rounds: `preprocess_rates.py`, `preprocess_extras.py`, `audit_fields.py`), the dataset table (`DATASETS.md`), the split (`splits.json`) and the 28 test cell groups (`test_cell_groups.txt`) |
| `ckpt/` | Float checkpoints: every Phase 2 and Phase 3 model, the N1 banks and the N2 single-delay models; the deployed weights come from `phase3/S0_s0.pt` and the files named in `REPRODUCE.md` |
| `env/` | Python requirements, toolchain report, board settings and set-up |
| `results/` | Every result file of every round: board benchmarks, power, reconfiguration timings, C-sim and mutant results, HLS sweep, post-implementation reports, evaluation tables and summaries, logs; `overnight/` and `gpu/` for those runs |

## Built but never run on the board

The GPU run built three designs that met timing at 250 MHz [post-impl] but have never run on the board:

- **The two-lane kernel**, one neuron per cycle (`sagru_lanes.cpp`, `SG_LANES=2`).
- **The configuration accelerator**, with doorbell, clock gate and fused readout (`SG_V4_*` flags).
- **A DDR state cache without the clock gate.**

All three pass C-sim [fixed-sim]. The first build of the configuration accelerator froze the board because one reset input was left unconnected. The block-design script now connects every reset and stops on any open clock or reset input, but read the critical warnings in a build log before loading any bitstream built from these flags. Details are in `report/GPU_REPORT.md`, section 12.

## Verifying the kernel

```
python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_v3 --defines SG_C=8 SG_NMAX=64 SG_V3_OFFSET SG_V3_WIDEMAP   # the configuration on the board
python hls/scripts/board_csim.py --local --kernel top --defines SG_C=4 SG_NMAX=64                                                    # kernel v2 (C = 4), deployed bank set
python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_n1 --defines SG_C=4 SG_NMAX=64                          # 4 indicator and cell-type banks
python hls/scripts/board_mutants.py --local --config a                                                                              # planted bugs, kernel v3
python ref/test_fixed_gru.py; python ref/test_fxp.py                                                                                # integer reference
```

C-sim uses the open-source `ap_int` headers (`HLS_arbitrary_Precision_Types`) and, for the stream interfaces, AMD's `hls_stream.h` from a local Vitis install, copied into a temporary build folder; neither is in this repository. The two measured bitstreams were built with the commands in `hw/builds/README.md`; the design report's section 17 lists every build. Board scripts read the board password from the `KRIA_PW` environment variable; it is not stored anywhere.

## Not included

- **The datasets.** The CASCADE ground truth (Rupprecht et al., GPL-3.0) is not redistributed; `REPRODUCE.md` names the repository commit used (`5c5ccef3`) and the preprocessing command. Processed data and the noisy test batches are derived from it and are not included either.
- **`PLAN.md` and the run briefs (`PROMPT_*.md`).** They are the working plan and the instructions for each run, including board-access arrangements; every command, decision and pre-registration they led to is in `EXPERIMENTS.md`.
- **Bitstreams that never ran on the board** (two-lane kernel, configuration accelerator, DDR state cache, and the first configuration-accelerator build that froze the board). Their timing and resource reports are in `results/`.
- **Checkpoints of the later algorithm rounds** (third, fourth, overnight, physics and d = 5 runs). Their result files are here; the models can be retrained with the scripts in `ml/`.
- **AMD headers and the AMD tools.**
- **Absolute paths.** Some scripts point to a local work folder (`C:/Users/areeb/sagru-work/...`) for data, checkpoints and build output; `REPRODUCE.md`, step 0, lists what to set. Kernel C-sim (`hls/scripts/board_csim.py`, also used by `board_mutants.py`) reads the ap_int header folder from `SAGRU_AP_INC`, and `ref/board_test.py` its working folder from `SAGRU_BOARD_TEST_WORK`; both fall back to the original paths.

## Naming

The project was developed under an earlier internal name. For publication every file name, identifier, path and log line was changed to SA-GRU (`sagru` in code) by plain text substitution. Logs and Vivado reports were produced under the earlier name; nothing else in them was changed, except that the host name in Vivado reports, the board's network address and host key, and the licence account details are redacted. The renamed sources were checked again with C-sim and the reference tests, and both build snapshots pass C-sim against their golden vectors. They were not rebuilt in Vivado. Binary files are unchanged: the bitstreams and checkpoints hold no name, so their md5 are the measured ones. The overlays in `hw/builds/` were compiled from the renamed sources; `hw/builds/README.md` gives the md5 of the overlay that was on the board.

## Data and licence notes

- **Golden-vector inputs** are short ΔF/F snippets derived from the CASCADE ground-truth database (Rupprecht et al., GPL-3.0). The datasets themselves are not redistributed here.
- **Models** were trained on the same ground truth (see the design report, section 2).
