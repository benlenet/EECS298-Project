# SpikGRU on the Kria KV260: hardware

An HLS kernel that runs a small GRU spike-inference model (H = 16, ReLU readout, 267 ms output delay) for every imaged neuron, every frame. It is built and measured on the AMD Kria KV260. This folder holds the hardware side of that work: kernel, block design, board software, the bit-exact fixed-point reference with its golden vectors, and the measurements. It is separate from the kernel in the repository's top-level `hls/`.

Full write-up: [`report/DESIGN_REPORT.md`](report/DESIGN_REPORT.md). Every number there carries an evidence label: [board], [post-impl], [HLS-est], [fixed-sim], [float-sim], [desktop] or [analytic].

## Headline results

| | Value | Evidence |
|---|---|---|
| Neurons in real time at 30 Hz | **57,344**. A frame takes 2.32 ms p99 end to end, 7% of the 33.3 ms budget. The kernel alone takes 0.919 ms. | [board], 250 MHz |
| Accuracy | median r **0.827** at native noise (test split); every board output identical to the fixed-point model (22.4 M outputs) | [board] |
| What limits N | hidden-state memory: 42 of 64 URAM; logic is 22% of LUTs and 23% of DSPs | [post-impl] |
| Power at the deployment point | 3.88 W for the whole SOM, 0.135 W above idle | [board] |
| Against the A53 | 54× faster than all four cores at N = 10,000; about 35× less energy per neuron-step | [board] |

## Layout

| Folder | Contents |
|---|---|
| `hls/src/` | Kernel (`spikgru_kernel.h`, `spikgru_core.h`); memory-mapped top with burst interface (`spikgru_top.cpp`, the one on the board); AXI4-Stream variant (`spikgru_axis.cpp`); generated bank headers |
| `hls/tb/` | Testbenches: golden-vector C-sim, bank switching, shadow-bank prefetch, per-neuron reset |
| `hls/scripts/` | Synthesis (`synth_kernel.py`), local C-sim (`board_csim.py`), planted-bug tests (`board_mutants.py`), design-space and reconfiguration models, plots |
| `hw/` | Vivado block design (`vivado/create_bd.tcl`, 250 MHz, KV260 preset) and the device-tree overlay |
| `sw/board/` | Host program (`spikgru_host.cpp`: verify / bench / stream modes), deployment, benchmarks, power, L3/DFX measurements |
| `sw/baselines/` | CPU baselines (A53 C++ / numpy, desktop PyTorch) |
| `ref/` | Bit-exact integer reference (`fixed_gru.py`, `fxp.py`) with tests; golden vectors and bank payloads (`golden/`); bank library with per-bank output delays (`golden/bank_library.json`) |
| `docs/` | Weight-bank assignment guide, the fourth-round hardware design (delay ensemble, 3 slots per ROI), and microscope requirements for active sensing |
| `results/` | Board benchmarks, power, reconfiguration timings, C-sim and mutant results, HLS sweep, post-implementation reports (host name redacted), CPU baselines, logs |

## Verifying the kernel

```
python hls/scripts/board_csim.py --local --kernel top --defines SG_C=4 SG_NMAX=64                          # deployed bank set
python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_n1 --defines SG_C=4 SG_NMAX=64  # 4 indicator / cell-type banks
python hls/scripts/board_mutants.py --local                                                                 # planted bugs: 24 of 26 caught, 2 equivalent
python ref/test_fixed_gru.py; python ref/test_fxp.py                                                        # integer reference
```

C-sim needs a local Vitis install: the script copies AMD's `ap_int` headers into a temporary build folder. They are not in this repository. Building the bitstream uses `hls/scripts/synth_kernel.py` and then `hw/vivado/create_bd.tcl`; the report (section 15) has the exact commands. Board scripts read the board password from the `KRIA_PW` environment variable; it is not stored anywhere.

## Not included

- **The training and evaluation code (`ml/`), the datasets and the lab notebook.** They live in the author's full project. Scripts in `ref/` that export banks or run the test split import that code and will not run on their own. The integer reference, its tests, the golden vectors and the kernel do run on their own.
- **Bitstreams and AMD headers.**
- **Absolute paths.** Some scripts point to local working folders (`C:/Users/areeb/spikgru-work/...`) for checkpoints, data and build output; adjust them before running.

## Data and licence notes

- **Golden-vector inputs** are short ΔF/F snippets derived from the CASCADE ground-truth database (Rupprecht et al., GPL-3.0). The datasets themselves are not redistributed here.
- **Models** were trained on the same ground truth (see the report, section 2).
