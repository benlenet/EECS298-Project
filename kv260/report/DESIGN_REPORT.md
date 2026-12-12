# SA-GRU on the Kria KV260: design report

Status: **final, 2026-11-30, with the follow-up (N0 to N5), the third round (C0 to C4, C6), the fourth round (E0 to E7; section 12) and the overnight optimization run (O0 to O6; section 13).** A later run compared the FPGA with the laptop's GPU (section 7, "Against the laptop"; `GPU_REPORT.md`). An offline run on 2026-12-01 tested parallel delays, physics-informed training and Bayesian baselines (section 14; `PHYSICS_REPORT.md`): no idea passed its gate, and the deployed model is unchanged. A further offline run tested whether a 5-frame (167 ms) delay can reach 90% of the maximum at the highest noise (note at the end of section 14; `D5_REPORT.md`): it cannot, with models of any size. Every phase has run. The kernel runs bit-exact on the KV260 at 250 MHz, and both headline numbers are measured on the board. The follow-up added indicator and cell-type banks (kept, section 8) and tested multi-head look-ahead (not adopted, section 9). The third round (section 11) tested choosing banks and calibrating neurons automatically from the traces. No classifier, self-calibration or count-preserving fine-tune passed its gate, so banks stay metadata-driven, with a logged session-level indicator check as the recommended addition. The EXC test split has been used twice: once for the deployed model, once (labelled) for the follow-up's model families. The third round did not use it. The fourth round (section 12) found that the spike scale cannot be measured reliably from the traces, even at 120 Hz. Disagreement among diverse experts flags large-error frames slightly better than seed-only disagreement. Averaging the generalist at three output delays beats the single model at the same delay. It beats the deployed model on held-out datasets but not on EXC validation, and it costs two thirds of the ROI capacity. Every number carries its evidence label, and "not measured" means exactly that.

Evidence labels:

- **[float-sim]**: floating-point model.
- **[fixed-sim]**: the bit-exact fixed-point reference or C-simulation.
- **[HLS-est]**: C-synthesis estimate.
- **[post-impl]**: Vivado report.
- **[board]**: measured on the KV260.
- **[desktop]**: measured on the development laptop.
- **[analytic]**: from a formula or model.

Contributions map to sections as follows:

- (1) model search: section 2.
- (2) quantization and the HLS kernel: sections 4 and 5.
- (3) the on-board accelerator against CPU baselines: section 7.
- The extension (specialization and reconfiguration): sections 3 and 6, and the follow-up: sections 8 to 10; the third round (meta-predictor, self-calibration, session policies): section 11; the fourth round (timing, statistics, disagreement, active sensing): section 12.

## 1. Headline

> "The accelerator processes **57,344** neurons in real time at 30 Hz with a correlation of **0.827** against ground truth (native noise; 267 ms output delay; 0.569 at added noise nu = 8)."
>
> Follow-up: with the GCaMP8 weight bank selected for those cells, held-out GCaMP8 recordings reach **0.91** (native noise, 267 ms) [float-sim]. A GCaMP8 bank trained at a 133 ms delay matches the 267 ms bank at native noise (+0.004 [0.003, 0.005]) and loses 0.015 at ν = 8. At 67 ms it loses 0.014 at native noise [float-sim, held-out].

X and Y are measured on the KV260 [board]; the follow-up figure is a float simulation on held-out GCaMP8 datasets (leave-one-dataset-out, 117 cell groups, section 8).

| | Value | Evidence |
|---|---|---|
| X | **57,344 neurons.** Paced at 30 Hz, a frame takes 2.26 ms p50, **2.32 ms p99** and 2.36 ms max end to end (write inputs, run the kernel, read outputs). That is 7% of the 33.3 ms budget, so the p99 criterion holds with a 14x margin. Every output was checked against the golden outputs (0 mismatches). | **[board]**, second bitstream (burst interface), 250 MHz (`results/board_bench_250mhz_burst.csv`) |
| X, latency after section 13 | The same 57,344 neurons now take **0.61 ms p99** end to end (0.59 ms p50), paced at 30 Hz: 1.07 ms from the new host data path on the same bitstream, 0.61 ms with the C = 8 kernel (2 cycles per neuron) that is now on the board. 0 mismatches, including soak runs with every frame checked. | **[board]**, `results/overnight/o1_host.csv`, `o2_board_c8.csv` |
| Why not more | The hidden state of 57,344 neurons fills 42 of the device's 64 URAM blocks (65.6%; 70% is the resource budget). Logic is 22% of LUTs and 23% of DSPs, and the kernel computes for 0.92 ms of each 33.3 ms frame. N is set by on-chip state memory, not by compute (H5). | [post-impl], [board] |
| Y | **Median r 0.827 at native noise, 267 ms output delay** (IQR 0.799 to 0.869 over the 28 test cell groups); 0.769 / 0.682 / 0.631 / 0.569 at added noise nu = 2 / 4 / 6 / 8; mean over the five levels 0.695. | **[board]**, test split, deployed bank (`results/board_test.json`) |
| Y check | The whole test split was streamed through the FPGA (all five noise levels and five noise seeds: 22,384,652 outputs). Every board output is identical to the fixed-point model's, so Y [board] equals Y [fixed-sim] exactly (`results/final_test.json`). | [board], [fixed-sim] |

Y is the median over cell groups of the Pearson correlation between the predicted and the ground-truth rate (Gaussian sigma = 50 ms, output delay 8 frames = 267 ms), as defined in `ml/metrics.py`. The test split was used for these final numbers after every choice had been fixed on validation, and once more (labelled as the second use) for the follow-up's model families (sections 8 and 9).

## 2. Model search (contribution 1)

Data (`data/DATASETS.md`):

- CASCADE ground truth: the 18 excitatory datasets of the global EXC model (DS03 to DS20, 202 neurons, about 17 h), resampled to 30 Hz.
- Split 70/15/15 by cell group (`data/splits.json`).
- Inhibitory and GCaMP7/8 datasets are evaluation-only in this part; the follow-up (section 8) trains banks on them with leave-one-dataset-out.
- Native noise is low (median nu 0.35 to 1.64 per dataset), so the noise bands come from added noise.

The score is the mean, over native and nu 2, 4, 6 and 8, of the median r (validation, five noise seeds). Finalists ran with three seeds [float-sim]:

| Model | MACs/step | State (16 bit) | Score (val) | r native (val) |
|---|---|---|---|---|
| GRU H=8, d=8, softplus | 224 | 16 B | 0.665 | 0.762 |
| **GRU H=16, d=8, relu (chosen)** | 832 | 32 B | **0.690 +- 0.002** | **0.794** |
| GRU H=32, d=8, relu | 3,200 | 64 B | 0.693 | 0.808 |
| GRU H=16, d=4, relu | 832 | 32 B | 0.616 | 0.803 |
| CNN, non-causal reference (CASCADE-style, 1 seed) | | | 0.703 | 0.794 |

- **Test split, run once** (`results/final_test.json`):
  - Deployed model, fixed point: score 0.695, native 0.827.
  - Same model in float: 0.697 / 0.825.
  - Finalists (float, 3 seeds): 0.6955 +- 0.0038.
  - CNN reference: 0.712 / 0.818 on the same CPU-drawn noise as the deployed model (`results/final_test_rerun_cpu.json`; 0.714 on the CUDA-drawn noise in `results/final_test.json`, see `REPRODUCE.md` step 3).
- Figures: `results/plots/phase2_pareto_macs.png`, `phase2_pareto_state.png`, `phase2_delay.png`; table `results/phase2_final_summary.csv`.
- **H1 (a small causal GRU comes close to the non-causal CNN): supported** at native and low noise, and weakly at high noise.
  - On test, the GRU matches the CNN at native noise (0.827 vs 0.818, within the resolution of about 0.01) with a quarter of its look-ahead: 267 ms against 1.03 s (the CNN's 64-frame window reaches 31 frames ahead).
  - It trails by 0.017 in the noise-averaged score; the CNN keeps more at nu 4 to 8 (0.599 vs 0.569 at nu 8, same noise draws).
- **Delay is the dominant design axis.** Without delay (d = 0), causal models are far worse (pilot score 0.27). d = 8 frames (267 ms) is the chosen trade-off (`phase2_delay.png`).
- Light GRU (two matrix products) scored 0.671 against the GRU's 0.679 at equal budget. The GRU stays: state memory, not MACs, limits the neuron count (confirmed in section 5).
- ReLU output is better calibrated than softplus (native error 0.81 vs 1.00, bias -0.05 vs +0.20 at H=32) and needs no table. However, 4 of 15 from-scratch ReLU runs died (all-zero output) and were restarted with new seeds, so the ReLU rows are survivors.

## 3. Specialization and switching (extension)

Bands are low (native, nu 2), mid (nu 4) and high (nu 6, 8). Validation, three seeds [float-sim]:

| Variant | Payload per switch | Own-band gain over the generalist S0 |
|---|---|---|
| S1 independent specialists | 931 words | native +0.021; mid +0.004; high -0.001 to +0.006 |
| S2b shared core (biases, input affine, readout) | 115 words | native +0.010 to +0.012 |
| S2 readout only | 19 words | native +0.002 |
| S3 one model + oracle noise level | 0 | native +0.012; with the estimated level, worse than S0 in all drift scenarios |
| S4 larger H for the low band (bound) | topology | native +0.014 (H=32 vs H=16), nothing at high noise |

- **Payload words.** 931 words is every parameter of an independent model. The kernel's LOAD_BANK moves 897 words because the exporter folds the input gain and offset into the input weights and bias (−2), and merges the input and recurrent biases of the r and z gates (−32).
- **H2 (specialists justify switching): refuted** for mid and high noise, and only weakly supported at native/low noise (+0.01 to +0.02).
- **H3 (a shared core keeps most of the gain with a small payload): partly supported.** It keeps about half of the native gain with 12% of the payload, and hidden states stay compatible across switches.
- **Switch transients.** An independent specialist that keeps the old state is 0.009 to 0.022 below steady state 5 to 30 s after the switch. Resetting or warming up recovers to within 0.006, and shared-core switches stay within about 0.015.
- **Noise estimator.** A streaming estimator over 10 s windows reaches 0.88 to 0.93 accuracy on the mid band and settles in 4 to 8 s.
- **Policy.** Settings: hysteresis 0.3, dwell 5 s, prefetch margin 0.7. In four drift scenarios:
  - The shared-core policy minus S0 is between -0.005 and +0.008 (per seed, within +-0.023).
  - Prefetch hit rates are 0.76 to 0.94.
  - A perfect per-neuron oracle adds at most about +0.008, which also bounds how much per-neuron versus population-wide selection can matter.
  - Oscillating at a band edge costs 5.4 switches per minute. Shared cores lose no accuracy from it; independent specialists lose up to 0.13.
- **Recommendation: one generalist (S0); no switching on noise level is needed for accuracy.** (Banks for indicator and cell type do pay; section 8.) L0 bank select and L1 shadow loading remain as hardware capabilities, and they are verified on the board (section 6).

## 4. Quantization (contribution 2)

- The integer reference `ref/fixed_gru.py` (AP_RND_CONV, AP_SAT, exact accumulators with a proven bound of 9 integer bits) was checked against AMD's `ap_fixed`: 0 mismatches over 41,332 values x 11 formats, and 4 mutant rounding/overflow modes rejected [fixed-sim].
- Format sweep (three seeds of the chosen architecture). Drop in median r, mean over seeds (largest in brackets) [fixed-sim]:

| Weights / state | Native | nu 4 | nu 8 |
|---|---|---|---|
| **12 bit / 12 bit `<12,2>` (chosen)** | -0.004 (-0.001) | -0.001 (0.000) | 0.000 (0.001) |
| 10 bit / 10 bit `<10,1>` (narrow option) | -0.006 (-0.002) | 0.002 (0.004) | 0.001 (0.005) |
| 8 bit / 12 bit | -0.003 (0.007) | 0.002 (0.005) | 0.005 (0.014) |
| 10 bit / 8 bit `<8,1>` | 0.007 (0.017) | 0.016 (0.028) | 0.018 (0.052) |

- **Float against fixed point on test:** score 0.697 against 0.695, native 0.825 against 0.827.
- **Nonlinearities** (same three seeds) [fixed-sim]:
  - Tables of 1024 or 256 entries, and piecewise-linear with 16 or 8 segments, are all within 0.0023 of float.
  - Hard sigmoid/tanh without retraining lose 0.36 to 0.52.
  - **1024-entry half tables (512 stored) were kept.** They live in LUTs and do not show up as a resource problem in synthesis.
  - No quantization-aware training is needed.
- Negative drops (fixed point better than float) show the resolution of one median over 28 groups, about 0.005 to 0.01.
- **Limitation: the number format shifts count calibration, and the format sweep did not measure it.** The sweep compared median r only. At native noise on EXC validation, the deployed model reads an isolated spike as 1.01 spikes in fixed point against 1.19 in float, and bursts as −32% against −24% (N0, `results/n0_summary.csv`) [fixed-sim], [float-sim]. So r is format-robust, but absolute spike counts are not. Any count-based gate should be evaluated in the deployed format; section 11.3 has the fixed-point re-check of the C3b candidates.

## 5. HLS kernel and design-space exploration (contribution 2)

**Architecture** (`hls/src/sagru_kernel.h`, shared by every variant):

- One flattened pipelined loop over (neuron, column chunk): C recurrent columns per cycle, the 3H gate rows in parallel, and neurons interleaved so each recurrence has a whole frame to complete.
- Packed hidden state per neuron in URAM, per-neuron bank map in BRAM, and four writable weight banks in LUTRAM.
- Commands: RUN_FRAME, LOAD_BANK (shadow-bank prefetch), RESET_STATE (per-neuron mask), SET_BANKMAP, plus a status register.
- Runtime `h_active` for the scalable variant K2; `SG_GLOBAL_BANK` for K4.
- The loop-carried accumulation is split into a product sum plus one add, which takes the loop from II = 4 to **II = 1**.

There are two interface variants:

- **Memory-mapped** (`sagru_top.cpp`): built for the board.
- **AXI4-Stream** (`sagru_axis.cpp`): for an AXI DMA; synthesized and verified in C-sim, but no DMA system was built.

**Verification** [fixed-sim]:

- **Golden vectors:** 900 frames x 24 neurons, four banks, mid-stream bank switches, per-neuron resets, N = 24 / 1 / 2 per call, and a shadow-bank decoy scenario: 0 output and 0 state mismatches. This holds for K1 at C = 1 and C = 4, for K4 (population-wide stream), for the AXI4-Stream variant (0 protocol errors), and for K2 at h_active 16 and 32.
- **Planted bugs:** the testbench catches **24 of 26** (`results/csim_mutants.csv`). The 2 survivors are proven equivalent mutants.
- **The single `DEPENDENCE ... inter false` pragma** has a written argument in the source and is exercised by the N = 1 test.
- **C/RTL co-simulation** passes for a smoke kernel, but for this kernel the tool's RTL-testbench generation step fails without a diagnostic. Seven variants were tried, including the restructured burst-interface top (`EXPERIMENTS.md`). RTL correctness is therefore established on the board instead (section 7).

**Design space at 57,344 neurons, 250 MHz** [HLS-est] (`results/hls_sweep.csv`, figure `results/plots/phase5_hls_sweep.png`):

| Design | DSP | LUT | FF | URAM | II | Frame time at 57,344 [analytic] |
|---|---|---|---|---|---|---|
| K1, C = 1 | 146 | 55,899 | 41,691 | 42 | 1 | 3.67 ms |
| K1, C = 2 | 192 | 60,983 | 48,328 | 42 | 1 | 1.84 ms |
| **K1, C = 4 (built)** | 288 | 67,138 | 53,864 | 42 | 1 | 0.92 ms |
| K1, C = 8 | 480 | 86,411 | 73,433 | 42 | 1 | 0.46 ms |
| K1, C = 4, burst interface (second bitstream) | 288 | 62,843 | 48,005 | 42 | 1 | 0.92 ms |
| AXI4-Stream, C = 4 | 288 | 63,224 | 48,316 | 42 | 1 | 0.92 ms |
| K2, H_MAX = 32, C = 4, 28,672 neurons | 576 | 128,205 (109%) | 102,122 | 42 | 1 | HLS estimate exceeds the device; not implemented |

- Every point keeps all 57,344 neurons in real time and has the same accuracy (same model and formats), so the trade-off is latency against logic.
- **The neuron count is set by the state memory:** 42 URAM, the same at every C. A larger H halves the count (K2 at H_MAX = 32: 28,672 neurons). K2's HLS estimate exceeds the device (109% of LUTs), but HLS over-estimated LUTs about 3x on the built kernel, so K2 might fit; it was not implemented.
- **H5 (memory, not DSPs, limits N): supported.** At 57,344 neurons the C = 4 design uses 65.6% of the URAM but only 23% of the DSPs [post-impl]. Even C = 1 would leave the kernel idle for about 90% of each frame [analytic].
- **Post-implementation** (C = 4, first bitstream) [post-impl]:
  - Whole design: 27,192 LUT (23.2%), 36,255 FF, 290 DSP (23.2%), 17.5 BRAM36, 42 URAM (65.6%).
  - Kernel alone: 23,685 LUT, about a third of the HLS estimate. HLS LUT estimates are pessimistic by about 3x here.
  - **Timing at 4 ns: WNS +0.004 ns** with `Performance_ExplorePostRoutePhysOpt`; the default strategy missed by 2 ps.
- **Post-implementation** (C = 4, second bitstream with the burst interface) [post-impl] (`results/postimpl_k1_c4_n57344_burst_*.rpt`):
  - Whole design: 26,329 LUT (22.5%), 35,743 FF, 288 DSP (23.1%), 27.5 BRAM36 (19.1%; the dataflow FIFOs add 10), 42 URAM (65.6%).
  - Kernel alone: 22,871 LUT.
  - **Timing at 4 ns met on the first pass: WNS +0.054 ns, WHS +0.008 ns.**
- **The first board measurement found a memory-interface bottleneck** that synthesis did not show:
  - **Symptom:** the frame loop took 32 cycles per neuron instead of 4 [board].
  - **Cause:** `x[n]` and `y[n]` were single 16-bit m_axi accesses that HLS could not turn into bursts (HLS 214-232), so each access paid a DDR round trip.
  - **Fix:** the second version moves x and y as 128-bit words through a dataflow region (burst reader, unchanged frame loop, burst writer). It uses the same byte layout, so the host program is unchanged.
  - **Status:** bursts are now inferred at 128 bit, with II = 1 kept [HLS-est]. It is bit-exact in C-sim, with 3 new interface mutants all killed. **On the board, the kernel takes 0.919 ms per frame at 57,344 neurons**, exactly the II = 1 prediction and 8x faster than the first bitstream [board].
  - **Lesson for the DSE:** until the interface streams, the C sweep is moot on the board; C = 1 would have been just as fast as C = 4.

## 6. Reconfiguration (extension)

N = 10,000 unless stated; a 30 Hz frame is 33.3 ms. Board figures are medians over 100 to 200 repetitions (L0/L1, second bitstream; the first gave the same within 5%) or 10 (L2/L3).

| Level | Mechanism | Time per switch | Frames lost | Evidence |
|---|---|---|---|---|
| L0 | global bank: one AXI-Lite register write (host) | 0.35 us | 0 | [board] |
| L0 | per-neuron bank map, SET_BANKMAP (kernel) | 0.337 ms (1.93 ms at N = 57,344) | 0 | [board] |
| L0 | per-neuron state reset, RESET_STATE (kernel) | 0.337 ms (1.93 ms at N = 57,344) | 0 | [board] |
| L1 | LOAD_BANK into a shadow bank (897 words, kernel) | 5.5 us (+2.2 us host) | 0 | [board]; prefetch verified bit-exact on the board |
| L2 | partial bitstream, 4.04 MB slot (AMD's two-slot example), `fpgautil -f Partial` | 89 ms wall (`fpgautil` reports 19 ms for the PCAP load) | 2 | [board], see note |
| L2 | partial reconfiguration through dfx-mgr (`xmutil loadapp` into a slot) | not measured | | see note |
| L3 | full load of our 7.80 MB bitstream, `fpgautil -b` | 213 ms | 6 | [board] |
| L3 | our app through dfx-mgr, `xmutil unloadapp` + `loadapp` | 982 ms | 29 | [board] |
| L3 | stock 1.87 MB (compressed) bitstream, `fpgautil -b` / `xmutil` | 158 / 858 ms | 4 / 25 | [board] |

- Figures: `results/plots/phase6_switch_cost.png`, `results/plots/phase6_lost_frames.png`; table `results/phase6_reconfig.csv`; scripts `hls/scripts/reconfig_model.py`, `plot_phase6.py`.
- **L0 and L1 cost microseconds to milliseconds and fit between frames at every N** [board]. Even at 57,344 neurons, SET_BANKMAP (1.93 ms) plus a frame (2.3 ms) leaves 29 ms idle. SET_BANKMAP and RESET_STATE read the 8-bit map with narrow bursts (about 8.5 cycles per neuron); widening that port would make them about 8x faster, but nothing needs it.
- **H4 (all banks resident, per-neuron selection costs microseconds): supported** [board]. Four banks sit on chip at once: 12,584 bits of information each, 832 weights at 12 bits and 65 biases at the accumulator's 40 bits (14 bits per word on average; LOAD_BANK moves them as 897 64-bit words). LOAD_BANK refills one in 5.5 us, and the shadow-bank decoy test passes on the FPGA.
- **H6 (switching hides in the frame's idle time): supported** [board]. A frame at N = 10,000 takes 0.39 ms end to end (2.26 ms at 57,344), leaving 31 to 33 ms of each 33.3 ms frame idle.
- **L2 and L3 do not hide.** A full load costs about 140 ms of fixed overhead plus 9.3 ms per MB [board, two bitstreams], so "partial time scales with size" was too optimistic.
  - AMD's example partitions are about half the device each (4.04 and 3.34 MB partial bitstreams).
  - The PCAP write of such a partial took 89 ms of wall time (median; 76 to 118 ms in 8 of 10 loads, two outliers at 215 ms and 9.4 s).
  - Through dfx-mgr, each switch also pays a few hundred ms of daemon and overlay handling (as `xmutil` does for full loads).
- **DFX note.** We built no partial bitstreams ourselves: the Basic license, and the brief, rule out working around licensing. Measuring AMD's prebuilt example on the board was tried twice:
  - In the first run, dfx-mgrd 2023.1 crashed (SIGSEGV) while still rescanning a newly copied firmware folder, before loading the DFX shell. Its `xmutil` times were discarded. The raw `fpgautil` partial loads ran, but over our design rather than the shell, so they are valid only as PCAP write times.
  - In the second run, the daemon was stopped while files changed, and the board hung (no network) during the run. It came back after a power cycle: the package database was clean, and the second bitstream and all later measurements ran on the rebooted board.
- **At the measured switch rates:** 0.85 per minute per neuron in step, ramp and bleaching drift, and 5.4 per minute when oscillating at a band edge.
  - L2 would lose about 0.1% to 0.6% of frames (2 frames per switch).
  - L3 would lose 0.3% to 9% of frames, and every hidden state.
  - L0/L1 lose none.
- **Frames lost assume no input buffering.** With 14x time headroom (2.3 ms of work per 33.3 ms frame at 57,344 neurons), a short input queue would turn an 89 ms partial load into a one-time latency spike of about 3 frames rather than lost frames, as long as the hidden state lives in the static region. L3 still loses every hidden state. The conclusion does not rest on lost frames: L2 has nothing worth loading. Every bank this project kept (section 8) is an L0/L1 weight payload of 115 to 897 words.
- **Recommendation: L0 and L1 cover everything the specialization results ask for; L2 does not break even here.**
  - L2's possible accuracy gain (at most 0.014, the H=32 bound) is reachable at L0/L1.
  - A smaller reconfigurable module cannot raise the neuron count, because the state memory must stay in the static region.
  - L3 is a deployment-time operation.
- **Reconfiguration levels in use after the follow-up:**
  - **L0:** the per-neuron bank map selects the indicator or cell-type bank, set once at session start (section 8).
  - **L1:** LOAD_BANK places the session's banks.
  - **L1 self-teaching updates:** not used, because N3 was skipped.
  - **L2 and L3:** measured, and they do not pay off.

## 7. On-board results and CPU baselines (contribution 3)

**System:**

- **Hardware.** Zynq UltraScale+ PS with the KV260 preset, and the HLS kernel at 250 MHz (PL clock 0, read back as 249.999998 MHz). s_axi_control sits on HPM0 at 0xA0000000, and the three m_axi ports go through one SmartConnect to HP0 (128 bit) (`hw/vivado/create_bd.tcl`, `hw/overlay/sagru.dtso`).
- **Loading.** The app is loaded with `xmutil loadapp sagru`; `sw/board/deploy.py` installs everything after a reboot.
- **Software, without PYNQ.** A `u-dma-buf` buffer (write-combining) and `/dev/mem` registers, driven by `sw/board/sagru_host.cpp` (modes verify, l01, bench, stream). The host thread runs on core 3 at real-time priority.

**Correctness [board]:**

- Golden stream: 21,600 of 21,600 golden outputs match (BOARD RESULT PASS) for both bitstreams, at 200 and 250 MHz, and after every reload.
- Benchmarks: 0 mismatches over the 41.5 million outputs checked in each bitstream's benchmark run (plus 54.7 million more during the power runs on the second).
- Test split: all 22.4 million outputs are identical to the fixed-point model (section 1).

**FPGA latency, second bitstream** (burst interface), on an idle board, p50 / p99 [board] (`results/board_bench_250mhz_burst.csv`; figures `results/plots/phase7_latency_hist.png`, `phase7_latency_vs_n.png`):

| N | Kernel only (p50) | End to end, back to back | End to end, paced at 30 Hz | First bitstream: kernel / end to end p99 |
|---|---|---|---|---|
| 100 | 0.003 ms | 0.006 / 0.006 ms | | 0.015 / 0.018 ms |
| 1,000 | 0.017 ms | 0.040 / 0.041 ms | 0.040 / 0.042 ms | 0.130 / 0.156 ms |
| 10,000 | 0.161 ms | 0.388 / 0.395 ms | 0.389 / 0.407 ms | 1.29 / 1.53 ms |
| 30,000 | 0.481 ms | 1.17 / 1.20 ms | | 3.86 / 4.70 ms |
| 57,344 | **0.919 ms** | 2.26 / 2.27 ms | **2.26 / 2.32 ms** (max 2.36) | 7.36 / 9.22 ms |

- **Kernel time.** The kernel now runs at its II = 1 prediction: 0.919 ms against 0.92 ms [analytic], 4 cycles per neuron. That is 8x faster than the first bitstream.
- **Host overhead.** The rest of the end-to-end time (1.34 ms at 57,344) is the A53 writing inputs to and reading outputs from uncached memory.
- **CPU load at 30 Hz.** One core spends 3.2 ms per frame at 57,344 neurons (about 10% of that core), which includes this testbench's output check. The host busy-polls for completion; interrupt-driven completion was not built.
- **Back-to-back outliers.** Back-to-back runs at N = 57,344 show 2 frames out of 600 at 49 to 54 ms; paced runs show none.
  - The size matches the 50 ms per second that Linux real-time throttling takes from a SCHED_FIFO thread that never sleeps (`sched_rt_runtime_us` 950,000 of 1,000,000), and they appear only in the longest continuously busy run.
  - This is consistent with throttling but not tested by changing the setting. The p99 is unaffected.

**CPU baselines.** Same model, same traces, outputs checked against a float64 reference before timing. Frame latency for all N neurons, p50 / p99:

| N | FPGA [board] | A53 C++ float32, 4 cores [board] | A53 C++ 1 core [board] | A53 numpy [board] | Laptop PyTorch 12 threads [desktop] |
|---|---|---|---|---|---|
| 100 | 0.006 / 0.006 ms | 0.21 / 0.59 ms | 0.83 / 0.86 ms | 1.56 / 1.67 ms | 0.079 / 0.240 ms |
| 1,000 | 0.040 / 0.041 ms | 2.09 / 2.32 ms | 8.33 / 8.45 ms | 13.1 / 13.3 ms | 0.300 / 0.626 ms |
| 10,000 | 0.388 / 0.395 ms | 20.9 / 22.6 ms | 83.4 / 84.0 ms | 131.8 / 132.6 ms | 0.837 / 1.37 ms |
| 30,000 | 1.17 / 1.20 ms | 62.9 / 69.1 ms | 250 / 252 ms | not run | not run |
| 57,344 | 2.26 / 2.27 ms | not run | not run | not run | not run |
| 100,000 | (exceeds on-chip state) | | | | 9.24 / 10.9 ms |

**Real-time limit at 30 Hz** (p99 < 33.3 ms). The CPU limits are interpolated from the measured points:

| Platform | Neurons at 30 Hz |
|---|---|
| A53, numpy | about 2,500 |
| A53, C++ on one core | about 4,000 |
| A53, C++ on four cores | about 14,000 |
| **FPGA kernel** | **57,344**, at 7% of the budget; on-chip state, not time, is the limit |
| Laptop, 12 threads | ≥ 100,000 (largest tested; p99 10.9 ms there) |
| Laptop GPU (RTX 5080 Laptop), tuned, float32 | ≥ 57,344 (largest tested; paced p99 0.46 ms there) [desktop] |

**Against the A53:**

- At N = 10,000 the FPGA is 54x faster than all four cores.
- It processes 4x more neurons in real time; the cap is on-chip state memory, not time.
- It uses about 35x less energy per neuron-step (below).

**Against the laptop's CPU:** the FPGA is faster at every measured N (2.2x at p50 at N = 10,000 with this section's bitstream). The laptop scales further only because its memory is not limited to 57,344 states.

**Against the laptop's GPU** it depends on the metric (GPU run of 2026-11-30, `GPU_REPORT.md`). The numbers below are for the C = 8 kernel of section 13 and a tuned GPU baseline: one fused CUDA kernel reading and writing mapped host memory, kept awake before each frame. Each cell is median / p99 in us; at 57,344 neurons there are 3 runs of 3,000 frames per platform, FPGA [board], GPU [desktop].

| Metric at 57,344 neurons | FPGA | Tuned laptop GPU | Who is ahead |
|---|---|---|---|
| Whole-frame latency, back to back | 488 / 509 | 72 / 339 | GPU, median and p99 |
| Whole-frame latency, paced at 30 Hz | 489 / 504 | 182 / 465 | GPU on the median; the p99 is a split |
| Streaming latency: inputs arrive in 64 chunks over the frame period, time from the last chunk to its outputs | 12.1 / 13.4 | 44.7 / 351 | FPGA, median and p99 (also with 16 and 512 chunks) |
| Energy per frame at 30 Hz | 125 mJ (whole module) | at least 461 mJ (GPU board alone; one run each) | FPGA |
| Frame to decision (a 4-channel readout) | not measured | 84 / 93 back to back | no comparison |

- **Whole frames:** the FPGA is ahead only at small sizes, below about 3,300 neurons back to back and about 13,000 paced (median; interpolated between measured sizes, with single FPGA runs at the smaller sizes). Its time grows by about 10 ns per neuron; the tuned GPU's is nearly flat.
- **Streaming:** the FPGA is ahead at every size measured, because only the last chunk is left to compute when the last input arrives.
- The plain PyTorch GPU version first measured (0.24 to 0.30 ms at every size) is 3 to 7 times slower than the tuned one; the FPGA beat it up to about 25,000 neurons.
- New hardware from that run (a two-lane kernel at one neuron per cycle, a doorbell interface with a clock gate and a fused readout, a state cache refilled from DDR) has not run on the board; see `GPU_REPORT.md`.

**Power [board]** (`results/board_power.csv`, `sw/board/measure_power.py`; SOM total from the SOM's INA260 at 5 Hz, 20 s per condition; the spread between samples is about +-0.12 W, so the means are good to about 0.01 W):

| Condition | Frame time | Mean power | Above idle | Energy per frame above idle | Per neuron-step |
|---|---|---|---|---|---|
| Idle (app loaded) | | 3.748 W | | | |
| FPGA, paced 30 Hz, N = 10,000 | 33.3 ms | 3.786 W | +0.04 W (near resolution) | about 1.3 mJ | about 130 nJ |
| FPGA, paced 30 Hz, N = 57,344 | 33.3 ms | 3.883 W | +0.135 W | 4.5 mJ | 78 nJ |
| FPGA, back to back, N = 10,000 | 0.388 ms | 4.388 W | +0.640 W | 0.25 mJ | 25 nJ |
| FPGA, back to back, N = 57,344 | 2.25 ms | 4.357 W | +0.609 W | 1.37 mJ | 24 nJ |
| A53 C++, 4 cores, back to back, N = 10,000 | 21.0 ms | 4.164 W | +0.416 W | 8.7 mJ | 870 nJ |

- **Per neuron-step**, the FPGA uses about 35x less energy than the four A53 cores counting only the increment above idle, and about 51x less counting the whole SOM (1.70 mJ against 87.5 mJ per 10,000-neuron frame).
- **At the deployment point** (57,344 neurons at 30 Hz), the whole SOM draws 3.88 W, 0.135 W above idle.
- **Caveat on the paced figures.** Scaling the back-to-back increment (+0.609 W at 100% duty) to the paced duty of 6.8% predicts +0.041 W, against +0.135 W measured. The extra 0.09 W is most likely the host's pacing and wake-up loop (not investigated). The 78 nJ per neuron-step therefore includes host overhead; the kernel-and-copy cost alone is closer to the back-to-back 24 nJ.
- **Scope:** carrier-board power (fan, USB, display) is not included.

**Live switching on the A53** (nu-hat estimator plus policy driving L1): not built, because Phase 3 recommends no switching. The hardware path is exercised by the bit-exact board verify: mid-stream bank switches, per-neuron resets and shadow-bank prefetch.

**Deviations from the proposal** (`docs/proposal.pdf`):

- **KV260 instead of KR260.** The KV260 was the board available. It carries the same K26 SOM (XCK26), so the PL design and results transfer; the carrier differs.
- **m_axi instead of an AXI DMA system.** The memory-mapped kernel reads and writes DDR directly, which made bring-up and bit-exact checking simpler. The AXI4-Stream variant for an AXI DMA is synthesized and verified in C-sim only.
- **No live noise-level switching on the A53.** Phase 3 found that noise specialists do not justify switching. The switching hardware is used instead for indicator and cell-type banks chosen at session start (section 8).

## 8. Indicator and cell-type banks (follow-up N0, N1; extension)

The first round left the bank hardware without a job: noise-level specialists do not justify switching (section 3). The follow-up specializes on what changes the calcium response, the indicator and the cell type, and selects banks per neuron with the existing L0 bank map. Brief: `PROMPT_FOLLOWUP.md`. Notebook entries: "Follow-up N0" and "Follow-up N1".

**Where the generalist fails (N0, no training).** These are the 14 held-out CASCADE datasets: 265 cell groups and 52 h, all already in `data/`. CASCADE has no newer ground truth (our clone is the public repository's HEAD). The deployed model is shown in fixed point [fixed-sim], native / ν = 8, with five noise seeds (`results/n0_summary.csv`):

| Group | Median r, native / ν = 8 | vs EXC validation at native [95% CI] | Bias (native) | Isolated spike read as | Bursts |
|---|---|---|---|---|---|
| EXC validation (reference) | 0.800 / 0.577 | | −0.07 | 1.01 spikes | −32% |
| GCaMP8f/m/s (DS30–32) | 0.798 / 0.678 | −0.002 [−0.058, 0.032] | **+1.35** | 2.67 | +19% |
| GCaMP7f (DS29) | 0.767 / 0.689 | −0.033 [−0.099, 0.053] | **+1.92** | 1.64 | +27% |
| XCaMP-Gf (DS28, 8 groups) | **0.691** / 0.638 | **−0.109 [−0.232, −0.032]** | +3.47 | 3.17 | +46% |
| Interneurons, GCaMP8 (DS33) | **0.681** / 0.459 | **−0.119 [−0.232, −0.058]** | −0.53 | 0.80 | **−79%** |
| Interneurons, GCaMP6f PV/SST/VIP (DS24–27) | 0.747 / 0.590 | −0.053 [−0.145, 0.015] | **−0.82** | 0.48 | **−88%** |
| Interneurons, OGB-1 (DS22–23) | **0.512 / 0.078** | −0.288 | −0.97 | 0.01 | −98% |
| Spinal cord, excitatory / inhibitory (DS40/41) | **0.464 / 0.393** native | −0.336 / −0.407 | −0.20 / +0.85 | 1.07 / 1.45 | −13% / −11% |

- **Event definitions** (fixed before any result).
  - An isolated spike has no other spike within ±500 ms.
  - A burst is ≥ 3 spikes inside 100 ms, isolated from other spikes.
  - The inferred count is the delay-aligned prediction summed over ±333 ms around the event.
- **The deficits are mostly calibration.** The generalist cannot know an indicator's fluorescence per spike: it reads 2 to 3 spikes for one on GCaMP8 and a tenth of the true count on interneurons, while r is often fine. Note that EXC itself under-counts bursts by about a third. The brief's absolute flags (|bias| > 0.2, burst bias < −0.1) therefore fire even in-distribution, and `results/n0_deficits.csv` ranks the groups relative to EXC.
- **Baselines** on the same protocol [float-sim], one noise seed: pretrained CASCADE (non-causal), OASIS (offline) and the deployed GRU, median r at native noise.

| Group | CASCADE | OASIS | Deployed GRU |
|---|---|---|---|
| GCaMP8 | 0.83 | 0.89 | 0.80 |
| GCaMP7f | 0.86 | 0.79 | 0.77 |
| XCaMP-Gf | 0.81 | 0.84 | 0.69 |

  - CASCADE's GCaMP8-trained model reaches 0.94. It was trained on these datasets, so it is an in-sample ceiling, not a comparison.
  - Spinal cord and OGB-1 interneurons are poor for every method, which points to the data rather than the model.
- **Fixed point against float, paired per group:** the median difference is ≤ 0.018 at native noise and ≤ 0.002 at ν = 8 in every dataset.
- **Literature priors** (Rupprecht et al. 2025, bioRxiv 10.1101/2025.03.03.641129):
  - **Checked against the preprint** (10.1101/2025.03.03.641129; check done by the user, numbers as given in `PROMPT_META.md`): on GCaMP8 at ν = 8, 30 Hz, default CASCADE reaches a median r of 0.75 [0.69; 0.78] and a GCaMP8-tuned model 0.82 [0.77; 0.87]. I could not reach the paper myself (bioRxiv rate limit, Nature Methods login).
  - **Also checked against the preprint** (values relayed by the user in `PROMPT_ENSEMBLE.md`):
    - per-variant tuned CASCADE: 0.84 [0.77; 0.89] at ν = 8;
    - temporal bias index of default CASCADE on GCaMP8: −0.20 ± 0.02 (3 datasets);
    - look-ahead needed to reach 90% of the maximum at low noise, at 60 Hz: GCaMP8f 32 ms, GCaMP8m 31 ms, GCaMP8s 33 ms, GCaMP7f 44 ms, AAV GCaMP6f 76 ms, AAV GCaMP6s 80 ms; about 50 ms for GCaMP8 and GCaMP7f at ν = 8.
  - **Our protocol:** default CASCADE reaches 0.73 at ν = 8 (prior 0.75), and the GCaMP8-trained model 0.84 (prior 0.82; in-sample here, because it was trained on these datasets).

**Banks (N1).** Each bank is fine-tuned from the deployed model with a recipe fixed before any run (`ml/n1_banks.py`).

- **Folds.** Leave-one-dataset-out within each group (GCaMP8: 3 folds; interneurons: 7; spinal cord: 2). The GCaMP7f-only bank had a single dataset, so it used a cell-group split: weaker evidence.
- **Variants.**
  - (a) full fine-tune;
  - (b) shared core: biases, input affine and readout, 115 words;
  - (c) mixed: EXC data plus the group.
- **Seeds.** 3 seeds each.
- **Comparison.** Paired per cell group against the generalist of the same seed, on held-out data only, with a 10,000-resample bootstrap.

| Bank (kept variant) | Held-out cell groups | Median r: bank / generalist (native) | Gain native [95% CI] | Gain averaged over ν | Bias (native) | Fixed − float |
|---|---|---|---|---|---|---|
| **GCaMP8 (a)** | 117 | **0.912** / 0.782 | **+0.135 [0.119, 0.144]** | +0.145 | +1.49 → +0.01 | −0.0004 |
| **Interneurons (b)** | 74 | 0.717 / 0.695 | **+0.021 [0.009, 0.041]** | +0.035 [0.023, 0.048] | −0.82 → +0.11 | +0.002 |
| **Spinal cord (b)** | 44 | 0.447 / 0.412 | **+0.046 [0.034, 0.064]** | +0.026 | +0.37 → +0.31 | +0.003 |
| GCaMP7f only (a), weak | 4 | 0.951 / 0.714 | +0.229 [0.082, 0.375] | +0.223 | +4.40 → +0.21 | not exported |

Sources: `results/n1_gate.csv`, `n1_gate_by_dataset.csv`, `n1_fixed.csv`.

- **All four groups pass the gate.** The gate requires a gain ≥ 0.02 with an interval excluding 0, and bias not worse by more than 0.1. Variant (b) is kept where it comes within 0.005 of (a).
- **Fixed point.** All kept banks are within 0.003 of float in the deployed formats, unchanged; at most 2 weights clip, in 3 of the 9 GCaMP8 (a) fold models.
- **Cross-application** (`results/n1_cross.csv`, figure `results/plots/n1_cross.png`):
  - **The GCaMP8 bank generalizes to the other fast indicators it never saw:** +0.144 on all 22 GCaMP7f groups and +0.246 on XCaMP-Gf. It therefore covers GCaMP7f too, and the 4-group GCaMP7f bank is not exported.
  - **The wrong bank is costly.** On EXC validation neurons the GCaMP8 bank costs −0.16, the interneuron bank −0.09 and the spinal bank −0.18. On the EXC test split (second use, `results/n5_test_summary.json`) the cost is −0.10 to −0.11, and the interneuron bank over-counts EXC spikes eightfold.
  - **Mixed training (c) is the safe option:** −0.02 when misassigned, but it gains less on its own group.
- **Against stronger references on GCaMP8** (`results/n1_followup.json`; 117 held-out groups, paired by cell group, 95% intervals). Median r of the bank (267 ms look-ahead) at native / ν = 8 is 0.912 / 0.820.

  | Reference | Its median r, native / ν = 8 | Bank minus reference, native | ν = 8 | Averaged over noise |
  |---|---|---|---|---|
  | CASCADE-style CNN, fine-tuned on the same folds with the same recipe (non-causal, 1.03 s look-ahead) | 0.920 / 0.818 | −0.009 [−0.013, −0.005] | +0.001 [−0.001, 0.004] | −0.002 |
  | OASIS (offline, whole trace) | 0.886 / 0.772 | +0.037 [0.024, 0.041] | +0.046 [0.036, 0.056] | +0.039 |
  | The EXC CNN, not fine-tuned | 0.785 / 0.704 | +0.125 | +0.125 | +0.130 |

  - The causal bank comes within 0.01 of a fine-tuned non-causal CNN, with a quarter of its look-ahead.
  - It beats offline OASIS.
  - Fine-tuning is what matters, for both models.
- **GCaMP8 bank against the GCaMP7f-only bank** on the latter's 4 held-out GCaMP7f groups, seed-matched: −0.034 at native noise (the four groups give −0.014 to −0.037), −0.021 at ν = 8. On GCaMP7f the dedicated bank is about 0.03 better. The evidence is weak (4 groups, one dataset), so bank 1 still serves GCaMP7f; a GCaMP7f bank is the candidate if more GCaMP7f ground truth becomes available.
- **Limits.**
  - GCaMP8s keeps a +1.1 bias when held out; a per-variant bank would help, but it cannot be tested leave-one-dataset-out.
  - GCaMP8-recorded interneurons (DS33) gain nothing from any bank.
  - The interneuron bank's bias scatters from −0.5 to +2.1 between datasets.
- **Deployment.** Each bank is trained on all of its group's data. The banks and a mixed golden stream (all four banks used by different neurons in the same frames) run on the **existing kernel and bitstream unchanged**:
  - the header constants are identical (29);
  - C-sim gives 0 output and 0 state mismatches (`ref/golden/txt_h16d8relu_w12h12_n1`).

  On the KV260 the same stream gives 21,600 of 21,600 outputs matching (BOARD RESULT PASS) [board]. Usage, from experiment metadata and never inferred: `docs/bank_assignment.md`.

**Reading.** The L0 per-neuron bank map now has a measured job:

| Bank | Model |
|---|---|
| 0 | Generalist |
| 1 | GCaMP8, also used for GCaMP7f and XCaMP-Gf |
| 2 | Cortical interneurons |
| 3 | Spinal cord |

Most experiments use one indicator, so this means one L1 load at session start. Per-neuron selection serves dual-indicator or labelled-cell experiments.

## 9. Multi-head look-ahead (follow-up N2)

**Question.** Can one GRU give a fast provisional estimate and a slower accurate one from the same state? The model is the deployed core (H = 16) with ReLU heads at d = 2, 4, 8 and 16 frames (67 to 533 ms), trained from scratch with the deployed recipe, 3 seeds (`ml/n2_multihead.py`).

**Variants.**

- plain multi-head, with equal or short-favouring head weights;
- a d = 0 diagnostic head;
- separate single-delay models (SEP);
- distillation of the short heads toward the model's own d = 16 head or toward SEP d = 16, at α = 0.3, 0.5 and 0.7;
- a curriculum.

Median r on EXC validation [float-sim], native / ν = 8 (`results/n2_curves.csv`, figure `results/plots/n2_delay.png`):

| Delay | Separate model (SEP) | Head of one multi-head model (mh_eq) |
|---|---|---|
| 0 frames (diagnostic) | | 0.417 / 0.214 |
| 2 frames, 67 ms | 0.736 / 0.366 | 0.706 / 0.358 |
| 4 frames, 133 ms | **0.782** / 0.458 | 0.776 / 0.448 |
| 8 frames, 267 ms (deployed) | **0.782** / 0.576 | 0.768 / 0.569 |
| 16 frames, 533 ms | 0.784 / 0.593 | 0.779 / 0.588 |

Gates, paired per cell group and seed (`results/n2_gates.csv`):

- **Adopt multi-head: fails for all ten variants.** Sharing one state costs the d = 8 head 0.012 to 0.021 at native noise against the separate d = 8 model (tolerance 0.01). A short head within 0.01 of the deployed model exists only at native noise.
- **Report a d = 16 gain at ν ≥ 6: fails.** The best is +0.019; SEP d = 16 gains +0.017 on validation and +0.016 [0.000, 0.047] on test.
- **Keep distillation or curriculum: fails.** On the short heads they differ from plain multi-head by −0.008 to +0.003.
- **Noise-adaptive delay.** Choosing the shortest head within 0.01 of the d = 16 head per noise band gives d = 8 (low) and d = 16 (mid, high). A ν̂-driven delay would therefore never go below the deployed 267 ms and would lengthen it at higher noise for about +0.02. It was not simulated with ν̂ or on drift scenarios, because no model was adopted.

What did come out:

- **133 ms comes close at low noise.** A separate d = 4 model is within 0.005 of the deployed d = 8 family at native noise: 0.782 against 0.782 on validation, and −0.004 [−0.026, −0.001] on test (second use). The test interval excludes 0, so it is slightly but consistently lower. It loses 0.07 to 0.12 at ν = 8.
- **Which d = 8 number is which (EXC validation, native noise).**
  - The separate d = 8 model in this section is the deployed recipe at seeds 0 to 2: median over cell groups of the 3-seed mean, 0.782.
  - The deployed model is seed 0 of that recipe: 0.794 in float and 0.800 in fixed point. Seeds 1 and 2 score 0.782 and 0.780, so the deployed seed is the best of the three by 0.012 to 0.014.
  - Section 2's 0.794 is a different set of checkpoints: the mean of three Phase 2 finalist runs (0.7942 ± 0.0034).
  - Every N2 comparison pairs models of the same seed.
- **Fast indicators need less look-ahead** (`results/n2_delay_by_indicator.csv`, models trained on EXC only). The shortest delay within 0.01 of the best is:
  - **67 ms** at native noise and 133 ms at ν = 8 for GCaMP8, GCaMP7f and XCaMP-Gf;
  - 133 ms (native) and 533 ms (ν = 8) for EXC GCaMP6 data;
  - 267 ms for GCaMP6f interneurons and spinal cord.

  On GCaMP8 a longer delay even lowers r. This matches the ordering of the checked literature look-ahead times (GCaMP8 31–33 ms < GCaMP7f 44 ms < GCaMP6 76–80 ms at 60 Hz, section 8). Our numbers are longer because a 30 Hz frame is 33 ms and our criterion (within 0.01 of the best r) is stricter than 90% of the maximum.
- **GCaMP8 bank at shorter delays** (follow-up item 1). Same folds, recipe and variant; each starts from the EXC model at its own delay; paired against the 267 ms bank on 117 held-out groups [float-sim].

  | GCaMP8 bank delay | Median r, native | Difference to the 267 ms bank: native | ν = 8 | Averaged over noise |
  |---|---|---|---|---|
  | 133 ms (d = 4) | 0.916 | **+0.004 [0.003, 0.005]** | −0.015 [−0.018, −0.013] | −0.003 |
  | 67 ms (d = 2) | 0.896 | −0.014 [−0.016, −0.010] | −0.091 | −0.049 |

  - **133 ms holds; 67 ms does not.** The 133 ms bank is within the 0.01 tolerance; the 67 ms bank is not.
  - **What did not transfer.** The EXC-trained models' 67 ms on GCaMP8 does not carry over to a GCaMP8-trained bank.
  - **Optional library bank (fourth round, E0).** The 133 ms GCaMP8 bank halves the latency for GCaMP8 experiments at low noise. It is now exported as an optional bank, not loaded by default (`ref/golden/bank_library.json`, delay recorded for the host's output alignment). Fixed point matches float (−0.0004 at native noise, 117 groups) [fixed-sim], and a four-bank stream with it in slot 1 runs bit-exactly on the existing kernel in C-sim. The deployed banks keep 267 ms.

## 10. Self-teaching (N3) and hardware (N4)

- **N3 (offline simulation of self-teaching): skipped.** The fast head of an adopted multi-head model would learn online from the slow head through L1 shadow-bank updates. No multi-head model passed N2's adoption gate, so there was no model to adapt.
- **N4 (hardware): no kernel change is needed.** N1's banks use the deployed formats and run on the existing kernel. Multi-head outputs and the hidden-state tap were dropped with N2/N3.
- **Board run of the mixed-bank stream** (approved by the user): 21,600 of 21,600 outputs match, BOARD RESULT PASS, with the existing bitstream at 250 MHz [board] (`results/logs/board_verify_n1_mixed.log`). N4 is complete.

## 11. Meta-predictor, self-calibration and prefetching (third round)

The third round (`PROMPT_META.md`) asked whether the system can choose banks and calibrate neurons by itself at session start, from the ΔF/F traces alone. The answer is no, with one narrow exception. Neither a trace classifier nor per-neuron self-calibration nor a count-preserving fine-tune passed its gate, so the session policy stays metadata-driven. A session-level indicator check is kept as a logged warning. All results are leave-one-dataset-out on held-out datasets or on EXC validation; the EXC test split was not used in this round.

### 11.1 Classifier ladder (C1, C2)

- **Data [desktop].** 139,795 windows of 10, 30 and 60 s from 420 cell groups in 32 datasets (EXC train, validation and the external datasets), at native noise and ν = 2 to 8, with 29 features computed from the trace (event rate and amplitudes, rise and decay, noise, spectrum). Spikes are never used as inputs.
- **Rung (a)**: logistic regression and gradient-boosted trees, leave-one-dataset-out, with probabilities calibrated on held-back training cell groups. Results are [float-sim, held-out] (`results/c2_*.csv`, `results/plots/c2_abstention.png`).

| Task | Gate | Best result | Verdict |
|---|---|---|---|
| Cell type (inhibitory) | precision > 0.861 at prevalence 0.2 with ≥ 30% coverage, window ≤ 60 s | 0.30 at 30% coverage (trees, 60 s); AUC 0.58 / 0.61 / 0.64 at 10 / 30 / 60 s | fail |
| Indicator family, per neuron | ≥ 90% of swapped labels flagged at ≤ 1% false alarms | 13–35% flagged at 1.9–3.1% false alarms; AUC 0.945 at native noise, 0.81 at ν = 8 | fail |
| Region (spinal), per neuron | same | 45–62% flagged at 3.2–3.9% false alarms | fail |

- **Why it fails: dataset shift.**
  - The features identify the dataset: 27.5% accuracy over 30 datasets, against a 12.8% majority baseline.
  - When the test cell groups come from datasets also seen in training (GroupKFold), the AUCs are 0.79 (cell type), 0.90 (indicator) and 0.90 (region). Leave-one-dataset-out gives 0.61, 0.80 and 0.75 at 30 s.
  - Part of the gap is a leave-one-dataset-out prevalence artifact. Removing it with class-balanced folds raises the cell-type AUC to 0.70 and the best precision to 0.38 (`results/c2_balanced_check.csv`). The rest is shift between labs and preparations.
  - The noise level alone explains none of it: a classifier on ν alone has no skill at matched noise.
- **No rung (b).** The brief climbs only if the next rung plausibly fixes the failure.
  - **Cell type.** At 30% coverage, a precision of 0.861 needs about 1.2% false positives, roughly an AUC of 0.89 [analytic]. That is above even the same-dataset AUC (0.79). Each labelled dataset is a single class, so a network on raw windows would mostly learn more dataset signatures.
  - **Indicator family.** A wrong indicator label is a property of the whole session, and pooling neurons fixes most of it at native noise. Mean probability over 5 or 20 neurons flags 87–89% or 97–98% of swapped sessions at 1% false alarms. This is an upper bound: the threshold was set on the held-out sessions; C4 sets it on calibration folds. With added noise (ν ≥ 4), pooling saturates at 20–30% flagged in one swap direction. The limit is the information in the trace, not the classifier.
- **Kept (exit C2).** The 60 s gradient-boosted-tree model, used only as a session-level indicator check that is logged. Its inference cost [desktop, one core]: 1.27 ms of feature extraction per 60 s window, and 1.1 µs per window for the 200 trees when batched. About 30 ms covers a 20-neuron session check. It was not measured on the A53; even several times slower it is far below a second per session.

### 11.2 Self-calibration (C3)

- **Method.** Per neuron, a mixture fit of isolated-event amplitudes at 1, 2 and 3 × the one-spike size. The estimator is confident only with ≥ 8 isolated events, an amplitude ≥ 2σ and a relative standard error < 0.15; otherwise it reports "unknown". It runs at session start on 60 s, then once per minute on the last 120 s, with a 10% deadband and steps capped at ±20%.
- **Results** [float-sim, held-out; noise seed 0] (`results/c3_selfcal.csv`):

| Test | Without | With self-calibration |
|---|---|---|
| Coverage (confident at session start) | – | 16% of recordings at native noise, 6% at ν = 2, 0–1.5% at ν ≥ 4 |
| No change, EXC validation | r 0.794 | r 0.783; 19.3 gain changes > 10% per neuron-hour (gate: ≤ 0.1) |
| Whole recording × 2 (native) | bias +0.70 | +0.62 |
| Whole recording × 0.5 (native) | −0.42 | −0.40 |
| Step × 2 at half time (native) | +0.45 | +0.47 (no recovery) |
| Interneuron bias spread (7 datasets, native) | −0.46 to +2.95 | −0.43 to +2.96 |
| Generalist on GCaMP8, bias (native) | DS32 +1.71, DS31 +1.69, DS30 +0.99 | +1.15, +1.41, +0.99 |

- **Verdict: fail** on every criterion: bias is not halved, r drops by 0.011, and false alarms are 190× the limit. Isolated events in 60–120 s of one neuron are too few for a confident estimate, especially in noisy GCaMP6 data. The GCaMP8 row shows that when the scale is estimated it carries the right signal: the reference one-spike sizes are 0.35 ΔF/F (EXC training) against 0.77–0.86 (GCaMP8), a ratio close to the generalist's over-count on GCaMP8. A session-level pooled scale, one per preparation from all neurons, is the untested next step. Self-calibration is dropped from the policies.

### 11.3 Burst calibration (C3b)

The deployed model under-counts spikes in bursts. Two count-preserving fine-tunes were tried, each at λ = 1 and 3, on the generalist and on the GCaMP8 bank: a window-count loss over 100 / 333 / 1000 ms, and a burst-vs-isolated ratio penalty using the N0 event definitions. Each used 3 seeds, leave-one-dataset-out for GCaMP8, the deployed topology, and was paired against the deployed bank [float-sim] (`results/c3b_summary.csv`).

| Native noise | Burst bias | Isolated count | Δr native | Δr averaged |
|---|---|---|---|---|
| Generalist, deployed | −0.238 | 1.17 | – | – |
| Generalist, window loss λ = 1 / 3 | −0.252 / −0.251 | 1.13 / 1.11 | −0.004 / −0.008 | −0.005 / −0.010 |
| Generalist, burst penalty λ = 1 / 3 | −0.310 / −0.357 | 0.81 / 0.73 | −0.005 / −0.008 | −0.001 / −0.003 |
| GCaMP8 bank, deployed | −0.022 | 1.29 | – | – |
| GCaMP8, window loss λ = 1 / 3 | +0.034 / +0.037 | 1.59 / 1.60 | −0.002 / −0.005 | −0.002 / −0.005 |
| GCaMP8, burst penalty λ = 1 / 3 | −0.043 / −0.076 | 1.41 / 1.31 | −0.001 / −0.001 | −0.002 / −0.004 |

- **Verdict: fail** for all eight combinations. The gate needs burst bias within ±10%, an isolated count between 0.9 and 1.1, and r losses of at most 0.005 (native) and 0.01 (averaged). Nothing was exported.
- Both losses moved the overall count scale, not the split between a burst and one large transient. The burst penalty narrowed the burst-to-isolated ratio gap from 0.76 vs 1.17 to 0.64 vs 0.73 by lowering every count.
- Counts also depend on the number format. At native noise the bit-exact deployed model counts 1.01 per isolated spike and −32% in bursts (the figures in section 15). Float gives 1.19 and −24%. The gate was evaluated in float, as specified.
- **Fixed-point re-check (fourth round, E0):** all candidates and their references re-run through the bit-exact model, same gate [fixed-sim] (`results/c3b_summary_fixed.csv`). In fixed point the deployed generalist reads 1.08 per isolated spike, inside the band, and −27% in bursts; the GCaMP8 bank reads 1.19 and −6%. The verdict does not change: all eight combinations fail. The closest is again the GCaMP8 burst penalty at λ = 3 (burst −0.099, Δr −0.001, isolated 1.25).

### 11.4 Session policies (C4)

- **Simulated sessions.** CASCADE has no mixed-population ground truth, so a session here is 20 held-out neurons drawn from different recordings. Each neuron's accuracy under each bank is looked up from the existing held-out evaluations; classifier scores come from one random 60 s window per neuron.
- **Scenarios:**
  - (0) EXC neurons;
  - (i) EXC plus 4 interneurons from one dataset, with the cell type known (i-a) or unknown (i-b);
  - (ii) one GCaMP8 dataset;
  - (iii) wrong indicator metadata: GCaMP8 recorded as GCaMP6 (iii-a), and EXC GCaMP6 recorded as GCaMP8 (iii-b);
  - (iv) drift.
- **Policies:**
  - P0: the generalist everywhere;
  - P1: metadata;
  - P2: P1 plus logged classifier warnings;
  - P3: P1 plus self-calibration, which is unavailable after C3;
  - P4: P1 plus the session indicator check, set to follow the classifier;
  - P5: P4 plus a noise-aware delay (generalist at d = 4 / 8 / 16, GCaMP8 bank at d = 2 / 4 / 8).
- **Cell type.** Following the brief's early-stop rule, P4 and P5 do not auto-assign cell type after C2 failed. Doing it anyway (row P4ct) gives the interneuron bank to 0–4% of unknown neurons and changes nothing.
- **Thresholds and statistics.** All thresholds come from calibration folds. Each figure is the median session r. Differences are paired against P1, with 95% intervals from 10,000 bootstrap replicates over cell groups [float-sim, held-out] (`results/c4_*.csv`).

| Scenario | Noise | P0 generalist | P1 metadata | P4 + indicator check | P5 + noise-aware delay | Banks P1 / P5 (max) |
|---|---|---|---|---|---|---|
| (0) EXC | native | 0.793 | 0.793 | 0.793 (0.000) | 0.783 (−0.010 [−0.052, +0.009]) | 1 / 2 |
| | ν = 8 | 0.576 | 0.576 | 0.576 (0.000) | 0.593 (+0.017 [−0.014, +0.078]) | 1 / 1 |
| (i-a) EXC + interneurons, type known | native | 0.777 | 0.781 | 0.781 (0.000) | 0.774 (−0.013 [−0.037, +0.004]) | 2 / 3 |
| | ν = 8 | 0.567 | 0.567 | 0.567 (0.000) | 0.585 (+0.029 [−0.001, +0.066]) | 2 / 2 |
| | mixed | 0.673 | 0.676 | 0.676 (0.000) | 0.680 (+0.003 [−0.010, +0.023]) | 2 / 4 |
| (i-b) the same, type unknown | native | 0.777 | 0.777 | 0.777 (0.000) | 0.763 (−0.014 [−0.042, +0.003]) | 1 / 2 |
| | ν = 8 | 0.567 | 0.567 | 0.567 (0.000) | 0.585 (+0.032 [+0.001, +0.067]) | 1 / 1 |
| (ii) GCaMP8 | native | 0.778 | 0.907 | 0.907 (0.000; 3% false flags) | 0.911 (+0.005 [+0.003, +0.008]) | 1 / 1 |
| | ν = 8 | 0.688 | 0.832 | 0.832 (0.000) | 0.832 (0.000) | 1 / 1 |
| (iii-a) GCaMP8 labelled GCaMP6 | native | 0.778 | 0.778 | 0.907 (+0.127 [+0.101, +0.147]) | 0.911 (+0.131 [+0.105, +0.152]) | 1 / 1 |
| | ν = 8 | 0.688 | 0.688 | 0.693 (0.000; 8% flagged) | 0.675 (−0.024 [−0.029, −0.017]) | 1 / 1 |
| | mixed | 0.730 | 0.730 | 0.839 (+0.122 [0.000, +0.150]) | 0.841 (+0.124 [−0.011, +0.152]) | 1 / 2 |
| (iii-b) EXC labelled GCaMP8 | native | 0.793 | 0.655 | 0.793 (+0.138 [+0.060, +0.256]) | 0.783 (+0.128 [+0.055, +0.233]) | 1 / 2 |
| | ν = 8 | 0.576 | 0.471 | 0.471 (0.000; 0% flagged) | 0.471 (0.000) | 1 / 1 |
| | mixed | 0.689 | 0.561 | 0.561 (0.000 [0.000, +0.126]) | 0.539 (−0.018 [−0.048, +0.140]) | 1 / 3 |

- **The indicator check works only at native noise.**
  - It flags 99–100% of mislabelled sessions at native noise; with added noise, 8–34% of GCaMP8-as-GCaMP6 sessions and none of the reverse.
  - It wrongly flags 3% of correctly labelled GCaMP8 sessions at native noise, against a 1% calibration target, and 0% elsewhere.
  - Per-neuron warnings fire on 2–17% of neurons in correctly labelled sessions, which is too often to act on per neuron.
- **Noise-aware delay buys +0.02 to +0.03 only at ν ≥ 4**, by waiting 533 ms (d = 16).
  - At native noise it loses about 0.01. With 14 validation groups per half, the choice between d = 4 and d = 16 is unstable.
  - In mixed-noise sessions it needs up to four banks at once, plus a shadow slot for any switch: five, against four slots.
- **Drift (iv):**
  - A noise step from native to ν = 8 is worth at most +0.011 [−0.001, +0.044] to P5 in the second half. This is a static upper bound without the switching transient.
  - Under gain steps of × 0.5 to × 2, self-calibration changes r by −0.015 to +0.005 (C3).
- **C3b banks inside P1** (descriptive): the burst-penalty generalist lowers the median per-neuron |bias| in EXC sessions by 39–46% at native noise. It failed its own count gate (section 11.3), so it is not used.

**Gates** (`results/c4_gates.csv`):

| Policy | 1. Matches P1 (≥ −0.01) when the metadata is right | 2. Recovers ≥ 50% of the mislabel loss (native and mixed noise) | 3. ≥ +0.02 r or ≥ 50% \|bias\| cut somewhere | Adopted |
|---|---|---|---|---|
| P4 | pass (worst 0.000) | fail: native 100% both ways; mixed noise 86% (iii-a) but 0% (iii-b) | pass, only through the mislabel scenarios | no |
| P5 | fail (−0.013, (i-a) native) | fail | pass (also +0.032 at ν = 8, (i-b)) | no |

**Recommended default: P2.** Banks come from metadata, as today. The session-level indicator check runs once at session start on the A53 and is logged, not acted on. P3 is unavailable because self-calibration failed.

What automatic assignment did not deliver:

- cell type cannot be read from traces across labs;
- a wrong indicator label is caught only at native noise;
- the delay choice by noise class adds latency and slots for a gain that appears only at high noise.

Every neuron keeps the 267 ms delay. The simulated sessions need at most 2 of the 4 slots.

### 11.5 Reconfiguration, updated

| Level | Used in the third round? | When |
|---|---|---|
| L0: bank map (SET_BANKMAP), per-neuron delay | bank map: yes, as before; per-neuron delay: no (P5 not adopted, all banks at 8 frames) | session start, from metadata |
| L1: bank prefetch into slots (LOAD_BANK), shadow slot | prefetch: yes, the session's banks from the library in DDR (at most 2 of 4 slots in the simulated sessions); shadow slot: not needed, because nothing changes banks mid-session under P2 | session start |
| L3: full reload | no: the kept classifier is 200 trees on the A53, so there is no FPGA meta-predictor | – |
| L2 / DFX | not needed. The mid-session meta-predictor swap that would need it (and the CORE license tier) does not arise. | – |

### 11.6 Board (C5)

Not run. C4 kept only P2, which is a host-side session check on the A53: no kernel, bank or slot change. Measuring its A53 time and the start-up path on the board needs the user's go-ahead (STOP rule). Until then, its cost is the desktop figure in section 11.1.

### 11.7 Limitations of the third round

- **Simulated mixed sessions.** Sessions combine neurons from different recordings and labs, and accuracy is looked up per neuron. All 20 EXC validation groups appear in every EXC session, so those sessions vary only through the bootstrap, the classifier windows and mixed noise.
- **Few datasets per category, from few labs:** 7 interneuron, 3 GCaMP8 and 2 spinal datasets. Every labelled dataset is a single class, which confounds class with lab and makes dataset shift, not the classifier, the limit (section 11.1).
- **Synthetic calibration changes.** Gain drift is a multiplication of ΔF/F, and noise drift is added white noise. The noise-step result for P5 is a static lookup without the switching transient.
- **Self-calibration coverage on noisy GCaMP6:** 0–1.5% of recordings are confident at ν ≥ 4. C3 used one noise seed.
- **Threshold transfer.** Thresholds set on calibration folds did not always hold out of sample: 3% false flags on GCaMP8 sessions against the 1% target.

## 12. Timing, statistics, disagreement and active sensing (fourth round)

The fourth round (`PROMPT_ENSEMBLE.md`) asked whether the spike-scale ambiguity of 30 Hz imaging can be resolved, and whether the system can tell when it is unsure. It tested five ideas against five hypotheses:

- timing (HE1);
- pooled statistics (HE2);
- disagreement among diverse experts (HE3);
- a learned second stage, "stacking" (HE4);
- active sensing with a hand-off to a fast-rate model (HE5).

All evidence is EXC validation and leave-one-dataset-out (or leave-one-category-out) on held-out datasets. The EXC test split was not used in this round.

### 12.1 Carry-overs (E0)

- **C3b in fixed point.** The count-preserving fine-tunes were re-run bit-exactly with the same gate. The verdict does not change: all eight fail (section 11.3).
  - In fixed point the deployed generalist reads 1.08 per isolated spike, inside the ±10% band; the float run's starting point of 1.19 was a format effect.
  - The closest candidate is again the GCaMP8 burst-penalty fine-tune: burst −0.099 and Δr −0.001 pass, but the isolated count is 1.25.
- **Number format and counts.** Added to section 4: r is robust to the format, but absolute counts shift by about 15% between float and fixed point.
- **133 ms GCaMP8 bank.** Now an optional library bank (`ref/golden/bank_library.json`, with its 4-frame delay for the host's output alignment). Fixed point matches float (−0.0004 at native noise), and C-sim passes on the deployed kernel (section 9, `docs/bank_assignment.md`).
- **Literature priors.** All are now checked against the preprint (section 8).
- **C5 (A53 timing of the P2 check).** Not run: board work was not approved.

### 12.2 Multi-rate data and the true scale (E1)

- **Rates.** 60 Hz, 120 Hz and native-rate versions exist for 15 datasets (`data/DATASETS.md`, "Frame rates"). They are downsampled only, and ν is kept per √Hz, so the same ν means twice the noise per frame at 120 Hz.
  - **120 Hz:** the fast indicators (XCaMP-Gf, GCaMP7f, GCaMP8f/m/s, DS33; 110–128 Hz native), EXC GCaMP6f/6s V1 (DS10–13, 141–180 Hz) and Cal-520 (DS03, 500 Hz).
  - **60 Hz:** additionally DS09, DS14, DS15 and DS16.
  - **Below 60 Hz:** no other interneuron dataset and no spinal dataset.
- **Pools.** Pools of 100 neurons are impossible (the largest dataset has 41 usable neurons). Pools of 20 exist only for DS11 and GCaMP8 DS30–32.
- **True one-spike size (the yardstick).**
  - The primary measure is the peak of the isolated-spike-triggered average (no other spike within ±500 ms) at each rate. 386 of 425 neurons have at least 5 isolated spikes at 30 Hz.
  - The secondary measure, a per-neuron kernel regression, agrees for the fast indicators (median log ratio −0.12 to +0.32).
  - It disagrees 1.8–10× for GCaMP6, whose supralinear response makes a burst's per-spike fluorescence much larger than a single spike's. For nonlinear indicators there is no single "spike scale".

| | 30 Hz | 120 Hz |
|---|---|---|
| Neurons (non-test) | 425 | 238 |
| With ≥ 5 isolated spikes | 386 | 225 |
| Isolated-spike peak, 120 Hz vs 30 Hz (fast indicators) | – | +13 to +42% |
| Kernel fit / isolated peak, median \|log ratio\| | 0.55 | 0.30 |

### 12.3 Estimating the scale from the trace (E2)

The estimators used only ΔF/F (`ml/e2_scale.py`, `results/e2_*`, `results/plots/e2_data_needed.png`, `e2_pools.png`) [float-sim]:

- (a) event clustering (C3's mixture fit);
- (b) fluctuation analysis (variance over mean, with an autocovariance extrapolation that removes white noise);
- (c) step counting (decay-corrected rises over 25 ms);
- (d) pooled versions of (a)–(c).

Error is measured against the true scale at the same rate.

| Fast indicators, native noise, 5 min | 30 Hz | 60 Hz | 120 Hz |
|---|---|---|---|
| (a) event clustering | 0.69 | 0.73 | 0.89 |
| (b) fluctuation analysis | 1.27 | 1.12 | 1.05 |
| (c) step counting | 0.39 | 0.31 | 0.48 |

Values are the median |log(estimate / true)| over confident neurons; 0.14 ≈ 15%. On EXC GCaMP6 every estimator's error is 1.3–2.0.

- **HE1 fails.** Step counting at ≥ 60 Hz from ≤ 2 minutes reaches at best 0.18 with 61% coverage (GCaMP8m, 120 Hz). Higher frame rates do not help: at a fixed ν the noise per frame grows with √rate, which cancels the resolved steps (GCaMP8m at 20 min: 0.15 at 30 Hz, 0.24 at 120 Hz). Added noise destroys every estimator (coverage 12–15% at ν ≥ 4).
- **Fluctuation analysis** over-estimates by e^1.5–2.0. The error grows with burstiness (Spearman with the Fano factor 0.36–0.43; median Fano 3.8), so the Poisson assumption fails.
- **HE2 fails** as defined (median over datasets of the pool error 0.57–2.3).
  - Within single datasets, pooled step counting at 30 Hz does reach 15% for GCaMP8m (pools of 5: 0.09; pools of 20: 0.03, against 0.20 per neuron) and GCaMP8s (pools of 5: 0.13). Elsewhere it does not.
  - Pooling removes estimator noise but not the estimator's offset from the isolated-spike scale, which differs by indicator.
- **Gain correction is not kept.** It was tested on the deployed generalist in fixed point.
  - The best configuration (pooled event clustering) cut median |bias| by 39%, and the oracle gain from the true scale by only 25%.
  - It helps only badly mis-scaled indicators: GCaMP8 bias +1.35 → +0.15, r +0.056; GCaMP7f/XCaMP-Gf +2.24 → −0.01, r +0.14. The GCaMP8 bank does this better (r 0.91, bias +0.01).
  - The oracle over-corrects GCaMP8 (−0.66) because the generalist's count calibration follows GCaMP6's burst responses, not its small single-spike size.

### 12.4 Disagreement as uncertainty (E3)

Sixteen ensembles of four experts each were tested (`ml/e3_disagree.py`, `results/e3_*`) [float-sim]:

- seeds, the control: the deployed recipe at four seeds;
- delays: SEP 2/4/8/16;
- groups: the generalist and the GCaMP8, interneuron and mixed banks, each the fold model that never saw the neuron's dataset;
- negative-correlation-trained ensembles at λ = 0.1, 0.3 and 1.

Outputs are aligned by target frame, on EXC validation and all held-out datasets.

| Large-error frames of the deployed model, held-out datasets | AUROC native | Averaged over noise | Latency |
|---|---|---|---|
| seeds (control) | 0.758 [0.733, 0.784] | 0.739 | 267 ms |
| delays | 0.783 | 0.762 | 533 ms |
| groups | 0.776 | 0.750 | 267 ms |
| NCL λ = 0.1 / 0.3 | 0.787 / 0.781 | 0.764 / 0.765 | 267 ms |
| NCL λ = 1 | **0.815** [0.791, 0.838] | 0.785 | 267 ms |

- **HE3 passes narrowly.** NCL λ = 1 beats the seed ensemble by 0.057 on frames at native noise, against the required 0.05. Averaged over noise the margin is 0.045.
  - Most of the signal is generic: any spread grows with the signal, so even seed-only disagreement reaches 0.76 (0.93 on EXC validation).
  - Diversity costs accuracy: λ = 1 experts average r 0.756 against 0.777 for seeds.
- **Disagreement does not find the bad neurons.** Spread in total counts vs a neuron's |bias| gives AUROC 0.41–0.61 on held-out data.

### 12.5 Stacking (E4)

A second stage reads the experts' output streams and estimates the rate at a decision delay D, the largest delay among the experts it uses. It is trained only on data its experts never saw. The 9 held-out units are five EXC-validation folds and four external categories (GCaMP8, GCaMP7f/XCaMP-Gf, interneurons, spinal); each stacker trains on the other eight. It is compared at matched delay with the best single expert at that delay (`ml/e4_stack.py`, `results/e4_*`) [float-sim, 3 seeds].

- **Attempt 1 (pre-registered): fail.** A small GRU stacker gains up to +0.016 r on external datasets (D = 6) but loses 0.01–0.04 on EXC validation. Its |bias| rises by 0.6–2.1, against a limit of +0.1.
  - The training-data |bias| is about 0.7 but the held-out |bias| 1.4–5.0, and 4,000 iterations do not change it.
  - An unconstrained second stage learns category-specific scaling and misapplies it on new labs.
- **Attempt 2 (requested by the user; protocol and primary variant fixed before running): pass.**
  - The stacker is constrained to a convex combination of the experts' aligned estimates (it cannot rescale). A GRU sets the weights from the outputs and disagreement features.
  - It beats the best single expert at matched delay in 4 of 14 comparisons, all delay ensembles, with |bias| unchanged (≤ +0.017).

| Delay ensemble, Δr vs best single expert at D | EXC validation | Held-out datasets |
|---|---|---|
| D = 6 (200 ms), gated convex stacker | +0.013 [+0.003, +0.023] | +0.018 [+0.016, +0.019] |
| D = 16 (533 ms), gated convex stacker | +0.018 [+0.016, +0.024] | +0.015 [+0.013, +0.018] |
| D = 6, plain average (baseline) | +0.022 [+0.000, +0.035] | +0.049 [+0.041, +0.052] |
| D = 16, plain average (baseline) | +0.023 | +0.035 |

- **What the pass means.**
  - It is a second attempt on the same held-out units, and the gate counts any of 14 comparisons. The EXC test split was not available to confirm it.
  - The disagreement features add +0.001 at most.
  - The learned weights transfer worse than equal weights (−0.012 to −0.021 on held-out datasets). The gain comes from combining experts with different look-ahead, so the method worth keeping is the plain average.
  - The groups, seeds and NCL ensembles do not pass in either attempt.
- **Practical result.** Averaging the generalist at delays 2, 4 and 6 frames (200 ms) beats the 6-frame model alone by +0.027 (EXC validation) and +0.042 (held-out datasets) [fixed-sim, seed 0].
  - Against the deployed model (267 ms, bit-exact), it is better on the held-out datasets: +0.015 at native noise, +0.039 averaged over noise.
  - It is not better on EXC validation: +0.002 [−0.007, +0.017] at native noise and −0.034 at ν = 8. The shorter delay loses at high noise (section 9).
  - It costs three hidden states per ROI (section 12.7). On GCaMP8 neurons the GCaMP8 bank stays far better (0.912 against 0.810).

### 12.6 Active sensing (E5)

The simulation used the fast indicators at 120 Hz: GCaMP8f/m/s, GCaMP7f and XCaMP-Gf, 136 neurons (`ml/e5_*`, `results/e5_*`, `docs/microscope_requirements.md`) [fixed-sim for the bound, float-sim otherwise].

- **The calibration gate cannot be reached, for two independent reasons.**
  - Even 20 minutes of continuous 120 Hz step counting puts at most 27–32% of GCaMP8m/s neurons, and no others, within 15% of the true scale.
  - Even the true per-neuron scale, applied as a gain to each neuron's metadata bank, cuts median count |bias| by only 19% (GCaMP8 30%, GCaMP7f/XCaMP 26%, EXC worse), against the 50% required.
- **Triggers** (budgets 2–10%, windows 2–10 s):
  - Every trigger calibrates 1–16% of neurons within 20 minutes.
  - Onset-triggered windows waste fewest windows: 23–54% contain no event, against 42–83% for random.
  - A microscope latency of 0–100 ms makes no measurable difference.
  - The statistical-uncertainty trigger is no better than random. The disagreement trigger (kept because HE3 passed) fails its gate: 7.1% calibrated, against 7.8% (statistical uncertainty) and 7.2% (random).
- **Hand-off after a switch (HE5) passes.** In the first 2 s after switching to 120 Hz, context forwarding beats a cold start by +0.051 [0.043, 0.057] at native noise (+0.050 at ν = 4). The forwarded inputs are the 30 Hz GCaMP8 bank's and the generalist's outputs. A rate-aware model that carries its state across the switch gains +0.047.
  - Neither beats simply staying at 30 Hz with the GCaMP8 bank (−0.003 to −0.013), and a 120 Hz model running continuously is no better than that bank.
  - Fast sampling bought no accuracy for GCaMP8 here.
- **Not modelled:** field-of-view loss when a raster scanner speeds up, motion, the real microscope control loop, and photobleaching.

### 12.7 Hardware (E6)

`docs/round4_hardware.md` has the design.

- **No kernel change is needed for the kept delay ensemble.** Each ROI takes 3 neuron slots, bank-mapped to the d = 2 / 4 / 6 banks and fed the same ΔF/F. The host averages the three outputs after aligning each by its bank's delay.
  - The banks are plain LOAD_BANK payloads in the deployed formats: 0 clipped weights, at most 9 of 21 accumulator integer bits, identical header constants.
  - A 24-neuron golden stream (6 ROIs × the generalist plus the three delay banks, on identical inputs) runs bit-exactly in C-sim on the deployed kernel: 0 output and 0 state mismatches.
- **Costs.**
  - Capacity falls to 19,114 ROIs, because the state memory, not compute, is the limit (section 7).
  - Input writes triple.
  - The averaging costs about 3.4 M operations/s on the A53 [analytic].
  - Three of the four bank slots are used, which leaves one for a specialist bank or the shadow slot.
- **Fixed point.** The averaged ensemble's r equals float within 0.0034 at every noise level (gate ≤ 0.01) [fixed-sim; EXC validation and all held-out datasets, five noise seeds]. Against the deployed model see section 12.5.
- **Paper items, not built:**
  - several passes per frame for fast sampling: possible for a static set of neurons by putting them first; a changing set would need a start offset and state moves;
  - the convex stacker: about 0.19 GMAC/s on the A53;
  - the disagreement flag: 4 slots per ROI.
- **Board work** (a run of the ensemble stream) waits for the user's go-ahead.

| Reconfiguration after the fourth round | Used? |
|---|---|
| L0 bank map | yes: 3 slots per ROI for the delay ensemble; specialist banks per ROI as before |
| L0 per-bank delay | yes, on the host: aligning the ensemble and the optional 133 ms GCaMP8 bank |
| L1 bank prefetch | yes, at session start; delay banks come from the library like any bank |
| Rate banks, passes per frame | no (active sensing not kept) |
| L3 full reload, L2 / DFX | no; DFX is still not needed |

### 12.8 Limitations of the fourth round

- **Few high-rate datasets.** Only 15 datasets reach 60 Hz, and the fast-indicator ones come from one lab's GCaMP7f/8 and XCaMP recordings. No interneuron dataset except DS33, and no spinal dataset, reaches 60 Hz.
- **The reference scale is a definition.** The isolated-spike-triggered peak disagrees 1.8–10× with a kernel fit for supralinear GCaMP6, and it depends on the frame rate. Estimator errors are relative to this yardstick.
- **Simulated microscope.** Fast windows are cut from the recorded high-rate data, with a fixed latency, no field-of-view loss and no motion.
- **Synthetic noise,** added per √Hz, and few labs per category.
- **Selection on the same held-out units.** E4's pass came on a second attempt on the same units, and the E4 compute cut reduced the folds to 9 units, leaving one dataset category out (stricter than one dataset). The EXC test split was not used, so no result of this round has an independent confirmation.
- **One noise realization** in E3–E5 frame-level analyses, five in E2's downstream and E6's fixed-point checks.

## 13. Overnight optimization (host data path, kernel v3, clock and power)

One unattended run on 2026-11-30 (`PROMPT_OVERNIGHT.md`; the morning report is `OVERNIGHT_REPORT.md`, the record is in `EXPERIMENTS.md` under O0 to O5). No weights and no number formats changed, so the accuracy numbers of sections 1 to 12 stand. Every board number below was taken from a run with 0 mismatches against the golden outputs.

**Host data path, no new bitstream [board]** (`sw/board/sagru_host2.cpp`, `results/overnight/o0_profile.csv`, `o1_host.csv`). At 57,344 neurons the frame time was mostly host copies: input write 547 us, kernel 919 us, output read 782 us.

- The output buffer is now mapped cacheable and invalidated from user space after each kernel call (782 -> 74 us); the input stays write-combining and is written as one prepared frame (547 -> 49 us; for the ensemble each ROI goes straight into its three slots, 217 -> 36 us).
- The host no longer busy-polls: it sleeps until 40 us before the kernel's known finish time, then polls. Host CPU per frame falls from 2.42 ms to 0.32 ms at the same latency, and the 50 ms real-time throttling stalls of long back-to-back runs disappear.
- Result, paced at 30 Hz: **end-to-end p99 2.30 -> 1.07 ms at 57,344 neurons**; delay ensemble (19,114 ROIs, including alignment and averaging) 2.32 -> 1.22 ms. The kernel was then 88% of the end-to-end time.
- Tried and not kept: cacheable input buffer (slower), hand-written NEON averaging (the compiler's is faster), in-place output processing (0.5%). Double buffering works (the buffer addresses can change per call) and raises back-to-back throughput to 1,027 frames/s, but doubles the latency; it is not used at 30 Hz.

**Kernel v3** (`hls/src/sagru_kernel.h`, compile-time flags; golden tag `h16d8relu_w12h12_v3`, `ref/export_v3.py`; testbench cfg 3 to 5; 17 new planted bugs, all caught).

| | v2 (sections 5 to 7) | v3 variant A, C = 4 | v3 variant A, C = 8 | Evidence |
|---|---|---|---|---|
| Timing at 250 MHz (WNS) | +0.054 ns | +0.044 ns | +0.028 ns | [post-impl] |
| LUT / DSP / BRAM36 / URAM | 26,329 / 288 / 27.5 / 42 | 26,928 / 288 / 29 / 42 | 31,377 / 480 / 21 / 42 | [post-impl] |
| Kernel time per frame, 57,344 neurons | 919 us | 919 us | **460 us** | [board] |
| End-to-end p50 / p99, new host program | 1,045 / 1,068 us | 1,044 / 1,069 us | **586 / 614 us** | [board] |
| Delay ensemble, 19,114 ROIs, latency p50 / p99 | 1,135 / 1,216 us | 1,134 / 1,208 us | **675 / 738 us** | [board] |
| SET_BANKMAP, RESET_STATE at 57,344 neurons | 1,915 us | 230 us (one cycle per neuron) | 230 us | [board] |
| Bank slots | 4 | 8 | 8 | [board] |
| Start offset (any contiguous subset per call) | no | yes; a 1,024-neuron map update takes 4.6 us | yes | [board] |
| Completion interrupt | not wired | wired (UIO) | wired | [board] |

- Variant A is bit-exact on the board (eight banks with shadow-slot prefetch; the stream at the top of the address range in up to three passes per frame; 21,600 outputs each; with polling and with the interrupt). The v2 register map and buffer layouts are unchanged, so the v2 host program runs on it as it is (tag `overnight-known-good-2`).
- **The interrupt is not the default.** Against the sleep-then-poll loop it saves 5% host CPU and adds 56 us to every frame (p99 1.16 against 1.07 ms): an interrupt wakes the host after the kernel has finished, the hybrid loop is awake before.
- **Variant B** (one input per ensemble ROI forwarded to its three slots; delay-aligned average computed on chip, one output per ROI, bit-identical to the host's) passes C-sim and runs bit-exact on the board at 200 MHz, where the on-chip combine cuts the ensemble latency by 12.5%, host CPU per frame by 70% and the bytes moved by 67%. **It missed timing at 250 MHz twice** (WNS -0.124 and -0.169 ns): its 96-bit history memory takes 53 BRAM36 and its unregistered cascade read is too slow. It was dropped by the run's two-failures rule; the fix (registered reads, or a smaller history memory) is the first open item.
- **Frame-boundary pipelining was not built:** all per-call overhead is 1.2 us of 919 us [board], so at most 0.14 us could be gained.
- **C = 8 recurrent columns per cycle** (the same source with `SG_C=8`; Phase 5 had set it aside on its HLS LUT estimate, which is three times the implemented size): 2 cycles per neuron instead of 4. Timing met at 250 MHz; 26.8% LUT, 38.5% DSP, 14.6% BRAM, 65.6% URAM [post-impl]. Bit-exact on the board: every earlier golden tag with the v2 host program, the v3 checks, and soak runs with every frame checked (2.4 billion outputs). **End-to-end p99 at 57,344 neurons is now 0.61 ms** (2.30 ms before this run), 1,580 frames/s back to back. This is the bitstream left on the board (`overnight-known-good-3`).
- **One 300 MHz attempt** (variant A, C = 4, from an IP synthesized for 3.333 ns) did not close: WNS -0.349 ns estimated after placement and physical optimization, with routing congestion at level 5 [post-impl, before routing]; the build was stopped after 1 h 46 min of routing without a routed result. Nothing from it was loaded; 250 MHz stays the clock.

**Clock and power [board]** (`results/overnight/o5_clock_*.csv`, `o5_clkscale*.csv`). The PL clock can be changed at run time with one sysfs write; nothing is rebuilt.

| Configuration, 57,344 neurons paced | Paced SOM power | End-to-end p99 | Host CPU per frame |
|---|---|---|---|
| C = 4, 250 MHz fixed | 3.67 W | 1.07 ms | 0.32 ms |
| C = 4, 100 MHz fixed | 3.43 W | 2.46 ms | 0.32 ms |
| C = 4, 25 MHz fixed | 3.32 W | 9.35 ms | 0.34 ms |
| C = 4, 250 MHz only while a frame runs, 10 MHz otherwise | 3.30 W | 1.07 ms | 0.99 ms |
| C = 8, 250 MHz fixed (as left on the board) | 3.78 W | 0.62 ms | 0.32 ms |
| C = 8, 250 MHz only while a frame runs, 10 MHz otherwise | **3.29 W** | **0.62 ms** | 0.98 ms |

- The power a slow clock saves is idle power, and the kernel works for under 1 ms of every 33.3 ms. Raising the clock 0.6 ms before each frame is due and lowering it after the outputs are read gives the 250 MHz latency at 10 to 13% less power; soak runs of 36,000 paced frames with every output checked had 0 mismatches. Each clock change takes 0.32 ms of host CPU through the kernel's clock framework, hence the higher CPU figure.
- The C = 8 kernel costs 0.11 W at a fixed 250 MHz (more logic on the clock) and nothing with per-frame scaling. With scaling it beats the start of the run on both axes: 0.62 ms and 3.29 W against 2.30 ms and 3.67 W.

**Capacity [fixed-sim]** (`results/overnight/o3_state9_summary.csv`). A 9-bit state `<9,1>` would pack 86,016 neurons into the same URAM. With the deployed weights it keeps the correlation (drop of the median r at most 0.006 averaged over noise levels) but moves the count calibration (median bias on EXC validation -0.07 -> +0.25). It failed the pre-registered gate; capacity stays at 57,344 neurons / 19,114 ensemble ROIs.

**Algorithm track [float-sim]**, one pre-registered attempt each (`results/overnight/o4_*.csv`):

- **Burst under-counting.** On EXC validation at native noise the deployed recipe counts -24% in bursts (float). Giving the model the neuron's true single-spike size as an input (an oracle) fixes the isolated-spike count (1.17 -> 1.02) and brings bursts to -14% [-24, +4]; a CNN with about 1 s of look-ahead reaches -15% only by counting everything higher (isolated 1.39). Neither reaches +-10%: part of the deficit is per-cell scale, none of it is look-ahead, and about -0.14 remains.
- **Windowed causal CNN** (48 frames back, 8 or 16 ahead) against the GRU at the same delay: no gain at high noise on EXC validation (+0.002 / -0.006 at nu 6 / 8 for d = 8), at 11 times the MACs. Gate failed. On held-out indicators it is ahead by 0.02 to 0.05 (description only).
- **GCaMP8 delay ensemble** (d = 4 / 6 / 8): +0.006 r against the single bank, below the +0.01 gate.

## 14. Parallel delays, physics-informed training and Bayesian baselines (physics run)

One offline run on 2026-11-30 and 2026-12-01 (`PROMPT_PHYSICS.md`, milestones R0 to R6; the full account is `PHYSICS_REPORT.md`, the record is in `EXPERIMENTS.md`). It asked whether three ideas work at all: several delays in parallel, physical knowledge in training, and Bayesian baselines. No board work, no change to the deployed model or banks, and the EXC test split was not used.

All numbers are [float-sim]: 3 seeds, EXC validation (28 cell groups) and the held-out datasets (265 cell groups), averaged over native noise and ν = 2, 4, 6, 8. A difference is the median over cell groups of the paired difference, with a 95% bootstrap interval. Every gate was written down before its comparison and tried once.

| ID | Question | Verdict | Key number |
|---|---|---|---|
| HR1 | Does mixing delays (d = 2/4/6) beat three averaged seeds of d = 6? | fail | +0.029 [+0.022, +0.033] on the held-out datasets, -0.016 [-0.033, 0.000] on EXC validation (needed +0.01 on both) |
| HR1b | Do five delays beat three? | fail | +0.001 on both sets |
| HR2 | Does one 28-unit model match the ensemble? | fail | -0.014 [-0.019, -0.010] on the held-out datasets (limit -0.005) |
| HR3 | Where does a fixed-lag Bayesian smoother stand? | description | at 267 ms: 0.05 to 0.06 below the GRU on EXC validation, 0.03 above it on the held-out datasets |
| HR4 | Does photon-like training noise help? | fail | the project's noise already is photon-like; against constant noise +0.001, against a shot-plus-read mixture -0.001 |
| HR5 | Does a reconstruction loss help generalization? | fail | -0.002 [-0.003, 0.000] on the held-out datasets |
| HR6 | Does the smoother's estimate help as a GRU input? | fail | +0.002 (d = 4) and -0.007 (d = 8) on EXC validation |
| HR7 | Do F₀ or the neuropil trace reduce the burst-count bias? | fail | F₀ input 12% larger, neuropil input 11% smaller (needed 25% smaller) |

**The delay curve** (`report/figures/phys_delay_curve.svg`; single models at d = 2 to 8 and 16, the ensembles and the smoother; table in `PHYSICS_REPORT.md`, section 2):

- On EXC validation, look-ahead pays only under noise: at native noise the median r is flat from d = 3 on (0.78 to 0.80); at ν = 8 it climbs from 0.37 (d = 2) to 0.59 (d = 16).
- On the held-out datasets the GRU's curve is flat at every noise level (0.65 to 0.68 averaged over noise for d = 2 to 16).

**What it means for the design:**

- **Nothing changes in the deployed model.** No idea passed its gate, and every candidate that would have needed a 12-bit re-check failed in float first. A reference run of the d = 2/4/6 ensemble and the single d = 6 and d = 8 models in the deployed number formats differs from float by a median of at most 0.001 in r per cell group, and by up to 0.005 in the median over cell groups [fixed-sim].
- **The delay ensemble of section 12 is a tool for data unlike the training set.** Against one d = 6 model it gains +0.048 on the held-out datasets, of which +0.018 is plain averaging, and nothing on EXC validation (-0.0003 [-0.019, +0.011]). Under noise its short-delay members hold it back on the training family. Section 12's native-noise figures stand (with 3 seeds: +0.027 and +0.059).
- **Plain seed averaging gains on both sets, and the gain is small:** +0.010 and +0.018 at d = 6; at the deployed d = 8, +0.007 and +0.009 (described after the fact). It fits the kernel as three bank slots and costs two thirds of the ROI capacity. A single 28-unit model gains about as much at d = 6 (+0.006 and +0.026) for 2.9 times the multiplies, and needs a wider recurrent array.
- **A self-calibrating smoother beats the generalist GRU on indicators it has not seen** (DS28 to DS33: +0.054 [+0.043, +0.062] with family parameters, +0.079 [+0.067, +0.100] self-calibrated, at d = 8) and loses on indicators it has seen (-0.012 and -0.032). A bank trained on the indicator still beats both (section 8). Feeding its estimate to the GRU does not transfer the advantage: the two-input GRU stays 0.03 below the smoother alone on the held-out datasets.
- **The smoother is not plausible on this FPGA** [analytic]: 12,000 to 91,000 multiplies per neuron per frame against the GRU's 864, and 50 to 383 kbit of state against 192 bits, which is room for 30 to 240 neurons on the 42 URAM in use.
- **F₀ predicts a cell's spike size within an indicator** (Spearman's ρ -0.5 to -0.9 in the four datasets with enough cells; log-log slope about -0.8) [descriptive]. As an extra input trained across indicator variants it did not help; its use as a per-cell calibration input inside an indicator-specific bank is untested.

**Note: d = 5 (167 ms) at high noise** (a later offline run, 2026-12-01; `PROMPT_D5.md`, `D5_REPORT.md`). d = 5 (167 ms) does not reach 90% of the maximum at the highest noise; the limit is information. The target was median r >= 0.534 at nu = 8 on EXC validation (90% of the 16-unit d = 16 model's 0.593); the 16-unit d = 5 model has 0.484. All four pre-registered tests failed [float-sim unless stated]:

- **No hardware limit (HQ1):** GRU 128, GRU 256, GRU 128 + 128 and a dilated causal CNN (58 to 229 times the multiplies) reach 0.498 to 0.509; the best is 85.8% of the maximum. The same two-layer model at d = 16 reaches 0.630, so capacity worth +0.04 with 16 frames of look-ahead is worth about +0.01 with 5.
- **Sized for the FPGA (HQ2):** the best feasible model, GRU 48, reaches 0.509 at nu = 8 in 12-bit fixed point [fixed-sim]. It would cost 7,200 multiplies per neuron-frame, 69% of the DSPs and a kernel with its state in DDR [analytic]. It is not a bank on the existing kernel.
- **High-noise training (HQ3)** gains +0.004 (weighted loss) and +0.002 (routed specialist). **Distillation from the d = 16 teacher (HQ4)** gains +0.003. Each gate needed +0.02.
- **Context:** the smoother at lag 5 is below the GRU on EXC validation (-0.02 at nu = 8). The GCaMP8 bank at d = 5 is within 0.007 of the 267 ms bank at nu = 8 on held-out GCaMP8 cells (+0.005 native, -0.000 averaged), so for fast indicators 167 ms costs almost nothing.

Nothing changes in the deployed model, banks or kernel.

## 15. Limitations and threats to validity

- **Selection on validation.** Model and format choices used the same 28 validation groups, which favours the selected options by an unmeasured amount.
  - The test split (28 other groups) was used once, and it keeps the validation ranking: the GRU is level with or ahead of the CNN at native noise and trails it in the noise-averaged score (by 0.018 on test, 0.013 on validation).
  - Absolute values differ between the splits (native r 0.827 on test, 0.794 on validation), so they describe these groups, not a population.
- **Synthetic noise and drift.** Noise is added white noise, and the drift scenarios are synthetic. Most CASCADE recordings have low, stationary native noise.
- **Resolution.** One median over 28 groups resolves differences of about 0.005 to 0.01, and several reported gains are at that level.
- **Measurement conditions.**
  - The first bitstream was timed while Ubuntu's automatic update ran (load about 2), with the host on a dedicated real-time core.
  - The second bitstream, the power and the test-split runs used an idle, freshly booted board.
  - Power is SOM-level, so it includes the PS, the DDR and the idle Ubuntu desktop.
- **L2.** It was measured with AMD's example partitions (about half the device each), not with a partition sized for this design, and only as the PCAP write; the dfx-mgr path is not measured.
- **RTL correctness rests on the board**, because co-simulation does not run for this kernel. The board covers this with three checks:
  - every command and the shadow-bank scenario on the golden stream (N = 24);
  - 41.5 million benchmark outputs per bitstream at up to 57,344 neurons per frame (neurons with a fixed bank);
  - 22.4 million test-split outputs.
- **ReLU dead starts.** ReLU training sometimes dies; the reported ReLU rows are survivors after restarts.
- **Interneuron spike counts are unreliable.** With the interneuron bank, bias scatters from −0.5 to +2.1 between held-out datasets (section 8). Use interneuron outputs as relative rates (correlation), not as spike counts.
- **Bursts are under-counted, even in-distribution.** On EXC validation the deployed model counts about 32% fewer spikes than are present in bursts (N0: bursts of 3 or more spikes within 100 ms), while isolated spikes are counted correctly (1.01) [fixed-sim, native noise]. Rates during high-frequency firing are therefore biased low. In float the same model counts 1.19 per isolated spike and −24% in bursts, so absolute counts also depend on the number format. Count-preserving fine-tunes did not fix the burst bias (section 11.3).
- **Follow-up data.** The held-out indicator and cell-type datasets are few (2 to 7 per group) and come from a handful of labs. Leave-one-dataset-out removes training on the evaluated recordings, but the groups were chosen after seeing N0. The GCaMP7f-only bank rests on 4 test cell groups. The EXC test split has now been used twice; the second use only evaluated families fixed on validation.

## 16. Open items and next steps

1. **DFX through dfx-mgr is not measured.**
   - On this board's dfx-mgr 2023.1 the daemon crashed once, and a second attempt hung the board until a power cycle (section 6).
   - It is not needed for this design (L2 does not pay). If wanted, measure it on a freshly booted board with only AMD's example installed, with the package installed through apt rather than copied.
2. **Not done, by choice:**
   - Kria-PYNQ (needs the user's go-ahead);
   - the AXI DMA system for the stream variant;
   - (interrupt-driven completion: done in section 13; the sleep-then-poll loop turned out better);
   - K2 fitting through a shared update stage;
   - the co-simulation root cause.
3. **Possible improvements:**
   - (Done in section 13: the nmap port is 128 bits wide in kernel v3, one cycle per neuron.)
   - (Done in section 13 on the host side: the copies fell from 1.33 ms to 0.13 ms; the kernel was then 88% of the frame time.)
   - **To hold more neurons**, the state must drop to 144 bits or fewer per neuron. URAM rows are 72 bits wide: the deployed 16 × 12 bits = 192 bits needs 3 URAM columns, and a 10-bit state (160 bits) still needs 3, so `<10,1>` gains nothing. A 9-bit state, or H = 8, needs 2 columns, i.e. 86,016 neurons in the same 42 URAM. A 9-bit state was not evaluated for accuracy (8-bit lost 0.01 to 0.03).
   - **Follow-up candidates:**
     - per-variant GCaMP8 banks, for the 8s calibration (section 8);
     - a GCaMP7f bank, if more GCaMP7f ground truth becomes available.
   - **Third-round candidates (section 11):**
     - C5 for P2: time the session indicator check on the A53 and log it at session start. This needs the go-ahead for board work.
     - Session-level self-calibration: estimate one scale per preparation from all neurons instead of per neuron. C3 showed that the scale carries the right signal on GCaMP8, but single neurons give too few isolated events.
     - A pre-registered test of a per-neuron count-bias objective for the generalist. The burst-penalty fine-tune lowered per-neuron |bias| in C4's sessions, although it failed the burst / isolated count gate.
   - **Fourth-round candidates (section 12):**
     - Confirm the delay-ensemble result on independent data. HE4 passed only on a second attempt on the same held-out units. A confirmatory run on the EXC test split would be its third use and needs the user's decision.
     - Run the delay-ensemble golden stream on the board (needs the go-ahead), then a host implementation of the averaging.
     - Recover the ROI capacity the ensemble costs (3 states per ROI): a 9-bit state, or H = 8.
     - A GCaMP8 delay ensemble, if GCaMP8 banks at short delays can be made to hold (the 2-frame one failed).

4. **After the overnight run (section 13):**
   - Variant B at 250 MHz: registered reads for the ensemble history memory, or a smaller history memory, then one more implementation. Its functions are verified; only timing is missing.
   - The kernel is 79% of the frame time again with C = 8. C = 16 (one cycle per neuron) would need about 960 DSP, over the 70% budget; a faster clock is the other route (the one 300 MHz attempt of this run was 0.35 ns short after placement, so it needs design changes, not a retry).
   - Per-frame clock scaling without the firmware call: write the PL clock divider directly (needs the user's go-ahead); this would remove its 0.67 ms of host CPU per frame.
   - A 9-bit state needs a fine-tune with the 9-bit state in the loop to keep the count calibration; pre-register it before trying.
   - Per-cell spike size as a model input (estimated, not oracle), and a windowed model for cross-indicator generalization: both are hypotheses from the overnight algorithm track, not results.
   - Earlier items the run closed: the delay ensemble runs bit-exact on the board at 19,114 ROIs; the GCaMP8 delay ensemble was tested (+0.006 r, not worth three slots).
5. **After the physics run (section 14):** F₀ as a per-cell calibration input inside an indicator-specific bank; a confirmation of the neuropil input's lower count error (one unregistered observation); the smoother's output as a training target for a bank on an indicator without ground truth; a coarser-grid smoother on the host. All are hypotheses, not results; the list is in `PLAN.md`.
6. **After the d = 5 run (note at the end of section 14):** none of its models is proposed. A shorter delay is plausible only per indicator: the GCaMP8 bank at d = 5 is within 0.007 of the 267 ms bank. A d = 5 GCaMP8 bank in the library, like the d = 4 one, is a user decision.
6. **After the GPU run (`GPU_REPORT.md`):** three designs are built, meet timing at 250 MHz [post-impl], and are unverified on the board (the two-lane kernel, timing met at 250 MHz with +0.002 ns; the doorbell kernel with clock gate and fused readout, +0.108 ns; the DDR state cache without the clock gate, +0.124 ns). The list of what is left is in `PLAN.md`.

## 17. Reproduction
```
# environment: Python venv (env/requirements.txt), Vitis/Vivado 2026.2 with a Basic license, KV260 with Kria Ubuntu 22.04
python data/...                                    # data pipeline: data/DATASETS.md, EXPERIMENTS.md Phase 1
python ml/sweep.py <grid>; python ml/eval.py ...   # Phase 2 models, five-seed evaluation
python ml/spec_run.py base|shared <seed>; python ml/switch.py ...; python ml/policy.py ...   # Phase 3
python ref/ptq.py <ckpt> --tag ...; python ref/act_compare.py <ckpt> --tag ...                # Phase 4
python ref/export_golden.py h16d8relu_w12h12 "w12,h12" S0_s0.pt S2b_low_s0.pt S2b_mid_s0.pt S2b_high_s0.pt
python hls/scripts/board_csim.py --local --kernel top --defines SG_C=4 SG_NMAX=64   # bit-exact C-sim (or on the KV260 without --local)
python hls/scripts/board_mutants.py --local         # planted-bug test
python hls/scripts/synth_kernel.py --name k1_c4_n57344 --defines SG_C=4 SG_NMAX=57344 [--steps csim synth package --extra package.output.format=ip_catalog]
vivado -mode batch -source hw/vivado/create_bd.tcl -tclargs <ip_repo> <out_dir> 250 xilinx.com:kv260_som:part0:1.4 8 Performance_ExplorePostRoutePhysOpt
dtc -@ -O dtb -o sagru.dtbo hw/overlay/sagru.dtso   # app folder /lib/firmware/xilinx/sagru: sagru.bit.bin, sagru.dtbo, shell.json
python sw/board/deploy.py --bit <sagru.bit.bin>        # u-dma-buf for the running kernel, bitstream, host build, verify
python sw/board/run_board_bench.py --label <label> --rt; python sw/board/measure_power.py
# the two measured bitstreams (sections 7 and 13): exact sources, md5 and commands in hw/builds/README.md; full reproduction path in REPRODUCE.md
python hls/scripts/synth_kernel.py --name ip_k1_c4_n57344_wide --defines SG_C=4 SG_NMAX=57344 --steps csim synth package --extra package.output.format=ip_catalog   # burst build, from hw/builds/k1_c4_burst_250mhz
vivado -mode batch -source hw/vivado/create_bd.tcl -tclargs <ip>/comp/hls/impl/ip <out_dir> 250 xilinx.com:kv260_som:part0:1.4 8 Performance_ExplorePostRoutePhysOpt   # -> md5 d789a468 (2.32 ms; r 0.827 on the board)
python hls/scripts/synth_kernel.py --name ip_v3a_c8_n57344_300 --tag h16d8relu_w12h12_v3 --defines SG_C=8 SG_NMAX=57344 SG_V3_OFFSET SG_V3_WIDEMAP --clock-ns 3.333 --steps csim synth package --extra package.output.format=ip_catalog   # v3 C = 8, from hw/builds/v3a_c8_250mhz
vivado -mode batch -source hw/vivado/create_bd.tcl -tclargs <ip>/comp/hls/impl/ip <out_dir> 250 xilinx.com:kv260_som:part0:1.4 6 Performance_ExplorePostRoutePhysOpt 1   # -> md5 40be675e (0.61 ms)
python sw/board/deploy_v3.py --bit <sagru.bit.bin> --mhz 250   # overlay hw/overlay/sagru_v3.dtso compiled on the board, earlier golden tags re-verified
sudo taskset -c 3 chrt -f 50 ./sagru_host2 prof 0xA0000000 golden h16d8relu_w12h12 57344 900 1 c8_single_paced_hybrid hdr=1,cfg=o1,v3=1,cyc=2   # on the board: the 0.61 ms row
python sw/board/measure_l3.py --app sagru --bit /lib/firmware/xilinx/sagru/sagru.bit.bin --label sagru; python sw/board/measure_dfx.py
python ref/final_test.py; python ref/board_test.py export|run-board|score      # test split, once
python hls/scripts/reconfig_model.py; python hls/scripts/plot_phase6.py; python hls/scripts/plot_phase5.py; python sw/board/plot_phase7.py
# follow-up (PROMPT_FOLLOWUP.md)
python ml/n0_eval.py; python ml/n0_summary.py; <venv_baselines>/python ml/n0_baselines.py     # N0 (baselines: TF + tf-keras + oasis-deconv venv)
python ml/n1_banks.py --generalist; python ml/n1_banks.py --group gcamp8|interneurons|spinal|gcamp7f; python ml/n1_summary.py
python ml/n1_fixed.py gcamp8:a interneurons:b spinal:b; python ml/n1_banks.py --group <g> --variants <v> --seeds 0 --final
python ref/export_banks_n1.py h16d8relu_w12h12_n1 <gcamp8.pt>:gcamp8 <interneurons.pt>:interneurons <spinal.pt>:spinal
python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_n1 --defines SG_C=4 SG_NMAX=64
python ml/n2_multihead.py --sep8 --variants sep16 mh_eq mh_short sep2 sep4 distself_a3 distself_a5 distself_a7 distsep_a3 distsep_a5 distsep_a7 curr mh_d0; python ml/n2_summary.py
python ml/n5_test.py                                   # second use of the EXC test split, once
python ml/plot_n1.py; python ml/plot_n2.py
# third round (PROMPT_META.md); the EXC test split is not used
python ml/c1_features.py; python ml/c2_ladder.py; python ml/c2_balanced_check.py; python ml/c2_session.py; python ml/plot_c2.py   # C1, C2
python ml/c3_selfcal.py                                                                                  # C3
python ml/c3b_counts.py --target generalist|gcamp8 --lam 1 3 [--loss cnt|bur]; python ml/c3b_summary.py   # C3b
python ml/c4_calpred.py; python ml/c4_policy.py --boot 10000                                             # C4
# fourth round (PROMPT_ENSEMBLE.md); the EXC test split is not used
python ml/e0_c3b_fixed.py --part generalist DS30 DS31 DS32; python ml/c3b_summary.py --fixed               # E0: C3b in fixed point
python ml/n1_banks.py --group gcamp8 --variants a --seeds 0 --final --delay 4; python ml/n1_fixed.py gcamp8_d4:a   # E0: 133 ms bank
python data/preprocess_rates.py --gt <Ground_truth> --proc30 <processed> --out <processed_120> --rate 120 (and 60, native)
python ml/e1_truescale.py                                                                                    # E1
python ml/e2_scale.py --rates 30 60 120 native; python ml/e2_scale.py --pools; python ml/e2_summary.py; python ml/e2_downstream.py
python ml/n2_multihead.py --variants sep6 --seeds 0 1 2; python ml/e3_ncl.py; python ml/e3_disagree.py; python ml/e3_summary.py
python ml/e4_stack.py --ensembles <...>; python ml/e4_stack.py --arch cvx --ensembles <...>; python ml/e4_summary.py   # E4 attempts 1, 2
python ml/e5_bound.py; python ml/e5_triggers.py; python ml/e5_handoff.py                                    # E5
python ref/export_delay_ensemble.py h16d8relu_w12h12_e6; python hls/scripts/board_csim.py --local --kernel top --tag h16d8relu_w12h12_e6 --defines SG_C=4 SG_NMAX=64
python ml/e6_ensemble.py                                                                                     # E6 fixed point
# physics run (PROMPT_PHYSICS.md); the EXC test split is not used
python data/audit_fields.py; python data/preprocess_extras.py; python ml/r_kernels.py; python ml/r5_f0_check.py   # R0, R5 first check
python ml/r_smoother_test.py; python ml/r1_bayes.py --sets val; python ml/r1_bayes.py --sets external --seeds 1 --cal-frames 2700 --out results/r1_bayes_external.csv.gz
<venv_baselines>/python ml/r1_oasis.py                                                                       # R1
python ml/r_run.py sep5 sep7 sep6x h28 h48 base8 base4 const8 mix8 rec8g_0.1; python ml/r_eval.py r2; python ml/r_eval.py r3a; python ml/r_eval.py r3b --names rec8g_0.1:8   # R2, R3
python ml/r4_bayes_input.py prepare; python ml/r_run.py bay4 bay8 prep4 prep8                                # R4
python ml/r4_bayes_input.py eval --sets val --out results/r_eval_r4_val.csv.gz; python ml/r4_bayes_input.py eval --sets external --out results/r_eval_r4_ext.csv.gz
python ml/r_eval.py names --names prep4:4 prep8:8 --out results/r_eval_r4prep.csv.gz; python ml/r_eval.py post
python ml/r5_extras.py train; python ml/r5_extras.py eval; python ml/r5_posthoc.py                           # R5
python ml/r_summary.py all; python ml/r_plot.py; python report/figures/render_png.py phys_delay_curve
# d = 5 run (PROMPT_D5.md); the EXC test split is not used
python ml/q_cost.py; python ml/q_run.py g16; python ml/q_eval.py g16d5:5 sep16:16 --out results/q_eval_q0.csv.gz            # Q0
python ml/q_run.py --stage A <model>:lr=<lr> ... --seeds 0; python ml/q_eval.py <model>d5_lr<lr>:5 ... --stage A --seeds 0 --levels native 8 --out results/q_eval_stagea.csv.gz
python ml/q_run.py g256:lr=5e-3 gg128:lr=2e-3 g128:lr=5e-3 tcn64:lr=1e-3 gg128:lr=2e-3:d=16; python ml/q_eval.py <variants> --batch 16 --out results/q_eval_q2*.csv.gz   # Q2
python ml/q_run.py g32 g48 g64 gg32; python ml/q_eval.py g32d5:5 g48d5:5 g64d5:5 gg32d5:5 avg3:g32d5:5 avg3:g48d5:5 --out results/q_eval_q3.csv.gz
python ml/q_fixed.py ranges g16d5 g32d5 g48d5; python ml/q_fixed.py eval sep5 g32d5 g48d5 --avg3 g32d5 g48d5 --procs 3          # Q3
python ml/q_router.py; python ml/q_run.py g48:hi=1 g48:spec=1 g48:teach=gg128d16_lr2e-3                                         # Q4, Q5
python ml/q_eval.py g48d5_hi:5 route:g48d5_spec:g48d5:5 g48d5_spec:5 --theta 5.0698 --out results/q_eval_q4.csv.gz; python ml/q_eval.py g48d5_tgg128d16_lr2e-3:5 --out results/q_eval_q5.csv.gz
python ml/n1_banks.py --group gcamp8 --variants a --delay 5; python ml/q_summary.py all
```

Lab notebook with every command, result file and decision: `EXPERIMENTS.md`. Plan and status: `PLAN.md`. Toolchain: `env/TOOLCHAIN_REPORT.md`; board set-up: `env/BOARD_SETUP.md`. Test split: `data/splits.json` (the 28 test cell groups also in `data/test_cell_groups.txt`).
