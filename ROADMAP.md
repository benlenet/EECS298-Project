# Roadmap

Condensed from the research guide (Nov 2, 2026). Each step has an exit check: don't start the next step until it passes. Every number in the paper must come from a logged run; tag the repo before writing results.

| Proposal claim | Evidence | Steps |
|---|---|---|
| A compact causal GRU predicts spike rates well | Pearson correlation vs. ground truth on held-out neurons, per noise bin | 2–3 |
| Fixed-point HLS keeps that accuracy | Float → fixed correlation drop; bit-exact C-sim / co-sim / board vs. reference | 4–5 |
| The board returns every rate soon after each frame, lower than CPU and Arm. SA-GRU: 0.61 ms p99 at 57,344 neurons, r 0.827 ([kv260/](kv260/), measured on the board) | Per-frame latency (p50 / p99, end to end and kernel only) vs. N, against the desktop GRU, the Arm GRU and OASIS at the same N; resources | 6–8 |

## Steps

| # | Step | Weeks | Lead | Support | Code | Exit check |
|---|---|---|---|---|---|---|
| 0 | Toolchain | 5 | All | — | [VERSIONS.md](VERSIONS.md) | Everyone trains a toy model, synthesizes a toy kernel, runs a bitstream on the board |
| 1 | Literature + bibliography | 5 | Aidan | All | [paper/](paper/) | Paper compiles with every citation resolved; one notes page per paper |
| 2 | Data pipeline | 5–6 | Aidan | Ben | [data/](data/) | Plot of 3 test neurons (one per noise bin); `manifest.csv` with every neuron's split |
| 2.5 | Architecture selection (side track) | 7 | — | — | [below](#step-25-architecture-selection) | Speed-up table for every cell; smallest passing H per cell; one cell chosen for HLS by Mon Nov 30 under the winner rule |
| 3 | Float GRU + sweep H ∈ {8, 16, 32, 64} | 6 | Aidan | Yue | [train/](train/) | H × noise-bin table of median correlation (3 seeds, mean ± std); H chosen on validation by the knee rule (`python -m train.knee`) |
| 4 | Quantize + bit-exact reference | 6–7 | Yue / Aidan | Ben | [quant/](quant/), [hls/include/gru_ref.h](hls/include/gru_ref.h) | Format → correlation table, including 3-segment PWL activations and weights narrower than activations (e.g. 10-bit); float vs. fixed drop on the bit-exact reference under the pass rule (`python -m quant.accuracy --ladder`; hypothesis: 16-bit + LUTs passes) |
| 5 | HLS kernel | 7 | Ben | Yue | [hls/](hls/) | Zero co-sim mismatches on all test neurons; synthesis report with latency per frame and II |
| 6 | Design space | 7–8 | Ben | Yue | [hls/](hls/) | Pareto plot of per-frame latency at N = 1,000 vs. DSPs (colored by W) from post-implementation numbers; one chosen design |
| 7 | KV260 integration | 8 | Areeb | Ben | [hw/](hw/), [host/](host/) | Board outputs bit-exact; per-frame latency p50 / p99 vs. N, end to end and kernel only, logged |
| 8 | CPU / Arm baselines | 8 | Areeb | Ben | [bench/](bench/) | [L] and [Y] filled in, each traceable to a script and a log; OASIS accuracy on the same test neurons (`python -m bench.oasis_baseline`) and CPU throughput |
| 10 | Paper + slides | 9–10 | All | Areeb (slides) | [paper/](paper/) | Two rehearsals |

## Fixed choices (change only with a note here)

**Presented model (decided Dec 7, after every result below was in).** The paper and slides present **SA-GRU** ([kv260/](kv260/)), and its code and results are the source of truth for the headline. Its protocol is its own and replaces the ones below for every headline number: the 18 excitatory CASCADE datasets (DS03–DS20, 202 neurons) at 30 Hz, its own train / validation / test split, an output delay of 8 frames (267 ms), a target smoothed with σ = 50 ms, 12-bit weights and state, and median r over cell groups ([kv260/report/DESIGN_REPORT.md](kv260/report/DESIGN_REPORT.md), sections 1–4). The 30 Hz and native-rate results below stay as supporting studies (cell screening, H sweep, fixed-point margins, CASCADE lookahead). Their numbers are not on SA-GRU's protocol and must not sit beside its numbers as if they were.

**Protocol change (decided Nov 29, before any native-rate selection results).** The accuracy results move to Yue's native-rate setup ([bench/native_cnn_gru.md](bench/native_cnn_gru.md)); the 30 Hz choices below stay as the record of the earlier protocol and still define the HLS test vectors.

- Data: **all 503 CASCADE source neurons** (1,788 recordings) at each recording's **native sample rate** (2.5–500 Hz, median 122 Hz), `data/processed/cascade_native_real_grouped.npz` from `python -m data.native`. Noise bins are the 30 Hz pipeline's terciles (168 / 167 / 168).
- Split: Yue's five noise-stratified source-neuron folds (fold seed 73). **Fold 5 (100 neurons: 33 low / 34 medium / 33 high) is the test fold**, scored once at the end; every choice is made by 4-fold CV over folds 1–4 ([bench/native_grid.py](bench/native_grid.py)).
- Score: Pearson correlation per recording, averaged over a neuron's recordings, **median across neurons per noise bin at the 100 ms reporting budget** (the prediction available at t + 100 ms against the target rate at t; the same 100 ms as the 30 Hz D = 3). 0 and 200 ms are reported beside it. A constant prediction scores 0.
- Selection: smallest model (MACs per neuron-step) within 0.01 of the best CV median in every bin; grid over cell (GRU, CNN-GRU) × H {16, 32, 64} × loss recipe × training length × training target delay at 1 seed, then 3 seeds for the top 2. Fixed point: the 30 Hz pass rule on a CV fold's held-out neurons ([quant/native_fixed.py](quant/native_fixed.py)).
- Selection fallback (added Nov 29 after the 1-seed grid, before any seed or test results): no config came within 0.01 of the best in every bin, because the best low-noise score (0.414, `gru_H32_mse_s10000_d100`) belongs to a model 0.06–0.07 behind in the other bins. The top 2 are instead ranked by their worst shortfall from the per-bin best (minimax): `gru_H64_wnmse_s10000_d0` (0.013) and `cnn-gru_k5c8_H64_wnmse_s10000_d0` (0.015). After 3 seeds, the same rule picks between them, and the smaller model wins if their worst shortfalls are within 0.01 of each other. **Result:** `gru_H64_wnmse_s10000_d0`. Its 3-seed CV is 0.726 overall (seed std 0.006): low 0.397, medium 0.716, high 0.825. The CNN-GRU collapsed to a constant output in 4 of its 12 CV runs (seed 1 on fold 2, seed 2 on folds 2–4) and fell to 0.442. Conv size was not swept, because the winner has no conv. **Test fold 5** (scored once, 3 seeds): 0.708 overall at 100 ms (seed std 0.009) against 0.552 for raw ΔF/F. By bin: low 0.457 vs 0.505, medium 0.737 vs 0.541, high 0.839 vs 0.680. The low bin is mostly neurons sampled below 40 Hz, where the model ties raw ΔF/F (0.424 vs 0.438). At 40 Hz and above it scores 0.811 against 0.644 ([tables/native_test.md](tables/native_test.md)). 16-bit fixed point passes with the 30 Hz formats unchanged: the largest drop on CV fold 1 is 0.0006 ([tables/fixed_point.md](tables/fixed_point.md)). Hardware cost: H = 64 is about 15× the GRU H = 16 MACs. On the built kernel's 55 DSPs the cost model gives 235 cycles per neuron, 0.94 ms at 1,000 neurons, against 0.39 ms measured on the desktop CPU (8 threads). One gate row per cycle (about 200 DSPs) gives 0.26 ms.
- Follow-ups (declared Nov 29, before any of these runs): (a) GRU H = 16 and H = 32 (normalized MSE, 10k steps, no delay) get 3 CV seeds and one test score each. These test scores are **reported only**, for the accuracy-vs-hardware trade-off, and change no choice. (b) The winner trained for 20k and 40k steps, 3 seeds, **CV only**. A gain goes to the deck's next-steps slide; the chosen model and its test score stay as above. (c) Bootstrap confidence intervals over test neurons for the model minus raw ΔF/F. **Outcomes (Nov 30):** (a) CV 0.699 / 0.714 / 0.726 and test 0.654 / 0.660 / 0.708 for H = 16 / 32 / 64. On test, H = 64 leads H = 16 by 0.05; CV showed 0.027. (b) 20k and 40k steps leave the overall CV flat (0.722) but lift the low-noise bin from 0.397 to 0.439 and 0.488 (raw ΔF/F 0.459). This is a next step and has not been scored on test. (c) H = 64 minus raw is +0.156 (95% CI +0.066 to +0.205). The low-noise bin, −0.048 (−0.149 to +0.037), is a tie. CPU at H = 32: 0.26 ms at 1,000 neurons. All in [tables/native_grid.md](tables/native_grid.md) and [tables/native_test.md](tables/native_test.md).
- Not rerun on this protocol: OASIS, CASCADE, the lookahead ablation and the Step 2.5 candidates (their 30 Hz results stand as they are). Hardware: no board work for the chosen H = 64 model; the [hls/](hls/) kernel numbers are the 30 Hz H = 16 GRU build. Merged Dec 7 from other branches, each on its own model: [kv260/](kv260/) (SA-GRU, H = 16, 267 ms delay, own split and score, measured on the board) and [hls/cnn_gru/](hls/cnn_gru/) (native-rate CNN-GRU H = 32, bitstream built, not run on a board).

- Frame rate: every trace resampled to **30 Hz** (`data/pipeline.py: FS_TARGET`).
- Target: spikes binned at 30 Hz, smoothed with a Gaussian of **σ = 0.2 s** (`SIGMA_S`).
- Noise bins: CASCADE's noise level, cut at the **terciles** of per-neuron noise; cut-offs saved in `data/processed/meta.json`.
- Split (decided Nov 23): test is **whole held-out datasets, DS10 (GCaMP6f) and DS32 (GCaMP8s)**, 61 neurons the model never trains on, 21 low / 21 medium / 19 high noise. They were picked as the most even noise bins of any 15–25 % holdout that includes a closed-loop indicator (GCaMP6f/6s) and keeps every GCaMP generation in training. The other 193 neurons split 70 : 15 (≈ 82 / 18) into train and val by neuron, seed 0 (`HOLDOUT_DATASETS`; `--holdout-datasets none` gives the old random 70 / 15 / 15).
- Target delay (decided Nov 23): the output at frame t is scored against the spike rate at **t − 3 frames (100 ms)**, the internal-model feedback limit in hira2024closedloop (`--target-delay`, default 3). The raw-ΔF/F baseline is scored with the same delay.
- Accuracy (decided Nov 23): Pearson correlation per neuron, reported as the **median across neurons, per noise bin**. H and the Step 2.5 cell are chosen on **validation**; test is reported once and never used for choices.
- Headline metric (decided Nov 23, revised the same day): **per-frame latency** comes first. Latency is the time from the frame's last ΔF/F sample being ready on the host to every neuron's rate being back in host memory (DMA in, kernel, DMA out, host), reported as p50 and p99 over frames, against N, with kernel-only latency beside it. Every baseline is timed the same way at the same N. The **reference N is 1,000 neurons** (decided Nov 23: a typical two-photon field of view); [L] is quoted there, with the full latency-vs-N curve beside it. Board runs export test vectors with `--neurons 1000`. Bar to beat (Nov 24, desktop PyTorch GRU, H = 16 as deployed, 8 threads, 1,000 frames): 0.28 ms p50 / 0.49 ms p99 (three repeats: p50 0.23–0.28, p99 0.48–0.49). The Nov 23 bar at H = 32 was 0.30 / 0.43 ms over only 200 frames, which understated p99. At 1,000 neurons per-call overhead dominates, so H barely changes the time. Still reported: N_max (most neurons whose end-to-end time stays under 33.3 ms) and the maximum frame rate at each N. The kernel's state memory (`--n-max`) is sized to the K26's on-chip memory limit.
- Board (decided Nov 23): **Kria Ubuntu** image with **PYNQ** as the host path.
- Baselines (decided Nov 23): the CPU and Arm baseline is PyTorch with all N neurons batched per frame ([bench/cpu_baseline.py](bench/cpu_baseline.py)). **OASIS** is the causal accuracy and throughput baseline.
- Noise-specialized switching (former Step 9) was **dropped** Nov 23: the sweep trains general models only.
- Datasets (decided Nov 23): the **`gcamp-cortex` preset** only (GCaMP6f/6s/7f/8 in mouse cortex, in vivo, excitatory; 255 neurons), the setting of the closed-loop studies in [paper/notes/realtime_use_cases.md](paper/notes/realtime_use_cases.md). It is the pipeline's default. CASCADE's `X-` folders are always skipped, and so is DS32 `jGCaMP8s_472182_7` (`EXCLUDED_NEURONS`): it reaches ΔF/F ≈ 460 and alone moved the input scale from 0.73 to 2.44.
- Input normalization: one global scale (std of training ΔF/F); the host divides by it before sending samples.
- Model: input 1 → unidirectional GRU(H) → Linear(H, 1) → ReLU. Parameters: 3H² + 9H + H + 1 (H = 32: 3,393). This is the **baseline and fallback**; Step 2.5 may replace the cell by Nov 23.

## Step 2.5: architecture selection

Runs beside Steps 2–3; the plain GRU path keeps going. Goal: pick the one cell to implement in HLS that gives the **largest HLS speed-up** over the GRU without losing accuracy.

### Candidates

| Cell | Matrix MACs per neuron-step | State per neuron | Nonlinearities | Source |
|---|---|---|---|---|
| GRU (baseline) | 3H² | H | σ, tanh | Cho et al. 2014 |
| MGU | 2H² | H | σ, tanh | Zhou et al. 2016 |
| Li-GRU, clipped ReLU | 2H² | H | σ, clip | Ravanelli et al. 2018 |
| minGRU, 2 layers | 2H² (layer 2 only; layer 1 is element-wise) | 2H | σ | Feng et al. 2024 |
| MiRU-2 (fixed λ, β; also a learned-per-unit variant) | H² | H | tanh | Zyarah & Kudithipudi 2025 |
| RGRU (training ablation only, `--freeze-recurrent`, no HLS) | 3H² | H | σ, tanh | Hameed & Zyarah 2026 |

Out of scope: causal TCN and LSTM (more state per neuron), spiking networks (related work only), delta networks / EdgeDRNN (data-dependent frame time; future work).

Neurons are interleaved and each neuron's h(t−1) is ready a whole frame before it is needed, so there is no intra-frame recurrence bottleneck: per-neuron cost is set by **total** MACs, nonlinearities and state traffic, not by which matrices sit on the recurrent path.

### Speed-up definition

S = T_GRU / T_cell, where T is kernel cycles per frame for N neurons:

- at the **same DSP budget** as the GRU design it is compared with (iso-DSP),
- each cell at its **smallest H that passes the accuracy guardrail** (accuracy-matched, not H-matched; equal-H numbers are reported too),
- with neurons pipelined back to back, so the per-neuron pipeline depth is paid once per frame, not once per neuron.

The GRU reference is the GRU built under the same method: the current interleaved kernel, 16 cycles per neuron at H = 16 (Vitis 2026.2 estimate, Nov 24).

### Screening methods (cheapest first)

| # | Method | What it gives | Cost | Applied to |
|---|---|---|---|---|
| S1 | Analytical op count: matrix + vector MACs, nonlinearity calls, state and weight bits per neuron-step | Predicted cycles ≈ ⌈MACs / DSP budget⌉ + fixed per-neuron work; first speed-up ranking | Minutes, Python | All cells, H ∈ {8, 16, 32, 64} |
| S2 | Bound model: S = min of compute bound (MACs ÷ DSPs), LUT-port bound (σ/tanh lookups ÷ table ports), state-port bound (H·W bits read + written per step ÷ BRAM/URAM port width × banks), weight-port bound, and fixed overhead (Amdahl) | Catches cells whose MAC savings are capped by memory ports or fixed per-neuron work | Minutes, Python | All cells |
| S3 | HLS micro-kernel: just the per-neuron step function per cell, same `ap_fixed` types and activation functions, C synthesis only (no testbench, no AXI) | HLS-estimated II, depth, DSP, LUT, BRAM per cell | ~Minutes per run | Top 3 from S1–S2 |
| S4 | Unroll / DSP sweep on the S3 micro-kernels | Cycles-vs-DSP curve per cell; S read at the GRU's DSP count and at the full-device budget | ~1 hour per cell | Top 2 |
| S5 | Accuracy-matched re-rank: float training per cell (matched state bits, 3 seeds, per noise bin) gives each cell's smallest passing H; recompute S at that H | The decisive number. MACs grow with H², but with the GRU's 3 LUT ports small cells become lookup-bound, so S grows only linearly as H shrinks unless tables are replicated | Training time | Every cell still in the running |

Code: S1–S2 are `python -m screen.cost_model` (add `--cell-hidden miru=16 ...` for S5); training per cell is `python -m train.sweep --cells ... --match-state`; each cell's smallest passing H (winner rule 1) is `python -m train.knee`.

Rejected as screens: CPU/PyTorch timing (does not predict HLS cycles); hls4ml (supports GRU/LSTM, not the custom cells; usable only as a GRU cross-check).

Predicted ranking at equal H from S1 alone: MiRU-2 (~3×), then MGU, Li-GRU and 2-layer minGRU (~1.5×), then GRU and RGRU (1×). S2–S5 decide whether that survives fixed overhead, memory ports and accuracy.

### Winner rule (fixed before any numbers come in)

1. Median validation correlation within **0.01 of the knee-chosen GRU in every noise bin** (mean over 3 seeds, same split). Changed Nov 23 from mean test correlation, before any numbers came in.
2. Among cells that pass, the **largest iso-DSP, accuracy-matched speed-up S** wins.
3. Tie-break (S within 10%): larger max N at 30 Hz, with hidden state allowed ≤ 80% of the BRAM + URAM left after the kernel's other memory.

### Rules and dates

- All cells use the same 16-bit format with LUT activations during screening; the Step 4 format sweep runs on the winner only.
- Code: one `--cell {gru,mgu,ligru,mingru,miru}` option through train, quant and export; the winning cell enters HLS behind a compile-time `CELL` macro, leaving the GRU kernel untouched.
- Li-GRU trains with a clipped ReLU, min(max(x, 0), c), c from range profiling; dropped if clipping costs > 0.01 correlation.
- CPU / Arm baselines (Step 8) cover only the GRU and the final design.
- Moved Nov 23 (only S1–S2 were done). **Mon Nov 30**: S3–S5 done, one cell chosen. **Fri Dec 4**: if the chosen cell's kernel does not pass co-sim, ship the GRU and report the alternative from S1–S5 and float accuracy only.

## Known gaps and risks

| Issue | Fix |
|---|---|
| Overleaf uses `\bibliography{sample-base}`; cited keys don't exist | Use [paper/refs.bib](paper/refs.bib) and `\bibliography{refs}` |
| Intro claim about real-time imaging FPGA systems has no citation | Cited: closed-loop studies and prior real-time systems in [paper/notes/realtime_use_cases.md](paper/notes/realtime_use_cases.md) |
| DeCalciOn (the closest FPGA system) decoded better from raw calcium traces than from its threshold-based inferred spikes | Report the raw-ΔF/F baseline next to every model result; OASIS is in scope as the causal baseline (Step 8) |
| CASCADE's window includes future frames; our GRU is causal | Report CASCADE's number as context, compare against a causal baseline. Done Nov 24: retrained on our split ([bench/cascade_baseline.py](bench/cascade_baseline.py)), test median 0.933 vs. 0.848 for the GRU |
| A cell's MAC savings can vanish behind fixed per-neuron work or state-memory ports | Screen with S2's bound model before writing any HLS (Step 2.5) |
| N may be limited by state memory, not compute | State is N × H × W bits (10,000 × 32 × 16 = 5.1 Mb); size BRAM/URAM early in Step 6 |
| Throughput alone will not beat the CPU baselines (Nov 23): OASIS handles ≈ 900k neurons per frame on one core, and the PyTorch GRU (H = 16, 8 threads) 100k neurons in 6.2 ms of the 33.3 ms frame (21 ms on one thread), while the K26's on-chip state memory caps the kernel at tens of thousands of neurons | Claim per-frame latency instead (decided Nov 23) |
| The kernel's margin over the desktop depends on DMA and host time. With neurons interleaved (Nov 24) it is 16 cycles per neuron at H = 16 (Vitis 2026.2 estimate; 42 before interleaving): 64 µs kernel-only at the 1,000-neuron reference against 0.28 ms PyTorch end to end, leaving ≈ 215 µs for DMA and the PYNQ host; 0.64 ms at 10k against 0.93 ms | Measure DMA and PYNQ overhead on the board first. If more kernel speed is needed, process several gate rows per cycle: an H = 16 step is 3H² + 4H = 832 MACs and the interleaved build uses 56 of 1,248 DSPs |
| PYNQ's Python DMA calls can add tens to hundreds of µs per frame, more than the kernel at small N | Time the host's share separately on the board (Step 7); if it dominates, drive the same DMA from C++ on the same image |
| The output delay already spends the latency budget: D = 3 frames (100 ms) equals hira2024closedloop's 100 ms internal-model limit, and frame readout adds about one more frame | Report total feedback delay = acquisition + D + compute latency; compute latency matters for the claim, but the paper must not imply it alone sets the loop delay |
| Per-frame DMA overhead can dominate kernel time | Measure kernel-only and end-to-end time separately (Step 7) |
| Week 8 is overloaded | Step 9 dropped Nov 23; HLS starts on random weights in Week 6 |
| Three hardware models with three protocols (Dec 7) | Resolved Dec 7: SA-GRU is presented (see Fixed choices). The paper says which protocol each supporting number comes from |
| SA-GRU's 267 ms output delay is past the 100 ms internal-model limit this repository used to motivate D = 3 ([paper/notes/realtime_use_cases.md](paper/notes/realtime_use_cases.md)) | The paper motivates 267 ms from the same source's ≤ 1 s reinforcement-learning loops and 200–500 ms two-photon BMIs, not from the 100 ms limit. The design report's 133 ms GCaMP8 bank (matches 267 ms at native noise, float only) is the shorter-delay option to mention |
| SA-GRU's training and evaluation code (`ml/`), datasets and bitstreams are not in this repository; 13 scripts in `kv260/ref/`, `kv260/sw/baselines/` and `kv260/report/figures/` import `ml/` and will not run, and about 20 result files the reports cite (the follow-up and later rounds' `n*`, `c*`, `r*` tables) are missing. The headline's evidence files are present (`board_test.json`, `final_test.json`, `board_bench_250mhz_burst.csv`, `overnight/o1_host.csv`, `overnight/o2_board_c8.csv`) | Resolved Dec 9 (issue #2, merged from `areeb/kv260-hardware`): `ml/`, every result file, the float checkpoints, the test split (`kv260/data/splits.json`), the two measured bitstreams with matching md5 (`kv260/hw/builds/`) and the lab notebook are in; [kv260/REPRODUCE.md](kv260/REPRODUCE.md) goes from the CASCADE ground truth to each headline number. Still not included: the CASCADE data (GPL-3.0; REPRODUCE.md names commit `5c5ccef3`), `PLAN.md` and the run briefs, and the later rounds' checkpoints. `env/requirements.txt` omits `cupy` (`sw/baselines/gpu_bench.py`) and `cascade2p` (`ml/n0_baselines.py`). The merge stores the kv260 files with CRLF line endings, as committed on that branch |
| Absolute paths in kv260 scripts | Kernel C-sim reads `SAGRU_AP_INC` and `ref/board_test.py` reads `SAGRU_BOARD_TEST_WORK` (Dec 7); `ml/` reads `SAGRU_DATA` and `SAGRU_WORK`. `CK2`, `CK3` (`ref/final_test.py`) and `CK` (`ref/export_v3.py`) are still constants ([kv260/REPRODUCE.md](kv260/REPRODUCE.md), step 0). Other paths are in logs and Vivado reports, which are records |
| `main` has none of this branch's work (still at `dddc64a`) | Resolved Dec 9: [PR #3](https://github.com/benlenet/EECS298-Project/pull/3) merged (`cc47094`). Paper fixes now go straight to `main`, one commit per batch. Still to do: tag `submission` on the commit the paper's numbers come from once the paper is final |
| Paper audit (Dec 9): every number in `paper/submission/main.tex` traced to `kv260/report/` and `kv260/results/` | Fixed: soak-frame count on the v3 bitstream (9,000, not 36,000), test-split reuse stated, co-sim status, bank-switch time in the abstract, float-sim label on the GCaMP8 result, energy per frame, OASIS against the generalist, ReLU survivors, the CNN's single seed, clock-scaling CPU cost. "Systolic Array" is no longer expanded in the paper or this README: the deployed kernel uses an adder tree. Second pass (Dec 10): Chen et al. 2022 does no spike inference; 0.62 ms (not 0.61) at 3.29 W; bit-exact evidence split by kernel version; v3 planted bugs; Light GRU and hameed2026rgru cited; pipeline depth labelled HLS estimate; "at native noise" in the abstract; total feedback delay (about 300 ms) and the 133 ms bank in Limitations; kernel versions v1 to v3 defined. Not compiled on this machine (no TeX): check the page count in Overleaf |
| Paper sentences that change with Thursday's board results | Edit only once a result exists (no placeholders). **H1** two-lane kernel bit-exact by Thu Dec 10 12:00: replace the 0.61 ms headline (abstract, contribution 3, Latency, Conclusion, Fig. 1–3 captions) or move it from Future Works "Lower latency" to a "Further hardware" subsection. **H7** direct clock-divider write: Power section, the 0.98 ms host CPU clause. **H8** co-sim: Board Integration and Verification, the COSIM 212-5 sentence. **H4** CNN-GRU bitstream: not in the paper. **Demo recording** (`kv260/sw/board/demo/`): one sentence in Weight Banks and Reconfiguration citing the recording |

## Decision rules (confirmed Nov 23, before any results)

- **Knee rule for H** ([train/knee.py](train/knee.py)): the smallest H whose median validation correlation (mean over 3 seeds) is within 0.01 of the best H's in every noise bin. In a bin where the best H's seed std exceeds 0.01, the tolerance widens to that std. If the best H is the largest swept and still more than the tolerance above the next one, take it and say in the paper that accuracy was still climbing.
- **Fixed-point pass rule** ([quant/accuracy.py](quant/accuracy.py)): a format passes if the float → fixed drop in median validation correlation is under 0.01 in every noise bin, same trained model, same neurons, measured on the bit-exact C++ reference. On a miss, widen in this order: weights to 18 bits, then data, activations and output by 2 bits (both free in DSPs: the DSP48E2 multiplies 18 × 27), then the hidden state by 2, then 4 (it sets N; report N at both widths). Test drops are reported, never used to choose.
- **OASIS** ([bench/oasis_baseline.py](bench/oasis_baseline.py)): online AR(1) OASIS in NumPy (the `oasis-deconv` package is source-only), read causally with the same delay and Gaussian as the target, one decay time and s_min for all neurons chosen on validation. Its spikes match the official `oasis-deconv` 0.3.2 to machine precision (tested). First run (Nov 23, D = 3): τ = 2.0 s, s_min = 0; test median 0.843 (low 0.695 / medium 0.862 / high 0.854, rebuilt-data bins) against 0.764 for raw ΔF/F.
- **OASIS throughput** ([bench/oasis_throughput.py](bench/oasis_throughput.py), official compiled package): 0.037 µs per neuron-frame (f64; 0.034 f32) on one desktop core, amortized over whole-trace calls: an upper bound of ≈ 900,000 neurons per 33.3 ms frame. Log: [bench/results/oasis_throughput.csv](bench/results/oasis_throughput.csv).

## Results

- **Step 3 sweep** (Nov 24; GRU trained on all bins, D = 3, 3 seeds; `runs/sweep_results.csv`). Median correlation, mean over seeds (± seed std):

  | H | val all | val low | val medium | val high | test all |
  |---|---|---|---|---|---|
  | 8 | 0.784 ± 0.005 | 0.728 ± 0.015 | 0.864 ± 0.006 | 0.849 ± 0.012 | 0.844 |
  | **16** | **0.795 ± 0.008** | **0.748 ± 0.008** | **0.878 ± 0.000** | **0.866 ± 0.001** | **0.848** |
  | 32 | 0.793 ± 0.005 | 0.743 ± 0.003 | 0.875 ± 0.002 | 0.869 ± 0.001 | 0.857 |
  | 64 | 0.797 ± 0.001 | 0.746 ± 0.001 | 0.875 ± 0.002 | 0.865 ± 0.003 | 0.858 |

  Per-bin numbers here and below are under the rebuilt data's noise bins (Nov 25; noise measured at each recording's original frame rate, [tables/README.md](tables/README.md)); the traces and so the models and "all" columns are unchanged, and runs were rescored, not retrained. Knee rule: **H = 16** (best is H = 16 in low and medium, H = 32 in high, all within 0.01; not still climbing; the earlier bins also gave H = 16). Deployed seed: s1, the best validation median of the three (`runs/H16_all_s1`).
- **GRU H = 16 vs baselines** (seed mean, median correlation per bin):

  | | val low | val medium | val high | test low | test medium | test high |
  |---|---|---|---|---|---|---|
  | GRU H = 16 | 0.748 | 0.878 | 0.866 | 0.811 | 0.857 | 0.862 |
  | OASIS | 0.689 | 0.798 | 0.813 | 0.695 | 0.862 | 0.854 |
  | raw ΔF/F | 0.517 | 0.707 | 0.764 | 0.675 | 0.775 | 0.805 |
  | *CASCADE, non-causal ceiling* | *0.891* | *0.972* | *0.951* | *0.918* | *0.952* | *0.945* |

  The GRU beats OASIS in every validation bin and in the low and high test bins. It ties OASIS on test medium (−0.005, within seed spread). CASCADE (Nov 24, `python -m bench.cascade_baseline`: its network and training recipe retrained on our training split, 5-model ensemble, ≈ 1 s of lookahead; retrained Nov 25 on the rebuilt data) sits 0.08–0.14 above the GRU per bin: the price of being causal. Details: [tables/baselines.md](tables/baselines.md).
- **GRU with CASCADE's lookahead** (Nov 25; D = 31 instead of 3, 3 seeds; [tables/lookahead.md](tables/lookahead.md)): validation median 0.899 at H = 16 and 0.910 at H = 32 (knee H = 32 at this delay), against 0.795 at D = 3 and CASCADE's 0.912 single model / 0.923 ensemble. Lookahead, not architecture, is most of CASCADE's lead; per bin, CASCADE still leads by about 0.02 single against single and ensemble against ensemble (GRU 3-seed ensemble at H = 32: 0.922); D = 31 (1.03 s) is outside the closed-loop limit, so the deployed D = 3 stands.
- **Step 2.5 accuracy (S5)** (Nov 25; every candidate at 8 / 16 / 32 state words, 3 seeds, trained like the GRU; [tables/candidates.md](tables/candidates.md)). No cell passes the guardrail at 16 words or fewer: at 16 words each is 0.055–0.115 below the GRU in the low-noise bin. Under the rebuilt data's bins, MGU and Li-GRU (clip c = 1, set by the 16-bit state format because the profiled ranges are far wider) pass only at H = 32; under the earlier bins the clipped Li-GRU missed there by 0.007, so margins this small are not meaningful. minGRU, MiRU-2 (fixed and learned) and RGRU fail at every H. At H = 32 the cost model predicts S = 0.39 for MGU and Li-GRU (2,208 MACs per neuron-step against 864 for the GRU at H = 16). **No cell has S > 1, so the GRU stays** (winner rule 2); S3–S4 HLS micro-kernels are not needed.
- **Training options at H = 16** (Nov 24; gcamp-cortex rebuilt with causal resampling and noise measured at each recording's original frame rate; D = 3, 3 seeds; `runs/cortex/`). Validation only, median correlation, mean over seeds (± seed std). These are separate runs from the Step 3 sweep (`runs/`), so they differ slightly from it in the bins.

  | Training | val all | val low | val medium | val high | val R² (median) | val at added noise 4 | val at added noise 8 |
  |---|---|---|---|---|---|---|---|
  | Step 3 settings (MSE, windows by length) | 0.795 ± 0.008 | 0.743 ± 0.011 | 0.879 ± 0.002 | 0.866 ± 0.003 | 0.52 | 0.633 | 0.483 |
  | Neuron-weighted (`--loss nmse --sample neuron`) | 0.808 ± 0.002 | 0.785 ± 0.006 | 0.851 ± 0.005 | 0.868 ± 0.005 | 0.59 | 0.661 | 0.453 |
  | Neuron-weighted + noise training (`--aug-noise 0,9 --val-noise 0,2,4,6,8`) | 0.775 ± 0.007 | 0.695 ± 0.007 | 0.841 ± 0.003 | 0.851 ± 0.004 | 0.52 | 0.711 | 0.607 |
  | Linear filter, 64 taps (`train.baselines`) | 0.699 | 0.633 | 0.775 | 0.791 | 0.24 | | |
  | Raw ΔF/F | 0.640 | 0.517 | 0.707 | 0.764 | | | |

  The rebuilt data leave the Step 3 result unchanged (0.795 ± 0.008 either way). Neuron weighting gains 0.013 overall and 0.04 in the low bin and varies less between seeds (± 0.002 against ± 0.008), but loses 0.03 in the medium bin, so the defaults stay at the Step 3 settings until we decide. Noise training costs 0.03 on clean validation and gains 0.05 at added noise level 4 and 0.15 at level 8 (CASCADE's noise measure; about 90% of these neurons are below 2). Test was not looked at.
- **Neuron weighting and a conv front end, checked by dataset-fold CV** (Nov 25; [tables/training_options.md](tables/training_options.md)). 5 folds by dataset over the 10 non-test gcamp-cortex datasets, H = 16, 2 seeds, 193 held-out neurons pooled. Median correlation: Step 3 GRU 0.782, neuron-weighted 0.800, GRU + causal 5-tap 8-channel conv (`--conv-taps 5`) 0.808. Both gain in every noise bin and every held-out fold (conv: 92% of neurons improve); the medium-bin loss of neuron weighting on the main split (9 validation neurons) does not reappear on 62. On the main split the conv model is 0.805 at H = 16 (knee stays H = 16); neuron weighting moves the knee to H = 64, still climbing. The conv costs 1,240 MACs and 20 state words per neuron-step against 864 and 16, and a kernel change; it passes in 16-bit fixed point (largest drop 0.0003; the reference implements it, the kernel not yet). Both together (Nov 26) tie the conv alone on CV (0.810, +0.000 per neuron, p = 0.41) and move the knee to H = 64, so the gains do not stack. Adoption is the team's call; the defaults are unchanged.
- **Fixed point** (Step 4, `runs/H16_all_s1/fixed_accuracy.csv`): the default 16-bit formats (data 16,6; weight 16,4; state 16,2; act 16,2; out 16,8; acc 32,12) pass at the first ladder step. Validation drop ≤ 0.0004 in every bin (rebuilt-data bins; ≤ 0.0006 under the earlier bins); test drop ≤ 0.0001.
- **CPU baseline at H = 16** (Nov 24, `runs/H16_all_s1`, 1,000 frames; [bench/results/cpu_baseline.csv](bench/results/cpu_baseline.csv)), frame time p50 / p99 in ms:

  | N | 8 threads | 1 thread |
  |---|---|---|
  | 100 | 0.094 / 0.19 | 0.091 / 0.20 |
  | 1,000 | 0.28 / 0.49 | 0.27 / 0.53 |
  | 10,000 | 0.93 / 1.20 | 2.04 / 3.67 |
  | 100,000 | 6.2 / 8.6 | 21.4 / 32.3 |
- **Kernel at H = 16** (Nov 24, Vitis 2025.1 HLS estimate, `runs/H16_all_s1` exported with `--neurons 1000`): C-sim bit-exact (0 mismatches, 1,000 neurons × 200 frames); 40 cycles per neuron, estimated Fmax 342 MHz; DSP 71 / BRAM 20 / LUT 9.4k / FF 8.4k. Kernel-only frame time at 250 MHz: 160 µs at 1,000 neurons. Details in [hls/README.md](hls/README.md).
- **Neurons interleaved** (Nov 24, Vitis 2026.2): one II = 1 pipeline over every (neuron, gate row) pair. 16 cycles per neuron (42 for the sequential kernel on 2026.2), 64 µs kernel-only per frame at 1,000 neurons and 250 MHz; DSP 56 / BRAM 20 / LUT 9.8k / FF 9.3k. Bit-exact in C-sim. HLS flags both versions 0.47 ns over the 4 ns clock target, but out-of-context place and route (Vivado 2026.2) meets it: WNS +0.147 ns (≈ 260 MHz), LUT 3,601 / FF 4,051 / DSP 55 / BRAM 19. RTL co-simulation is still to do: xsim needs a simulator license this machine's Basic license lacks.
