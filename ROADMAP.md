# Roadmap

Condensed from the research guide (Nov 2, 2026). Each step has an exit check: don't start the next step until it passes. Every number in the paper must come from a logged run; tag the repo before writing results.

| Proposal claim | Evidence | Steps |
|---|---|---|
| A compact causal GRU predicts spike rates well | Pearson correlation vs. ground truth on held-out neurons, per noise bin | 2–3 |
| Fixed-point HLS keeps that accuracy | Float → fixed correlation drop; bit-exact C-sim / co-sim / board vs. reference | 4–5 |
| The kernel serves [X] neurons in real time | Neurons per 33.3 ms frame, latency per step, resources, speed-up vs. CPU and Arm | 6–8 |

## Steps

| # | Step | Weeks | Lead | Support | Code | Exit check |
|---|---|---|---|---|---|---|
| 0 | Toolchain | 5 | All | — | [VERSIONS.md](VERSIONS.md) | Everyone trains a toy model, synthesizes a toy kernel, runs a bitstream on the board |
| 1 | Literature + bibliography | 5 | Aidan | All | [paper/](paper/) | Paper compiles with every citation resolved; one notes page per paper |
| 2 | Data pipeline | 5–6 | Aidan | Ben | [data/](data/) | Plot of 3 test neurons (one per noise bin); `manifest.csv` with every neuron's split |
| 2.5 | Architecture selection (side track) | 7 | — | — | [below](#step-25-architecture-selection) | Speed-up table for every cell; smallest passing H per cell; one cell chosen for HLS by Mon Nov 30 under the winner rule |
| 3 | Float GRU + sweep H ∈ {8, 16, 32, 64} | 6 | Aidan | Yue | [train/](train/) | H × noise-bin table of median correlation (3 seeds, mean ± std); H chosen on validation by the knee rule |
| 4 | Quantize + bit-exact reference | 6–7 | Yue / Aidan | Ben | [quant/](quant/), [hls/include/gru_ref.h](hls/include/gru_ref.h) | Format → correlation table, including 3-segment PWL activations and weights narrower than activations (e.g. 10-bit); float vs. fixed drop (hypothesis: 16-bit + LUTs loses < 0.01) |
| 5 | HLS kernel | 7 | Ben | Yue | [hls/](hls/) | Zero co-sim mismatches on all test neurons; synthesis report with latency per frame and II |
| 6 | Design space | 7–8 | Ben | Yue | [hls/](hls/) | Pareto plot of N_max vs. DSPs (colored by W) from post-implementation numbers; one chosen design |
| 7 | KR260 integration | 8 | Areeb | Ben | [hw/](hw/), [host/](host/) | Board outputs bit-exact; end-to-end frame time < 33.3 ms at the chosen N |
| 8 | CPU / Arm baselines | 8 | Areeb | Ben | [bench/](bench/) | [X] and [Y] filled in, each traceable to a script and a log; OASIS accuracy and CPU throughput on the same test neurons |
| 10 | Paper + slides | 9–10 | All | Areeb (slides) | [paper/](paper/) | Two rehearsals |

## Fixed choices (change only with a note here)

- Frame rate: every trace resampled to **30 Hz** (`data/pipeline.py: FS_TARGET`).
- Target: spikes binned at 30 Hz, smoothed with a Gaussian of **σ = 0.2 s** (`SIGMA_S`).
- Noise bins: CASCADE's noise level, cut at the **terciles** of per-neuron noise; cut-offs saved in `data/processed/meta.json`.
- Split (decided Nov 23): test is **whole held-out datasets, DS10 (GCaMP6f) and DS13 (GCaMP6s)**, 49 neurons the model never trains on. The other 206 neurons split 70 : 15 (≈ 82 / 18) into train and val by neuron, seed 0 (`HOLDOUT_DATASETS`; `--holdout-datasets none` gives the old random 70 / 15 / 15).
- Target delay (decided Nov 23): the output at frame t is scored against the spike rate at **t − 3 frames (100 ms)**, the internal-model feedback limit in hira2024closedloop (`--target-delay`, default 3). The raw-ΔF/F baseline is scored with the same delay.
- Accuracy (decided Nov 23): Pearson correlation per neuron, reported as the **median across neurons, per noise bin**. H and the Step 2.5 cell are chosen on **validation**; test is reported once and never used for choices.
- Headline N (decided Nov 23): N_max is the most neurons whose **end-to-end** frame time (DMA in, kernel, DMA out, host) stays under 33.3 ms. The kernel's state memory (`--n-max`) is sized to the K26's on-chip memory limit, not to a target N. The paper also reports the **maximum frame rate** at each N.
- Board (decided Nov 23): **Kria Ubuntu** image.
- Baselines (decided Nov 23): the CPU and Arm baseline is PyTorch with all N neurons batched per frame ([bench/cpu_baseline.py](bench/cpu_baseline.py)). **OASIS** is the causal accuracy and throughput baseline.
- Noise-specialized switching (former Step 9) was **dropped** Nov 23: the sweep trains general models only.
- Datasets (decided Nov 23): the **`gcamp-cortex` preset** only (GCaMP6f/6s/7f/8 in mouse cortex, in vivo, excitatory; 255 neurons), the setting of the closed-loop studies in [paper/notes/realtime_use_cases.md](paper/notes/realtime_use_cases.md). It is the pipeline's default. CASCADE's `X-` folders are always skipped.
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

The GRU reference is the GRU built under the same method, not the 57 cycles/neuron (Vitis 2025.1 estimate) of the current sequential kernel.

### Screening methods (cheapest first)

| # | Method | What it gives | Cost | Applied to |
|---|---|---|---|---|
| S1 | Analytical op count: matrix + vector MACs, nonlinearity calls, state and weight bits per neuron-step | Predicted cycles ≈ ⌈MACs / DSP budget⌉ + fixed per-neuron work; first speed-up ranking | Minutes, Python | All cells, H ∈ {8, 16, 32, 64} |
| S2 | Bound model: S = min of compute bound (MACs ÷ DSPs), LUT-port bound (σ/tanh lookups ÷ table ports), state-port bound (H·W bits read + written per step ÷ BRAM/URAM port width × banks), weight-port bound, and fixed overhead (Amdahl) | Catches cells whose MAC savings are capped by memory ports or fixed per-neuron work | Minutes, Python | All cells |
| S3 | HLS micro-kernel: just the per-neuron step function per cell, same `ap_fixed` types and activation functions, C synthesis only (no testbench, no AXI) | HLS-estimated II, depth, DSP, LUT, BRAM per cell | ~Minutes per run | Top 3 from S1–S2 |
| S4 | Unroll / DSP sweep on the S3 micro-kernels | Cycles-vs-DSP curve per cell; S read at the GRU's DSP count and at the full-device budget | ~1 hour per cell | Top 2 |
| S5 | Accuracy-matched re-rank: float training per cell (matched state bits, 3 seeds, per noise bin) gives each cell's smallest passing H; recompute S at that H | The decisive number. MACs grow with H², but with the GRU's 3 LUT ports small cells become lookup-bound, so S grows only linearly as H shrinks unless tables are replicated | Training time | Every cell still in the running |

Code: S1–S2 are `python -m screen.cost_model` (add `--cell-hidden miru=16 ...` for S5); training per cell is `python -m train.sweep --cells ... --match-state`.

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
| CASCADE's window includes future frames; our GRU is causal | Report CASCADE's number as context, compare against a causal baseline |
| A cell's MAC savings can vanish behind fixed per-neuron work or state-memory ports | Screen with S2's bound model before writing any HLS (Step 2.5) |
| N may be limited by state memory, not compute | State is N × H × W bits (10,000 × 32 × 16 = 5.1 Mb); size BRAM/URAM early in Step 6 |
| Per-frame DMA overhead can dominate kernel time | Measure kernel-only and end-to-end time separately (Step 7) |
| Week 8 is overloaded | Step 9 dropped Nov 23; HLS starts on random weights in Week 6 |

## Open decisions

- **Knee rule for H** (proposed Nov 23, pending): the smallest H whose median validation correlation (mean over 3 seeds) is within 0.01 of the best H's in every noise bin.
- **Fixed-point bar** (proposed Nov 23, pending): the format "passes" if the float → fixed drop in median correlation is under 0.01 in every noise bin, same trained model, same neurons. On a miss, widen weights and activations first (free in DSPs up to the DSP48E2's 18 × 27-bit multiplier), the hidden state last (it sets N), and report N at both widths.
- **Held-out test is unbalanced across noise bins**: DS10 + DS13 give 37 low / 9 medium / 3 high neurons, so the high-noise test median rests on 3 neurons. Accept and say so, or change the held-out datasets (the high-noise neurons are mostly in DS29–DS32).
- **One outlier neuron sets the input scale**: DS32 `jGCaMP8s_472182_7` reaches ΔF/F ≈ 460; whether it is in train moves the scale 0.73 ↔ 2.44, and with it the fixed-point input range. Exclude it, or use a robust scale (e.g. a high percentile of |ΔF/F|).
- No script yet measures float vs. fixed correlation (Step 4); it must apply the run's `target_delay` from `metrics.json`.
