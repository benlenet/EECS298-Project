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
| 3 | Float GRU + sweep H ∈ {8, 16, 32, 64} | 6 | Aidan | Yue | [train/](train/) | H × noise-bin table (3 seeds, mean ± std); chosen H justified by the accuracy knee |
| 4 | Quantize + bit-exact reference | 6–7 | Yue / Aidan | Ben | [quant/](quant/), [hls/include/gru_ref.h](hls/include/gru_ref.h) | Format → correlation table; float vs. fixed drop (hypothesis: 16-bit + LUTs loses < 0.01) |
| 5 | HLS kernel | 7 | Ben | Yue | [hls/](hls/) | Zero co-sim mismatches on all test neurons; synthesis report with latency per frame and II |
| 6 | Design space | 7–8 | Ben | Yue | [hls/](hls/) | Pareto plot of N_max vs. DSPs (colored by W) from post-implementation numbers; one chosen design |
| 7 | KR260 integration | 8 | Areeb | Ben | [hw/](hw/), [host/](host/) | Board outputs bit-exact; end-to-end frame time < 33.3 ms at the chosen N |
| 8 | CPU / Arm baselines | 8 | Areeb | Ben | [bench/](bench/) | [X] and [Y] filled in, each traceable to a script and a log |
| 9 | Noise-specialized switching (optional) | 8 | Areeb | Aidan | — | Accuracy gain vs. reload / reconfiguration cost. Only if Step 3's diagonal beats the general model |
| 10 | Paper + slides | 9–10 | All | Areeb (slides) | [paper/](paper/) | Two rehearsals |

## Fixed choices (change only with a note here)

- Frame rate: every trace resampled to **30 Hz** (`data/pipeline.py: FS_TARGET`).
- Target: spikes binned at 30 Hz, smoothed with a Gaussian of **σ = 0.2 s** (`SIGMA_S`).
- Noise bins: CASCADE's noise level, cut at the **terciles** of per-neuron noise; cut-offs saved in `data/processed/meta.json`.
- Split: **70 / 15 / 15 by neuron**, seed 0; `--holdout-datasets` sends whole datasets to test.
- Input normalization: one global scale (std of training ΔF/F); the host divides by it before sending samples.
- Model: input 1 → unidirectional GRU(H) → Linear(H, 1) → ReLU. Parameters: 3H² + 9H + H + 1 (H = 32: 3,393).

## Known gaps and risks

| Issue | Fix |
|---|---|
| Overleaf uses `\bibliography{sample-base}`; cited keys don't exist | Use [paper/refs.bib](paper/refs.bib) and `\bibliography{refs}` |
| Intro claim about real-time imaging FPGA systems has no citation | Find and cite 1–2 such systems (Step 1) |
| CASCADE's window includes future frames; our GRU is causal | Report CASCADE's number as context, compare against a causal baseline |
| N may be limited by state memory, not compute | State is N × H × W bits (10,000 × 32 × 16 = 5.1 Mb); size BRAM/URAM early in Step 6 |
| Per-frame DMA overhead can dominate kernel time | Measure kernel-only and end-to-end time separately (Step 7) |
| Week 8 is overloaded | Step 9 is optional; HLS starts on random weights in Week 6 |

Open question: is 30 Hz for all neurons the fixed target, or should the paper also report the maximum frame rate at a given N?
