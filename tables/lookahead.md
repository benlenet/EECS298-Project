# GRU with CASCADE's lookahead

Is CASCADE's lead over the GRU its architecture or its lookahead? CASCADE estimates frame t from frames t − 32 to t + 31, so it sees 31 frames (≈ 1 s) past the spike. Here the GRU is retrained with the same lookahead: target delay D = 31 instead of 3, so the output at frame t is scored against the rate at t − 31. Everything else is the Step 3 recipe (3 seeds, all noise bins, warmup 32).

Source: `runs/H<H>_all_s<seed>_D31/metrics.json`, `runs/sweep_results_D31.csv` (`python -m train.train --hidden H --target-delay 31`, `python -m train.sweep --tabulate --target-delay 31`). Trained Nov 25, 2026; per-bin numbers are under the rebuilt data's noise bins ([README.md](README.md)). GRU rows: mean over 3 seeds ± seed std. CASCADE rows from [baselines.md](baselines.md).

## Validation

| Model | Lookahead | all | low | medium | high |
|---|---|---|---|---|---|
| GRU H = 16 (deployed setting) | 3 frames | 0.795 ± 0.008 | 0.748 ± 0.008 | 0.878 ± 0.000 | 0.866 ± 0.001 |
| GRU H = 16 | 31 frames | 0.899 ± 0.003 | 0.849 ± 0.011 | 0.924 ± 0.003 | 0.912 ± 0.009 |
| GRU H = 32 | 31 frames | 0.910 ± 0.003 | 0.862 ± 0.005 | 0.938 ± 0.010 | 0.925 ± 0.006 |
| GRU H = 64 | 31 frames | 0.911 ± 0.002 | 0.862 ± 0.007 | 0.942 ± 0.006 | 0.929 ± 0.000 |
| GRU H = 16, 3-seed ensemble | 31 frames | 0.902 | 0.862 | 0.931 | 0.920 |
| GRU H = 32, 3-seed ensemble | 31 frames | 0.922 | 0.869 | 0.946 | 0.931 |
| GRU H = 64, 3-seed ensemble | 31 frames | 0.919 | 0.865 | 0.946 | 0.931 |
| CASCADE, single model | 31 frames | 0.912 ± 0.003 | 0.871 ± 0.009 | 0.961 ± 0.006 | 0.945 ± 0.007 |
| CASCADE, 5-model ensemble | 31 frames | 0.923 | 0.891 | 0.972 | 0.951 |

## Test (reported only)

| Model | Lookahead | all | low | medium | high |
|---|---|---|---|---|---|
| GRU H = 16 (deployed setting) | 3 frames | 0.848 ± 0.008 | 0.811 ± 0.006 | 0.857 ± 0.005 | 0.862 ± 0.003 |
| GRU H = 16 | 31 frames | 0.888 ± 0.007 | 0.865 ± 0.005 | 0.922 ± 0.005 | 0.886 ± 0.010 |
| GRU H = 32 | 31 frames | 0.904 ± 0.002 | 0.889 ± 0.002 | 0.934 ± 0.006 | 0.901 ± 0.003 |
| GRU H = 64 | 31 frames | 0.909 ± 0.005 | 0.894 ± 0.005 | 0.942 ± 0.002 | 0.907 ± 0.007 |
| GRU H = 16, 3-seed ensemble | 31 frames | 0.896 | 0.880 | 0.929 | 0.895 |
| GRU H = 32, 3-seed ensemble | 31 frames | 0.914 | 0.898 | 0.942 | 0.913 |
| GRU H = 64, 3-seed ensemble | 31 frames | 0.916 | 0.898 | 0.949 | 0.918 |
| CASCADE, single model | 31 frames | 0.925 ± 0.005 | 0.908 ± 0.002 | 0.938 ± 0.007 | 0.932 ± 0.009 |
| CASCADE, 5-model ensemble | 31 frames | 0.933 | 0.918 | 0.952 | 0.945 |

Ensembles average the seeds' predicted rates frame by frame, then score the average, as CASCADE's ensemble does.

## Result

- **Lookahead explains most of the gap.** On validation (all), CASCADE's ensemble leads the deployed GRU by 0.128. Giving the GRU the same lookahead recovers 0.104 of that at H = 16 and 0.115 at H = 32.
- **Single model against single model, the GRU is level with CASCADE on the pooled validation median** (0.910 at H = 32 against 0.912) and trails it on test by 0.021. Per bin, CASCADE is ahead everywhere: by 0.009 / 0.023 / 0.020 (low / medium / high) on validation and 0.019 / 0.004 / 0.031 on test (H = 32).
- **Ensemble against ensemble, CASCADE stays about 0.02 ahead per bin.** Averaging the GRU's 3 seeds (H = 32) adds about 0.01, as ensembling does for CASCADE. CASCADE's 5-model ensemble then leads in every bin: by 0.022 / 0.026 / 0.020 on validation and 0.020 / 0.010 / 0.032 on test. The pooled validation medians tie (0.922 against 0.923) because a median over all 34 neurons is not the mean of the three bin medians; the per-bin rows are the fair comparison.
- **Why a gap is left (not tested).** Two likely causes. CASCADE's 31-frame filters average noise on both sides of the frame in one step, while the GRU must filter recursively and hold the spike's evidence in its state for 31 steps. And CASCADE sees each 64-frame window afresh, while the GRU's state carries the whole recording's history, so slow drift or unfamiliar noise statistics in the held-out test datasets (DS10 GCaMP6f, DS32 GCaMP8s) can bias it; the gap is larger on test, and largest in the test high-noise bin.
- **Capacity matters again with lookahead.** At D = 3 accuracy was flat from H = 16 to 64; at D = 31 the knee rule picks **H = 32** (H = 16 is 0.013 short of the best H in the low bin and 0.018 in the medium bin). Remembering a second of input needs more state. H = 64 adds nothing over H = 32 once ensembled.

So a convolutional front end would not close the gap at D = 3: what CASCADE has and the deployed GRU lacks is the second of future frames.

## What this means for the design

- D = 31 is a 1.03 s output delay, ten times the 100 ms closed-loop limit behind the D = 3 choice (ROADMAP fixed choices). It does not change the deployed model.
- The kernel does not depend on D: D only changes the training target. The same H = 16 bitstream could run D = 31 weights for uses that tolerate a 1 s delay (online monitoring rather than closed-loop feedback), at 0.888 test instead of 0.848 with no hardware change. H = 32 would need a re-synthesized kernel.

## Caveats

- **Scored frames differ slightly.** Both are scored from frame 32 of each recording, but against the rate 31 frames back for the GRU and 3 frames back for CASCADE, so each skips about 28 different frames at one end of each recording: under 1% of the average recording (≈ 5,700 frames on validation).
- **Raw ΔF/F is not a baseline at D = 31.** Scored against the rate 31 frames earlier it drops to 0.33 (validation), so it is left out.
- **Best epochs** were 22–71, all well under the 100-epoch cap.
