# GRU with CASCADE's lookahead

Is CASCADE's lead over the GRU its architecture or its lookahead? CASCADE estimates frame t from frames t − 32 to t + 31, so it sees 31 frames (≈ 1 s) past the spike. Here the GRU is retrained with the same lookahead: target delay D = 31 instead of 3, so the output at frame t is scored against the rate at t − 31. Everything else is the Step 3 recipe (3 seeds, all noise bins, warmup 32).

Source: `runs/H<H>_all_s<seed>_D31/metrics.json`, `runs/sweep_results_D31.csv` (`python -m train.train --hidden H --target-delay 31`, `python -m train.sweep --tabulate --target-delay 31`). Trained Nov 25, 2026. GRU rows: mean over 3 seeds ± seed std. CASCADE rows from [baselines.md](baselines.md).

## Validation

| Model | Lookahead | all | low | medium | high |
|---|---|---|---|---|---|
| GRU H = 16 (deployed setting) | 3 frames | 0.795 ± 0.008 | 0.725 ± 0.012 | 0.824 ± 0.002 | 0.866 ± 0.001 |
| GRU H = 16 | 31 frames | 0.899 ± 0.003 | 0.856 ± 0.007 | 0.901 ± 0.006 | 0.912 ± 0.009 |
| GRU H = 32 | 31 frames | 0.910 ± 0.003 | 0.865 ± 0.007 | 0.911 ± 0.005 | 0.926 ± 0.006 |
| GRU H = 64 | 31 frames | 0.911 ± 0.002 | 0.865 ± 0.007 | 0.912 ± 0.001 | 0.929 ± 0.000 |
| GRU H = 32, 3-seed ensemble | 31 frames | 0.922 | 0.874 | 0.918 | 0.931 |
| CASCADE, single model | 31 frames | 0.906 ± 0.004 | 0.876 ± 0.003 | 0.926 ± 0.004 | 0.941 ± 0.003 |
| CASCADE, 5-model ensemble | 31 frames | 0.921 | 0.896 | 0.933 | 0.948 |

## Test (reported only)

| Model | Lookahead | all | low | medium | high |
|---|---|---|---|---|---|
| GRU H = 16 (deployed setting) | 3 frames | 0.848 ± 0.008 | 0.824 ± 0.004 | 0.852 ± 0.006 | 0.862 ± 0.003 |
| GRU H = 16 | 31 frames | 0.888 ± 0.007 | 0.870 ± 0.005 | 0.913 ± 0.006 | 0.887 ± 0.010 |
| GRU H = 32 | 31 frames | 0.904 ± 0.002 | 0.892 ± 0.001 | 0.920 ± 0.006 | 0.901 ± 0.003 |
| GRU H = 64 | 31 frames | 0.909 ± 0.005 | 0.899 ± 0.003 | 0.922 ± 0.004 | 0.907 ± 0.007 |
| GRU H = 32, 3-seed ensemble | 31 frames | 0.914 | 0.898 | 0.926 | 0.913 |
| CASCADE, single model | 31 frames | 0.923 ± 0.004 | 0.915 ± 0.006 | 0.914 ± 0.007 | 0.930 ± 0.003 |
| CASCADE, 5-model ensemble | 31 frames | 0.933 | 0.919 | 0.924 | 0.945 |

## Result

- **Lookahead explains most of the gap.** On validation (all), CASCADE's ensemble leads the deployed GRU by 0.126. Giving the GRU the same lookahead recovers 0.104 of that at H = 16 and 0.115 at H = 32.
- **Single model against single model, the GRU matches CASCADE on validation** (0.910 at H = 32 against 0.906) and trails it on test by 0.019. Per bin, CASCADE is ahead everywhere except test medium, by 0.011–0.015 on validation and up to 0.029 on test (high noise, H = 32).
- **Ensemble against ensemble, CASCADE stays about 0.02 ahead per bin.** Averaging the GRU's 3 seeds (H = 32) adds about 0.01, as ensembling does for CASCADE. CASCADE's 5-model ensemble then leads in every bin but test medium: by 0.022 / 0.015 / 0.017 (low / medium / high) on validation and 0.021 / −0.002 / 0.032 on test. The pooled validation medians happen to tie (0.922 against 0.921) because a median over all 34 neurons is not the mean of the three bin medians; the per-bin rows are the fair comparison.
- **Why a gap is left (not tested).** Two likely causes. CASCADE's 31-frame filters average noise on both sides of the frame in one step, while the GRU must filter recursively and hold the spike's evidence in its state for 31 steps; the gap is largest at high noise. And CASCADE sees each 64-frame window afresh, while the GRU's state carries the whole recording's history, so slow drift or unfamiliar noise statistics in the held-out test datasets (DS10 GCaMP6f, DS32 GCaMP8s) can bias it; the gap is larger on test.
- **Capacity matters again with lookahead.** At D = 3 accuracy was flat from H = 16 to 64; at D = 31 the knee rule picks **H = 32** (H = 16 is 0.0105 short in the medium bin). Remembering a second of input needs more state.

So a convolutional front end would not close the gap at D = 3: what CASCADE has and the deployed GRU lacks is the second of future frames.

## What this means for the design

- D = 31 is a 1.03 s output delay, ten times the 100 ms closed-loop limit behind the D = 3 choice (ROADMAP fixed choices). It does not change the deployed model.
- The kernel does not depend on D: D only changes the training target. The same H = 16 bitstream could run D = 31 weights for uses that tolerate a 1 s delay (online monitoring rather than closed-loop feedback), at 0.888 test instead of 0.848 with no hardware change. H = 32 would need a re-synthesized kernel.

## Caveats

- **Scored frames differ slightly.** Both are scored from frame 32 of each recording, but against the rate 31 frames back for the GRU and 3 frames back for CASCADE, so each skips about 28 different frames at one end of each recording: under 1% of the average recording (≈ 5,700 frames on validation).
- **Raw ΔF/F is not a baseline at D = 31.** Scored against the rate 31 frames earlier it drops to 0.33 (validation), so it is left out.
- **Best epochs** were 22–71, all well under the 100-epoch cap.
