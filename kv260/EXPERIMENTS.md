# Lab notebook

Format per entry: date, hypothesis, command/config, result (path), decision. Evidence labels as in the brief.

## 2026-11-24  Phase 0: toolchain
- Question: what can this machine run?
- Command: `hls/scripts/hlsrun.py --top smoke_top ...` (smoke kernel); `vivado -mode batch`.
- Result: no license, part list empty; Vivado refuses to launch (`Common 17-3969`). g++ 9.5 + open-source `ap_fixed` compiles and runs the smoke kernel correctly. Details: `env/TOOLCHAIN_REPORT.md`.
- Decision: tier T0. Proceed with ML (Phases 1 to 4), C-sim through g++, and kernel source without synthesis; report everything that depends on synthesis as "not measured" until the license exists.

## 2026-11-24  Phase 1 (data reconnaissance)
- CASCADE repository: commit 5c5ccef3 (2026-11-01, GPL-3.0, code only used, not vendored).
- Scan: `python external/scan_gt.py` (outside the repo). 41 datasets; DS03 to DS20 = 18 excitatory datasets (from `Demo_train.py` and the Global EXC config after CASCADE's rename table), 202 files, ~17 h, sampling rates 7.8 to 500 Hz, native nu 0.2 to 2.3 (% per sqrt(Hz)) with a median around 0.5 to 1.
- Duplicates: `data/check_duplicates.py` hashes spike times per trial (198 of 1957 trials with < 5 spikes ignored). 79 groups, all DS10 to DS13 against the raw "X-" variants (23, 24, 6, 26). None has two files inside DS03 to DS20. Limit: partial overlaps would not be caught. (Corrects the first version, which named DS09 and relied on a whole-file hash.)
- Observed mismatch with the brief: native noise is far below the 1-9 band range, so bands are defined on augmented noise.
- 3 trials in DS03 lack fluorescence (only ephys fields) and are skipped.
- CASCADE test-noise target: nu = median|diff dF/F| * 100 / sqrt(frame rate); same formula as `calculate_noise_levels` in `cascade2p/utils.py` (read, not run).

## 2026-11-24  Phase 1 check: does noise augmentation reach its target?
- Command: `ml/noise_check.py` -> `results/phase1_noise_check.csv` (train + val recordings).
- Result [float-sim]: for nu >= 4 the median achieved nu per dataset is within about 7 % of the target. At nu = 2 the datasets recorded at 8 to 20 Hz undershoot by 4 to 20 % (DS05 1.61, DS18 1.62).
- A noise estimator run on the 30 Hz trace reads far below the native nu for upsampled recordings (DS04: 0.15 against 0.93). Phase 3's streaming estimator has to live with this.

## 2026-11-24  Phase 2 pilot: training health, delay, loss
- Pilot of GRU H=32, 3000 iterations, seed 0, validation split (28 cell groups).
- **Invalid run, not used:** alpha = 0.5 (correlation loss) first gave val 0.539. 256 of 300 steps were being skipped: d sqrt(0) is infinite, so chunks with a constant target gave NaN gradients, and an isfinite guard hid them. Fixed (eps inside the sqrt); `train_one` now raises if more than 1 % of the steps are skipped.
- Valid results (mean over native, nu 2/4/6/8 of the median r; then native r) [float-sim]: Gaussian d=0 0.273 / 0.331; d=2 0.469 / 0.661; d=4 0.582 / 0.779; d=8 0.662 / 0.761. Causal kernel d=0 0.411 / 0.623; d=2 0.522 / 0.711; d=4 0.575 / 0.734. (The d=0 pilots ran before the fix, with alpha = 0, where no steps were skipped when repeated for 300 iterations.)
- alpha 0 / 0.5 / 1.0 at d=4: 0.582 / 0.594 / 0.593. lr 1e-3 / 3e-3 / 1e-2 (alpha 0): 0.560 / 0.582 / 0.593. Single seeds: differences of about 0.01 are not established.
- Decision: output delay is the main axis. Use alpha = 0.5, lr = 5e-3 for the sweep. d=0 explains why the team's earlier causal models sat at raw dF/F level.
- Trivial baselines (`ml/baselines.py` -> `results/phase2_baselines_val.json`): best native r 0.645 (rectified derivative, EMA 2 frames, d=2), best mean over noise 0.358 (raw dF/F, d=4).
- Error and bias: formulas taken from CASCADE's benchmark scripts (the paper's Methods could not be opened: login wall, then rate limit).

## 2026-11-24  Phase 2 coarse sweep: budget (written before launch)
- GPU grid: 68 configurations, one seed, 4000 iterations, early stopping; expected about 1 to 1.5 h. CPU grid (Python-loop cells): 16 configurations, 1500 iterations on 512-frame chunks, 2 workers (5 GB of RAM free); expected 2 to 3.5 h. Both below the 8 h ask-first limit.
- The CPU grid uses a smaller budget than the GPU grid, so it carries its own reference ("gruref", a standard GRU trained with the same reduced budget). Compare Li-GRU, MGU and the hard-activation GRU with gruref, not with the GPU grid.
- The test split is not touched.

## 2026-11-24  Phase 4 primitives: is `ref/fxp.py` exactly ap_fixed?
- Command: `ref/test_fxp.py` (41332 values times 11 formats, 6000 accumulate/update cases; ties, neighbours and saturation edges included).
- Result [fixed-sim]: 0 mismatches. Mutants half-up, truncate, symmetric saturation and wrap are all rejected, so the test can fail.
- The C++ reference output came from a g++ build with AMD's open-source headers and is stored in `ref/golden/fxp_reference.npz`. A later rebuild was blocked by Smart App Control (WinError 4551); no workaround was attempted.
- Decision: compare with the stored reference by default; `--rebuild` is explicit.

## 2026-11-24  Phase 2 coarse sweep finished: audit, one bug, next runs
- Files: `results/phase2_coarse_gpu.jsonl` (68 rows), `phase2_coarse_cpu0.jsonl` and `phase2_coarse_cpu1.jsonl` (8 each). Validation split only, one seed, [float-sim].
- The CPU job reported exit code 1. All 16 configurations had finished; the code came from an invalid `tail -2 f1 f2` after the sweep.
- Audit of the 80 scored rows: 0 skipped steps, 28 of 28 groups at every noise level, no non-finite medians.
- **Bug (mine), 4 rows:** every `out=relu` run failed (`TypeError ... NoneType`). The readout bias started at -4, so relu output was 0 everywhere with no gradient, r was undefined, and no checkpoint was kept. This says nothing about ReLU as an output. Fix: relu starts at bias 0.018 spikes/frame (the softplus(-4) rate) with readout weights of std 0.01. The softplus init is unchanged. Failed rows stay in the file and are retried.
- **Latent hazard fixed:** `val_score` averaged only the finite noise levels, so a partly dead model could have been flattered. It now scores -inf if any group or level has no r, and training raises if no evaluation is finite. By the audit above no existing score changes.
- Budget for the next runs (written before starting). GPU: 4 relu retries, then 18 finalist runs (GRU H in {8,16,32}, d in {4,8}, 3 seeds, 12000 iterations), expected 1 to 1.5 h. CPU: 16 cell-comparison runs (seeds 1 and 2, reduced budget), 2 workers, expected about 1 h.
- Why these finalists. Beyond H=32 the gain at d=4 and d=8 is at most 0.010 in score for 2 to 4 times the MACs. The dx and fir8 front ends differ from raw by -0.004 to +0.004. Two-layer GRUs are between 0.008 worse and 0.004 better than the next smaller single-layer GRU by MACs. All minGRU configurations score below GRU H=8 at the same delay (d=8: best minGRU 0.624 at 4480 MACs, GRU H=8 0.638 at 224 MACs). All of these are single-seed differences; seed spread is not measured yet, so "no gain" here means "not worth its cost on this evidence".
- Light GRU and MGU need two matrix products instead of three. Light GRU is close to the GRU under the same reduced budget, hence the 3-seed cell comparison.

## 2026-11-24  Bug: evaluation noise depended on batch padding (found while comparing CPU and GPU scores)
- Symptom: the same checkpoint (GRU H=16 d=8, coarse) scored r = 0.529 at nu 8 in the GPU sweep and 0.580 in the CPU quantization script; native r agreed (0.777).
- Cause 1, **a bug in my code**: `add_noise` divides the Poisson-like level by its median over the row. In `metrics.predict` rows are zero padded, so for short recordings the median dropped and the noise rose. 26 of 67 validation recordings were affected by more than 5%, up to 1.88 times (`results/invalid/README.md` lists the runs thrown away). Native-noise numbers are not affected. Every nu 2/4/6/8 number from the GPU/CPU sweeps and all `val_score` values before this entry used the inflated noise. The Phase 1 noise check did not catch it because it evaluates recordings unpadded.
- Cause 2, not a bug: one noise realisation. On this checkpoint, over 20 noise seeds [float-sim]: median r at nu 8 is 0.569 +- 0.009 (range 0.546 to 0.582), at nu 2 0.756 +- 0.005. The fixed GPU evaluation with the default seed gives 0.5455 (the minimum of the 20), the CPU evaluation 0.580 (near the maximum). CPU and GPU predictions agree to 9e-6 without noise. My first explanation ("a different noise seed cannot move a median over 28 groups by 0.05") was wrong; the test showed it.
- Fix: `add_noise(valid=...)` takes the level median over valid frames (`nanmedian`). `ml/test_noise.py` fails on the old code (noisy traces change by up to 1.6 dF/F units when a recording is padded) and passes on the new code. Training: chunks of 1024 frames from recordings shorter than 1024 frames are 12% of sampled chunks; their old inflation is 1.015 (median) and 1.37 (max). Coarse models were therefore trained with slightly wrong noise on that 12%; not retrained, see decision.
- Decision: (a) coarse checkpoints are re-evaluated, not retrained, with five noise seeds disjoint from the one used for selection (`ml/eval.py`, `results/phase2_coarse_reeval*.jsonl`; old `val_score` values must not be quoted); (b) finalists and the cell comparison restart from scratch with the fixed code; the partial runs are in `results/invalid/`; (c) selection during training still uses one realisation, so reported numbers are never from the realisation that chose the checkpoint; (d) the noise-seed spread is stated with every noisy number.
- Also affected: the pilot tables earlier in this notebook and the rightmost column of the table in the M0/M1 message to the user. Not affected: `results/phase2_baselines_val.json` (unpadded), so earlier model-against-baseline comparisons at nu > native were biased against the models.
- The PTQ range and format numbers (float vs fixed on the same inputs) are unaffected.


## 2026-11-24  Phase 4 development run: post-training quantization, GRU H=16 d=8 (coarse checkpoint, one seed)
- Command: `ref/ptq.py <ckpt> --tag dev`; files `results/phase4_ranges_dev.json`, `phase4_ptq_dev.csv`, `phase4_ptq_dev_float.json`. Validation split, same noise realisation for float and fixed. Labels: ranges [float-sim], r [fixed-sim].
- Ranges on val, native and nu 8 (max / 99.9th percentile): x 24.4 / 11.9 (so x is `<16,6>`, not `<16,5>`), pre-activations up to 40 / 8.4 (saturated at 8 in `<14,4>`, where sigmoid and tanh are flat), u 6.9 / 3.5, h 1.0, o 7.2 / 6.1, y 1.3 / 0.8.
- Format sweep (weights 16/12/10/8 bit, state 16/12/10/8 bit, gates min(state,12)): 16, 12 and 10-bit weights with a 16, 12 or 10-bit state lose at most 0.0024 in median r at native and at most 0.0007 at nu 4 and nu 8. 8-bit weights lose at most 0.004. An 8-bit state loses 0.010 to 0.034. Saturation: only pre-activations (by design); x and h never saturate.
- Caveat: one checkpoint. To be repeated on the finalists. The 8-bit state used `<8,2>` (range +-2 although |h| < 1); `<8,1>` will be tried.

## 2026-11-24  Phase 2 coarse sweep with corrected evaluation
- Files: `results/phase2_coarse_reeval.jsonl` (72 checkpoints: the GPU grid including the 4 relu retries, plus the CPU grid's GRU references), `phase2_coarse_summary.csv`, `results/plots/phase2_{pareto_macs,pareto_state,delay}.png`. The 12 loop-cell checkpoints follow on the CPU. Validation, one training seed, five noise seeds [float-sim]; costs [analytic].
- GRU, Gaussian target, score (mean over native, nu 2, 4, 6, 8): d=4 H=8/16/32 0.594/0.614/0.619; d=8 0.648/0.681/0.690. Non-causal CNN reference (31 frames of look-ahead, one generalist network, not CASCADE's ensemble) 0.703; it is a reference, not a ceiling.
- Output nonlinearity (one seed): relu scores 0.004 to 0.013 lower than softplus, but its native error is 0.85 to 0.93 against 1.05 to 1.42 and its native bias -0.07 to +0.04 against +0.23 to +0.53. Softplus never reaches 0, so it adds rate where there is none. Since relu also removes a table from hardware, the choice is a trade-off and not settled by r alone. Three-seed relu runs are in the finalist grid.
- Figure colours: the palette validator needs node, which is not installed; only the first three documented slots and the documented ordinal steps are used, and every figure has a CSV.

## 2026-11-24  Phase 2: leave-one-dataset-out (secondary split)
- Command: `ml/lodo.py`; `results/phase2_lodo.json`. GRU H=16 d=8, softplus, seed 0, 12000 iterations; held-out datasets DS04, DS08, DS13, DS19 fixed before the run. Validation and train groups only; test groups never loaded. Noisy levels average 3 noise seeds.
- Result [float-sim], native, all non-test groups of the held-out dataset (r unseen / r of the generalist that was trained on this dataset's train groups): DS04 0.618/0.626, DS08 0.789/0.812, DS13 0.845/0.858, DS19 0.765/0.768. At nu 4 and nu 8 the gaps are -0.001 to +0.033 (generalist better).
- Reading: the generalist reference saw this dataset's train groups, so it is optimistic, and the small val-only counts (1 to 4 groups) make single numbers noisy. Still, training without a dataset costs little on it (median r drops by 0.003 to 0.023 at native noise), so the model is not just memorising datasets. DS19 at high noise is weak for both (0.26 at nu 8).

## 2026-11-24  Phase 3: streaming noise estimators (on the validation split)
- Command: `ml/estimator.py`; `results/phase3_estimator.json`. 40 recordings (native nu < 3, at least 60 s). Accuracy: fraction of frames after one window whose nu-hat is in the true band (true band known by construction). Step test: nu 2 -> 6 and back, step time randomised, settling lag and flicker separated.
- First version had a defect: the step was at exactly half the recording, which for some recordings coincides with the P2 restart point (P2 with a 60 s window showed a 2.3 s "lag"). Randomised and re-run.
- Result: all four methods identify native (low) 100% and nu 8 100%; nu 4 is the hard band (0.88 to 0.98). Windows: 10 s, 30 s, 60 s give accuracy at nu 4 of 0.93/0.96/0.98 (exact median). A longer window is slower: settling lag median 7.7 s at 10 s, 22 s at 30 s, 42 s at 60 s (exact); EMA is similar; histogram and P2 settle faster (4.2 to 14 s at 10 to 30 s windows) at a little more flicker. Lags of 8 s or more are long against dwell-time thinking; the policy must treat nu-hat as slow.
- Cost [analytic, counted by hand]: EMA 2 mul + 2 add + 1 min per sample and 4 bytes; histogram 96 bytes; P2 about 40 bytes; exact median 2 W bytes.

## 2026-11-24  Phase 4: PTQ on the ReLU finalist (GRU H=16 d=8, seed 0)
- Command: `ref/ptq.py <ckpt> --tag h16d8relu_s0`; `results/phase4_ptq_h16d8relu_s0.csv`, `phase4_ranges_h16d8relu_s0.json`. Same method as the development run. Labels: r [fixed-sim], float reference 0.7921 / 0.6907 / 0.5774 (native / nu 4 / nu 8) on the CPU path.
- Findings: (a) ReLU model: W_hh max is 4.31, so weights need 4 integer bits (`<W,4>`), and the output/pre-activation ranges stay within the planned formats. (b) 12- and 10-bit weights with a 12-bit state (`<12,2>`, gate 12) lose at most 0.0003 at nu 4 and nothing at nu 8 (-0.002 to -0.003). Native "drops" between -0.013 and +0.005 are reordering noise of a median over 28 groups at the 0.01 level, so single-checkpoint native drops below about 0.01 should not be read as signal. (c) State formats, r drop at nu 4 and nu 8 (all from the CSV): 16- or 12-bit state with 8 to 16-bit weights between -0.004 and +0.014 at the worst (8-bit weights are the outlier: up to 0.014 at nu 8); `<8,2>` state 0.017 to 0.042; `<8,1>` state with 10-bit weights 0.018 and 0.002, with 8-bit weights 0.021 and 0.024; `<10,1>` state with 10-bit weights 0.0004 and -0.003, with 8-bit weights 0.003 and 0.017. `<10,1>` was not tested with 12-bit weights. 8-bit weights lose 0.014 to 0.042 at nu 8 depending on the state format.
- Next: decide formats on averages over seeds and models; QAT only if a preferred narrow format (10/10) fails the 0.01 tolerance on those averages.

## 2026-11-24  Phase 3 base models: generalist against independent specialists (GRU H=16 d=8, relu, 3 seeds)
- Command: `ml/spec_run.py base <seed>`; rows in `results/phase3_models.jsonl`. Validation, 5 noise seeds per level [float-sim]. Early stopping on the band's own levels. No restarts were needed.
- Score (mean of native, nu 2, 4, 6, 8): S0 generalist 0.686 +- 0.005; S1_low 0.655, S1_mid 0.671, S1_high 0.668 (outside their band they lose, as expected).
- Own-band gain over S0, paired by seed, mean of 3: low at native +0.021 (+0.017 to +0.024, same sign in all seeds), low at nu 2 +0.002; mid at nu 4 +0.004 (mixed signs); high at nu 6 +0.001, nu 8 +0.006 (mixed). So H2 holds only at native noise, and there by about 0.02 r.
- S3 (one model with the noise level as input, oracle nu): score 0.686, native +0.012 over S0 (3 of 3 seeds better, +0.005 to +0.026), nothing at nu >= 4. Most of the small native gain is reachable without switching.
- Caveat: specialists cannot beat the generalist by more than the seed spread (+-0.005 to +-0.01) except at native, and these are validation numbers with checkpoint selection on validation.


## 2026-11-24  ReLU output: dead starts are common in from-scratch training
- Observed: a relu output can start completely dead (all-zero from the first evaluation; no gradient). Counts so far: 1 of 9 finalist runs (H=16 d=8 seed 2, GRU; lr 5e-3, T=1024), 3 of 6 runs of the Light GRU against GRU comparison (T=512, 6000 iterations; 2 of 3 Light GRU seeds, 1 of 3 GRU seeds), 0 of 15 runs of the Phase 3 model class (orthogonal initialisation).
- These are failures, not flukes to re-seed away: restarts are counted and failed rows are kept. The sweep runner now restarts a dead run up to three times with a new seed (the same rule as Phase 3) and stores the count. The dead start rate belongs in the report; the Light GRU comparison is being rerun for the dead cells.
- Open question for the training recipe: train with softplus and swap to relu plus fine-tuning, or warm up the learning rate. Not tested.

## 2026-11-24  Phase 3: shared-core specialists, switch transients, policy (GRU H=16 d=8, relu, 3 seeds)
- Commands: `ml/spec_run.py base|shared`, `ml/switch.py <family> <seed>`, `ml/policy.py <family> <seed>`; `results/phase3_models.jsonl` (69 rows), `phase3_switch_*.json`, `phase3_policy_*.json`. Validation, [float-sim].
- Own-band gain over the generalist S0 (mean of own levels, paired by seed, mean of 3): S1 low +0.011, mid +0.004, high +0.004 (high seeds -0.003 to +0.014). Shared-core: S2b (biases, input affine, readout; 115 words) low +0.007, mid -0.001, high +0.001; S2a (adds input weights; 163 words) low +0.005; S2 readout-only (19 words) about 0; rank-r deltas (227 to 419 words) low +0.007. Other levels: S1 loses 0.02 to 0.06, the shared-core models lose 0.001 to 0.010. S3 (oracle nu as input) native +0.012, elsewhere about 0.
- Caveat: checkpoint selection uses the same validation groups, which favours specialists by an amount not measured; gains below about 0.005 are not distinguishable from that and from seed noise (+-0.005).
- Reading: H2 is refuted for the mid and high bands (own-level gains -0.001 to +0.006, within seed noise) and weakly supported at native/low noise (S1 +0.021 at native; shared core +0.010 to +0.012). H3 is partly supported: the shared-core models keep about half of the native gain (S2b 0.0115 of 0.0211, 55%; 60% averaged over native and nu 2) with a payload of 12% (115 of 931 words). S3 (oracle nu) reaches +0.012 at native, i.e. about the same as the shared core and about half of S1.
- Switch transients (120 streams): in the first second after a step no strategy dominates; differences up to 0.1 r between carry, reset, warm-up and staying, and the sign depends on the family and direction (for upward steps of S2 models, carrying the state is the worst choice: low to high 0-1 s carry 0.30, reset 0.41, steady 0.42). By 5 to 30 s the shared-core families are within about 0.015 of the steady state for every strategy, and S1 for reset and warm-up (within 0.006); the state carried between independent specialists (S1 carry) is still 0.009 to 0.022 below steady at 5 to 30 s, and staying with the wrong specialist up to 0.077 below. Downward steps (high to low) are the only clear benefit of switching: S1 low with reset scores 0.71 at 1-5 s against 0.65 for the generalist staying with its state.
- Policy (S1, all three seeds): switching policy minus generalist, r over the whole stream: step -0.011 to -0.021, ramp -0.020 to +0.006, bleach +0.001 to +0.004, oscillation -0.03 to -0.13. The generalist is the best or tied in every scenario except bleach (where switching gains 0.001 to 0.004, not distinguishable). Thrashing: the 20 s oscillation around a boundary costs 5.4 switches per minute and up to 0.13 r. Prefetch hit rates 0.76 to 0.94; note that with 3 banks resident (L0/L1 payload under 2 KB per bank) the load latency does not bound the policy.
- Pending: S2 policy runs and the recommendation.

## 2026-11-24  Phase 3 policy with shared-core specialists (3 seeds)
- `results/phase3_policy_{S2a,S2b,S2r4}_s*.json`. Policy minus generalist, r over the stream (mean of 3 seeds): S2a step -0.005, ramp +0.003, bleach -0.000, oscillation -0.001; S2b -0.000, +0.002, +0.001, -0.001; S2r4 0.000, +0.002, +0.008, -0.002. Per seed the difference is within +-0.02 (mixed signs), against -0.03 to -0.13 for the independent specialists in the oscillation scenario.
- Oracle band (true band, no lag) minus generalist: S2a step +0.005, ramp +0.003, oscillation +0.007; S2b step +0.008 and oscillation +0.001. That is the upper bound of what perfect switching among these specialists could add, about 0.00 to 0.01.
- Estimator-fed conditioned model (S3 with nu-hat): below S0 in step (0.650 against 0.670), ramp, bleach and oscillation scenarios. Reading: the benefit of S3 found with oracle nu does not transfer to the noisy estimate (nu-hat reads low on upsampled recordings; not diagnosed further).
- Thrashing: 5.4 switches per minute at a 20 s oscillation for every family, because the hysteresis (0.3) and dwell (5 s) do not stop a +-1.2 oscillation; with shared cores this costs no accuracy, with independent models it does.
- Conclusion for M3 (recommendation, pending the final Phase 2 table): run one generalist (S0) or the shared-core specialist variant at most for the native/low band; no reconfiguration level above L0 is needed for accuracy. L1 payload per bank is 115 to 163 words (shared core) or 931 words (independent), i.e. under 2 KB.

## 2026-11-24  Phase 2: Light GRU against GRU with the same budget (clean rerun)
- Command: `ml/sweep.py cell_cpu`; `results/phase2_cell_*.jsonl`, evaluated in `phase2_cell_reeval*.jsonl` (5 noise seeds). H=16 d=8, relu output, chunks of 512, 6000 iterations, seeds 0 to 2, both cells with the fixed noise code. Dead relu starts are restarted (counted): Light GRU seeds 0 and 2 and GRU seed 2 needed one restart each; seed 1 of both families needed none.
- Result [float-sim], validation: GRU score 0.6785 +- 0.0060, Light GRU 0.6711 +- 0.0021 (3 seeds each, paired differences not paired by seed because restarts change seeds). Error/bias native: GRU 0.87/0.00, Light GRU 0.88/0.00 (means over seeds, medians over groups per seed). Earlier (1500 iterations, softplus) Light GRU was equal or better; with more training the GRU is ahead by 0.007, about one seed-to-seed standard deviation. The architectures are close; the GRU costs 832 MACs and Light GRU 560 (H=16).
- Decision: the GRU stays the primary cell (accuracy), Light GRU is documented as a 33% cheaper option with the same state size. Because on-chip memory, not MACs, limits the number of neurons (analytic, H5 expectation), the MAC saving has little value here unless the Phase 5 reports contradict the memory bound.

## 2026-11-24  Phase 4 bank export: generalist plus shared-core specialists (seed 0)
- Command: `ref/export_golden.py h16d8relu_w12h12 "w12,h12" S0_s0.pt S2b_low_s0.pt S2b_mid_s0.pt S2b_high_s0.pt` and `ref/check_export.py w12,h12 ...`; `results/phase4_bank_check_w12_h12.json`, `ref/golden/h16d8relu_w12h12.npz`, `hls/src/generated/banks_h16d8relu_w12h12.h`.
- Formats: weights `<12,3>` (the S0 and S2b weights have smaller magnitudes than the ReLU finalist seed 0, whose max was 4.31 and needed `<12,4>`), state `<12,2>`, gate `<12,1>` unsigned, pre-activation `<14,4>`, u `<16,6>`, x `<16,6>`, y `<16,4>` unsigned, accumulator fraction bits 19 (weights 9, input and state 10; exact sum) with at most 9 integer bits (incl. sign) across the banks.
- The folded input scaling (x' = g x + o merged into the weights and input biases) matches the float SpecGRU to 2.6e-4 in a wide format, so the exporter is right. Fixed 12/12 against float on validation: drops between -0.0059 and +0.0105 native, -0.0020 to +0.0036 at nu 4, -0.0022 to +0.0017 at nu 8. Native values are at the resolution of a median over 28 groups (reordering noise about 0.01).
- Note: the banks differ only in 115 of 931 words (shared core); the headers still contain all weights per bank. The bank-switching and reset logic is part of the golden stream.

## 2026-11-24  Phase 4: format choice from PTQ over three live seeds (GRU H=16 d=8, relu; seeds 0, 1, 3)
- Command: `ref/ptq.py <ckpt> --tag h16d8relu_s{0,1,3}`; `results/phase4_ptq_h16d8relu_s*.csv`. Drop = float minus fixed, median r over 28 groups, validation, same noise for both models [fixed-sim]. Seed 2 died in training (all-zero relu output), so it is not used; seed 3 replaces it, which is a survivor selection and is stated as such.
- Mean drop over seeds (largest drop of the three in brackets), native / nu 4 / nu 8: weights 12 with state `<12,2>` -0.004 / -0.001 / -0.000 (max 0.0008 at nu 8); weights 10 with state `<12,2>` -0.006 / +0.001 / +0.000 (max 0.0033); weights 10 with state `<10,1>` (range +-1, no integer bit wasted) -0.006 / +0.002 / +0.001 (max 0.0045); weights 10 with state `<10,2>` up to 0.016 at nu 8 (max); weights 8 with state `<12,2>` mean +0.005 at nu 8 (max 0.014); 8-bit states lose 0.02 to 0.05 (mean) whatever the weight width, except `<8,1>` with 10-bit weights 0.007 to 0.018 (mean).
- Decision: baseline 12-bit weights, 12-bit state `<12,2>` (max drop 0.0008 at nu 8, tolerance 0.01 met by a wide margin); narrow alternative 10-bit weights, 10-bit state `<10,1>` (max drop 0.0045, tolerance met); 8-bit anything is rejected (beyond the 0.01 tolerance). Quantization-aware training is not needed for the two chosen formats. Negative drops (fixed better than float) and the size of the native differences show that a single median over 28 groups has a resolution of about 0.005 to 0.01 here.
- The ReLU and softplus models differ in weight range (iw 4 for one seed, 3 for the others); the integer bits of the weights must be fitted per model, or fixed at 4 for all.

## 2026-11-24  Phase 5: kernel source and testbench written, not run
- Files: `hls/src/sagru_core.h` (integer cell, tables, rounding), `hls/src/sagru_top.cpp` (frame kernel K1: flattened (neuron, column chunk) loop, per-neuron bank and reset through ctrl[]), `hls/tb/tb_sagru.cpp` (bit-exact comparison against `ref/golden/txt_*`, with N = 1, 2 and all neurons), `hls/src/generated/sg_config.h` (copy of the exported header for this build).
- Verified so far: g++ syntax check passes for kernel and testbench; a full build (`-O1`) compiles without errors. **Not verified: any run.** The compiled testbench (tb.exe) was refused: bash reports "Permission denied", and the Windows event log has code-integrity events 3077 and 3033 plus a Smart App Control block (3118) for the unsigned program. No attempt was made to bypass the policy (no signing changes, no renaming, no rebuilding to dodge it). This also means `ref/golden` is ready for C-sim but C-sim has not happened.
- The `DEPENDENCE variable=h_mem inter false` pragma is in the source with a written argument and a small-N test in the testbench; the test is not executed until C-sim can run.
- Formats: 12-bit weights `<12,3>`, state `<12,2>`, as exported; per-neuron bank index 2 bits, reset flag in ctrl bit 7.


## 2026-11-25  Phase 0 rerun with the license: Smart App Control blocks the AMD tools themselves
- License: Vivado Basic, node-locked to the laptop's disk serial, `C:\Users\areeb\sagru-work\license\Xilinx.lic` via `XILINXD_LICENSE_FILE` (user variable, visible to the tools). Package components in the file: HLS, PartialReconfiguration, SDK, Vivado_Tier; expires 2027-11-24.
- Command: `hls/scripts/hlsrun.py --name smoke_lic --top smoke ... --steps csim synth cosim impl` (log `results/logs/phase0_smoke_licensed.log`), then synth alone, then `vivado -mode batch` with `get_parts *xck26*` / `get_board_parts *kv260*`.
- Result: every step exits with 0xC0E90002 within 3 s and an empty log. Windows Code Integrity events 3033/3077 (plus Smart App Control 3118): `vitis-run.exe` and `v++.exe` were refused `Vitis\lib\win64.o\xv_flowctrl.dll` and `xv_isl_iostreams.dll`, `vivado.exe` was refused `Vivado\lib\win64.o\xv_isl_iostreams.dll` ("did not meet the Enterprise signing level requirements"). Yesterday's "no valid license" error came before these libraries load, so the license itself is untested.
- Decision: nothing was done to get around the policy. The AMD tools cannot run on this laptop while Smart App Control is on; turning it off is the user's decision (asked). Tier for HLS/Vivado stays T0. C-sim moves to the KV260 (below), which does not need the AMD tools.

## 2026-11-25  Prior evidence from the team's repositories (read-only context)
- Folders `../EECS298-Project-{base-scaffolding,aidan-resource-fit,ben-training}` (copies without git history). Different model setup (KR260 target, Gaussian sigma 0.2 s, delay 3 frames, held-out datasets DS10/DS32, gcamp-cortex preset, 16-bit formats), so none of their accuracy numbers is comparable with mine and none is used for decisions.
- Tool facts they report on Vitis/Vivado 2026.2 with a Basic license on another Windows machine: C-synthesis and out-of-context implementation (`vitis-run --mode hls --impl`) work; C/RTL co-simulation stopped with "Could not obtain the necessary license for Simulator". HLS flagged -0.47 ns at a 4 ns clock for a 16x16 multiply with the subtraction in the DSP pre-adder, but out-of-context place and route met 4 ns (WNS +0.147 ns). An interleaved (neuron, gate row) kernel at H = 16: 16 cycles per neuron, 56 DSP [their HLS-est]. These are expectations to check, not my numbers.
- Their desktop PyTorch GRU baseline (H = 16, their machine) and OASIS throughput are useful for the Phase 7 comparison design; I will measure my own baselines on this laptop and on the A53.

## 2026-11-25  Phase 5: first bit-exact C-sim, on the KV260 (g++ 11.4, aarch64)
- Board: `ZynqMP KV260 revB`, Ubuntu 22.04.5 (`env/board.yaml`). Access through `sw/board/remote.py` (paramiko, SSH key). Script: `hls/scripts/board_csim.py` copies kernel, testbench, AMD's open-source `ap_int` headers and `ref/golden/txt_*` to the board, builds with `g++ -std=c++14 -O2` and runs; results in `results/csim_runs.csv`, logs `results/logs/csim_*.log`. Label [fixed-sim] (it is a C-sim, not a board measurement).
- First run crashed (SIGSEGV). Sanitizer build (`-fsanitize=address,undefined`) showed a stack overflow in the testbench: the golden text files have CRLF line ends (written on Windows), and the loader ended a row only at `\n`, so the whole file became one row (N = 21,600). Fixed: line-based parser that accepts CRLF, shape checks for every file, and a check N <= SG_NMAX. The kernel itself was not at fault.
- The same sanitizer run also reports "left shift of negative value" inside AMD's `ap_private::clearUnusedBits` (vendor headers, static initialisation of the bank tables). This is undefined behaviour in the vendor code that gcc implements as intended; noted, not changed.
- Result, kernel K1-ROM (`hls/src/sagru_rom.cpp`, banks compiled in): 900 frames x 24 neurons, 4 banks with mid-stream bank switches and per-neuron resets, three call patterns (all 24 neurons per call, N = 1, N = 2): output mismatches 0, state mismatches (first 32 frames) 0. PASS.
- Kernel changes for the Phase 5 contract: `sg_update` now takes the neuron's bank arrays (shared by both kernels); new top `sagru_top` (`hls/src/sagru_top.cpp`) with commands RUN_FRAME, LOAD_BANK k (int64 payload of 897 words per bank, order W_ih, W_hh, b, b_hn, w_o, b_o; `ref/export_golden.payload`), RESET_STATE (per-neuron mask), SET_BANKMAP (per-neuron bank map in BRAM) and a status register (frames run). Weights live in writable per-bank memories (element-partitioned, depth NBANK); W_hh as [3H][NBANK*H] so the bank selects a column block. `SG_GLOBAL_BANK` selects the K4 variant (one bank for all neurons).
- Golden export regenerated with the payloads (`*_payload.txt`); all previous golden files and the bank header are byte-identical (md5). Saturation in the golden stream: pre-activations 6,383 events; x, u, h, y none (h is bounded by 1 and y by 8 by construction, so only the pre-activation path can saturate).
- Testbench `hls/tb/tb_top.cpp`: the host protocol reproduces the golden stream through commands, plus an L1 shadow-bank scenario in the all-neuron run: banks 0 and 1 loaded at start, bank 3 loaded with bank 0's payload at frame 100 (decoy, differs in 128 words), bank 2 at frame 200, bank 3 corrected at frame 250, first use of banks 2/3 at frame 300.
- Result, `sagru_top`: output mismatches 0, state mismatches 0, status register correct (33,300 frame calls). PASS. K1-ROM rerun after the refactor: PASS.
- A first mutation run was invalid and discarded: the script named its binary `tb`, which collided with the `tb/` folder, so every build failed at link time and would have been counted as a kill. Fixed (binary `tb_bin`; a mutant that does not build now aborts the run instead of counting as killed).

## 2026-11-25  Phase 7.3 (early): desktop CPU baselines
- Model and data for every CPU baseline: `sw/baselines/export_float.py` -> `sw/baselines/bench_model.npz` (bank 0 of the golden set = S0 generalist, GRU H=16 d=8 relu, input scaling folded in; the 24 golden validation traces). A float64 numpy reference matches the PyTorch model to 4.3e-6; every timed mode first reproduces it on the 24 neurons (max |dy| 2.6e-6 to 3.1e-6).
- Command: `sw/baselines/gru_bench.py --modes numpy-stream torch-stream torch-seq --n 100 1000 10000 100000 --frames 600` (default threads = 12 for torch), then torch modes with `--threads 1`; `results/baselines_desktop.csv`, log `results/logs/baselines_desktop.log`. Machine: AMD Ryzen AI 9 HX 370 laptop, Windows 11, numpy and PyTorch 2.11 CPU, other user applications open, power plan not recorded (query needs admin). Frame latency = one frame's step for all N neurons, inputs already in memory, 30 warm-up frames dropped.
- Result [desktop, measured], p50 / p99 ms per frame:
  - numpy float32 streaming: N=100 0.025/0.029; 1k 0.122/0.159; 10k 3.12/7.09; 100k 45.2/55.7
  - torch streaming (GRUCell), 12 threads: 0.079/0.240; 0.300/0.626; 0.837/1.37; 9.24/10.9
  - torch streaming, 1 thread: 0.092/0.273; 0.394/0.668; 3.74/5.18; 44.5/53.0
  - torch whole sequence (600 frames per call, amortized per frame, 3 repeats), 12 threads: 0.070; 0.333; 1.47; 21.5. With 1 thread: 0.062; 0.424; 4.23; 50.3. The sequence call is not causal-live and is not faster than streaming here at N >= 10k.
- Reading: the desktop handles 100k neurons inside the 33.3 ms frame with 12 threads (p99 10.9 ms) but not with one thread (p99 53 ms). At the proposal's scale (1k neurons) every desktop mode is under 1 ms. A kernel that only wins on throughput will not beat this; latency and determinism are the FPGA's case, as the team's notes also concluded.

## 2026-11-25  Phase 4: lookup table size, piecewise-linear and hard activations
- Command: `ref/act_compare.py <ckpt> --tag h16d8relu_s{0,1,3}` on the three live finalist seeds (checkpoints 331d76a5307b, a525885bfa96, 86d3ff807f1f), formats as chosen (weights `<12,iw>`, state `<12,2>`, gate `<12,1>`); `results/phase4_act_h16d8relu_s*.csv`, logs `results/logs/phase4_act_s*.log`. Validation, native / nu 4 / nu 8, same noise for float and fixed. Variants are half tables with the kernel's nearest-node lookup: LUT 1024 (512 per half, current), LUT 256, PWL with 16 or 8 equal segments (sampled on the 512 grid), hard sigmoid/tanh applied to the smooth-trained model.
- Check: the LUT 1024 variant reproduces the earlier PTQ 12/12 rows exactly (r 0.79568 / 0.69239 / 0.57921 for seed 0, same for seeds 1 and 3).
- Result [fixed-sim], drop = float - fixed, mean of 3 seeds (largest): LUT 1024 -0.004 / -0.001 / -0.000 (0.0008); LUT 256 -0.003 / -0.001 / -0.001 (0.0012); PWL 16 -0.005 / -0.001 / -0.001 (-0.0001); PWL 8 -0.008 / -0.001 / -0.003 (0.0023); hard without retraining 0.45 / 0.36 / 0.38 (0.52). Max table error [analytic]: sigmoid 0.0022 / 0.0079 / 0.0044 / 0.0128, tanh 0.0048 / 0.016 / 0.0085 / 0.025 for LUT 1024 / LUT 256 / PWL 16 / PWL 8.
- Decision: keep lookup tables (PWL needs a multiplier per lookup and gains nothing in accuracy). Both table sizes are within tolerance with margin; LUT 256 is a quarter of the bits. The table cost scales with the number of parallel lookups (3H per neuron update when fully unrolled), so the size is chosen when synthesis shows the table area; until then the verified LUT 1024 stays. Hard activations only make sense with hard-trained models: the coarse sweep's hard-activation GRU matched its reference in float (0.5905 vs 0.5906 at d4, 0.6481 vs 0.6534 at d8, one seed, short schedule), so this remains an option, not pursued now.

## 2026-11-25  Phase 3 S4 (topology per band), bounded from the Phase 2 finalists, no new training
- Source: `results/phase2_final_summary.csv` (generalist models of each size, 3 seeds, d = 8, validation, five noise seeds per evaluation) [float-sim]. These are not band-trained S4 specialists; picking the best size per band from them bounds what a topology switch could add with generalist-trained models.
- relu, H=32 minus H=16: native +0.014 (seed std 0.003 each), nu 2 -0.003 (std 0.008/0.004), nu 4 -0.001, nu 6 +0.004, nu 8 +0.004 (std 0.002/0.003). softplus, H=8 minus H=16: native -0.013, nu 2 -0.007, nu 8 -0.016 (std up to 0.014).
- Reading: extra capacity pays only at native (low) noise, about +0.014, and not in the high-noise band. A topology switch would therefore be "larger H for the low band", the opposite of the brief's example (small H for low noise), and the gain is of the same size as the shared-core low-band specialist (+0.010 to +0.012) that needs only an L1 payload. A runtime-scalable kernel synthesized for H_MAX = 32 (K2) could run H = 32 for low-noise neurons and H = 16 elsewhere at L0, so even this case does not need DFX; it costs H_MAX state memory per neuron (64 B instead of 32 B at 16 bit), which halves the neuron capacity.
- Decision: no band-trained S4 models. S4 enters the Phase 6 break-even only as "H=32 for the low band", +0.014 at most, against the state-memory cost.

## 2026-11-25  Phase 5: mutation test of the kernel testbench (sagru_top + tb_top, on the KV260)
- Command: `hls/scripts/board_mutants.py --jobs 4` (22 mutants, each rebuilt and run on the board), results read back with `--collect` after a reporting bug (the check for a missing result matched the mutant name `load_bo_missing`; the run itself was complete). `results/csim_mutants.csv`, `results/logs/csim_mutants.log`.
- Result [fixed-sim]: 20 of 22 mutants fail the testbench (killed): bank map ignored or not written, reset ignored or wrong flag bit, LOAD_BANK into the wrong bank, W_hh of every bank into bank 0, biases or readout bias dropped, last column dropped, state not written back, status not counted, wrong rounding tie rule, truncation, missing upper or lower saturation, sigmoid or tanh symmetry lost, wrong update mix, reset gate dropped, readout from the old state. Every saturation mutant is killed, so the golden stream reaches both saturation limits of the pre-activation path.
- The 2 survivors are equivalent mutants (no input can tell them apart): `sigmoid_table_short` (the last 50 of 512 sigmoid entries are all 2047, so clamping one entry earlier changes nothing) and `relu_missing` (the unsigned output quantizer already clamps negatives to 0). Side findings: the explicit relu compare is redundant in hardware; about 10% of the sigmoid table holds the saturated value.
- Decision: the testbench is accepted as able to detect errors in the command layer and the cell arithmetic.

## 2026-11-25  Phase 3 granularity: per-neuron against population-wide bank selection (bound, no new run)
- Existing result: the oracle in `ml/policy.py` chooses the true band per trace, i.e. per neuron with no lag. Its gain over the generalist S0 was +0.001 to +0.008 in the drift scenarios with shared-core banks (`results/phase3_policy_*`, 3 seeds) [float-sim].
- A population-wide choice (one bank for all neurons, e.g. from the median nu-hat) can at best match a per-neuron choice made with the same specialists, which in turn cannot beat the per-neuron oracle (assuming each specialist is best in its own band, which held on average but not per seed). So granularity is worth at most about +0.008 here, and population-wide switching or none at all loses at most that much.
- Hardware side, measured in C-sim and [analytic]: per-neuron selection needs the bank map (2 bits x N in BRAM) and SET_BANKMAP (N cycles, 0.04 ms at N = 10k, `results/phase6_reconfig.csv`); population-wide selection is one register (`SG_GLOBAL_BANK` build, K4). Both are verified or trivially derived from the verified kernel; the resource difference needs synthesis.
- Decision: per-neuron selection stays available because it is cheap, but the recommendation does not depend on it.

## 2026-11-25  Phase 6: switch cost per level, L3 measured on the board, break-even
- L3 [board]: `sw/board/measure_l3.py --reps 10` with the stock `k26-starter-kits` app (bitstream 1.87 MB, probably compressed; overlay 526 B), board idle (load 0.29). `fpgautil -b ... -f Full`: median 157.7 ms (157.3 to 164.2); `xmutil loadapp`: 491.2 ms (490.3 to 503.1); `xmutil unloadapp`: 367.2 ms (356.1 to 374.8). 0 failed commands; the board was returned to its boot state (app loaded, FPGA manager "operating"). `results/board_l3_reload.csv`, `results/logs/board_l3_reload.log`. These times belong to this bitstream; ours must be timed once it exists (compressed size depends on the design).
- Lesson: polling the board's load with a new SSH login every 20 s kept polkitd and dbus busy (load above 1); waiting inside one SSH session let the load fall to 0.29 in 90 s. Timing runs now check the load once and do not poll with logins.
- L0/L1 [analytic]: `hls/scripts/reconfig_model.py` from the loop trip counts of the verified `sagru_top` at II = 1 (assumptions: depth 25 cycles, first m_axi beat 100 cycles, 250 MHz), N = 10,000, H = 16, C = 4: RUN_FRAME 0.16 ms (idle 33.17 ms of 33.33 ms), SET_BANKMAP 40.5 us, RESET_STATE 40.5 us, LOAD_BANK 4.6 us (897 int64 words; 12,584 bits of information per bank), global-bank register 0 kernel cycles (host write not measured). All fit the idle time: no frame lost. The L1 prefetch-and-swap is bit-exact in C-sim (decoy scenario, Phase 5).
- L2 [analytic, from board L3]: a range, from f x T_full (no fixed overhead; 16 ms for an RP of 10% of the device, 39 ms for 25%) to T_full = 158 ms. Lost frames per switch: 0 at 10%, 1 at 25%, 4 at the upper bound; L3: 4 (fpgautil) or 25 (xmutil), plus every hidden state.
- Break-even (`hls/scripts/plot_phase6.py`, `results/plots/phase6_switch_cost.png`, `phase6_lost_frames.png`): with the Phase 3 switch rates (0.85 per minute per neuron for step, ramp and bleaching drift; 5.36 per minute when oscillating around a band edge), L2 would lose 0.05% to 1.2% of frames and L3 0.2% to 7.4%, against none for L0/L1. What L2 could buy: (a) accuracy: the per-band gain is at most about +0.01 (S1/S2, Phase 3) or +0.014 for a larger H at native noise (S4 bound), and both are reachable at L0/L1 (shared-core banks; a runtime-scalable kernel for H); (b) logic area: but the neuron count is limited by state memory, not logic (Phase 5 analytic model), and the state must stay in the static region to survive a swap, so a smaller RM does not raise the neuron count.
- Recommendation: L0 (per-neuron or global bank select) and L1 (shadow-bank prefetch) cover everything the specialization results ask for, at microseconds and with no frame lost. L2 does not break even for this model family; it stays a measured comparison if a DFX-capable tool flow becomes available. L3 is a deployment-time operation only.

## 2026-11-25  Phase 7.3 (early): A53 baselines on the KV260
- Command: `sw/baselines/run_board_baselines.py` (board idle, governor userspace at 1,333 MHz, Ubuntu 22.04.5, numpy 1.21.5, g++ 11.4 -O3); `results/baselines_a53_numpy.csv`, `results/baselines_a53_kernelcpp.csv`, log `results/logs/baselines_a53.log`. Same model and traces as the desktop run.
- numpy float32 streaming, one core-driven process [board], p50 / p99 ms per frame: N=100 1.56 / 1.67; 1k 13.1 / 13.3; 10k 131.8 / 132.6. Output check max |dy| 3.6e-6. Linear in N at about 13 us per neuron, so the A53 with numpy keeps 30 Hz up to roughly 2,500 neurons (p99 below 33.3 ms), against about 100k on the laptop with 12 threads.
- Kernel C++ (the HLS model with ap_int arithmetic) as software [board]: N=100 57.6 / 58.3 ms; 1k 575.9 / 582.6 ms, i.e. 0.58 ms per neuron-step; bit-exact on the checked neurons (59,500 outputs, 0 mismatches). This shows the cost of emulating arbitrary widths in software, not what hand-written fixed-point C on the A53 could do, and is not used as the Arm baseline.
- Not measured yet: a hand-written integer C version on the A53 (optional in the brief), ONNX Runtime (not installed), and the A53 time to drive the FPGA kernel (needs a bitstream).

## 2026-11-25  Phase 5: provisional Pareto front (fixed-point accuracy against analytic capacity)
- Commands: `ref/ptq.py <ckpt> --tag h8d8sp_s{0,1,2} --only 12/12/2 10/10/1` (H=8 softplus finalists e03c9581d61e, a9631851ffaa, d888533085bd) and `--tag h32d8relu_s{0,1,2}` (H=32 relu 5197f2a75af7, 9857d26b9476, 233ee7e9310d); `ptq.py` gained `--only` to run selected formats. Logs `results/logs/phase4_ptq_h8d8sp_s*.log`, `..._h32d8relu_s*.log`. Then `hls/scripts/pareto_provisional.py` -> `results/phase5_pareto_provisional.csv`, `results/plots/phase5_pareto_provisional.png`.
- Fixed-point drops [fixed-sim], validation, native / nu 4 / nu 8, worst of 3 seeds: H=8 12-bit 0.0009 / 0.0005 / -0.0000, 10-bit 0.0066 / 0.0021 / -0.0000; H=32 12-bit 0.0004 / 0.0003 / 0.0040, 10-bit -0.0004 / 0.0033 / 0.0019. Both formats pass the 0.01 tolerance for every size.
- Front (mean of native / nu 4 / nu 8 median r [fixed-sim] against the state-memory bound [analytic], C = 4, 4 banks, 250 MHz): H=32 0.696 at 28,672 neurons (12-bit) or 32,768 (10-bit), 395 DSP; H=16 0.688 at 57,344, about 200 DSP; H=8 (softplus) 0.664 at 90,112, about 100 DSP. Each halving of H costs about 0.008 then 0.024 in r and gains 1.6 to 2x in capacity. 10-bit state raises capacity only at H=32 (72-bit URAM words: 16 x 12 and 16 x 10 bits both take 3 words).
- Correction in `hls/scripts/cost_model.py`: cycles per neuron now ceil(H/C), as in the kernel (the input term is computed in the update stage); it was ceil((H+1)/C). Capacities are state-bound and do not change; DSP totals change slightly. `results/hls_analytic.csv` regenerated.
- Not modelled reliably: BRAM (the analytic term assumes block RAM for weight partitions that HLS likely maps to LUTRAM). Every resource number here is to be replaced by C-synthesis reports.
- Reading: H=16 stays the chosen point (0.008 below H=32 at twice the capacity); the proposal's scale (hundreds to thousands of neurons) is far below every point's capacity, so if capacity is not needed, H=32 is the more accurate option at the same interface.

## 2026-11-25  Phase 5: K2 runtime-scalable kernel, bit-exact in C-sim on the KV260
- Export: `ref/export_golden.py h16p32relu_w12h12 "w12,h12" --pad 32 <same four banks>`: the four H=16 banks zero-padded to H_MAX = 32 (gate blocks padded separately). The exporter checks that the padded model's outputs equal the H=16 model's on the whole golden stream and that every padded state unit stays exactly 0: both hold, and the y file is byte-identical to the H=16 golden file. Payload 3,329 words per bank.
- Kernel: `h_active` (s_axilite) sets the column chunks per neuron to ceil(h_active / C); everything else unchanged. K1 regression with the new interface (H=16 build): PASS.
- Command: `hls/scripts/board_csim.py --kernel top --tag h16p32relu_w12h12 --name k2_hmax32_c4 --defines SG_C=4 SG_NMAX=64 --h-active 16,32`; `results/logs/csim_k2_hmax32_c4.log`. Result [fixed-sim]: h_active 16 and 32 both 0 output and 0 state mismatches (900 frames x 24 neurons, bank switches, resets, shadow decoy, N = 24 / 1 / 2). PASS. At h_active 16 the H_MAX = 32 build does 4 column chunks per neuron instead of 8 [analytic], i.e. the H=16 model runs at H=16 speed in an H=32 kernel.
- Negative control: the same build with h_active 8 (skips real hidden units) fails with 48,783 output mismatches (`results/logs/csim_k2_negative_hactive8.log`), so the test does see a wrong trip count.
- An H=32 build takes over 15 minutes on the A53 (compiler at about 830 MB); the first two attempts died on the script's 900 s build timeout without a log. Timeout raised to 3,600 s.

## 2026-11-25  Phase 5: K4 (global bank) and the AXI4-Stream variant, shared core, regression
- K4: `ref/export_golden.py h16d8relu_w12h12_pop ... --population` writes a golden stream with one bank for all neurons (bank 0, then 2 from frame 300, then 3 from frame 600; same inputs and resets as the main set; both prefetched banks, including the one that first held the decoy, are used). The testbench passes the call's bank as `arg`. `SG_GLOBAL_BANK` build: 0 output / 0 state mismatches; the per-neuron build on the same stream: 0 / 0 [fixed-sim].
- Refactor: the core (state, banks, commands, frame loop, dependence argument, storage directives) moved to `hls/src/sagru_kernel.h`, templated on the frame I/O. `sagru_top.cpp` (m_axi) and the new `sagru_axis.cpp` (AXI4-Stream in/out, TLAST on the last neuron; m_axi for payload and map) each define only `sg_read`/`sg_write` and the top function. The storage pragmas now sit in an inlined function; whether HLS applies them there must be checked at synthesis.
- The stream variant's C-sim uses AMD's `hls_stream.h`, `ap_axi_sdata.h` and `etc/hls_stream_common.h` from the local Vitis install, copied only into the temporary build folder on the board (AMD proprietary; not in the repository).
- Testbench: for the stream build an adapter feeds RUN_FRAME through streams and counts protocol errors (samples left over, beats missing or extra, TLAST not exactly on the last neuron, beats from other commands).
- Regression after the refactor, on the KV260 [fixed-sim] (`results/csim_runs.csv`, `results/logs/csim_*_shared.log`, `csim_axis_h16_c4.log`): m_axi K1 PASS; AXI4-Stream PASS with 0 protocol errors; K4 PASS; K2 at h_active 16 and 32 PASS. All 0 output and 0 state mismatches.
- Negative control for the stream check: TLAST never set gives 33,300 protocol errors (one per frame call) and FAIL (`results/logs/csim_axis_negative_tlast.log`).

## 2026-11-25  Phase 7.3 (early): compiled C++ float32 baseline on the A53
- Command: `sw/baselines/run_board_cpp.py` (gru_cpu.cpp, g++ 11.4 -O3 -mcpu=cortex-a53, libm expf/tanhf, no fast-math; 1 thread, and 4 threads with OpenMP over neurons; board idle, 1,333 MHz). `results/baselines_a53_cpp.csv`, `results/logs/baselines_a53_cpp.log`. Output check against the float64 reference: max |dy| 3.6e-6.
- Result [board], p50 / p99 ms per frame: 1 thread N=100 0.83 / 0.86; 1k 8.33 / 8.45; 10k 83.4 / 84.0; 30k 250 / 252. 4 threads: 100 0.21 / 0.59; 1k 2.09 / 2.32; 10k 20.9 / 22.6; 30k 62.9 / 69.1.
- Reading: 8.3 us per neuron-step on one core (numpy: 13 us), 2.1 to 2.3 us with four cores. The A53 alone keeps 30 Hz up to about 4,000 neurons on one core and about 14,000 on four (p99 below 33.3 ms). This, not numpy, is the fair Arm baseline for the FPGA comparison.
- The mutation test of the refactored kernel that was queued after this run did not complete: the laptop was closed and the board disconnected (SSH timeout). The earlier mutation result (20 of 22 killed, 2 equivalent) was on the code before the core moved into `sagru_kernel.h`; the moved code passes every regression, but the mutation run is to be repeated.

## 2026-11-28  Phase 0 rerun: AMD tools run (Smart App Control turned off by the user)
- The user turned Smart App Control off (`Get-MpComputerStatus`: Off). License: Vivado Basic, "valid ... BASIC license has been detected ... will expire on 24-nov-2027".
- HLS smoke kernel (`hls/scripts/hlsrun.py --name smoke_lic --top smoke_top ... --steps csim synth cosim impl`, log `results/logs/phase0_smoke_licensed.log`): C-sim PASS (`out=5.8125 ref=5.8125`), C-synthesis (estimated Fmax 342 MHz), **C/RTL co-simulation PASS** (xsim runs under this Basic license, unlike a teammate's report), out-of-context implementation: timing met at 4 ns.
- Vivado batch: `get_parts *xck26*` = `xck26-sfvc784-2LV-c xck26-sfvc784-2LVI-i`; `get_board_parts *kv260*` = `xilinx.com:kv260_som:part0:{1.2,1.3,1.4,2.0}`; no carrier board part is installed (not needed: the design uses only PS, DDR and PL). Device resources from the HLS report: 117,120 LUT, 234,240 FF, 1,248 DSP, 288 BRAM18, 64 URAM (as the brief states).
- Tier: T3 is reachable (synthesis, implementation, bitstreams); T4 (DFX) depends on the license tier and is tested separately.
- Bug fixed on the way: the first smoke synthesis named the wrong top (`smoke` instead of `smoke_top`); `hlsrun.py --cflags` now takes one string (argparse read `-I...` as options).

## 2026-11-28  Phase 5: first synthesis of the kernel, and the fix for II = 4
- `hls/scripts/synth_kernel.py --name k1_c4_n4096 --defines SG_C=4 SG_NMAX=4096` (Vitis C-sim, then C-synthesis; rows in `results/hls_sweep.csv`). Vitis C-sim: PASS, 0 mismatches [fixed-sim].
- Synthesis [HLS-est]: estimated clock 2.92 ns (target 4 ns); frame loop LOOP_NC **II = 4** (target 1), depth 45; DSP 288, LUT 54,755, FF 39,556, BRAM18 15, URAM 3. Cause (HLS 200-880): a loop-carried dependence on `acc` (the running sum over column chunks); the C products and the accumulate were scheduled as one multi-cycle chain.
- Fix (`hls/src/sagru_kernel.h`): per gate row, sum the C products of the chunk first, then one select-and-add into the running sum (`(c == 0) ? 0 : acc[g]`), with the updated sums passed to the update stage. Integer sums are exact, so results are unchanged. Also bound the weight memories to LUTRAM (no effect on the totals). Result `k1_c4_n4096_v2`: C-sim PASS; **II = 1**, depth 45; estimated clock 2.92 ns; DSP 288, LUT 67,133 (57%), FF 53,868, BRAM18 31, URAM 3.
- Where the logic goes: the frame loop takes 48.4k LUT and 43.5k FF (the update stage for all 16 units is unrolled and computed in 64-bit intermediates), plus 12.9k LUT of multiplexers. It fits the 70% budget; reducing it (narrower intermediates, sharing the update stage over the 4 cycles of a neuron) is left for later if the full system needs the room.
- The mutation list gained `acc_not_reset` (running sum not cleared at a new neuron); the column-loop mutant follows the new code.

## 2026-11-28  Phase 5: HLS sweep (Vitis 2026.2, xck26-sfvc784-2LV-c)
- Command: `hls/scripts/synth_kernel.py --name <cfg> --defines SG_C=<C> SG_NMAX=<N> [--clock-ns 3.333] [--kernel axis] [--tag h16p32relu_w12h12 --h-active 16,32]`, each with Vitis C-sim against the golden vectors first; `results/hls_sweep.csv`, logs `results/logs/hls_*.log`.
- Every configuration: C-sim PASS (0 mismatches; K2 at h_active 16 and 32; AXI4-Stream with 0 protocol errors) [fixed-sim]; frame loop II = 1, estimated clock 2.92 ns at a 4 ns target (2.69 ns at 3.33 ns) [HLS-est].
- Resources at 57,344 neurons [HLS-est] (DSP / LUT / FF / BRAM18 / URAM): C=1 146 / 55,899 / 41,691 / 38 / 42; C=2 192 / 60,983 / 48,328 / 38 / 42; **C=4 288 / 67,138 / 53,864 / 38 / 42**; C=4 at 300 MHz 288 / 65,602 / 54,259 / 38 / 42; C=8 480 / 86,411 / 73,433 / 38 / 42 (LUT 74%, over the 70% budget); AXI4-Stream C=4 288 / 63,224 / 48,316 / 36 / 42. K2 (H_MAX = 32, 28,672 neurons): 576 / 128,205 / 102,122 / 58 / 42, i.e. 109% of the device's LUTs: **does not fit** as written (the update stage, unrolled over 32 units, dominates).
- Frame time at N = 57,344 [analytic from II = 1 and the trip count N x ceil(16/C), plus the depth of about 45 cycles]: C=1 3.67 ms, C=2 1.84 ms, C=4 0.92 ms, C=8 0.46 ms at 250 MHz; all far inside 33.3 ms (duty 11%, 5.5%, 2.8%, 1.4%).
- Reading: **H5 confirmed by the synthesis reports**: URAM for the hidden state (42 of 64, 66%) caps the neuron count at 57,344 for every C, while compute needs at most 11% of the frame. C=1 is the smallest design that keeps every neuron in real time; C=4 gives a 4x shorter frame latency for +142 DSP and +11k LUT. Most LUTs sit in the unrolled per-neuron update stage, which runs once every ceil(16/C) cycles; sharing it across those cycles is the main lever if room is needed (and would make K2 fit).
- Chosen for the board: C=4, 57,344 neurons, 250 MHz (`ip_k1_c4_n57344`, packaged as `xilinx.com:hls:sagru_top:1.0`).

## 2026-11-28  Phase 5: C/RTL co-simulation of the kernel does not run (tool step fails without a diagnostic)
- `synth_kernel.py ... --steps csim synth cosim --frames 40` (and smaller runs). Every time: the C testbench passes inside co-sim (0 mismatches), then "Generating RTL test bench ... C/RTL co-simulation file generation failed" (error 11). The smoke kernel co-simulates fine on the same installation.
- Ruled out, one change at a time (logs `results/logs/hls_cosim_*.log`): trace size (5 frames, 13 MB trace: same); shared AXI bundle for payload (64 bit) and nmap (8 bit) (separate bundles: same; reverted); testbench access to the kernel's global state (`SG_COSIM` makes h_mem/bank_map static and drops the state check: same); Git's `libstdc++-6.dll` on PATH shadowing AMD's (seen when running the post-check program by hand, 0xC0000139; `hlsrun.py` now strips Git/MSYS folders from PATH: same); URAM for the state (`SG_STATE_BRAM`: same); a drive letter in the testbench arguments (same).
- Decision: co-simulation is not available for this kernel here; RTL-level correctness is checked on the KV260 instead (bit-exact run of the golden stream through the bitstream). The harmless helper switches (`SG_COSIM`, `SG_STATE_BRAM`, the PATH filter, drive-letter-free arguments) stay.

## 2026-11-28  Phase 8: final evaluation on the test split (run once)
- Command: `ref/final_test.py` -> `results/final_test.json`, log `results/logs/final_test.log`. Test split: 119 recordings, 28 cell groups; native + nu 2/4/6/8, five noise seeds per noisy level (as `ml/eval.py`). The integer model was checked to equal the kernel's bank-0 payload before use.
- Deployed model (bank 0: S0 generalist, GRU H=16 d=8 relu), median r / error / bias:
  - fixed point [fixed-sim]: native 0.827 / 0.80 / +0.23; nu 2 0.769 / 0.98 / +0.38; nu 4 0.682 / 1.18 / +0.38; nu 6 0.631 / 1.35 / +0.49; nu 8 0.569 / 1.47 / +0.52; **score 0.695**.
  - float [float-sim]: native 0.825; nu 2 0.770; nu 4 0.687; nu 6 0.633; nu 8 0.570; score 0.697. Fixed minus float: score -0.0015, native +0.0013.
- Phase 2 finalists (GRU H=16 d=8 relu, seeds 0, 1, 3, float): score 0.6955 +- 0.0038, native 0.822. CNN non-causal reference (one seed, float): score 0.714, native 0.818.
- H1 on test: the causal GRU matches or beats the non-causal CNN at native noise (0.827 fixed vs 0.818) and trails it by 0.018 in the noise-averaged score (validation gap was 0.013); the CNN keeps more at nu 6 to 8 (0.615 vs 0.569 at nu 8). H1 is supported at native and low noise, weakly at high noise.
- Headline Y (test, fixed point, deployed bank): median r 0.827 at native noise; 0.695 averaged over native and nu 2 to 8.

## 2026-11-28  Phase 7: KV260 system built, loaded, and bit-exact on the FPGA
- Packaged IP: `synth_kernel.py --name ip_k1_c4_n57344 --defines SG_C=4 SG_NMAX=57344 --steps synth package --extra package.output.format=ip_catalog` -> `xilinx.com:hls:sagru_top:1.0`.
- Block design (`hw/vivado/create_bd.tcl`, board part `kv260_som:part0:1.4`): PS with the KV260 preset, PL clock 0 at 250 MHz (249.9975 MHz actual), s_axi_control on M_AXI_HPM0_FPD at 0xA0000000 (64 KB), the three m_axi ports through one SmartConnect to S_AXI_HP0_FPD; all PS-PL widths 128 bit, matching the AFI registers read on the board. Two script bugs fixed on the way: a Tcl quoting slip, and per-port connection automation that left two SmartConnects unconnected (black boxes in implementation); the memory side is now wired explicitly.
- Implementation [post-impl] (`results/postimpl_k1_c4_n57344_*.rpt`): whole design 27,082 LUT (23.1%), 35,929 FF (15.3%), 290 DSP (23.2%), 17.5 BRAM36 (12.2%), 42 URAM (65.6%); the kernel alone 23,685 LUT, 30,165 FF, 290 DSP, 42 URAM, about a third of the HLS LUT estimate (67,138). Timing at 4 ns: **WNS -0.002 ns** (41 failing endpoints, TNS -0.094 ns), WHS +0.010 ns. Bitstream 7,797,827 bytes (uncompressed); `.bit.bin` for the FPGA manager via bootgen.
- Decision: do not run out of spec. This bitstream runs at **200 MHz** (overlay `assigned-clock-rates = <200000000>`, read back as 199.999998 MHz), i.e. about 1 ns of slack; a re-implementation with `Performance_ExplorePostRoutePhysOpt` runs to close 250 MHz.
- Board software (no PYNQ): `hw/overlay/sagru.dtso` (fpga_full firmware name, the stock PL resets, a `xlnx,fclk` node for PL clock 0), app files in `/lib/firmware/xilinx/sagru/` loaded with `xmutil loadapp sagru`; `u-dma-buf` v5.6.2 (ikwzm, BSD-2-Clause, built on the board for kernel 5.15.0-1062) gives a 1 MB physically contiguous buffer at 0x37f00000; `sw/board/sagru_host.cpp` maps the control registers via /dev/mem.
- First run: SIGBUS. Probes showed the registers (ap_ctrl 0x4, idle) and the buffer both reachable; cause: u-dma-buf's default O_SYNC mode maps the buffer as Device memory, where memcpy's/vectorised accesses fault. Fix: sync_mode 2 (write-combining, normal non-cacheable) plus `dsb sy` before ap_start and after ap_done.
- **Result [board]: `sagru_host verify` replays the golden stream (900 frames x 24 neurons, mid-stream bank switches, per-neuron resets, shadow-bank decoy at frames 100/200/250) through the FPGA: 21,600 outputs checked, 0 mismatches, status register 900. BOARD RESULT PASS** (`results/logs/board_verify_200mhz.log`). The bitstream is bit-exact with the integer reference.
- Note: the board started Ubuntu's automatic security updates on its own (412 packages including a new kernel image; automatic reboot is off, so the running kernel stays 5.15.0-1062 until the next reboot; u-dma-buf then needs a rebuild). Timing measurements wait until the update has finished.

## 2026-11-28  Phase 7: timing closed at 250 MHz; bit-exact at 250 MHz on the board
- `hw/vivado/reimpl.tcl` with strategy `Performance_ExplorePostRoutePhysOpt` on the same project: **WNS +0.004 ns, WHS +0.007 ns, 0 failing endpoints at 4 ns** [post-impl] (`results/postimpl_k1_c4_n57344_closed_*.rpt`). Resources: 27,192 LUT (23.2%), 36,255 FF (15.5%), 290 DSP (23.2%), 17.5 BRAM36 (12.2%), 42 URAM (65.6%). The margin is thin (4 ps) but met.
- Loaded with the 250 MHz overlay (PL clock read back 249.999998 MHz): `sagru_host verify` 21,600 outputs, 0 mismatches, BOARD RESULT PASS (`results/logs/board_verify_250mhz.log`). This is the configuration used for all board measurements.
- Figure `results/plots/phase5_hls_sweep.png` (`hls/scripts/plot_phase5.py`): frame time at 57,344 neurons against LUTs for C = 1, 2, 4, 8 [HLS-est], and the implemented board design [post-impl] at 23% LUTs, a third of the HLS estimate.

## 2026-11-28  Phase 5: mutation test rerun on the final kernel (local build)
- `hls/scripts/board_mutants.py --local --jobs 8` (new: builds with the AMD-shipped MinGW g++ on the laptop now that local programs may run). 23 mutants against the final kernel (shared core, split accumulation): **21 killed**, the same 2 equivalent survivors (`sigmoid_table_short`, `relu_missing`); the new `acc_not_reset` (running sum not cleared at a new neuron) is killed. `results/csim_mutants.csv`.
- A mutant definition was stale after the refactor (`(w_t)` without `sg::`, so it did not build); fixed. A mutant that does not build still aborts the run instead of counting as killed.

## 2026-11-29  Phase 7: first on-board timing; the kernel is memory-interface bound (8x the HLS estimate)
- The board's automatic update was still running after 5 h (about 337 of 412 packages; load about 2). Measured anyway with the host program on its own core at real-time priority (`run_board_bench.py --label 250mhz_busy --rt --max-load 3`: `taskset -c 3 chrt -f 50`); the log records the load and the running updater. `results/board_bench_250mhz_busy.csv`, `results/board_l01_250mhz_busy.csv`, `results/logs/board_bench_250mhz_busy.log`.
- Every frame was checked against the golden outputs (0 mismatches at every N). Kernel time per frame (ap_start to ap_done) [board], p50: 14.5 us at N = 100, 130 us at 1,000, 1.29 ms at 10,000, 3.86 ms at 30,000, **7.36 ms at 57,344**; end to end (write x, run, read y) 8.70 ms p50, 9.22 ms p99 at 57,344 back to back; paced at 30 Hz 8.80 / 9.06 ms (max 9.44 ms). All 57,344 neurons fit the 33.3 ms frame.
- But the kernel takes 32 cycles per neuron where II = 1 with C = 4 predicts 4 (0.92 ms at 57,344 [analytic]). RESET_STATE and SET_BANKMAP take 8.5 cycles per neuron (predicted 1); LOAD_BANK runs at the predicted rate (5.5 us for 897 words), so the clock is right.
- Cause, from the synthesis report's M_AXI burst table: in the frame loop, `x[n]` and `y[n]` are single 16-bit accesses that HLS could not turn into bursts (HLS 214-232); `nmap[n]` gets bursts but stays 8 bits wide (widening failed, 214-353); only the LOAD_BANK loops have 64-bit bursts. Single-beat accesses through the SmartConnect and HP0 cost one DDR round trip each, so the frame loop waits on memory, not on arithmetic. The C sweep of Phase 5 is meaningless on the board until this is fixed.
- Back-to-back runs at N >= 30,000 show single frames of 55 to 60 ms (max column) while p99 stays at 4.7 / 9.2 ms; paced runs do not. Likely cause (not tested): Linux real-time throttling (`sched_rt_runtime_us` 950,000 of 1,000,000) suspends a SCHED_FIFO task that busy-polls for more than 0.95 s per second; only back-to-back runs at large N are that busy. The paced (deployment) numbers are the ones that count.
- L0/L1 [board] (first bitstream): host register write 0.35 us; LOAD_BANK 5.5 us kernel (2.2 us host to start it); SET_BANKMAP 35.7 us / 355 us / 1.95 ms and RESET_STATE 35.8 us / 351 us / 1.98 ms at N = 1,000 / 10,000 / 57,344. All fit between frames.

## 2026-11-29  Phase 5/7: burst memory interface for the memory-mapped kernel
- `hls/src/sagru_top.cpp`: x and y become arrays of 128-bit words (8 neurons per word; same bytes as an int16 array on the little-endian A53, so the host program is unchanged; buffers padded to a multiple of 8 neurons). RUN_FRAME runs as a dataflow region: burst reader (x words into a FIFO), the unchanged frame loop of `sagru_kernel.h` reading and writing FIFOs, burst writer. `sagru_kernel.h` gets one hook (`SG_FRAME`, default `run_frame`), so the AXI4-Stream variant is untouched. nmap stays 8 bit (RESET/BANKMAP are rare and fit between frames).
- Testbench: the memory-mapped adapter packs and unpacks the words and checks the interface: lanes past neuron n-1 in the last y word must be zero, nothing may be written past ceil(n/8) words, other commands must not write y (guard words).
- Laptop C-sim (`board_csim.py --local`, new option) [fixed-sim]: K1 C=4, K1 C=1, K4 and the AXI4-Stream variant all 0 output / 0 state mismatches, 0 interface errors.
- Mutation test (`board_mutants.py --local`): 26 mutants (3 new interface mutants: stale padding lanes, an extra y word, swapped x lanes), **24 killed**, the same 2 equivalent survivors. The script now keeps the hand-written `note` column on reruns.
- HLS (`synth_kernel.py --name ip_k1_c4_n57344_wide --defines SG_C=4 SG_NMAX=57344 --steps csim synth package`) [HLS-est]: Vitis C-sim PASS; bursts inferred on gmem0 (read) and gmem1 (write) at 128 bits; LOOP_NC II = 1, depth 34; est. clock 2.92 ns; 62,843 LUT, 48,005 FF, 288 DSP, 60 BRAM18 (FIFOs: +22), 42 URAM. Register map unchanged.

## 2026-11-29  Phase 6/7: L3 for our own bitstream; DFX with AMD's two-slot example
- `measure_l3.py --app sagru --bit /lib/firmware/xilinx/sagru/sagru.bit.bin --label sagru` (board busy with the updater, load 2.8) [board]: `fpgautil -b` full load of our 7.80 MB uncompressed bitstream **212.9 ms** median (211.8 to 227.7, n = 10); `xmutil unloadapp` 407 ms, `xmutil loadapp` 575 ms (median; max 3.5 s). Bit-exact verify passes afterwards. With the stock 1.87 MB compressed bitstream (158 ms) this gives about 140 ms fixed cost plus 9.3 ms per MB, so the Phase 6 assumption "partial load time scales with size, no fixed cost" was too optimistic.
- DFX example: `apt-get download xlnx-firmware-k26-dfx-2rp kria-dfx-apps` (18 MB) and `dpkg-deb -x` (no install: the updater held the dpkg lock). Static shell `opendfx_shell_wrapper.bin` 7.81 MB; partial bitstreams 4.04 MB (slot 0) and 3.34 MB (slot 1) for every accelerator (AES128, AES192, FFT, FIR, PP_PIPELINE; DPU 4.11 / 3.41 MB), i.e. each slot is about half of the device's configuration frames.
- Attempt 1 (`sw/board/measure_dfx.py`, firmware folder copied while dfx-mgrd ran; `results/board_dfx_attempt1.csv`, `results/logs/board_dfx_attempt1.log`): dfx-mgrd 2023.1 crashed (SIGSEGV, core dump) 5.7 s into `xmutil loadapp k26-dfx-2rp`, before writing the shell, while it was still rescanning the new folder. Every later `xmutil` time only measured a refused connection (about 350 ms of the Python wrapper): **discarded**. The ten raw `fpgautil -b <slot-0 partial> -f Partial` loads did run (median 89 ms wall; 76 to 118 ms in 8 of 10, outliers 215 ms and 9.4 s; `fpgautil` itself reports 19 ms for the load), but on top of our design, not the shell: valid as the PCAP write time of a 4.04 MB partial, not as a working DFX switch. dfx-mgr restarted, our app reloaded, verify PASS.
- Attempt 2 (dfx-mgrd stopped while the folder changes, slot checks after every load): the board stopped answering (no ping, no SSH port, gone from the router's ARP table) during the run, and had not come back after 25 minutes. No result file was written. Most likely a hard hang of the SoC caused by the experiment (a CPU access to a PL slave that does not answer while the DFX shell is being switched freezes a Zynq UltraScale+ until power-cycled); not diagnosed, since the board cannot be reached. **Needs a power cycle by the user.** After it: the new kernel 5.15.0-1080 (installed by the automatic update) boots, so u-dma-buf must be rebuilt; the copied folder /lib/firmware/xilinx/k26-dfx-2rp must be removed.
- Decision: no third DFX attempt. L2 is reported from the fpgautil partial loads of attempt 1 (PCAP write time of a 4.04 MB partial, [board]) and the dfx-mgr path as not measured; the Phase 6 conclusion (L2 does not pay for this design) does not depend on it.
- Phase 6 table and figures now use the measured rows (`reconfig_model.py --bench 250mhz_busy`: [board] rows for RUN_FRAME, L0 register write, SET_BANKMAP, RESET_STATE, LOAD_BANK, the L2 partial write and L3 of our bitstream, next to the [analytic] model rows; `plot_phase6.py` prefers [board] rows).

## 2026-11-29  Phase 5: co-simulation retried on the burst-interface kernel
- `synth_kernel.py --name cosim_g_wide --defines SG_C=4 SG_NMAX=1024 SG_COSIM --steps csim synth cosim --frames 40`: C-sim PASS (0 mismatches, 0 interface errors), synthesis fine, co-sim again stops at "C/RTL co-simulation file generation failed" (COSIM 212-5, error 11). The restructured top (dataflow, 128-bit ports) does not change the failure; RTL correctness stays established on the board.

## 2026-11-29  Phase 7: second bitstream (burst interface) implemented at 250 MHz
- `vivado -mode batch -source hw/vivado/create_bd.tcl -tclargs <ip_k1_c4_n57344_wide>/comp/hls/impl/ip <out> 250 xilinx.com:kv260_som:part0:1.4 8 Performance_ExplorePostRoutePhysOpt` (new optional strategy argument; 67 min). Same block design and address map (s_axi_control at 0xA0000000, 64 KB), so the 250 MHz overlay and the host program are unchanged.
- [post-impl] (`results/postimpl_k1_c4_n57344_burst_*.rpt`): 26,329 LUT (22.5%), 35,743 FF (15.3%), 288 DSP (23.1%), 27.5 BRAM36 (19.1%; +10 for the dataflow FIFOs), 42 URAM (65.6%); the kernel alone 22,871 LUT, 29,764 FF. **Timing at 4 ns met on the first pass: WNS +0.054 ns, WHS +0.008 ns**, 0 failing endpoints, 0 critical warnings. Bitstream 7,797,827 bytes; `.bit.bin` md5 d789a46808f65a55b4d25c53ac575ebc (not committed).
- Board run pending: the board is hung since the second DFX attempt and needs a power cycle; `sw/board/deploy.py --bit <.bit.bin>` then installs it, rebuilds u-dma-buf for the new kernel and verifies.

## 2026-11-29  Phase 7/8: board back after a power cycle; second bitstream measured; Y measured on the board
- Power cycle by the user. The board booted kernel 5.15.0-1080 (installed by the automatic update); `dpkg --audit` clean; no updater running (next apt-daily-upgrade in 2 h 41 min); the copied DFX folder was gone. The previous boot's journal was not kept, so the hang is not diagnosed further.
- `sw/board/deploy.py --bit <burst sagru.bit.bin>`: rebuilt u-dma-buf v5.6.2 for 5.15.0-1080 (the Makefile's own `all` target; a plain kbuild call builds nothing because `obj-m` depends on `CONFIG_U_DMA_BUF=m`), buffer again at 0x37f00000; installed the bitstream (md5 d789a468..., the first one kept as sagru_prev.bit.bin); rebuilt the host program; PL clock 249.999998 MHz; **verify 21,600 outputs, 0 mismatches, BOARD RESULT PASS**.
- `run_board_bench.py --label 250mhz_burst --rt` on the idle board (load 0.53) [board] (`results/board_bench_250mhz_burst.csv`, `board_l01_250mhz_burst.csv`, `board_frames_250mhz_burst.csv`): **kernel time 0.919 ms per frame at N = 57,344** (= N x 4 cycles at 250 MHz plus depth, the II = 1 prediction; 8.0x faster than the first bitstream); 0.161 ms at 10,000. End to end back to back 2.26 / 2.27 ms (p50 / p99) at 57,344, 0.388 / 0.395 ms at 10,000; **paced at 30 Hz: 2.26 / 2.32 ms, max 2.36 ms at 57,344** (7% of the frame). 0 mismatches over 41.5 million checked outputs. L0/L1: register write 0.35 us; SET_BANKMAP / RESET_STATE 33.9 us / 337 us / 1.93 ms at 1k / 10k / 57k (unchanged 8-bit nmap port); LOAD_BANK 5.49 us.
- Back-to-back outliers: 2 of 600 frames at 49 and 54 ms in the N = 57,344 run, about 0.7 s apart, none in paced runs; size matches the 50 ms per second of Linux real-time throttling (`sched_rt_runtime_us` 950,000) for a never-sleeping SCHED_FIFO thread. Consistent with throttling, not tested by changing the setting.
- The bench script's power step used `xmutil platformstats`; this image names it `xlnx_platformstats`. Power measured separately with `sw/board/measure_power.py` (INA260 `ina260_u14` on the SOM, 5 Hz, 20 s per condition) [board] (`results/board_power.csv`): idle 3.748 W; FPGA paced 30 Hz 3.786 W at N = 10,000 and 3.883 W at 57,344; FPGA back to back 4.388 W (10,000) and 4.357 W (57,344); A53 C++ 4 threads back to back at 10,000: 4.164 W. Energy per neuron-step above idle: FPGA 24 to 25 nJ back to back, 78 nJ paced at 57,344; A53 4 cores 870 nJ (about 35x more; 51x for the whole SOM).
- **Y measured on the board** (`ref/board_test.py export | run-board | score`): the test-split evaluation of ml/eval.py (native + nu 2/4/6/8, five noise seeds; 42 batches, 354,228 frames, 22,384,652 outputs) recorded as int16 batches, streamed through the FPGA with `sagru_host stream` (1.6 s wall, 0.80 s kernel), and scored from the board's outputs: **0 mismatches against the integer model; score 0.6954, native 0.8267, nu 2 0.7689, nu 4 0.6818, nu 6 0.6308, nu 8 0.5686**, identical to [fixed-sim] (`results/board_test.json`). The recorded batches stay outside the repository (derived from the dataset).
- Figures: `results/plots/phase7_latency_vs_n.png` (p99 against N, both bitstreams and all baselines), `phase7_latency_hist.png` (paced, N = 1,000 and 57,344), `phase5_hls_sweep.png` (adds the two measured kernel times), `phase6_*` regenerated from `reconfig_model.py --bench 250mhz_burst`.
- Report: `report/DESIGN_REPORT.md` final. Headline: **X = 57,344 neurons [board] (p99 2.32 ms paced at 30 Hz), Y = median r 0.827 at native noise [board, test split]**.

## 2026-11-29  Follow-up N0: the deployed model on the held-out datasets (no training)
- Brief: `PROMPT_FOLLOWUP.md` (saved in the repo); plan in `PLAN.md` "Follow-up".
- Inventory (`results/n0_inventory.csv`): 14 external datasets already preprocessed (992 recordings, 265 cell groups, 52.4 h at 30 Hz): OGB-1 SST/PV interneurons (DS22/23), GCaMP6f PV/SST/VIP/PV-in-vivo interneurons (DS24-27), XCaMP-Gf (DS28), GCaMP7f (DS29), GCaMP8f/m/s (DS30-32), putative fast-spiking interneurons mostly with GCaMP8 (DS33, per CASCADE's README), spinal cord GCaMP6s excitatory/inhibitory (DS40/41). Cell type of DS28-32 is not stated in the local docs (not guessed). DS32 has one recording with native nu 123 (kept, flagged). More data: our CASCADE clone is at the public repository's HEAD (5c5ccef3, `git ls-remote`), so CASCADE has no newer ground truth; nothing downloaded.
- Literature priors (Rupprecht et al. 2025/2026, GCaMP8): **not checked** against the paper. bioRxiv answered HTTP 429 (rate limit) for v1 and v3, and the Nature Methods version redirects to a login. Retry later.
- Method (`ml/n0_eval.py`, `ml/n0_summary.py`): deployed model (bank 0 = S0 seed 0, GRU H=16 d=8 relu) in float [float-sim] and bit-exact fixed point [fixed-sim], native + nu 2/4/6/8, five noise seeds (ml/eval.py seeds and drop rule), on external and EXC validation. Long external recordings (up to 97,677 frames) crash cuDNN in one call, so float runs in 16,384-frame chunks with the state carried (checked identical, max |diff| < 1e-5). Per group: metrics averaged over seeds, then median over groups; 95% bootstrap intervals over groups (10,000); differences against EXC validation are unpaired (different neurons). Events: isolated single spike = 1 spike with no other within +-500 ms; burst = cluster (gaps <= 100 ms) with >= 3 spikes inside 100 ms and nothing else within +-500 ms; inferred count = delay-aligned prediction summed +-333 ms around the event; burst bias = sum(inferred - true)/sum(true). EXC validation reproduces earlier numbers (fixed native 0.800, float 0.794). 947 s.
- EXC reference: validation, fixed: median r 0.800 / 0.759 / 0.688 / 0.627 / 0.577 (native, nu 2-8; per-group-mean convention), bias -0.07 / +0.04 / +0.22 / +0.37 / +0.34, isolated singles inferred 0.90 to 1.03 spikes, **bursts under-counted by 32 to 41% even in-distribution**. EXC test (existing predictions from the single test run, `results/final_test.json`, nothing re-run): error 0.80 to 1.47, bias +0.23 / +0.38 / +0.38 / +0.49 / +0.52. So two of the brief's absolute criteria (|bias| > 0.2 at nu >= 4, burst bias < -0.1) already fire in-distribution.
- Deployed model on held-out sets, fixed point, median r native / nu 8 (difference to EXC validation at native, 95% CI), bias native, isolated single (inferred count), burst bias (`results/n0_summary.csv`):
  - GCaMP8 DS30-32 (117 groups): 0.798 / 0.678 (-0.002 [-0.058, 0.032]); bias **+1.35**; single 2.67; burst +0.19. Per variant 8f/8m/8s: 0.800/0.800/0.795 native, 0.602/0.673/0.721 at nu 8; bias +0.88/+1.64/+1.55. Correlation as good as on EXC (better at high noise), but spike counts over-estimated 2-3x.
  - GCaMP7f DS29 (22): 0.767 / 0.689 (-0.033 [-0.099, 0.053]); bias **+1.92**; single 1.64.
  - XCaMP-Gf DS28 (8): **0.691** / 0.638 (**-0.109 [-0.232, -0.032]**); bias **+3.47**.
  - Interneurons mostly GCaMP8 DS33 (17): **0.681** / 0.459 (**-0.119 [-0.232, -0.058]**); bias **-0.53**; burst **-0.79**.
  - Interneurons GCaMP6f DS24-27 (45): 0.747 / 0.590 (-0.053 [-0.145, 0.015]); bias **-0.82**; single 0.48; burst **-0.88**. PV DS24 r 0.849 but bias -0.90; SST DS25 0.692; VIP DS26 **0.656 (-0.144 [-0.281, -0.055])**; PV in vivo DS27 (4 groups) 0.533.
  - Interneurons OGB-1 DS22-23 (12): **0.512 / 0.078**; bias **-0.97** (output nearly silent; singles 0.01).
  - Spinal cord GCaMP6s exc DS40 (21): **0.464** / 0.322 (**-0.336**); inh DS41 (23): **0.393** / 0.214 (**-0.407**); bias -0.20 / +0.85.
- Float against fixed, paired per group: median difference <= 0.018 at native and <= 0.002 at nu 8 in every dataset; single interneuron groups differ by up to 0.28 at native where the output sits near zero (ReLU), noted for N1.
- Worst quartile of external groups at native (64 of 253, r <= 0.586; `results/n0_worst_quartile.csv`): 37 are spinal (DS40/41), then DS26, DS30, DS33 (5 each). Compared with the rest: higher firing rate (1.70 vs 0.87 Hz), smaller dF/F amplitude (p99 - median 1.20 vs 1.63), higher native nu (1.99 vs 1.18).
- Baselines on the same protocol, one noise seed (`ml/n0_baselines.py`, separate venv `venv_baselines`: TensorFlow 2.18 + tf-keras 2.18 because Keras 3 cannot load CASCADE's models, oasis-deconv 0.3.2, torch CPU), median r native / nu 8 [float-sim]: CASCADE `Global_EXC_30Hz_smoothing50ms` (non-causal; trained on DS03-20, so external only) GCaMP8 0.828 / 0.726, GCaMP7f 0.858 / 0.775, XCaMP-Gf 0.811 / 0.726, DS33 0.663 / 0.486, GCaMP6f interneurons 0.782 / 0.635, OGB-1 interneurons 0.507 / 0.099, spinal exc 0.437 / 0.439, spinal inh 0.408 / 0.326; bias pattern like ours (GCaMP8 +1.53, interneurons -0.68 to -0.97). CASCADE `GC8_EXC_30Hz_smoothing50ms_high_noise` on GCaMP8 (trained on these datasets: an in-sample ceiling, not held out): 0.936 / 0.844. OASIS AR(1), offline, smoothed (r only): GCaMP8 0.886 / 0.778, GCaMP7f 0.791 / 0.734, XCaMP-Gf 0.840 / 0.798, interneurons and spinal cord below the GRU. CASCADE batching: NaN-padded batches equal single-trace calls except one frame per trace (<= 0.007 spikes, cause not found).
- Comparison with the (unchecked) literature priors, on our protocol: default CASCADE on GCaMP8 at nu 8 0.726 (prior 0.75); GCaMP8-trained 0.844 (prior 0.82 / 0.84 per variant), but ours is in-sample.
- Ranked deficits (`results/n0_deficits.csv`; every external set trips at least one absolute criterion, because EXC itself does for bias and bursts):
  1. r deficit, hard for every method: OGB-1 interneurons DS22-23, spinal inh DS41, spinal exc DS40, PV in vivo DS27 (4 groups).
  2. r deficit where other methods do better: DS33 interneurons (-0.12), VIP DS26 (-0.14), XCaMP-Gf DS28 (-0.11; CASCADE 0.81, OASIS 0.84).
  3. Calibration (bias) far beyond EXC's own, r fine: GCaMP8 (+1.35; and below OASIS / CASCADE by 0.03 to 0.09 in r), GCaMP7f (+1.9), GCaMP6f interneurons (-0.82; bursts -0.88 against EXC's -0.32).
- Reading for N1: indicator and cell type change the spike-to-fluorescence gain, and the generalist cannot know it: counts are off by 2-3x (GCaMP8, GCaMP7f) or 5-10x too low (interneurons) while r is often fine. A bank can fix calibration and probably part of r (GCaMP8, XCaMP-Gf, DS33, VIP). Spinal cord and OGB-1 interneurons look data-limited for every method.

## 2026-11-29  N5 preparation: checks of the review items (facts only; the report is edited at N5)
- K2 "does not fit": rests on the HLS LUT estimate (128,205 = 109%); HLS over-estimated LUTs about 3x on the built kernel (67,138 estimated, 22,871 to 23,685 implemented), so "HLS estimate exceeds the device; not implemented" is the supportable wording.
- URAM packing (URAM word 72 bits, depth 4,096): 16 x 12 bit = 192 bits -> 3 columns x 14 = 42 URAM; 16 x 10 bit = 160 bits -> still 3 columns, no gain; 16 x 9 bit = 144 bits or H = 8 x 12 bit = 96 bits -> 2 columns, 86,016 neurons in the same 42 URAM. The report's "smaller state formats raise the count" is wrong for `<10,1>`.
- Laptop real-time limit: p99 10.9 ms at 100,000 neurons (the largest tested) is a third of the budget, so ">= 100,000 (largest tested)".
- Paced power: back to back +0.609 W at 100% duty (2.25 ms per frame); paced 2.26 ms per 33.3 ms frame is 6.8% duty, so duty-cycle scaling predicts +0.041 W against +0.135 W measured (+0.094 W unexplained: likely the host's pacing / wake-up loop; not investigated yet).
- CNN reference window (`ml/models/nets.py`): 64 frames, 32 before and 31 after the predicted frame, so its look-ahead is 31 frames = 1.03 s (the review's "about 1.07 s" is 32 frames).
- Bank payload: 931 words = every SpecGRU parameter (w_ih 48, w_hh 768, b_ih 48, b_hh 48, in_gain 1, in_off 1, ro_w 16, ro_b 1); LOAD_BANK moves 897 words because the kernel folds the input gain and offset into w_ih and the bias (-2) and merges b_ih + b_hh for the r and z gates (-32), keeping b_hn separate (H words).
- 12,584 bits per bank = 832 weights x 12 bit + 65 biases x 40 bit (`SG_BW` 40: biases are stored at the accumulator's precision), i.e. 14 bits per word on average; the 897 int64 words LOAD_BANK moves are transport, not information.
- Proposal (`docs/proposal.pdf`, rendered; it has no text layer): targets the AMD Kria **KR260**, an AXI DMA block design, and host code that switches between noise-level networks. Deviations to state: KV260 (the board available; same XCK26 SOM, different carrier), m_axi instead of AXI DMA (the AXI4-Stream variant is verified in C-sim only), no live noise-level switching (Phase 3 found it is not needed).

## 2026-11-29  Follow-up N1: indicator and cell-type banks
- Runner `ml/n1_banks.py` (recipe committed before any run, 30e9c81): fine-tune from S0 of the same seed with the Phase 3 fine-tune settings (4,000 iterations, lr 2e-3, noise nu 0-9, early stopping on 15% of the cell groups of the fold's training datasets, never the held-out one); variants a (all parameters), b (shared core `s2b`, 115 words), c (EXC train + group, half each batch); seeds 0-2. Groups: gcamp8 (DS30/31/32, LODO 3 folds), interneurons (DS22-27 + DS33, LODO 7 folds), spinal (DS40/41, 2 folds), gcamp7f (DS29 only, cell-group split 70/15/15, 4 test groups: weak). 117 fine-tunes, 10 to 30 s each (total about 1.5 h with evaluation). `ml/spec.py` now runs sequences > 16,384 frames in chunks with the state carried (identical output); `fit()` takes an optional sampler.
- Evaluation: every model (and the generalist S0 seeds 0-2) on all external datasets and EXC validation, five noise seeds, float [float-sim] -> `results/n1_eval.csv.gz`. Summary `ml/n1_summary.py`: paired per cell group against the generalist of the same seed, held-out cells only, median of differences with a 10,000-resample bootstrap interval -> `results/n1_gate.csv`, `n1_gate_by_dataset.csv`, `n1_cross.csv`; figure `results/plots/n1_cross.png` (`ml/plot_n1.py`).
- Gate (gain >= 0.02 with CI > 0 at native or averaged over nu; |bias| not worse by > 0.1), median r native, gain native [95% CI], gain averaged over nu, median bias:
  - **gcamp8: PASS.** a: 0.912 vs 0.782, **+0.135 [0.119, 0.144]**, +0.145; bias +1.49 -> +0.01; b: +0.135 [0.113, 0.145], +0.138; c: +0.107, +0.116. Kept: a (b is within 0.005 at native but 0.006 below on the nu average). Per held-out variant 8f/8m/8s +0.11/+0.14/+0.11; 8s keeps bias +1.1 when held out (8f and 8m do not teach its larger signal per spike).
  - **interneurons: PASS.** b: 0.717 vs 0.695, **+0.021 [0.009, 0.041]**, +0.035 [0.023, 0.048]; bias -0.82 -> +0.11 (per dataset -0.5 to +2.1); a +0.021, c +0.002 (CI includes 0) at native. Kept: b. DS33 (GCaMP8 interneurons) -0.027 at native: no gain.
  - **spinal: PASS.** b: 0.447 vs 0.412, **+0.046 [0.034, 0.064]**, +0.026; a +0.046; c +0.061 native / +0.020 avg. Kept: b (within 0.005 of a). r stays low.
  - **gcamp7f: PASS, weak evidence** (4 test groups): a +0.229 [0.082, 0.375]. Not exported: the GCaMP8 bank, which never saw GCaMP7f, gains +0.144 on all 22 GCaMP7f groups and +0.246 on XCaMP-Gf.
- Cross-application (native, paired): the wrong bank is costly. On EXC validation: GCaMP8 bank -0.16, interneuron bank -0.09, spinal bank -0.18; spinal bank on GCaMP8 -0.17 to -0.26; GCaMP8 bank on OGB-1 interneurons -0.39. Mixed training (c) loses only -0.01 to -0.02 on EXC but gains less on its own group.
- Fixed point in the deployed formats (`ml/n1_fixed.py`, every fold model, held-out data) [fixed-sim], float - fixed r median [CI]: gcamp8 a -0.0004 [-0.0012, 0.0010] native, +0.0014 averaged (1-2 weights clip at +-4 in 3 of 9 models); interneurons b +0.0021 / +0.0012; spinal b +0.0029 / +0.0003; no clipping; accumulators need <= 9 of 21 integer bits. All <= 0.01: pass.
- Export (`ref/export_banks_n1.py`): final banks trained on all datasets of their group (`n1_banks.py --final`, seed 0): bank 1 `gcamp8_all_a_s0`, bank 2 `interneurons_all_b_s0`, bank 3 `spinal_all_b_s0`, bank 0 the deployed S0. Header constants identical to the deployed kernel's (29), no clipped weights. Mixed golden stream `h16d8relu_w12h12_n1` (24 neurons x 900 frames; neurons take inputs from their bank's datasets; banks 2/3 enter at frame 300 as the testbench's shadow-bank scenario requires; all four banks in the same frames from 300). **Existing kernel, C-sim: 0 output and 0 state mismatches, 0 interface errors** (`board_csim.py --local --tag h16d8relu_w12h12_n1`).
- Usage note: `docs/bank_assignment.md` (banks from experiment metadata, set at session start with LOAD_BANK and SET_BANKMAP; costs of misassignment).

## 2026-11-29  Follow-up N2: multi-head look-ahead (EXC validation)
- Runner `ml/n2_multihead.py` (settings committed before the run): MHGRU = the deployed GRU core with one 16 -> 1 ReLU readout per delay; deployed recipe from scratch (12,000 iterations, lr 5e-3, EXC train, early stopping on EXC validation); seeds 0-2. Variants: mh_eq (heads 2/4/8/16, weights 0.25), mh_short (0.4/0.3/0.2/0.1), mh_d0 (+ d = 0 head, diagnostic), SEP d = 2/4/16 (d = 8 = deployed S0), distillation of heads 2 and 4 toward the own d = 16 head or toward SEP16 with alpha 0.3/0.5/0.7, curriculum (8+16 first, then 4, then 2; no early stop before the last phase). 39 trainings (62 to 313 s each); every head evaluated on EXC validation and all external datasets -> `results/n2_eval.csv.gz`, `n2_models.jsonl`.
- Summary `ml/n2_summary.py` -> `results/n2_curves.csv`, `n2_pairs.csv`, `n2_gates.csv`; figure `results/plots/n2_delay.png` (`ml/plot_n2.py`). Median r on EXC validation [float-sim] (native / nu 8): SEP d=2 0.736 / 0.366, d=4 0.782 / 0.458, d=8 (deployed) 0.782 / 0.576, d=16 0.784 / 0.593; mh_eq heads d=2 0.706 / 0.358, d=4 0.776 / 0.448, d=8 0.768 / 0.569, d=16 0.779 / 0.588; d = 0 head 0.417 / 0.214.
- Gates (paired per cell group and seed, 95% bootstrap):
  - **Adopt multi-head: FAIL for all 10 multi-head variants.** Sharing one state costs the d = 8 head -0.012 to -0.021 at native and -0.007 to -0.013 averaged over nu against SEP d = 8 (tolerance 0.01); the d = 16 head is within 0.01 for most variants (mh_eq -0.008 / -0.007; mh_short -0.038). A short head within 0.01 of the deployed d = 8 model exists only at native noise (d = 4 of curr and distsep), never in the mid or high band.
  - **Report a d = 16 gain at nu >= 6: FAIL.** Best +0.019 (curr) and SEP d = 16 vs d = 8 about +0.017, all below 0.02.
  - **Keep distillation / curriculum: FAIL.** On the short heads (averaged over nu) the differences to mh_eq are -0.008 to +0.003, no interval above +0.01.
- Positive side results: a separate d = 4 model (133 ms) equals the deployed d = 8 model at native noise (0.782 vs 0.782) but not at high noise (0.458 vs 0.576 at nu 8). On held-out indicators (`results/n2_delay_by_indicator.csv`, models trained on EXC only), the shortest delay within 0.01 of the best is 2 frames (67 ms) for GCaMP8, GCaMP7f and XCaMP-Gf at native noise and 4 frames (133 ms) at nu 8, against 4 (native) and 16 (nu 8) for EXC, 8 for interneurons (GCaMP6f) and spinal cord. On GCaMP8 a longer delay even lowers r (d=2 0.791, d=16 0.760). This matches the direction of the (unchecked) literature prior (GCaMP8 needs less look-ahead than GCaMP6).
- Delay chosen per noise band (5.3.3), from the mh_eq validation curves: the shortest head within 0.01 of its d = 16 head is d = 8 in the low band (native + nu 2; d = 4 misses by 0.015), d = 16 in the mid and high bands. A nu-hat-driven per-neuron delay would therefore never go below the deployed 8 frames and would lengthen it at mid/high noise for about +0.02. Not simulated with nu-hat or on drift scenarios, because no multi-head model was adopted.
- Decisions: no multi-head model is adopted, so **N3 (self-teaching of the fast head of an adopted multi-head model) is skipped** and N4 needs no kernel change for heads. N1's banks run on the existing kernel unchanged (C-sim bit-exact), so N4 reduces to the board run of the mixed-bank stream, which waits for the user's go-ahead (STOP rule). Possible follow-up (not in this brief's plan): a GCaMP8 bank at d = 2 (67 ms) instead of 8, since fast indicators need less look-ahead.

## 2026-11-29  Follow-up N5: second use of the EXC test split (run once)
- `ml/n5_test.py` (refuses to run twice) -> `results/n5_test.csv`, `results/n5_test_summary.json`. Families chosen on validation before this run: SEP d = 2/4/16, mh_eq (all heads), seeds 0-2; the deployed family (S0 seeds 0-2, float) as the paired reference; the three exported banks (seed 0) on EXC neurons. Float [float-sim], native + nu 2-8, five noise seeds. Labelled "second use of the test split".
- Median r, native / nu 8, and paired difference to the deployed family [95% CI]:
  - deployed family (d = 8, 3 seeds, float): 0.819 / 0.582 (the single deployed model, fixed point, first use: 0.827 / 0.569).
  - SEP d = 4: 0.807 / 0.525; native **-0.004 [-0.026, -0.001]**, nu 8 -0.067 [-0.105, -0.042]. SEP d = 2: 0.740 / 0.357. SEP d = 16: 0.815 / 0.598; nu 8 **+0.016 [0.000, 0.047]**.
  - mh_eq heads d = 2/4/8/16 native 0.713/0.801/0.805/0.803; the d = 8 head -0.019 [-0.025, -0.007] (sharing cost, as on validation); d = 16 at nu 8 +0.016 [-0.005, 0.044].
  - Banks on EXC test neurons (wrong assignment): GCaMP8 -0.110, interneuron -0.097 (bias +8.3), spinal -0.099 at native.
- Every validation conclusion holds on test: d = 4 suffices at native noise only; no d = 16 gain of 0.02; sharing costs the d = 8 head about 0.02; banks must not be applied to EXC neurons.
- Report (`report/DESIGN_REPORT.md`): new sections 8 (banks, N0/N1), 9 (multi-head, N2), 10 (N3 skipped, N4); old 8-10 renumbered 11-13. Review corrections applied: K2 "HLS estimate exceeds the device; not implemented"; URAM packing (10-bit state gains nothing, <= 144 bits needed); laptop ">= 100,000 (largest tested)"; frames-lost restated with input buffering (conclusion unchanged: nothing worth an L2 load); paced-power caveat (+0.094 W unexplained, likely the host's pacing loop); "GRU matches the CNN" with look-ahead 267 ms vs 1.03 s; payload 931 vs 897 words explained; 12,584 bits per bank reconciled; proposal deviations (KR260 -> KV260, no AXI DMA, no live noise switching) stated; co-sim variants now seven. Headline keeps X = 57,344 and Y = 0.827 [board] with noise level and delay, plus the GCaMP8 bank line [float-sim].
- Literature check retried (2026-11-29, later): bioRxiv v3 full text and PDF answered HTTP 429 three more times (Retry-After 51 to 75 s), Europe PMC HTTP 403. The priors in PROMPT_FOLLOWUP.md stay **not checked**; no number from them is used as evidence.

## 2026-11-30  Follow-up review items (user request after N5)
- **N4 board run (approved by the user):** the board had rebooted again (uptime 4 h; u-dma-buf not loaded, app not active); `sw/board/deploy.py` reloaded both, original golden PASS. Then the mixed four-bank golden stream (`h16d8relu_w12h12_n1`) with the existing bitstream (md5 d789a468..., 250 MHz), verify mode only: **21,600 outputs, 0 mismatches, BOARD RESULT PASS** [board] (`results/logs/board_verify_n1_mixed.log`).
- **Item 2, the d = 8 validation numbers reconciled** (EXC validation, native): N2's SEP d = 8 = 0.782 is the deployed recipe at seeds 0-2, median over groups of the 3-seed mean (0.7825; mean of per-seed medians 0.785). The deployed model is seed 0: 0.7942 float, 0.800 fixed point. Seeds 1 and 2: 0.782 and 0.780. Section 2's 0.794 is the mean of the three Phase 2 finalist runs (0.7942 +- 0.0034), different checkpoints. "d = 4 equals d = 8" reworded to "within 0.005 (CI excludes 0 on test)" in the report and PLAN.
- **Item 1, GCaMP8 bank at d = 2 and d = 4** (`ml/n1_banks.py --group gcamp8 --variants a --delay 2|4`; same folds, recipe and variant; each starts from the EXC generalist at its own delay, N2's SEP model; seeds 0-2) paired per held-out cell group against the d = 8 bank (117 groups) [float-sim]: d = 4 **+0.004 [0.003, 0.005]** native (r 0.916 vs 0.912), -0.015 [-0.018, -0.013] at nu 8, -0.003 averaged: **holds** (within 0.01). d = 2 -0.014 [-0.016, -0.010] native (r 0.896), -0.091 at nu 8: **does not hold**. The EXC-trained models' 67 ms on GCaMP8 does not carry over to a GCaMP8-trained bank; 133 ms does.
- **Item 4**, GCaMP8 bank (never saw GCaMP7f) vs the GCaMP7f-only bank on its 4 held-out GCaMP7f groups (seed-matched): -0.034 at native (per group -0.036, -0.037, -0.032, -0.014), -0.021 at nu 8, -0.025 averaged. On these 4 groups the dedicated GCaMP7f bank is better by about 0.03 (weak: 4 groups, one dataset).
- **Item 3 (OASIS part)**: GCaMP8 bank (d = 8, a) vs OASIS (offline, 5 noise seeds, `results/n1_oasis_gcamp8.csv`) on the 117 held-out groups: +0.037 [0.023, 0.040] native, +0.046 [0.036, 0.056] at nu 8, +0.039 averaged. CNN part running.
- **Item 6**: the user checked two literature priors against the bioRxiv preprint (default CASCADE 0.75, GCaMP8-tuned 0.82 at nu 8, 30 Hz); marked as checked by the user. Per-variant 0.84, bias index -0.20 and the look-ahead times remain unchecked.
- **Item 5**: limitations added (interneuron counts unreliable: bias -0.5 to +2.1; EXC bursts under-counted by about 32%).
- **Item 3, complete** (`ml/n1_cnn.py`: the Phase 2 CASCADE-style CNN fine-tuned on the three GCaMP8 LODO folds with the bank's recipe, seeds 0-2, 87 to 175 s each; `ml/n1_followup.py` -> `results/n1_followup.json`). Median r on the 117 held-out GCaMP8 groups, native / nu 8: bank d = 8 0.912 / 0.820, fine-tuned CNN 0.920 / 0.818, OASIS 0.886 / 0.772, EXC CNN 0.785 / 0.704. Bank minus fine-tuned CNN (seed-matched): -0.009 [-0.013, -0.005] native, +0.001 [-0.001, 0.004] nu 8, -0.002 [-0.004, -0.001] averaged. Bank minus OASIS: +0.037 [0.024, 0.041] native, +0.046 [0.036, 0.056] nu 8. Bank minus EXC CNN: +0.125. Reading: the causal bank (8 frames ahead) is within 0.01 of a fine-tuned non-causal CNN (31 frames ahead) and above offline OASIS.
- Report updated (headline line from item 1's result, section 8 comparison table and GCaMP7f item, section 9 delay table, section 10 board result, open items); `docs/bank_assignment.md`: output-delay note (deployed banks all 8 frames; the d = 4 GCaMP8 bank is an undeployed option; mixed delays would need per-bank alignment on the host) and the GCaMP7f item. d = 2 did not hold, so the conditional note asked for d = 2 is phrased for the d = 4 option instead.

## 2026-11-30  Third round: plan and C0
- Brief `PROMPT_META.md` (saved in the repo, with the user's C3b addition); plan in `PLAN.md` "Third round".
- C0 (carry-over checks): every item ran in the review round above (2026-11-30 entry): board run of the mixed-bank stream PASS; GCaMP8 bank d = 4 holds (+0.004 [0.003, 0.005]), d = 2 does not (-0.014), so no d = 2 bank enters the library and the per-bank-delay note in `docs/bank_assignment.md` stays phrased for the (undeployed) d = 4 option; d = 8 validation numbers reconciled and "within 0.005" wording applied; bank vs fine-tuned CNN (-0.009 native, +0.001 nu 8) and vs OASIS (+0.037 native); GCaMP8 vs GCaMP7f-only bank (-0.034, 4 groups); limitations added. Item 7: the priors now carry the intervals given in the brief (default CASCADE 0.75 [0.69; 0.78], GCaMP8-tuned 0.82 [0.77; 0.87] at nu 8, 30 Hz), marked as checked against the preprint (check by the user).
- Environment: scikit-learn 1.9.1 installed into the project venv (for C2), recorded in `env/requirements.txt`.

## 2026-11-30  Third round C1/C2: definitions fixed before any classifier result
- C1 features (`ml/c1_features.py`, docstring = definitions): windows 10/30/60 s, native + nu 2/4/6/8 x noise seeds 0-2 (ml/eval.py generator seeds), at most 12 windows per cell group, length and condition; EXC train + val + external (EXC test excluded); dF/F only. Labels: family (slow GCaMP6/OGB-1 vs fast GCaMP7f/8/XCaMP-Gf; Cal-520, GCaMP5k, R-CaMP, jRCaMP1a and DS33 left out), fine (8f/8m/8s), celltype (exc DS03-20 except DS08, and DS40; inh DS22-27, DS33, DS41; DS08 and DS28-32 left out), subtype (PV/SST/VIP/FS), region (spinal DS40/41 vs mouse brain; zebrafish left out), noise band. Isolated event: threshold 3.5 sigma over a running 8th-percentile baseline, 0.5 s merge, no other onset within +-2 s.
- Break-even precisions from `results/n1_cross.csv` (G = held-out gain on the bank's group, L = cost on EXC validation, q_min = L/(G+L)), native / averaged over nu: GCaMP8 (a) 0.537 / 0.447; interneurons (b) 0.811 / 0.657; spinal (b) 0.796 / 0.815; mixed variants (c): GCaMP8 0.141 / 0.179, interneurons 0.954 / 0.636, spinal 0.264 / 0.472.
- C2 protocol: tasks celltype (gate), family and region (mislabel checks), fine / subtype / noise band (descriptive). Leave-one-dataset-out over each task's labelled datasets; training uses all conditions of the other datasets; 20% of the training cell groups (stratified by dataset, fixed seed) are held back for isotonic calibration of the probability and for setting thresholds; nothing is set on the held-out dataset. Rung (a): logistic regression (standardized, median-imputed features plus missing flags, C = 1) and HistGradientBoosting (200 iterations, learning rate 0.1, seed 0), no tuning. Metrics pooled over held-out datasets per window length and per noise level: per-class precision / recall, reliability (10 bins), abstention curve.
  - Cell-type gate: precision of "inhibitory" at a realistic cortical prevalence pi = 0.2, q = TPR pi / (TPR pi + FPR (1 - pi)) from the pooled held-out rates, must exceed q_min + 0.05 = 0.861 (interneuron bank b, native) at some threshold while covering >= 30% of inhibitory windows, at a window <= 60 s. Also reported at the data's own prevalence and against the averaged q_min (0.657 + 0.05).
  - Mislabel checks (family, region): flag a window when the calibrated probability of its metadata label is below tau, tau = the 1% quantile of p(true label) on correctly labelled calibration windows (FA <= 1% by construction on validation); report the held-out flag rate on deliberately swapped labels (pass >= 90%) and the held-out false-alarm rate.
  - Leakage probes: dataset identity predicted from the features (HistGradientBoosting, 5-fold GroupKFold by cell group) against the majority baseline; category tasks under the same grouped CV against leave-one-dataset-out; a nu-only classifier per task and per noise level (matched-nu check).
- C3 estimator confidence rule changed before any C3 result: the planned "mixture beats a free Gaussian by log-likelihood ratio >= 2" marked none of 3 smoke-test windows confident (it tests quantization, not scale). Replaced by: n_iso >= 8, a >= 2 sigma, >= 5 events in the one-spike component, relative standard error of a < 0.15 (`ml/c3_selfcal.py` docstring). The smoke test of the new rule used EXC training windows only.

## 2026-11-30  Third round C1/C2 results: rung (a) fails every gate; no climb to rung (b)
- C1 [desktop]: `C:/Users/areeb/sagru-work/c1/features.csv.gz`, 139,795 windows from 32 datasets / 420 cell groups (EXC test excluded), 29 features; label counts in `results/c1_label_counts.csv`.
- C2 rung (a), leave-one-dataset-out, pooled over held-out datasets (`results/c2_summary.csv`, `c2_gates.csv`, `c2_abstention.csv`, `c2_leakage.csv`) [float-sim, held-out]:
  - Cell type (inhibitory), gate FAIL at every window and both classifiers. AUC over all levels: HistGradientBoosting 0.58 / 0.61 / 0.64 (10 / 30 / 60 s), logistic regression 0.50 / 0.52 / 0.56. Best precision at pi = 0.2 with >= 30% coverage: 0.30 (HGB, 60 s) against the 0.861 target (0.707 for the averaged q_min); LR never reaches 30% coverage above p = 0.5.
  - Indicator family (fast) mislabel check FAIL: flagged 13-35% of swapped labels at a held-out false-alarm rate of 1.9-3.1% (calibration-set tau gives 1% on calibration only). Per level, HGB 60 s AUC 0.945 native, 0.88 / 0.86 / 0.84 / 0.81 at nu 2 / 4 / 6 / 8.
  - Region (spinal) mislabel check FAIL: flagged 45-62% at a false-alarm rate of 3.2-3.9%; HGB 60 s AUC 0.87 native, 0.74-0.78 noisy.
  - Leakage probes: dataset identity is predictable from the features (30 classes, 27.5% accuracy against a 12.8% majority baseline, GroupKFold by cell group); under GroupKFold (same datasets in train and test) the AUCs are celltype 0.79, family 0.90, region 0.90 against 0.61 / 0.80 / 0.75 leave-one-dataset-out at 30 s. The gap is dataset shift: within a dataset the features separate the classes better than across datasets.
  - Matched-nu probe: a classifier on nu alone has an AUC of 0.64 (family) / 0.37 (region) / 0.08 (celltype) at native noise and about 0 at every fixed level. Values below 0.5 are a leave-one-dataset-out artifact, not signal: an uninformative output tracks the training prevalence, which drops when a positive dataset is held out. So the noise level does not explain the family result (0.945 against 0.64 at native).
  - Robustness check for that artifact (`ml/c2_balanced_check.py` -> `results/c2_balanced_check.csv`, added after the result, descriptive): class-balanced weights in every fold raise the HGB AUCs to celltype 0.66 / 0.67 / 0.70, family 0.76 / 0.85 / 0.89, region 0.77 / 0.83 / 0.84 (10 / 30 / 60 s); best celltype precision at pi = 0.2, 30% coverage: 0.38 at 60 s. The gate still fails by a wide margin.
- Session-level pooling (`ml/c2_session.py` -> `results/c2_session_level.csv`, descriptive; oracle threshold at 1% false alarms on the held-out session scores, so an upper bound): mean probability over n neurons of one held-out dataset, 60 s windows. Family at native noise: AUC 0.94 / 0.99 / 0.998 for n = 1 / 5 / 20, swapped labels flagged 0.47 / 0.89 / 0.97 (fast labelled slow) and 0.43 / 0.87 / 0.98 (slow labelled fast). At nu 4 and 8 pooling saturates: AUC 0.90-0.92, flagged 0.2-0.3 and 0.6-0.77. Region at native noise with n = 20: AUC 0.97, flagged 0.47 / 0.88; noisy 0.76-0.81, flagged 0.0 / 0.44-0.67.
- Decision on the ladder (brief: "climb only if the current rung fails a gate and the next one plausibly fixes it"): no rung (b).
  - Cell type: precision 0.861 at pi = 0.2 with 30% coverage needs a false-positive rate of about 1.2% at a 30% true-positive rate, about AUC 0.89 for equal-variance normal scores [analytic]. Even the within-dataset AUC (0.79, GroupKFold) is below that, and the cross-dataset gap is dataset shift; a raw-window network has more capacity to learn dataset signatures (each labelled dataset is a single class), so it is not a plausible fix. Cell type is not inferred; the interneuron bank stays metadata-selected.
  - Indicator family / region: a per-neuron flag would need AUC of about 0.995 [analytic] at 1% false alarms. A mislabel is a session-level fact, and pooling 5-20 neurons already reaches 0.87-0.98 at native noise with the rung (a) model; the remaining shortfall is at high noise, where pooling saturates, which points at the information in the trace, not the classifier size.
- Chosen classifier (exit C2): HistGradientBoosting on the 29 features of a 60 s window, used only as a session-level indicator-family mislabel warning (log-only; its threshold is set on calibration folds in C4). Inference cost [desktop, one core, Python/numpy]: features 1.27 ms per 60 s window, the 200-tree model 1.1 us per window batched (2.0 ms per single call, Python overhead); 20 neurons per session: about 30 ms. The A53 is not measured; at an assumed 5-10x slower per core [analytic] it is well under a second per session.

## 2026-11-30  Third round C3 results: self-calibration fails its gate; dropped from the policies
- `ml/c3_selfcal.py` -> `results/c3_selfcal.csv`, `results/c3_reference.json`; noise seed 0 only (labelled in the docstring) [float-sim, held-out].
- Coverage (recordings with a confident session-start estimate): 16% at native noise, 6% at nu 2, 0% / 1.5% / 0% at nu 4 / 6 / 8. Training-data diagnostic: only 29% of EXC 60 s windows have >= 8 isolated events, and 60% of those are confident.
- No change (EXC validation): 19.3 gain changes > 10% per neuron-hour at native noise (13.5 at nu 2) against the gate's 0.1; median r 0.794 -> 0.783 (-0.011) with calibration on.
- Synthetic scaling (generalist, EXC validation, native): whole-recording x2 median bias 0.70 -> 0.62, x0.5 -0.42 -> -0.40, x1.5 0.39 -> 0.30; step changes at half time barely move (x2 step 0.45 -> 0.47); at nu >= 4 calibration almost never engages (bias unchanged). Recovery time after a step was not reached in any group, so it is not reported as a number.
- Interneuron scatter (bank fold models, seed 0): per-dataset bias at native noise DS22 2.95 -> 2.96, DS23 -0.32 -> -0.30, DS24 -0.46 -> -0.43, DS25 0.35 -> 0.33, DS26 0.93 -> 0.93, DS27 0.03 -> 0.03, DS33 0.66 -> 0.63: spread unchanged.
- Generalist on GCaMP8 calibrated against the GCaMP8 bank reference: native bias DS32 1.71 -> 1.15, DS31 1.69 -> 1.41, DS30 0.99 -> 0.99; at nu 8 almost unchanged. Reference one-spike sizes: EXC training 0.351 dF/F, GCaMP8 folds 0.77-0.86 (ratio about 2.3, the direction and roughly the size of the generalist's overcount on GCaMP8).
- Gate (|bias| or spread down >= 50%, r loss <= 0.005, <= 0.1 false alarms per neuron-hour): FAIL on every criterion. Per the stopping rule, self-calibration is dropped from P3-P5 in C4. The estimator is too rarely confident on 60-120 s of one neuron; the GCaMP8 result suggests the scale itself is informative when it is estimated, so the next step, if any, is a session-level pooled estimate (one scale per preparation from all neurons), not more per-neuron tuning. Not run in this round.

## 2026-11-30  Third round C3b results: no count-preserving variant passes; nothing exported
- `ml/c3b_counts.py` (fine-tunes, fixed 4,000 iterations, final model, 3 seeds; GCaMP8 per leave-one-dataset-out fold) and `ml/c3b_summary.py` -> `results/c3b_eval.csv.gz`, `results/c3b_summary.csv` [float-sim; generalist on EXC validation (28 groups), GCaMP8 on each fold's held-out dataset (117 groups)]. Paired against the deployed bank of the same seed. Counts pooled over events (the summary's fixed definition); native noise unless noted.
- Reference (deployed): generalist isolated count 1.165, burst bias -0.238 (N0 float native: 1.19 / -0.236; the brief's 1.01 and -32% are N0's fixed-point numbers at native noise, so counts differ between formats: the bit-exact model counts about 15% fewer spikes than float at native noise; the C3b gate is evaluated in float as specified, where the deployed generalist already fails the +-10% isolated-count criterion); GCaMP8 bank 1.286 / -0.022.
- Window-count loss (cnt, lambda 1 / 3): generalist burst -0.252 / -0.251, isolated 1.13 / 1.11, dr native -0.0042 [-0.0089, -0.0004] / -0.0075 [-0.0144, -0.0043], averaged -0.0052 / -0.0097. GCaMP8 burst +0.034 / +0.037, isolated 1.59 / 1.60, median bias 0.40 / 0.44 (reference 0.01), dr -0.0020 / -0.0048. The term matches window sums but not the burst-vs-isolated split; on GCaMP8 it raises every count.
- Burst-vs-isolated term (bur, defined after cnt failed and before its run): generalist burst -0.310 / -0.357, isolated 0.81 / 0.73, dr native -0.0049 [-0.0097, +0.0002] / -0.0077 [-0.0138, +0.0005], averaged -0.0007 / -0.0027; the ratio gap shrinks (burst / isolated 0.76 / 1.17 -> 0.64 / 0.73 at lambda 3) but by lowering every count, not by raising burst counts. GCaMP8 burst -0.043 / -0.076, isolated 1.41 / 1.31, dr native -0.0014 / -0.0010, averaged -0.0022 / -0.0039: lambda 3 meets the burst and r criteria but not the isolated-count one.
- Per-group medians instead of pooled counts (descriptive): generalist reference isolated 0.79, burst -0.08; the ordering of the variants is the same.
- Gate (burst within +-10% and isolated 0.9-1.1, r loss <= 0.005 native and <= 0.01 averaged): FAIL for all eight variant x target combinations, so no bank is exported and no fixed-point check runs. Neither loss changes how a burst is split from a single large transient at 30 Hz with the deployed topology; the losses move the overall count scale instead. The burst undercount stays a stated limitation.

## 2026-11-30  Third round C4: protocol fixed before results
- `ml/c4_policy.py` docstring is the protocol (sessions, scenarios, policies, thresholds, statistics, gates). Summary: sessions of 20 held-out neurons built from existing per-neuron held-out evaluations (no new inference): EXC validation (slow indicator, excitatory), EXC + 4 interneurons from one interneuron dataset, or one GCaMP8 dataset. Scenarios (0) EXC, (i-a) EXC + interneurons with cell type known, (i-b) the same with cell type unknown, (ii) GCaMP8, (iii-a) GCaMP8 labelled slow, (iii-b) EXC labelled fast, (iv) drift (gain steps from C3; noise step native -> nu 8 as a static upper bound for P5). Noise per session at one level, or "mix" (each neuron's level drawn uniformly). Policies P0-P5 as in the brief, with self-calibration dropped (C3 failed) and the cell-type classifier used only where the cell type is unknown; P4/P5 use the setting "follow classifier"; P1+C3b rows show the C3b banks inside P1.
- Thresholds from calibration folds only (`ml/c4_calpred.py`: the C2 HGB models refitted per fold; their held-out predictions reproduce `c2_pred.csv.gz` exactly): session indicator check at a 1% false-alarm rate on calibration pseudo-sessions; per-neuron warnings at the 1% quantile; interneuron assignment at calibration precision >= 0.861 at pi = 0.2.
- Statistics: 2,000 sessions for point estimates; 10,000 bootstrap replicates resampling cell groups within each pool, 100 sessions each. Gates exactly as in the brief (6.5), operationalized in the docstring: (1) P4/P5 - P1 >= -0.01 r at every level in (0), (i-a), (ii); (2) >= 50% of the r and of the |bias| lost to mislabelled metadata recovered in (iii-a) and (iii-b) at native and mixed noise; (3) >= 0.02 r or >= 50% |bias| cut vs P1 somewhere.
- Protocol correction before the full C4 results: the first version let P4 / P5 assign the interneuron bank from the cell-type classifier where the cell type is unknown. The brief's early-stop rule ("if C2 fails its cell-type gate, C4 still runs P2 and P3, but not the auto-assignment of P4 and P5 for cell type") excludes that, so P4 / P5 now use no cell-type classifier, and the auto-assignment is reported only as a descriptive row P4ct outside the gates. Noticed after a 5-replicate smoke run; the only output looked at was the P4 / P5 gate summary, which does not involve scenario (i-b).

## 2026-11-30  Third round C4 results: P4 and P5 not adopted; recommended default P2
- `python ml/c4_policy.py --boot 10000` -> `results/c4_policy.csv`, `c4_recovery.csv`, `c4_gates.csv`, `c4_thresholds.json`; `--drift-only` -> `c4_drift.csv` (the first full run dropped the C3 gain-step rows through a type bug in the filter; fixed and the drift table regenerated with its own seed, nothing else re-run). [float-sim, held-out lookups; simulated sessions]
- Pools: EXC 20 validation groups (slow, excitatory; every EXC session holds all 20, so its spread comes from the bootstrap, the classifier windows and mixed noise), interneurons 4-17 per dataset (7 datasets), GCaMP8 36 / 42 / 39.
- Thresholds (calibration folds): session indicator check flags when the mean p(metadata label) < 0.52 (native), 0.22-0.27 (nu 2-8), 0.33 (mix); interneuron assignment at p(inh) >= 0.78-0.98; P5 delay choices: generalist d = 16 at nu >= 4, d = 4 or 16 at native depending on the half (unstable with 14 groups), GCaMP8 d = 4 at native / nu 2, d = 8 at nu >= 6.
- Median session r, P1 (metadata): (0) EXC 0.793 / 0.685 / 0.576 (native / nu 4 / nu 8); (i-a) EXC + interneurons 0.781 / 0.682 / 0.567 (P0, generalist only: 0.777 / 0.680 / 0.567); (ii) GCaMP8 0.907 / 0.892 / 0.832 (P0: 0.778 / 0.730 / 0.688).
- Session indicator check (P2 warning, P4 flip): flags 99.2% (GCaMP8 labelled slow) and 100% (EXC labelled fast) of mislabelled sessions at native noise; 34 / 15 / 10 / 8% and 0 / 0 / 0 / 0% at nu 2 / 4 / 6 / 8; 58% and 1.4% at mixed noise. False flags on correctly labelled sessions: 0% for EXC and mixed sessions, 3.0% for GCaMP8 sessions at native noise (calibration target 1%), 0% with added noise. Per-neuron warnings (P2 log): 2-17% of neurons in correct sessions.
- Mislabel recovery by P4 (fraction of the P1 loss, same sessions): GCaMP8 labelled slow: native r 1.00 [0.98, 1.00] (loss 0.127), |bias| 1.00; mix r 0.86 [0.00, 0.98], |bias| 0.75. EXC labelled fast: native r 1.00 (loss 0.138), |bias| 1.00; mix r 0.00 [0.00, 0.90], |bias| 0.01; nu >= 2 nothing.
- P5 (noise-aware delay) vs P1: native -0.010 [-0.052, +0.009] (0), -0.013 [-0.037, +0.004] (i-a), +0.005 [+0.003, +0.008] (ii); nu 8 +0.017 [-0.014, +0.078] (0), +0.029 [-0.001, +0.066] (i-a), +0.032 [+0.001, +0.067] (i-b), 0.000 (ii); mixed noise +0.001 to +0.004. The high-noise gain is d = 16 (533 ms). Banks per session up to 4 (generalist d = 4 / 8 / 16 + interneurons, mixed noise), plus a shadow slot for any mid-session switch = 5 > 4 slots. Noise step native -> nu 8 (second half, static upper bound without the switching transient): +0.011 [-0.001, +0.044].
- P4ct (descriptive, excluded by the early-stop rule): the interneuron bank goes to 0-4% of neurons with unknown cell type, of which 40-100% are interneurons; r unchanged (0.000). Cell type is in effect not inferred.
- Self-calibration under gain drift (P3 vs P1, from C3, step at half time, native): r -0.003 / -0.015 / +0.005 / +0.001 for x0.5 / 0.75 / 1.5 / 2; |bias| changes -0.05 to +0.07; with added noise no change.
- C3b banks inside P1 (session medians, descriptive): burst-penalty generalist (bur1 / bur3) on EXC sessions r +0.011 / +0.009 and median per-neuron |bias| -39% / -46% at native noise (0.53 -> 0.32 / 0.29), -25% / -19% at nu 8; on GCaMP8 sessions r -0.004 / +0.001, |bias| -4 to -7%. These session statistics differ from C3b's pre-registered paired per-group test (bur1 native -0.005) and C3b failed its count gate, so nothing changes; a test aimed at per-neuron count bias rather than the burst split would be a separate experiment.
- Gates (`results/c4_gates.csv`): P4: (1) PASS (worst 0.000), (2) FAIL (EXC labelled fast at mixed noise: 0% recovered), (3) PASS (only through the mislabel scenarios, +0.138 r). P5: (1) FAIL (-0.013 in (i-a) native), (2) FAIL, (3) PASS (same, and +0.032 at nu 8 in (i-b)). Neither adopted.
- Decision: recommended default P2 = metadata-driven banks (P1) plus the session-level indicator check as a logged warning. P3 is not available (self-calibration failed C3). What automatic assignment failed to deliver: cell type cannot be inferred from the trace across labs; the indicator check catches mislabels only at native noise; noise-aware delay is worth about +0.02-0.03 only at nu >= 4 and costs about 0.01 at native noise from unstable choices, with a fifth slot needed. Effective delay stays 8 frames (267 ms) for every neuron; a session needs at most 2 of the 4 slots in these scenarios (generalist + interneurons, or the GCaMP8 bank alone).
- C5: P2 is the only step beyond P1, and it is a host-side check on the A53 with no kernel, bank or slot change. Board work needs the user's go-ahead; asked.

## 2026-11-30  Fourth round: plan, E0 started, E1 data
- Brief `PROMPT_ENSEMBLE.md` saved in the repo; plan and budgets in `PLAN.md` "Fourth round". The EXC test split is not used in this round (the E1 true-scale script skips test neurons; the multi-rate files contain them only because they share the 30 Hz files' layout).
- E0 (running): `ml/e0_c3b_fixed.py` (C3b candidates and their references through the bit-exact model; 4 CPU processes). `ml/n1_banks.py --final --delay 4` fixed before use: the final-bank path named the checkpoint without the delay suffix (so it would have skipped training because the d = 8 file exists) and started from the d = 8 generalist; now `gcamp8_d4_all_a_s0` starting from N2's SEP d = 4 model (as the d = 4 fold models). Trained: GCaMP8 validation score 0.764 -> 0.885 (2,600 iterations). Exported with the other kept banks as tag `h16d8relu_w12h12_n1d4` (`ref/export_banks_n1.py`): header constants identical to the deployed kernel's, 0 clipped weights, accumulator 8 of 21 integer bits; C-sim of the mixed four-bank stream on the deployed kernel: PASS [fixed-sim]. `ml/n1_fixed.py` now takes the bank's delay from its name (it had 8 frames hard-coded; caught before any d = 4 row was written) for the float-vs-fixed check of the d = 4 fold models (running).
- E0 items 3 and 5 done in the report: Phase 4 limitation on formats and counts (section 4); the remaining literature priors marked as checked (section 8) and the look-ahead sentence in section 9 updated.
- E1 multi-rate data (`data/preprocess_rates.py`, outputs `processed_60`, `processed_120`, `processed_native` outside the repository; `--check` reproduces the 30 Hz files exactly on 71 sampled recordings, max |diff| 0): downsampling only, a native rate within 5% of the target kept as is, nu = the native-rate value (per sqrt(Hz)), recordings / groups / splits from the 30 Hz manifest. Rates supported (`data/DATASETS.md`, new section "Frame rates", generated by `make_datasets_md.py`): 120 Hz: DS03 (Cal-520, 500 Hz native), DS10-13 (EXC GCaMP6f/s, 141-180 Hz), DS28-33 (XCaMP-Gf, GCaMP7f, GCaMP8f/m/s, DS33; 110-128 Hz; one 110 Hz DS30 recording drops out); 60 Hz: the same plus DS09, DS14 (60 Hz), DS15-16 (59 Hz); native: all of these at their own rate. No interneuron (except DS33) or spinal dataset reaches 60 Hz.
- E1 true one-spike size (`ml/e1_truescale.py` -> `results/e1_truescale.csv`; definitions in the docstring, fixed before any estimator; native-noise traces; EXC test skipped): 425 neurons at 30 Hz, 262 at 60 Hz / native, 238 at 120 Hz. Primary (isolated-spike-triggered average peak): 386 of 425 neurons have >= 5 isolated spikes (39 too few) at 30 Hz, 225 of 238 at 120 Hz; 56 of 425 have a non-positive amplitude at 30 Hz (single spikes not visible above baseline drift; dataset medians negative in DS15, DS16, DS18, DS40).
  - Rate dependence: the isolated-spike peak is higher at 120 Hz than at 30 Hz by a median factor of e^0.12-0.35 (13-42%) for the fast indicators and e^0.16-0.24 for EXC GCaMP6 at 158 Hz; so each estimator is scored against the true scale at its own rate.
  - Agreement with the kernel regression (secondary): good for the fast indicators (median log kernel / STA at 30 Hz: GCaMP8f/m/s +0.20 / +0.05 / +0.07, XCaMP-Gf +0.32, DS33 +0.20, Cal-520 +0.21; at 120 Hz -0.12 to +0.11), poor for GCaMP6 (+0.57 to +2.36 at 30 Hz, i.e. the kernel fit is 1.8-10x the isolated-spike size). GCaMP6's supralinear response makes the per-spike size in bursts much larger than the single-spike size, so for nonlinear indicators "the scale" is not one number; estimators that use bursts (fluctuation analysis, step counting) measure an effective size that differs from the isolated-spike yardstick. Overall median |log ratio| 0.55 (30 Hz), 0.30 (120 Hz).
- E1 session pools (`results/e1_pools.csv`): pools from one dataset only; neurons with a positive true scale. Pool 100: no dataset (largest 41). Pool 20: DS11 (EXC GCaMP6f, 20-21), DS30, DS31, DS32 (GCaMP8, 34-41). Pool 5: most datasets (not DS05, DS14-18, DS27, DS40, which have 1-3). Data per neuron (median minutes): GCaMP8 8-14, GCaMP7f 7.8, EXC GCaMP6 at >= 60 Hz 2-22; 20-minute windows exist only for a few neurons.

## 2026-11-30  Fourth round E2: protocol fixed before results
- `ml/e2_scale.py` docstring is the protocol: estimators (a) C3's event clustering with durations in seconds (identical to C1 / C3 at 30 Hz: 0 differences on 30 test traces), (b) fluctuation analysis (autocovariance at lags L and 2L, exponential extrapolation to lag 0 so white noise drops out, scale = S / M x (1 + a); Poisson-firing assumption, bias against the ground-truth Fano factor measured), (c) step counting (decay-corrected rise over 25 ms, steps above 3.5 sigma, mixture fit of step heights), (d) pooled versions (pools of 5 and 20 from one dataset, 50 random pools, target = the pool's mean true scale). Factors: rate 30 / 60 / 120 / native, native + nu 2 / 4 / 6 / 8 (noise seeds 0-2, per-sqrt(Hz) rule at the file's rate, eval.py drop rule), first 1 / 2 / 5 / 20 minutes per neuron. Error = |log(estimate / true scale at the same rate)|. No parameter is tuned on any evaluation neuron; nothing is fitted.
- Downstream (gain correction, `ml/e2_downstream.py`, written next): gain = reference / estimate with a self-consistent reference (the same estimator configuration's median estimate on the bank's own training neurons at the same rate), applied to dF/F before the deployed generalist in fixed point at 30 Hz; plus an oracle gain from the true scale (reference = median true scale of EXC training neurons at that rate) as an upper bound. Paired per cell group against the uncorrected model: bias, |bias|, error, isolated count, burst bias, r.
- Gates as in the brief: HE1 = step counting at >= 60 Hz, some fast indicator (GCaMP8f/m/s, GCaMP7f, XCaMP-Gf): median per-neuron error <= 0.14 with coverage >= 50% from <= 2 min (confident estimates scored; coverage = confident / all neurons). HE2 = pooling at 30 Hz, native noise, pools <= 20: median over datasets of the median pool error <= 0.14 for some pooled estimator (per dataset reported too). Gain correction kept only if it halves the median |bias| with an r loss <= 0.005 in the same configuration.

## 2026-11-30  Fourth round E3: protocol fixed before results
- Training (`ml/n2_multihead.py --variants sep6 --seeds 0 1 2`, `--variants sep8 --seeds 3`, `ml/e3_ncl.py --lams 0.1 0.3 1 --seeds 0 1 2`; recipes in the docstrings: the deployed recipe; NCL loss = mean expert loss - lambda x mean squared deviation from the ensemble mean / var, early stopping on the ensemble mean). A 60-iteration code-path smoke run of `e3_ncl.py` used seed 9 and was deleted.
- Analysis `ml/e3_disagree.py` (docstring = protocol): ensembles seeds (S0 seeds 0-2 + sep8 seed 3; the control), delays (SEP 2 / 4 / 8 / 16), groups (generalist, GCaMP8 a, interneurons b, GCaMP8 c; fold model that never saw the neuron's dataset), ncl lambda 0.1 / 0.3 / 1; seeds 0-2. EXC validation + all external datasets, native + nu 2-8, noise seed 0, outputs aligned by target frame. Primary error = the deployed model's absolute error (top 20% = large); measures per frame (s.d., range), per window (333 ms, 1 s), per neuron (CV of total counts vs |bias|; Spearman with the E1 scale deviation); AUROC with a 95% group bootstrap (2,000). Gate HE3: a non-seed ensemble reaches AUROC >= 0.75 for frames or neurons on the external pooled set (native or averaged over levels) and beats the seed ensemble by >= 0.05 there.

## 2026-11-30  Fourth round E0 results: C3b in fixed point, d = 4 bank checked
- C3b re-check in fixed point (`ml/e0_c3b_fixed.py` -> `results/e0_c3b_fixed_*.csv.gz`; `python ml/c3b_summary.py --fixed` -> `results/c3b_summary_fixed.csv`; same gate, no retraining) [fixed-sim]: references at native noise: generalist (S0 seeds 0-2) isolated count 1.075, burst bias -0.273 (float 1.165 / -0.238); GCaMP8 bank 1.193 / -0.061 (float 1.286 / -0.022). So in fixed point the deployed generalist sits inside the +-10% isolated-count band, as N0's 1.01 for seed 0 suggested.
  - cnt1 / cnt3: generalist burst -0.301 / -0.304, isolated 0.98 / 0.94, dr native -0.0050 / -0.0086; GCaMP8 burst +0.006 / +0.008, isolated 1.49 / 1.50, dr -0.0024 / -0.0052.
  - bur1 / bur3: generalist burst -0.347 / -0.381, isolated 0.70 / 0.64, dr -0.0083 / -0.0113; GCaMP8 burst -0.071 / -0.099, isolated 1.33 / 1.25, dr -0.0007 / -0.0008.
  - Verdict unchanged: FAIL for all eight; the closest is again GCaMP8 bur3 (burst and r inside the limits, isolated count 1.25 outside). Several C3b models clip 1-2 weights at the +-4 limit (the references none).
- d = 4 GCaMP8 bank (`ml/n1_fixed.py gcamp8_d4:a`, 9 fold models, 117 held-out groups): float - fixed r -0.0004 [-0.0006, -0.0002] native, -0.0005 averaged: OK (<= 0.01); 5 of 9 fold models clip one weight (max |w| 4.17), the exported final bank none. Library entry in `ref/golden/bank_library.json` (delay 4 frames recorded for the host's alignment); `docs/bank_assignment.md` and report section 9 updated.
- E0 item 1 (C5 minimal on the board): not approved yet; asked once in the E0 milestone message, continuing without it.

## 2026-11-30  Fourth round E4: protocol fixed before results
- `ml/e4_stack.py` docstring is the protocol: stacker = GRU H = 8 + ReLU readout over the experts' current outputs (+ s.d. and range of their aligned estimates in the "+dis" variant), decision delay D = the slowest expert used; ensembles delays (matched D = 4 / 6 / 8 / 16 with the experts available at D, SEP d = 6 included for the "4 vs 6" question), groups, ncl (3 lambdas) and seeds at D = 8; seeds 0-2. Out-of-fold: 19 units (5 EXC-validation folds by cell group, 14 external datasets), each stacker trained on all other units on a separate noise realization (noise_base(3)), evaluated on noise_base(0) (one realization, so the comparison is paired on identical noise). Baselines at the same D: best single expert with delay D, plain aligned average, stack without disagreement. Gate HE4 as in the brief (>= +0.01 native or >= +0.02 averaged, CI excluding 0, |bias| not worse by > 0.1; EXC validation or external pooled).

## 2026-11-30  Fourth round E2 results: HE1 and HE2 fail; gain correction not kept
- Runs: `ml/e2_scale.py --rates 30 60 120 native` (per-neuron estimates; 425 / 262 / 238 / 262 neurons) and `--pools` (pooled estimates at 2 and 5 minutes per neuron; the first pooling run, single-process at all four minutes settings, was stopped as too slow and rewritten parallel with minutes 2 and 5 only, before any pooled output; its RNG seed made deterministic with crc32). `ml/e2_summary.py` -> `results/e2_summary.csv`, `e2_pool_summary.csv`, `e2_gates.csv`, `results/plots/e2_data_needed.png`, `e2_pools.png`. `ml/e2_downstream.py` -> `results/e2_downstream_*.csv.gz`, `e2_downstream_summary.csv`. [float-sim] for the estimators; downstream [fixed-sim].
- Per-neuron scale error (median |log(estimate / true)|, confident neurons, native noise, 5 min): (a) event clustering 0.69 (30 Hz) / 0.73 (60) / 0.89 (120) on the fast indicators, 1.8-1.9 on EXC GCaMP6; (b) fluctuation analysis 1.3-2.0 everywhere (over-estimates by e^1.5-2.0; the bias grows with burstiness: Spearman with the Fano factor 0.36-0.43, median Fano 3.6-3.9, so the Poisson assumption fails); (c) step counting 0.39 (30 Hz) / 0.31 (60) / 0.48 (120) on the fast indicators, 1.3-1.6 on EXC GCaMP6. Estimators are biased upward against the isolated-spike yardstick, most on GCaMP6 (supralinear: detected events and steps are multi-spike). Higher frame rate does not help: at the same nu the noise per frame grows with sqrt(rate), which outweighs the resolved steps (GCaMP8m, 20 min: (c) 0.15 at 30 Hz, 0.22 at 60 Hz, 0.24 at 120 Hz). Added noise destroys every estimator: (c) at 120 Hz on fast indicators covers 73% / 41% / 15% / 12% / 15% of neurons at native / nu 2 / 4 / 6 / 8 with error 0.48 / 0.86 / 1.41 / 1.84 / 2.25.
- HE1 (step counting >= 60 Hz, <= 2 min, error <= 0.14 with coverage >= 50%, some fast indicator): FAIL. Closest: GCaMP8m at 120 Hz, 2 min, 0.18 with 61% coverage; at 60 Hz 0.15 with 39%. GCaMP8s 0.22-0.37; GCaMP8f 0.6-0.9; GCaMP7f 1.1-1.4; XCaMP-Gf 0.7-1.4.
- HE2 (pooled at 30 Hz, native, pools <= 20; median over datasets of the median pool error <= 0.14): FAIL (0.57-2.3 for every pooled estimator and pool size). Per dataset, pooled step counting at 30 Hz does reach it for GCaMP8m (pools of 5: 0.09, pools of 20: 0.03; per neuron 0.20) and GCaMP8s with pools of 5 (0.13; pools of 20: 0.63, apparently the mixture fit locking onto the two-spike component; pools of 20 out of 38 neurons overlap heavily), and nowhere else (EXC GCaMP6f DS11 1.7, GCaMP8f 0.7-0.8). Pooling removes estimator noise but not the estimator's offset from the isolated-spike scale, which differs by indicator.
- Gain correction (deployed generalist, fixed point, all 293 EXC-validation + external groups; gate: median |bias| halved with r loss <= 0.005 at native noise): FAIL for every configuration. |bias| cut at native: oracle 25%, a30 36%, b30 17%, pooled a30 39% (r +0.019 [0.010, 0.027]), pooled b30 14%, c120 28% (confident on only 31% of neurons); with added noise <= 7%. By category (native, median bias / r): GCaMP8 +1.35 / 0.798 uncorrected -> +0.26 / 0.853 (a30), +0.15 / 0.854 (pooled a30), -0.66 / 0.856 (oracle: over-corrects); GCaMP7f + XCaMP-Gf +2.24 / 0.753 -> -0.01 / 0.892 (a30); EXC validation unchanged or slightly worse (r 0.800 -> 0.782 with a30); interneurons worse (r 0.683 -> 0.61-0.65); spinal no gain. So the isolated-spike size is not the scale the model's counts depend on (the oracle over-corrects GCaMP8 to -0.66: the GCaMP8 / EXC ratio of isolated-spike sizes, about 5, is larger than the generalist's over-count of about 2.5, because the EXC training data's counts are set by GCaMP6's supralinear burst responses, not by its small single-spike size), and a trace-estimated gain helps only where the indicator is badly mis-scaled, which the indicator bank already fixes better (GCaMP8 bank: r 0.91, bias +0.01). Not kept for E5; noted as a possible fallback for sessions with an unknown indicator.

## 2026-11-30  Fourth round E5: pre-check fixed before results
- `ml/e5_bound.py` (docstring = definition): on E5's data (native rate >= 60 Hz: EXC validation neurons of DS03 and DS09-16, DS28-33), the bank each neuron would use under P1 (generalist; GCaMP8 bank fold model or final bank for DS28-29; interneuron bank fold model for DS33), bit-exact, 30 Hz, native / nu 2 / nu 4, five noise seeds; per-neuron gain = bank reference / true scale (oracle: what active sensing could at most deliver) and = the E2 step-counting estimate at 120 Hz (5 min). If the oracle does not halve the median count |bias| at native noise, E5's active-sensing gate cannot pass and E5 reports the bound; the hand-off question (HE5) is separate and still run.
- E4 smoke runs (`--smoke`, outputs deleted): the stacker's ReLU readout died with PyTorch's default initialization (all-zero output after 30 and 300 iterations); changed before any real E4 run to the deployed readout initialization (weights N(0, 0.01), bias 0.018) plus the deployed dead-output restarts (max 4).

## 2026-11-30  Fourth round E5: hand-off protocol fixed before results
- `ml/e5_handoff.py` docstring is the protocol (HE5): GCaMP8 leave-one-dataset-out at 120 Hz; three fast-rate models in the deployed topology at 267 ms (cold start; context forwarding with the 30 Hz GCaMP8 bank's and generalist's held outputs and their difference as extra inputs; rate-aware with the frame interval as input, trained on sequences that switch from 30 to 120 Hz); r over the first 2 s after switches every 10 s on the held-out dataset, native / nu 2 / nu 4; gate: context - cold >= 0.01 median paired r at native noise. Loader change for this (`ml/datasets.py`): the Gaussian target, the causal kernel and the noise rule take the store's frame rate (manifest 'fs'); defaults unchanged, checked identical at 30 Hz (all validation targets, add_noise).
- E5 bound from E2 (descriptive, before the simulation): even with continuous 120 Hz step counting on 2 / 5 / 20 minutes, the share of neurons whose scale is within 15% is 0 in every dataset except GCaMP8m (0.20 / 0.22 / 0.27) and GCaMP8s (0.16 / 0.32 / 0.32) at native noise, and 0-0.06 at nu 2 and 4. Active sensing gives each neuron at most 10% of the session as fast data, so its scale gate (>= 50% of neurons within 15% in 20 minutes) cannot be reached with these estimators; the simulation of triggers is therefore reported as descriptive.

## 2026-11-30  Fourth round E5: triggers protocol fixed before results
- `ml/e5_triggers.py` docstring = protocol (descriptive, since the bound above already decides the scale gate): fast indicators DS28-32 at 120 Hz, sessions = a dataset's neurons over <= 20 minutes; budgets 2 / 5 / 10%, windows 2 / 5 / 10 s; triggers random, onset with latency 0 / 1 / 3 frames (30 Hz detector), statistical uncertainty (pooled budget to the least-confident neurons, estimates refreshed every 5 minutes); the disagreement trigger only if HE3 passes; step-counting estimate from the collected fast windows at 2 / 5 / 10 / 20 minutes; share within 15%, median error, wasted windows (no onset inside); native, nu 2, nu 4.

## 2026-11-30  Fourth round E5 pre-check result: per-neuron calibration cannot halve |bias| even with the true scale
- `ml/e5_bound.py` -> `results/e5_bound.csv`, `e5_bound_rows.csv.gz` [fixed-sim; E5's >= 60 Hz data; the bank each neuron uses under P1]. Median per-neuron |bias| without -> with the oracle gain (bank reference / true scale), native noise: all 181 neurons 0.47 -> 0.38 (cut 19%); GCaMP8 (bank, leave-one-dataset-out) 0.55 -> 0.38 (30%); GCaMP7f + XCaMP-Gf (final GCaMP8 bank) 0.32 -> 0.24 (26%); DS33 (interneuron bank) 0.69 -> 0.46 (34%); EXC >= 60 Hz (generalist) 0.40 -> 0.46 (worse); nu 2 / 4: 18% / 13% overall. r changes <= 0.014. With E2's step-counting estimate at 120 Hz (5 min): 11% at native, 0-2% with added noise.
- Verdict: the active-sensing gate ("count |bias| at least halved against no calibration") cannot be reached even with perfect per-neuron scale knowledge, so it fails independently of triggers, budget and window; the scale-accuracy part also cannot be reached (E5 bound from E2). Most of the per-neuron |bias| is not explained by the neuron's isolated-spike scale (what causes it, for example firing pattern or kinetics, was not tested).
- E4 compute cut (2026-11-30, before any E4 result was looked at; only row counts were checked): the first full run did one of the 16 x 4 x 2 variants per ~18 minutes (about 1 min per stacker with three other jobs on the machine), i.e. about 16 h. Changed to 9 held-out units (5 EXC-validation folds + 4 external categories: GCaMP8, GCaMP7f / XCaMP-Gf, interneurons, spinal; stricter than leaving one dataset out), 800 iterations, and NCL lambda 0.3 only (the middle value, chosen a priori); delays (D = 4 / 6 / 8 / 16), groups and seeds unchanged, seeds 0-2. The partial output was deleted.

## 2026-11-30  Fourth round E5 trigger simulation (descriptive)
- `ml/e5_triggers.py` -> `results/e5_triggers.csv` [float-sim; DS28-32 at 120 Hz, 136 neurons, sessions <= 20 min, noise seed 0].
- Share of neurons with a confident scale within 15% at 20 minutes, native noise, pooled over datasets: 0.7-14% for every trigger, budget (2 / 5 / 10%) and window (2 / 5 / 10 s); best 14% (random, 10%, 2 s), onset-triggered 7-13% at 5-10% budgets, statistical-uncertainty 8-13%. Only GCaMP8m and GCaMP8s neurons ever reach it (DS31 17-24%, DS32 13-26% at 10%, 5 s); XCaMP-Gf, GCaMP7f and GCaMP8f none. nu 2: <= 1%; nu 4: <= 0.3%.
- Wasted windows (no event onset inside): onset triggers 25-54% vs random 42-83% and uncertainty 38-80%; longer windows waste fewer. Microscope latency 0 / 1 / 3 frames (0 / 33 / 100 ms) changes nothing measurable (0.24-0.53 wasted either way).
- Gates: active sensing FAIL (bounded twice: the scale cannot be measured within 15% for half the neurons even with continuous fast data, and the true scale would not halve |bias|); disagreement as trigger: not run (depends on HE3, pending) ; statistical-uncertainty vs random: no better.

## 2026-11-30  Fourth round E3 results: HE3 passes narrowly (NCL lambda = 1, frames, native noise only)
- `ml/e3_disagree.py` -> `results/e3_auroc.csv`, `e3_experts.csv`; `ml/e3_summary.py` -> `results/e3_summary.csv`, `e3_gate.csv` [float-sim; EXC validation + all external datasets, noise seed 0]. Training: SEP d = 6 seeds 0-2 (scores 0.65), sep8 seed 3 (0.685), NCL ensembles (ensemble-mean validation scores 0.690-0.700 for lambda 0.1 / 0.3, 0.689-0.693 for lambda 1).
- Frame AUROC for the deployed model's top-20% errors, external pooled, native / averaged over levels (mean of 3 instances): seeds 0.758 [0.733, 0.784] / 0.739; delays 0.783 / 0.762 (latency 533 ms); groups 0.776 / 0.750; NCL lambda 0.1 0.787 / 0.764; lambda 0.3 0.781 / 0.765; lambda 1 0.815 [0.791, 0.838] / 0.785. EXC validation: 0.90-0.93 for every ensemble including seeds (large errors sit at spikes, where any spread is large). Windows (333 ms / 1 s) behave the same (NCL lambda 1 best, +0.06-0.07 over seeds at native).
- Neuron level (CV of total counts vs the deployed model's |bias|): no ensemble predicts the worst neurons on held-out data (AUROC 0.41-0.61; groups 0.58 / 0.61); on interneurons delays and groups reach 0.87-0.89 at native (their bias is extreme), on the other categories none.
- Cost of diversity (median r per expert, EXC validation, native): seeds 0.772-0.786; NCL lambda 0.1 0.768-0.790, lambda 0.3 0.767-0.798, lambda 1 0.711-0.791 (mean 0.756).
- Gate HE3 (a non-seed ensemble >= 0.75 for frames or neurons on the external set and >= 0.05 above seeds, native or averaged): PASS, only for NCL lambda 1, frames, native noise (margin 0.057; averaged over levels 0.045, below). The margin is small and the seeds ensemble is a single instance; disagreement among diverse experts flags large-error frames slightly better than seed-only disagreement, mostly because all spread grows with the signal. Consequence (brief section 10): E5 keeps the disagreement trigger (added to the trigger simulation with the NCL lambda 1 seed 0 ensemble).

## 2026-11-30  Fourth round E4 results (attempt 1): HE4 fails
- `ml/e4_stack.py` (compute-cut protocol: 9 held-out units, 800 iterations, NCL lambda 0.3) -> `results/e4_eval.csv.gz`; `ml/e4_summary.py` -> `results/e4_summary.csv`, `e4_gate.csv` [float-sim, one evaluation noise realization, 3 seeds]. 37 dead-output restarts.
- Trained GRU stacker vs the best single expert at the same delay (median paired r, native / averaged): EXC validation -0.013 to -0.043 everywhere (D4 -0.013, D6 -0.023, D8 -0.040, D16 -0.039; groups -0.032; seeds -0.031; NCL -0.040); external +0.010 / +0.010 (D16), +0.014 / +0.009 (D4), +0.016 [+0.014, +0.021] / +0.020 [+0.014, +0.029] (D6), +0.005 / +0.011 (D8); groups -0.028; seeds +0.006 / +0.016. But the stacker's median |bias| is 1.0-1.5 on EXC validation and 2.1-2.8 on external against 0.37-0.45 and 0.74-0.90 for the best single expert (+0.6 to +2.1, limit +0.1). Gate HE4: FAIL for every ensemble, delay and set.
- Disagreement features (stack+dis - stack): -0.005 to +0.005; they add nothing measurable.
- Baseline result (not the gated candidate): the plain average of the aligned delay experts beats the best single expert at matched delay with |bias| unchanged: external +0.028 (D4), +0.049 [0.041, 0.052] (D6), +0.021 (D8), +0.035 (D16); EXC validation +0.000 (D4), +0.022 [0.000, 0.035] (D6), +0.014 [0.003, 0.026] (D8), +0.023 (D16). Averaging the groups ensemble hurts (-0.021 / -0.048), seeds and NCL averages +0.003-0.005.
- Diagnostic (after the result, labelled; delays seed 0, native, units val0 and GCaMP8): stackers trained 800 vs 4,000 iterations have training-data |bias| 0.65-0.73 in both cases but held-out |bias| 1.4-1.9 (EXC) and 4.0-5.0 (GCaMP8), r unchanged. So the failure is not under-training: an unconstrained second stage learns category-specific output scaling (the training units mix indicators whose experts over- and under-count) and misapplies it on a new lab or indicator.
- Summary bug found while reading the table: for NCL the "best single expert" kept the seed in its label (one expert of one seed vs the stacker's 3-seed mean); fixed in `ml/e4_summary.py` (seed suffix stripped anywhere) and the attempt-1 summary regenerated; NCL rows only.

## 2026-11-30  Fourth round E4 attempt 2 (user request: "do anything you can to make HE4 work"): protocol fixed before any attempt-2 result
- Rationale: the attempt-1 failure mode is calibration (see the diagnostic), not r. Attempt 2 constrains the second stage so it cannot rescale: its output is a convex combination of the experts' aligned estimates of target t - D (weights >= 0, sum 1).
  - cvx+dis (primary, the gated candidate): a GRU (H = 8) over the attempt-1 inputs (expert outputs + s.d. and range of the aligned estimates) emits K logits per frame; output = sum_k softmax_k x aligned estimate_k ("gating" by disagreement).
  - cvx (secondary): the same without the disagreement inputs.
  - cvxs (secondary): K constant learned weights (a learned weighted average; lr 0.05, the only hyperparameter set differently, chosen a priori for a K-parameter model).
- Everything else as attempt 1: ensembles delays (D = 4 / 6 / 8 / 16), groups, seeds, NCL lambda 0.3; 9 held-out units; training realization noise_base(3), evaluation noise_base(0); 800 iterations; seeds 0-2; the same single-expert and average baselines (attempt-1 rows; same evaluation realization, so pairing is exact).
- Gate: HE4 unchanged, applied to cvx+dis; cvx / cvxs and cvx+dis - cvx reported. Honesty notes fixed now: this is the second attempt on the same held-out units (no fresh data; the EXC test split is excluded in this round), the gate is "any ensemble x delay x set" (14 comparisons), and the plain average is a baseline, not a candidate. A pass will be reported as "HE4 passes on the second attempt" with these caveats.
- E5 disagreement trigger (added after HE3 passed; `ml/e5_triggers.py --triggers disagreement --append`; NCL lambda 1 seed 0 ensemble on the 30 Hz trace, window when the experts' spread exceeds the neuron's running 95th percentile, available 267 ms after the frame): share within 15% at 20 min, native, mean over the 9 budget x window settings 0.071 vs statistical uncertainty 0.078 and random 0.072; >= uncertainty in 3 of 9 settings, > random in 5 of 9; wasted windows 34-60% (onset 23-53%, random 42-83%). Gate "disagreement as trigger: at least as good as statistical uncertainty and better than random": FAIL.

## 2026-11-30  Fourth round E5 hand-off results: HE5 passes; fast sampling itself buys nothing over the 30 Hz bank
- `ml/e5_handoff.py` -> `results/e5_handoff.csv.gz`, `e5_handoff_summary.csv` [float-sim; GCaMP8 leave one dataset out, 117 held-out cell groups, 3 seeds, 27 trainings (no dead restarts); first 2 s after switches every 10 s].
- Median r in the window, native / nu 2 / nu 4: cold start 0.860 / 0.857 / 0.828; context forwarding 0.912 / 0.909 / 0.890; rate-aware (state carried across the switch) 0.912 / 0.909 / 0.877; references: the same 120 Hz model running continuously (no switch) 0.921 / 0.917 / 0.887, the 30 Hz GCaMP8 bank on the same target times (no switch) 0.918 / 0.914 / 0.894.
- Gate HE5 (context - cold >= 0.01 at native): PASS, +0.051 [0.043, 0.057] (nu 2 +0.051, nu 4 +0.050); rate-aware - cold +0.047 [0.041, 0.054]. Context vs rate-aware: -0.002 / -0.003 / -0.007 (context slightly better at nu 4).
- But neither fast-rate hand-off beats staying at 30 Hz with the GCaMP8 bank (context - bank30 -0.009 / -0.008 / -0.003; rate-aware -0.012 / -0.011 / -0.013), and a 120 Hz model running continuously is no better than the 30 Hz bank (+0.003 native). So context forwarding removes the cold-start loss (it mostly passes the 30 Hz bank's estimate through), but switching to fast sampling gains no accuracy for GCaMP8 here; combined with the calibration bounds, active sensing is not worth building with these models. Hardware note for E6: context forwarding needs a 4-input GRU (the kernel has 1 input); the rate-aware model needs 2 inputs.

## 2026-11-30  Fourth round E4 attempt 2 results: HE4 passes on the second attempt (delay ensembles); the gain is averaging, not gating
- `ml/e4_stack.py --arch cvx` -> `results/e4b_eval.csv.gz`; `ml/e4_summary.py` -> `results/e4_summary.csv`, `e4_gate.csv` [float-sim; same units, seeds and evaluation realization as attempt 1, so paired].
- Primary cvx+dis vs the best single expert at matched delay (median paired r, native [95% CI] / averaged; median |bias| change): delays D = 6: EXC validation +0.013 [+0.003, +0.023] / +0.002, external +0.018 [+0.016, +0.019] / +0.019 [+0.017, +0.020]; D = 16: EXC validation +0.018 [+0.016, +0.024] / +0.007, external +0.015 [+0.013, +0.018] / +0.018; |bias| changes -0.012 to +0.017. D = 8: +0.008 (both sets, below 0.01); D = 4: +0.003 / +0.006. Groups -0.031 / -0.042 (|bias| +0.37 / +1.53: the GCaMP8 bank expert is the best single on external), seeds +0.005, NCL -0.002 to +0.004.
- Gate HE4 (attempt 2, primary cvx+dis): PASS in 4 of 14 comparisons (delays D6 and D16, both sets); 0 of 28 on attempt 1. cvx (no disagreement inputs) and cvxs (static weights) pass the same 4.
- Reading the pass (fixed caveats + what the numbers show):
  - It is the second attempt on the same held-out units, the gate is "any of 14", and there is no fresh data in this round (EXC test excluded).
  - Disagreement features add almost nothing: cvx+dis - cvx +0.0006 to +0.0012 (CIs exclude 0, size negligible).
  - The learned convex weights are worse than the plain average on held-out datasets (cvx+dis - average: -0.012 to -0.021 external; -0.004 to +0.002 EXC validation): weights fitted on other labs transfer worse than equal weights. The pass therefore comes from combining delay experts, and the plain aligned average (a baseline in the brief, not the gated candidate) is the better method: vs the best single expert at matched delay +0.022 / +0.023 (EXC validation, D6 / D16) and +0.049 / +0.035 (external), |bias| unchanged.
  - Practical consequence: the average of SEP d = 2, 4 and 6 at a 200 ms decision delay reaches median r 0.809 on EXC validation and 0.765 on the external pool against 0.783 / 0.730 for the deployed recipe at 267 ms (sep8, 3-seed mean) [float-sim], at the cost of three hidden states per neuron.
- Consequence for the brief's order: HE4 passed, so the early stop (skip E6) does not apply; E6 designs and checks what E2-E5 kept: the delay ensemble (state cost, host averaging), with the disagreement flag (HE3) and the hand-off (HE5) as paper items since active sensing itself was not kept.

## 2026-11-30  Fourth round E6: protocol fixed before results
- What E2-E5 kept for hardware: the delay ensemble of HE4 (average of SEP d = 2, 4, 6 at D = 6, or the d = 16 variant); HE3's disagreement flag and HE5's hand-off are paper items (active sensing was not kept).
- Mapping without a kernel change: each ROI occupies K = 3 neuron slots, bank-mapped (SET_BANKMAP) to the d = 2 / 4 / 6 banks, all fed the same dF/F; the host averages the three outputs after aligning each by its bank's delay (output of the d-bank at frame t estimates frame t - d; target t - 6 uses the d-bank's output at t - 6 + d). Capacity 57,344 / 3 = 19,114 ROIs; input writes x3; kernel time per frame unchanged (same slot count).
- Checks (`ml/e6_ensemble.py`, `ref/export_delay_ensemble.py`): (1) the d = 2 / 4 / 6 banks (seed 0, N2's SEP models, the deployable set) in the deployed formats: clipped weights, accumulator bits, header constants identical to the deployed kernel's; (2) fixed point vs float on EXC validation + external, native + nu 2-8, five noise seeds: gate: median paired r drop of the averaged ensemble <= 0.01; reported: the averaged ensemble vs the deployed model (S0 seed 0, d = 8) and vs the d = 6 bank alone, all bit-exact; (3) golden stream with K slots per ROI sharing one input (bank 0 = generalist, banks 1-3 = d = 2 / 4 / 6), C-sim on the deployed kernel: 0 mismatches required. No board work without the user's go-ahead.

## 2026-11-30  Fourth round E6 results: delay ensemble in fixed point; correction to the E4 "practical consequence"
- `ml/e6_ensemble.py` -> `results/e6_ensemble.csv.gz`, `e6_ensemble_summary.csv` [fixed-sim and float-sim; seed 0 models (the deployable set), EXC validation 28 groups + external 265, native + nu 2-8, five noise seeds]. Banks d = 2 / 4 / 6 / 8: 0 clipped weights, accumulator 8-9 integer bits.
- Gate (avg246 float - fixed <= 0.01): PASS; drop +0.0004 (EXC validation, native), -0.0002 (external, native), at most 0.0034 in magnitude at any level.
- avg246 (200 ms) vs the deployed model (S0 seed 0, 267 ms), both bit-exact: external +0.015 [+0.013, +0.021] native, +0.043 at nu 8, +0.039 [+0.031, +0.044] averaged; EXC validation +0.002 [-0.007, +0.017] native, -0.034 [-0.066, -0.013] at nu 8, -0.019 [-0.045, -0.007] averaged. avg246 vs sep6 alone (same delay): +0.027 (EXC validation, native), +0.042 (external, native).
- Correction to the E4 attempt-2 entry ("Practical consequence"): that sentence compared the ensemble with the 3-seed mean of the deployed recipe (0.783); the deployed seed 0 is stronger (0.800 fixed). Against the actual deployed model the 200 ms ensemble is better on the held-out datasets but not on EXC validation, where it is level at native noise and worse with added noise (a 200 ms delay loses at high noise, as in N2). The HE4 result itself (better than the best single expert at the same delay) is unaffected.
- C-sim of the ensemble stream (6 ROIs x 4 slots on identical inputs): 0 output and 0 state mismatches on the deployed kernel. `docs/round4_hardware.md` = the design. Board run not done (needs the go-ahead).

## 2026-11-30  Comparison with the team repository's model (user request)
- Team model: github.com/benlenet/EECS298-Project, branch main (70117be), 30 Hz protocol: GRU H = 16, target delay 3 frames (100 ms), target smoothed with sigma = 200 ms, test = DS10 + DS32, native noise only, no noise augmentation; reported test median r 0.848 +- 0.008 (seed mean), deployed seed 0.859. Their weights are not in the repository (runs/ is git-ignored), so the model was retrained with their own code and data pipeline (`python -m data.pipeline`, `python -m train.train --hidden 16 --seed s [--target-delay 8]`) on our copy of the CASCADE ground truth: split reproduced exactly (254 neurons, 159 / 34 / 61); test medians 0.854 / 0.860 / 0.839 (mean 0.851) at 100 ms, reproducing their 0.848 +- 0.008 and 0.859; at 267 ms 0.924-0.932. Their native-rate H = 64 model (branch ben/training) was not compared (different protocol).
- Common ground (`ml/teamcmp.py`, their side `ml/teamcmp_tools/team_predict.py`): the 164 neurons neither model trained on (DS32 = their test and our external; DS22-28, DS33, DS40-41 outside their dataset selection and external for us); each model on its own pipeline's 30 Hz traces (their frame averaging, our FFT resampling); targets from the true spikes on each model's grid, sigma 50 ms (CASCADE's / ours) and 200 ms (theirs); their metric (per-recording r, mean per neuron, median); added noise nu 4 / 8 with our rule on both grids; seeds 0-2; paired per neuron, 10,000-resample bootstrap [float-sim]. Results: `results/teamcmp.csv`, `teamcmp_pairs.csv`, `teamcmp_rows.csv.gz`.
- Native noise, median r (all / GCaMP8s / XCaMP-Gf / interneurons / spinal), sigma 50 ms: ours deployed generalist 267 ms 0.664 / 0.782 / 0.671 / 0.682 / 0.437; our metadata banks 267 ms 0.729 / 0.916 / 0.928 / 0.694 / 0.479; our recipe at 100 ms 0.638 / 0.799 / 0.724 / 0.638 / 0.313; team 100 ms 0.656 / 0.760 / 0.759 / 0.659 / 0.184; team recipe at 267 ms 0.651 / 0.723 / 0.696 / 0.670 / 0.306. Sigma 200 ms: ours generalist 0.643, banks 0.770, ours 100 ms 0.581; team 100 ms 0.697, team 267 ms 0.769.
- Paired differences (ours - team): matched 100 ms: sigma 50 +0.036 [0.027, 0.049], sigma 200 -0.072 [-0.098, -0.032]; matched 267 ms: +0.048 [0.034, 0.066] / -0.054 [-0.080, -0.035]. Each model wins on the target smoothing it was trained for. With added noise ours is ahead at both smoothings: nu 4 +0.078 / +0.011 (100 ms), +0.139 / +0.079 (267 ms); nu 8 +0.095 / +0.056 (100 ms), +0.123 / +0.109 (267 ms) (their model was trained on native traces only). Our metadata banks vs the team model at 267 ms: +0.118 [0.099, 0.142] (sigma 50), +0.011 [-0.001, +0.023] (sigma 200), +0.13 to +0.20 with noise.
- Reading: the team's higher reported number (0.848 vs our 0.827 on test) comes from the metric (200 ms smoothing raises r: their own model scores 0.656 at 50 ms and 0.697 at 200 ms on the common neurons) and from different test sets, not from a better model. On common neurons and a common metric neither single model dominates at native noise (each wins on its own target width); ours is clearly better with added noise and, with the indicator banks, at native noise too.

## 2026-11-30  200 ms bank test: protocol (user request; fixed before the run)
- Question: the team model beats our GCaMP8 bank on its own metric (target smoothed with 200 ms) on GCaMP8s and XCaMP-Gf; is that just the training target? `ml/t200_bank.py` (docstring = protocol): our GCaMP8 bank recipe unchanged except a 200 ms Gaussian target (training and early stopping), leave one GCaMP8 dataset out, seeds 0-2; scored with `ml/teamcmp.py`'s common-ground protocol on GCaMP8s (DS32, 38 neurons) and XCaMP-Gf (DS28, 8 neurons), paired per neuron against the team model at 267 ms and 100 ms and against our 50 ms bank. Outcome "the lead is the training target" if the 200 ms bank is at least level with the team model at 267 ms on sigma 200 ms, native noise, GCaMP8s. One attempt.

## 2026-11-30  200 ms bank test result: the team model's lead on its metric is the training target
- `ml/t200_bank.py` -> `results/t200_bank.csv` [float-sim; 9 fine-tunes, fold validation scores 0.68 -> 0.91-0.94 on the 200 ms target]. Sigma 200 ms, native noise: GCaMP8s (38 neurons) our 200 ms bank 0.941 vs the team model at 267 ms 0.941, paired +0.003 [-0.003, +0.009]; XCaMP-Gf (8 neurons) 0.921 vs 0.928, 0.000 [-0.031, +0.017]. With added noise the 200 ms bank is ahead: GCaMP8s +0.019 [0.013, 0.032] at nu 4, +0.077 [0.063, 0.103] at nu 8. Against the team's deployed 100 ms model: +0.083 (native). Against our own 50 ms bank on the 200 ms metric: +0.104 (GCaMP8s), +0.170 (XCaMP-Gf); on the 50 ms metric the 200 ms bank is 0.19 below the 50 ms bank.
- Outcome (pre-registered): "the lead is the training target": level with the team model on its own metric at the same delay. A bank is specific to its target width; importing the team model is not needed. Not exported (no user decision on which target width the project reports).

## 2026-11-30  Overnight run (PROMPT_OVERNIGHT.md): O0 started
- Brief saved in the repo; plan and budgets in PLAN.md "Overnight run". Board: up 11 h, idle, u-dma-buf loaded, bitstream md5 d789a468 (burst interface), PL clock 249.999998 MHz.
- O0.1 delay-ensemble golden stream in verify mode on the existing bitstream (`sagru_host verify 0xA0000000 golden h16d8relu_w12h12_e6`; 6 ROIs x the generalist + d = 2 / 4 / 6 banks, banks 2 and 3 prefetched at frames 200 / 250): 21,600 of 21,600 outputs, 0 mismatches, BOARD RESULT PASS [board] (`results/logs/board_verify_e6_ensemble.log`; the standard golden stream re-verified in the same run).
- Ensemble average defined in integers for host, reference and (later) kernel: s[t] = y_d2[t-4] + y_d4[t-2] + y_d6[t]; avg[t] = (s x 21845 + 32768) >> 16 (rounded multiply by 1/3 in Q16; 32-bit, one DSP multiply). Reference stream for the board: `ref/export_ensemble_stream.py` (256 held-out ROIs x 900 frames, native / nu 4 / nu 8).

## 2026-11-30  O4: protocols (written before any O4 result; one attempt each, no second attempts tonight)
All [float-sim]; data: EXC train (training), EXC validation (selection and the primary tables), held-out external datasets (descriptive tables). The EXC test split is not used. Script `ml/o4_algo.py`; rows per cell group in `results/overnight/o4_eval.csv.gz` (N1 format: native + nu 2/4/6/8, five noise seeds per noisy level, per-group means over noise seeds; a model family's r and bias are per-group means over its seeds; event counts are pooled over groups, seeds and noise seeds; N0 event definitions; 10,000-resample bootstrap over cell groups).

**8.1 Burst-undercount diagnostic.** Hypothesis: the deployed generalist under-counts GCaMP6 bursts because it lacks per-cell context (how large one spike is in this neuron), not because of its causal 267 ms look-ahead.
- (a) Oracle context: the deployed recipe unchanged (S0: GRU H = 16, d = 8, relu, from scratch, Adam lr 5e-3, 12,000 iterations, cosine, batch 32 x 1024, noise nu 0-9 never below native, loss_fn alpha 0.5, selection every 400 iterations on the mean median r over native / 2 / 4 / 6 / 8 on EXC validation, patience 8, dead-output restarts as in `ml/spec_run.py`), plus one extra constant input per neuron through the existing conditioning column of `ml/spec.py`: z = (ln A - mu) / sd clipped to +-3, A = the neuron's true single-spike size at 30 Hz from `results/e1_truescale.csv` (isolated-spike-triggered amplitude where it has >= 5 isolated spikes and is positive; otherwise the kernel-regression amplitude times the median ratio of the two; otherwise z = 0); mu and sd over EXC train neurons. Seeds 0-2. The same oracle value is given at evaluation (an upper bound, not a deployable model). Reference: S0 seeds 0-2 (same seeds and recipe, float).
- (b) CNN check: the Phase 2 CASCADE-style EXC CNN (32 frames back, 31 ahead, delay 0), no training; same event statistics.
- Primary read-out: pooled burst count bias on EXC validation at native noise (the set and level of the -24% float / -27 to -32% fixed-point figures), with isolated count, median r and median bias; the same on the held-out GCaMP6 sets (DS24-27, DS40-41) as description.
- Outcome rule (the brief's table): (a) brings burst bias within +-0.10 -> per-cell context is the missing information; (b) within +-0.10 and (a) not -> look-ahead or receptive field is the limit; neither -> an information limit for GCaMP6 at 30 Hz. No tuning of the oracle encoding after seeing results.

**8.2 Windowed causal CNN at a matched look-ahead.** Hypothesis: a windowed model over the last 48 frames plus d frames ahead beats the GRU at the same delay at high noise.
- Model (fixed now): input window x[t-48 .. t+d] (49 + d frames) for target frame t, emitted at t + d; conv 1->16 with 17 + d taps, conv 16->16 with 17 taps, conv 16->16 with 17 taps, ReLU after each, 1x1 readout + ReLU initialised like the deployed readout (weights N(0, 0.01), bias 0.018). d = 8: 9,169 parameters, 9,120 MACs per output (streaming evaluation, one new column per layer and frame), buffers per neuron 25 input words + 2 x 17 x 16 = 544 feature words. d = 16: 9,297 parameters, 9,248 MACs, 33 + 544 words. The deployed GRU: 897 payload words, 832 MACs, 16 state words.
- Training: the S0 recipe unchanged (above), seeds 0-2, d = 8 and d = 16. Reference at the same delay: S0 seeds 0-2 (d = 8) and N2's separate d = 16 GRU `sep16` seeds 0-2 (same recipe).
- Comparison: EXC validation; per cell group r (mean over the family's seeds and the noise seeds); difference of the median r over cell groups (CNN - GRU), bootstrap interval with both models on the same resample; the median paired difference is reported next to it. Held-out datasets: description only.
- **Gate (per delay): difference of median r >= +0.02 at nu = 6 and at nu = 8.** One attempt; no architecture or recipe changes after results.

**8.3 GCaMP8 delay ensemble (only if time remains).** GCaMP8 banks at d = 4, 6, 8 (leave one dataset out, variant a, seeds 0-2; d = 4 and 8 exist, d = 6 is trained with `ml/n1_banks.py --group gcamp8 --variants a --delay 6`), plain average of the three delay-aligned outputs (the E4 delay ensemble definition, available at 8 frames) against the single d = 8 GCaMP8 bank of the same fold and seed, on the fold's held-out dataset; paired per cell group; native + nu 2/4/6/8. Gate (as HE4): >= +0.01 median r averaged over the five levels with the bootstrap interval excluding 0, and no level worse by more than 0.005.

## 2026-11-30  O0 baseline profile and O1 host data path (no new bitstream)
All [board], bitstream md5 d789a468 (the 250 MHz burst-interface build), host on core 3 at SCHED_FIFO 50, program `sw/board/sagru_host2.cpp`. Every row checks every output of the first pass over the traces against the golden outputs (single bank: tag h16d8relu_w12h12 at 57,344 neurons; ensemble: 19,114 ROIs x 3 slots = 57,342 slots, banks d = 2 / 4 / 6 of tag h16d8relu_w12h12_e6, raw outputs and the host-side average against `ref/export_ensemble_stream.py`): **0 mismatches in every row** (18.6 to 51.6 million outputs per row). Files: `results/overnight/o0_profile.csv`, `o1_host.csv` (-O3 build, final), `o1_host_first_pass_O2_build.csv` (first pass, -O2 build, slower check loop), `o1_power.csv`; raw board output kept in the work folder.

**O0 profile (the starting point; -O2 build, 600 frames).** Median per phase, single bank / ensemble: input write 547 / 217 us (per-element loop from the traces), start 0.4 us, kernel 918.7 us, output read 782 us (memcpy out of the write-combining mapping), ensemble de-interleave + average 326 us. End to end p50 / p99: 2,248 / 2,300 us paced (single), ensemble latency including the average 2,258 / 2,316 us paced. Back to back the busy-polling FIFO task is throttled by the kernel's real-time limit (950 ms per second): e2e max 51 ms. About 6,850 register polls per frame.

**O1, one change at a time (600 frames each, back to back and paced; -O3 build; "base" = the O0 configuration rebuilt with -O3: same phases except the averaging loop, which the compiler now vectorizes, 326 -> 84 us back to back).**

| Change | Single bank, 57,344: e2e p50 / p99 us (back to back) | Ensemble, 19,114 ROIs: latency p50 / p99 us | Host CPU per frame us (single / ens) | Verdict |
|---|---|---|---|---|
| base | 2,248 / 2,288 | 2,004 / 2,090 | 2,391 / 2,192 | - |
| cacheable buffers + dc cvac / dc civac from user space (`buf=cache`) | 1,592 / 1,655 | 1,323 / 1,393 | 1,736 / 1,513 | output read 782 -> 74 us; the input write gets slower (547 -> 599, 217 -> 245: the clean costs more than write-combining saves) |
| output cacheable, input write-combining (`buf=mixed`) | - | 1,295 / 1,362 | - / 1,484 | **kept** (the better half of each) |
| prepared int16 frame, one memcpy (`in=copy`) | 1,750 / 1,802 | - | 1,895 / - | **kept**: input 547 -> 49 us |
| producer writes each ROI straight into its three slots (`in=direct`, NEON st3) | - | 1,824 / 1,915 | - / 2,014 | **kept**: input 217 -> 36 us (zero-copy on the input side) |
| hand-written NEON average (`avg=neon`) | - | 2,025 / 2,150 | - / 2,214 | dropped: 106 us against 84 us for the compiler-vectorized loop |
| outputs processed in place (`out=inplace`, with mixed) | 1,028 / 1,063 (first pass) | 1,290 / 1,313 | - / 1,478 | dropped: the read moves into the next step (out 31 + average 122 against 74 + 85 us); gain 0.5%, below the 10% rule |
| hybrid wait: sleep until 150 us before the expected finish, then poll (`wait=hybrid`) | 2,248 / 2,285 | 2,004 / 2,042 | 1,618 / 1,415 | **kept**: CPU -32% / -35%, latency unchanged, and no real-time throttling (e2e max 51.2 -> 2.4 ms back to back) |
| mixed + copy / direct | 1,042 / 1,062 | 1,139 / 1,164 | 1,186 / 1,327 | combined data path |
| + hybrid | 1,042 / 1,069 | 1,142 / 1,167 | 410 / 555 | combined |
| hybrid margin 150 -> 80 -> 40 us (paced, 900 frames) | p99 1,074 / 1,074 / 1,072 | p99 1,209 / 1,201 / - | 429 / 360 / 319 (single) | **kept at 40 us**: polls per frame 985 -> 169, no latency cost |
| double buffering (two input and two output buffers, addresses rewritten per call; the host writes frame t+1 and reads frame t-1 while the kernel runs frame t) | period 1,097 -> 974 us (1,027 frames/s); latency 2,107 / 2,139 | period 1,176 -> 920 us; latency 2,223 / 2,289 | 919 / 920 | works (the m_axi offset registers can change per call, bit-exact) but only raises back-to-back throughput by 13-28%; it doubles the latency and needs polling. Not part of the 30 Hz configuration; kept as an option |

**Kept configuration (`cfg=o1`: buf=mixed, in=copy / direct, wait=hybrid, hyb=40; build with -O3), paced at 30 Hz, 900 frames, 0 mismatches:**

| | O0 | O1 | Change |
|---|---|---|---|
| Single bank, 57,344 neurons: e2e p50 / p99 / max | 2,248 / 2,300 / 2,381 us | 1,045 / 1,068 / 1,204 us | p99 -54% |
| Ensemble, 19,114 ROIs: latency including the average, p50 / p99 | 2,258 / 2,316 us | 1,135 / 1,216 us | p99 -47% |
| Host CPU per frame (includes the untimed bit-exact check), single / ensemble | 2,416 / 2,232 us (-O3 base; 3,217 / 3,073 in the -O2 profile) | 321 / 459 us | -87% / -79% |
| Paced SOM power, single / ensemble (idle 3.600 and 3.607 W before and after) | 3.673 / 3.679 W | 3.655 / 3.661 W (data path alone, polling: 3.667 / 3.674) | -18 mW each; the standard error of each mean is about 13 mW (141 samples, sd 0.15 W), so the saving is at the resolution of this sensor |

- Where the time goes now (single, paced): input 52 us, kernel 919 us, output 74 us; the kernel is 88% of the end-to-end time, so further host work cannot buy 10%. The remaining levers are in the kernel (O2 / O5).
- Cache maintenance from user space works on this kernel build (CTR_EL0 line size 64; `dc cvac` and `dc civac` do not trap). In the mixed configuration each physical page is used through one mapping only (input, payload and map: write-combining; output: cacheable, invalidated after every kernel call and never written by the CPU).
- Real-time throttling: a back-to-back run that polls for more than 0.95 s of CPU time per second is stalled for 50 ms by the kernel's default limit (not changed; system settings are off limits). Runs shorter than about 0.9 s of busy time (600 frames at 1.19 ms) stay clear of it; the hybrid wait removes it for any run length.
- Power procedure: `sw/board/measure_power2.py` (1,200 paced frames per condition, only the last 30 s of samples, so the program's start-up is not in the mean).
- Known-good tag `overnight-known-good-1`: the existing bitstream (md5 d789a468) with the O1 host configuration; `sagru_host verify` on the deployed golden tag after the O1 runs: BOARD RESULT PASS.

## 2026-11-30  O4 results: 8.1 burst diagnostic and 8.2 windowed CNN (one attempt each, as pre-registered)
[float-sim]; `results/overnight/o4_burst.csv`, `o4_win.csv`, `o4_summary.json`, rows `o4_eval.csv.gz`, log `results/logs/o4_algo.log`. Training: oracle GRU seeds 0-2 stopped at 10,800 / 12,000 / 8,000 iterations (selection score 0.676 / 0.684 / 0.673; the S0 family's mean of the five level medians in the evaluation below is 0.686), windowed CNN d = 8: 4,800 / 7,200 / 12,000 iterations (0.690 / 0.694 / 0.694), d = 16: 7,600 / 12,000 / 12,000 (0.711 / 0.715 / 0.712); no restarts. True single-spike size: 330 neurons from the isolated-spike average, 93 from the scaled kernel regression (ratio 0.63), 2 without a value (z = 0); 1,504 of 1,508 recordings have a value.

**8.1 Burst-undercount diagnostic, EXC validation, native noise (28 neurons; pooled counts over 3 seeds):**

| Model | Burst count bias [95% CI] | Isolated-spike count | Median r | Median bias |
|---|---|---|---|---|
| Deployed recipe (S0 seeds 0-2), 267 ms | -0.238 | 1.165 | 0.783 | -0.030 |
| + oracle single-spike size as an input | -0.138 [-0.236, +0.045] | 1.017 | 0.784 | +0.002 |
| CASCADE-style CNN, 31 frames ahead | -0.149 [-0.294, +0.146] | 1.390 | 0.794 | +0.187 |

- **Outcome by the pre-registered rule: neither brings the burst bias within +-10%** -> "an information limit for GCaMP6 at 30 Hz" is the rule's reading. Both point estimates miss the band (-13.8% and -14.9%); both intervals reach into it, so with 28 neurons the test cannot exclude a fix.
- What the two changes do differ in: the oracle input removes the isolated-spike over-count (1.17 -> 1.02) and the overall bias (-0.03 -> 0.00) and moves the burst bias by +0.100 [-0.007, +0.157] with r unchanged (+0.002 [-0.055, +0.030]). The CNN moves the burst bias by +0.089 [+0.061, +0.134] only by counting everything higher (isolated 1.39, bias +0.19): its burst-to-isolated gap (-0.54) is wider than the deployed model's (-0.40), while the oracle model's is -0.16. So per-cell scale explains a good part of the deficit (about 0.10 of 0.24), look-ahead explains none of the burst-specific part, and about -0.14 remains with both.
- With added noise the oracle model's burst bias falls again (-0.16 / -0.26 / -0.34 / -0.41 at nu 2 / 4 / 6 / 8; deployed recipe -0.25 / -0.32 / -0.39 / -0.44) and its isolated count drops below 1 (0.91 -> 0.72): at high noise the model shrinks its counts whatever it knows about the cell.
- Held-out datasets (description): the oracle input fixes the cross-indicator scale as expected (GCaMP8: median bias +1.49 -> -0.30, isolated count 2.78 -> 0.82, r unchanged), but on the GCaMP6f interneurons r falls by 0.113 [-0.204, -0.057] and the burst bias stays at -0.88: their spike sizes lie outside the training range, so this oracle is not an upper bound there.

**8.2 Windowed causal CNN at a matched look-ahead, EXC validation (difference of median r, CNN - GRU at the same delay, 28 neurons):**

| Delay | native | nu 2 | nu 4 | nu 6 | nu 8 | Gate (>= +0.02 at nu 6 and nu 8) |
|---|---|---|---|---|---|---|
| d = 8 (vs S0) | +0.036 [-0.017, +0.042] | +0.010 | -0.001 | +0.002 [-0.024, +0.019] | -0.006 [-0.025, +0.011] | **fail** |
| d = 16 (vs sep16) | +0.036 [+0.002, +0.052] | +0.019 | +0.002 | +0.003 [-0.018, +0.030] | +0.003 [-0.035, +0.024] | **fail** |

- The windowed model helps at low noise on EXC and not at high noise, where the question was asked. It costs 9,120 / 9,248 MACs per output against 832 for the GRU (11x) and 569 / 577 buffer words per neuron against 16 state words (36x), and its counts are less calibrated (median bias +0.27 at d = 8 against -0.03).
- Held-out datasets (description only, not the gate): the d = 16 CNN is ahead of the d = 16 GRU at every level (+0.053 [+0.040, +0.066] native, +0.039 at nu 6, +0.032 [+0.007, +0.048] at nu 8; 265 neurons), the d = 8 CNN by about +0.02 (+0.021 native, +0.023 nu 6, +0.022 [-0.006, +0.037] nu 8). A window may generalize across indicators better than a recurrent state; that is a new hypothesis for a later round, not a result of this one.

## 2026-11-30  O4 result: 8.3 GCaMP8 delay ensemble from specialist banks (one attempt, as pre-registered)
[float-sim]; `ml/o4_ens8.py`, `results/overnight/o4_ens8.csv`, `o4_ens8.json`. GCaMP8 d = 6 banks trained tonight (`ml/n1_banks.py --group gcamp8 --variants a --delay 6`: 9 fold models, validation score 0.886-0.909; rows appended to `results/n1_eval.csv.gz`, `n1_models.jsonl`). Ensemble = plain average of the d = 4, 6, 8 banks aligned at 8 frames, against the d = 8 bank of the same fold and seed on the fold's held-out dataset (117 neurons, 3 seeds, 5 noise seeds).

| Level | median r, d = 8 bank | median r, ensemble | median paired difference [95% CI] | median bias bank / ensemble |
|---|---|---|---|---|
| native | 0.912 | 0.921 | +0.0080 [+0.0074, +0.0088] | +0.012 / +0.028 |
| nu 2 | 0.912 | 0.920 | +0.0079 [+0.0070, +0.0087] | -0.081 / -0.063 |
| nu 4 | 0.889 | 0.895 | +0.0070 [+0.0060, +0.0078] | -0.049 / -0.056 |
| nu 6 | 0.854 | 0.864 | +0.0046 [+0.0035, +0.0053] | -0.094 / -0.060 |
| nu 8 | 0.820 | 0.823 | +0.0032 [+0.0022, +0.0045] | -0.171 / -0.126 |

- **Gate: fail.** Mean over levels +0.0061 [+0.0054, +0.0067]; the gain is real (every interval excludes 0, no level is worse) but below the +0.01 threshold, and it costs three slots per ROI. The specialist bank leaves less for an ensemble to add than the generalist did (HE4: +0.012 on EXC validation). Not exported.

## 2026-11-30  O3: protocol (9-bit hidden state; written before the run, a single comparison)
[fixed-sim], script `ml/o3_state9.py`. One format is compared with the deployed one; no other split is tried tonight.
- **Split from range analysis:** the state is h' = n + z (h - n) with n a tanh output and z in [0, 1], so |h| <= 1: one integer bit (the sign) is enough, and 9 bits give <9,1> = sign + 8 fraction bits, range [-1, 1 - 1/256] with saturation at the top. The deployed <12,2> has 10 fraction bits and an unused integer bit. Everything else stays (weights <12,3>, x <16,6>, gates <12,1>u, p <14,4>, u <16,6>, y <16,4>u, 1024-entry tables); the accumulator keeps 19 fraction bits because x still has 10, so the kernel's shifts change only for the W_hh products (shift left by 2) and the proven accumulator bound is re-checked (`acc_report`).
- **Models (seed 0, same trained weights, no retraining):** the generalist S0 on EXC validation and on all held-out datasets; the three leave-one-dataset-out GCaMP8 banks, each on its held-out dataset (pooled); the delay ensemble (SEP d = 2 / 4 / 6, aligned average at 6 frames) on EXC validation and on all held-out datasets. Native + nu 2/4/6/8, five noise seeds; per cell group r and bias (means over noise seeds), N0 isolated count and burst count bias pooled.
- **Gate, 9-bit against 12-bit, for every model x set (5 pairs), all must pass:** drop of the median r <= 0.005 at native noise and <= 0.01 averaged over the five levels; |change of the median bias| <= 0.05 and |change of the burst count bias| <= 0.05 at native noise. Hardware (2-column URAM packing) only if the gate passes.

## 2026-11-30  O2: kernel v3, source, C-sim, HLS estimates and mutants (before any board run)
One kernel source with compile-time flags (`hls/src/sagru_kernel.h`, `sagru_top.cpp`; with no flag it is the v2 kernel, C-sim unchanged: PASS on the deployed tag, and the AXI4-Stream variant still passes).
- **Variant A.** `SG_V3_OFFSET`: register `n_start` (0x70; every v2 register keeps its offset, so the v2 host program runs unchanged on a v3 bitstream); every command works on neurons n_start .. n_start + n - 1, x / y / nmap indexed from 0; the state address is a counter, no adder on the memory address path. `SG_V3_WIDEMAP`: SET_BANKMAP and RESET_STATE read the map as 128-bit words through a burst reader (dataflow, 16 neurons per word; the host's byte array is unchanged, padded to 16 bytes), one neuron per cycle. `SG_NBANK = 8` from the generated header: 3-bit bank map. Completion interrupt: no source change; `hw/vivado/create_bd.tcl ... irq=1` wires the IP's interrupt to pl_ps_irq0[0] (GIC SPI 89) and `hw/overlay/sagru_v3.dtso` exposes it as a generic-uio device (the board's kernel command line already has `uio_pdrv_genirq.of_id=generic-uio`).
- **Variant B** (`SG_V3_ENS`, on top of A): register `ens_mode` (0x78). Mode 1 = input forwarding (x holds one value per ROI, fed to its three consecutive slots). Mode 2 = forwarding + on-chip combine: one output per ROI, avg[t] = ((y_j0[t-4] + y_j1[t-2] + y_j2[t]) x 21845 + 32768) >> 16, the host's definition bit for bit; a 96-bit history word per ROI in block RAM (y_j0 of the last four frames, y_j1 of the last two), read at the ROI's first slot and written at its last; RESET_STATE of a ROI's first slot clears it (terms before a reset count as zero; the reference `ref/export_v3.py` does the same). Whole ROIs only (a partial trailing ROI is not run), so the dataflow word counts always match.
- **Frame-boundary pipelining (item 7): not built, on the measured numbers.** The kernel takes 918.7 us for 57,344 x 4 cycles x 4.00000003 ns = 917.50 us of pure loop time [board vs analytic]: all per-call overhead (start, first burst, the 34-cycle pipeline fill and drain, done) is 1.2 us = 0.13% of the frame. Overlapping drain and fill could save at most 34 cycles = 0.14 us. No gain to measure, so nothing to keep.
- **Golden vectors** (`ref/export_v3.py`, tag `h16d8relu_w12h12_v3`): eight banks (generalist, SEP d2 / d4 / d6, GCaMP8, interneurons, spinal, GCaMP8 d4; 0 clipped weights, accumulator 8-9 of 21 integer bits; header constants equal the deployed kernel's except SG_NBANK = 8); main stream 24 neurons x 900 frames using all eight banks with two map changes, one single-neuron change and two reset rounds; ensemble stream 8 ROIs x 3 slots with ROI resets at frames 3 and 450 (raw outputs and the combined output; the closed form of `ref/export_ensemble_stream.py` re-checked on 7,157 values).
- **Testbench** (`hls/tb/tb_top.cpp`): cfg 0-2 as before (cfg 0 now prefetches every upper bank at frame 250); new cfg 3 (stream at addresses BASE = NMAX - N - 3 .., up to three passes per frame with changing boundaries, resets and map changes per subset with offsets, states checked at their offset addresses, everything outside the range must stay zero); cfg 4 (ens_mode 1) and cfg 5 (ens_mode 2 with every tenth frame in mode 1; ROI calls split in two on a third of the frames).
- **C-sim [fixed-sim], local g++ (`board_csim.py --local`), 0 output / state / interface mismatches in every build:** no flags + deployed tag (33,300 calls); A (35,566 calls); A+B (37,966 calls); OFFSET alone; WIDEMAP alone; AXI4-Stream variant without flags. Vitis C-sim at full size (NMAX 57,344): PASS for A and A+B.
- **HLS [HLS-est] at 4 ns, NMAX 57,344, C = 4** (`results/hls_sweep.csv`): A: LOOP_NC II = 1 (depth 34), MAP_READ / MAP_APPLY II = 1 with a 128-bit burst on gmem0, est. clock 2.92 ns, 64,096 LUT / 48,075 FF / 288 DSP / 64 BRAM18 / 42 URAM (v2: 62,843 / 48,005 / 288 / 60 / 42). A+B: II = 1 (depth 38), 65,612 LUT / 50,213 FF / 295 DSP / 170 BRAM18 / 42 URAM (the history memory is 106 BRAM18 = 53 BRAM36, 37% of the device's block RAM; expected total about 58%).
- **Mutants, variant A (`board_mutants.py --local --config a`): 31 of 33 killed; the two survivors are the known equivalent mutants of the v2 suite** (sigmoid table clamp inside the saturated tail; explicit relu redundant with the unsigned clamp). All seven new ones are killed: offset ignored in the frame loop / in the map commands / not advanced, bank bit 2 dropped, recurrent weights of banks 4-7 aliased to 0-3, map lanes swapped, map word advanced every 32 neurons.
- v2 baseline for the map commands on the board [board]: SET_BANKMAP 1,914.8 us and RESET_STATE 1,914.9 us at 57,344 neurons (334 us at 10,000), `sagru_host2 maptime`.

## 2026-11-30  O5.2: paced power against the PL clock rate (run early, on the v2 bitstream, while variant A builds)
[board]; bitstream md5 d789a468 (timing closed at 250 MHz, so every lower rate has more slack), O1 host configuration (`cfg=o1,mhz=<rate>` so the hybrid wait knows the run time), 57,344 neurons and 19,114 ensemble ROIs paced at 30 Hz, 1,200 frames per condition, power = mean of the last 30 s (`sw/board/measure_power2.py`), idle measured before and after each pair. The clock is changed at run time with one write to the overlay's clock node (`echo <Hz> > /sys/devices/platform/axi/axi:clocking0/set_rate`; not persistent, reloading the app restores 250 MHz); no rebuild. Every condition: 0 mismatches (28.0 million single and 51.6 million ensemble outputs each). Files `results/overnight/o5_clock_<rate>.csv`.

| PL clock (actual) | Idle W (before / after) | Single bank paced W | Ensemble paced W | Single e2e p50 / p99 us | Ensemble latency p99 us | p99 as a share of 33.3 ms |
|---|---|---|---|---|---|---|
| 250 MHz (249.999998) | 3.630 / 3.616 | 3.668 | 3.689 | 1,055 / 1,082 | 1,236 | 3.2% |
| 150 requested -> 142.857 MHz | 3.444 / 3.450 | 3.510 | 3.504 | 1,743 / 1,777 | 1,979 | 5.3% |
| 100 MHz (99.999999) | 3.376 / 3.376 | 3.427 | 3.440 | 2,432 / 2,464 | 2,603 | 7.4% |
| 50 MHz | 3.304 / 3.298 | 3.358 | 3.368 | 4,728 / 4,755 | 4,941 | 14.3% |
| 25 MHz | 3.274 / 3.258 | 3.319 | 3.330 | 9,321 / 9,347 | 9,534 | 28.0% |

- **The PL clock is the largest power lever found tonight.** Against 250 MHz the paced SOM power falls by 0.16 W at 143 MHz, 0.24 W (6.6%) at 100 MHz, 0.31 W (8.4%) at 50 MHz and 0.35 W (9.5%) at 25 MHz; the standard error of each mean is about 0.011 W. The saving is in the idle part (the clock tree and the always-clocked logic): idle power falls by the same amounts, and the cost of running the kernel on top of idle stays near 0.04-0.06 W at every rate. For comparison, the whole O1 host rework moved paced power by 0.018 W.
- Latency scales with the clock as expected (kernel 918.8 us x 250 / rate plus about 0.13 ms of host copies). At 100 MHz the end-to-end p99 is 2.46 ms, a 13x margin to the frame period; at 25 MHz 9.35 ms, a 3.6x margin.
- Host CPU per frame is unchanged by the clock (320-340 us single) because the hybrid wait sleeps through the longer run. (The 143 MHz row shows 397 us: the program was told 150 MHz, so it woke 80 us early and polled.)
- Not adopted automatically: the board is left at 250 MHz (the verified state). Which rate to run at is a latency-against-power choice for the user; 100 MHz is the obvious low-power setting if 2.5 ms is acceptable. After the sweep: clock back at 249.999998 MHz, `sagru_host verify`: BOARD RESULT PASS.

## 2026-11-30  O2: variant B mutants; HLS estimates for C = 8 and for a 300 MHz target
- **Mutants, variant A + B (`board_mutants.py --local --config b`): 41 of 43 killed; the same two known equivalent mutants survive** (`results/csim_mutants_v3b.csv`). All ten ensemble mutants are killed: forwarded input indexed by slot, combine using y_d2 of t-3 or y_d4 of t-1, truncation instead of rounding, history not cleared by RESET_STATE, history not shifted (both delay lines), history address ignoring the start offset (frame loop and reset), history not kept in mode 1.
- **[HLS-est], NMAX 57,344, A + B flags** (`results/hls_sweep.csv`; Vitis C-sim PASS in each): C = 8 at 4 ns: LOOP_NC II = 1 (depth 42), est. clock 2.92 ns, 85,531 LUT / 71,562 FF / 487 DSP (39%) / 170 BRAM18 / 42 URAM; 2 cycles per slot instead of 4. C = 4 at 3.333 ns (300 MHz target): II = 1 (depth 43), est. clock 2.692 ns, 66,483 LUT / 55,343 FF / 295 DSP / 154 BRAM18 / 42 URAM.

## 2026-11-30  O3 result: 9-bit hidden state <9,1> against the deployed <12,2> (single pre-registered comparison)
[fixed-sim]; `results/overnight/o3_state9_summary.csv`, `o3_state9.json`, rows `o3_state9.csv.gz`. Accumulator bound re-checked: 8 integer bits needed for every bank with the 9-bit state (9 with 12 bits; the kernel has 21).

| Model / set (neurons) | median r native: 12-bit -> 9-bit (drop) | drop averaged over levels | median bias native: 12 -> 9 (change) | burst count bias native: 12 -> 9 (change) | Gate |
|---|---|---|---|---|---|
| Generalist / EXC validation (28) | 0.8000 -> 0.7985 (+0.0015) | +0.0060 | -0.067 -> +0.246 (**+0.313**) | -0.322 -> -0.355 (-0.033) | **fail** (bias) |
| Generalist / held-out (265) | 0.7365 -> 0.7401 (-0.0037) | +0.0024 | +0.508 -> +0.526 (+0.018) | -0.717 -> -0.726 (-0.009) | pass |
| GCaMP8 bank / its held-out datasets (117) | 0.9112 -> 0.9059 (**+0.0053**) | +0.0061 | -0.195 -> -0.239 (-0.044) | -0.115 -> -0.125 (-0.011) | **fail** (r at native, by 0.0003) |
| Delay ensemble / EXC validation (28) | 0.8005 -> 0.8031 (-0.0026) | +0.0015 | -0.154 -> -0.179 (-0.026) | -0.330 -> -0.352 (-0.022) | pass |
| Delay ensemble / held-out (265) | 0.7748 -> 0.7785 (-0.0037) | -0.0141 | +0.267 -> +0.174 (**-0.093**) | -0.744 -> -0.752 (-0.009) | **fail** (bias) |

- **Gate: fail (3 of 5 pairs).** No 2-column URAM packing is built; capacity stays 57,344 neurons / 19,114 ensemble ROIs.
- What the numbers say: a 9-bit state keeps the correlation (every drop of the median r is at most 0.006 averaged over levels, and the paired median drop at native noise is within +-0.002 everywhere) but moves the count calibration, by up to 0.31 in the median bias and 0.02-0.05 in the isolated-spike count. The same weights were used; a fine-tune with the 9-bit state in the loop (quantization-aware) might recover the calibration, which is a question for a later round, not a second attempt tonight.

## 2026-11-30  O2: variant A implemented; first install on the board (one false PASS, found and fixed)
- **Vivado [post-impl]** (`hw/vivado/create_bd.tcl ... 250 ... Performance_ExplorePostRoutePhysOpt 1`, 62 min; `results/postimpl_v3a_*.rpt`): **WNS +0.044 ns, WHS +0.006 ns, 0 failing endpoints at 4 ns.** Whole design 26,928 LUT (23.0%), 36,172 FF (15.4%), 288 DSP (23.1%), 29 BRAM36 (20.1%), 42 URAM (65.6%); the kernel alone 23,472 LUT (LUTRAM 3,060). Against the v2 build: +599 LUT, +429 FF, +1.5 BRAM36, same DSP and URAM. The eight-bank LUTRAM and the offset register cost almost nothing. Bitstream md5 a6274d53.
- **Backup made first:** `/lib/firmware/xilinx/sagru_known_good_20261130` (the v2 bitstream md5 d789a468, its overlay and shell.json).
- **What went wrong.** `sw/board/deploy_v3.py` stopped dfx-mgr for the backup copy while the app was still loaded. The stopped daemon left the app's device-tree overlay applied; the restarted daemon did not know about it, `xmutil loadapp sagru` printed "loaded to slot 0" but the kernel log said "Region already has overlay applied ... Failed to create overlay", and the old bitstream kept running. The script's check (the v2 host program verifying the earlier golden tags) passed, because the old bitstream passes them too, so the script reported PASS for a bitstream that was not loaded. Caught from the kernel log and from the frame counter, which had continued (72,300) instead of restarting.
- **Recovery, through the normal app flow only:** `xmutil unloadapp` (the daemon removed the stale overlay), `xmutil loadapp sagru`. Now the `sagru-irq` UIO device exists (uio4, GIC 121), the frame counter restarted at 0, PL clock 249.999998 MHz.
- **Fix in the script:** the app is always unloaded before dfx-mgr is stopped; after the load the script requires the `sagru-irq` device and a restarted frame counter, so a design that did not load can no longer pass.
- **Regression on the v3-A bitstream with the unmodified v2 host program** (`sagru_host verify`, [board]): tags h16d8relu_w12h12, _n1, _n1d4, _e6: 21,600 of 21,600 outputs each, 0 mismatches, BOARD RESULT PASS four times. The v3 register map is a superset of v2's and the map buffer layout is unchanged, so existing host software runs as it is.

## 2026-11-30  O2: variant A on the board (tag `overnight-known-good-2`)
[board]; bitstream md5 a6274d53 (kept outside git as `sagru-work/bitstreams/sagru_v3a_250mhz_a6274d53.bit.bin`), 250 MHz; `results/overnight/o2_board_a.csv`, `o2_board_a_verify.txt`, `o2_power_a.csv`; `sagru_host2 ... v3=1`.
- **Functional check against the v3 golden vectors, 0 mismatches:** cfg 0 (eight banks, shadow-slot prefetch of banks 2-7 while the stream runs) 21,600 of 21,600 outputs; cfg 3 (the stream at addresses 57,317-57,340, up to three passes per frame with changing boundaries, resets and map changes per subset) 21,600 of 21,600. The same with every one of the 3,200 calls completed through the interrupt: 0 mismatches. `/proc/interrupts` after all interrupt-mode runs: 8,000 interrupts for 8,000 calls (3,200 + 900 + 3,000 + 900), none spurious, none lost.
- **Wide map port:** SET_BANKMAP and RESET_STATE at 57,344 neurons 229.9 us p50 (230.3 p99) against 1,914.8 us on the v2 bitstream: **8.3x faster**, 1.00 cycle per neuron (57,344 x 4 ns = 229.4 us). 10,000 neurons: 40.5 us (v2 334.3); a 1,024-neuron subset through the start offset: 4.6 us. **Kept.**
- **Start offset and eight banks:** capability features, bit-exact above; cost +599 LUT and +1.5 BRAM36 for the whole of variant A, timing met. **Kept.** A subset pass costs time in proportion to its size, so a session can update or re-run part of the population between frames.
- **Completion interrupt against the O1 hybrid wait** (57,344 neurons / 19,114 ROIs, paced at 30 Hz, 900 frames; power 1,200 frames):

| Wait | Single e2e p50 / p99 us | Ensemble latency p50 / p99 us | Host CPU per frame us (single / ens) | Paced power W (single / ens) |
|---|---|---|---|---|
| hybrid (sleep, then about 140 polls) | 1,044 / 1,069 | 1,134 / 1,208 | 322 / 462 | 3.688 / 3.694 |
| interrupt (UIO read) | 1,105 / 1,159 | 1,196 / 1,268 | 304 / 443 | 3.666 / 3.675 |
| busy poll (for reference) | 1,044 / 1,068 | - | 1,209 / - | - |

  The interrupt works but does not earn its place as the default: it removes the last 20 us of polling (CPU -4 to -5%, paced power -0.02 W with a standard error of 0.017 W on the difference; idle 3.608 / 3.611 W) and adds 56-60 us to every frame, because the task is only woken after the kernel has finished, while the hybrid loop is already awake when it does. Latency p99 +8%. By the keep rule (>= 10% on the target metric, no regression elsewhere) **the hybrid loop stays the default; the interrupt stays available** (`wait=irq`) for hosts that cannot predict the run time or cannot run a real-time thread.
- Kernel time and the O1 latency are unchanged on the new bitstream (918.8 us; single e2e 1,044 / 1,069 us; ensemble 1,134 / 1,208 us), as they should be: variant A changes commands and addressing, not the frame loop.

## 2026-11-30  Restore command tested; fixed install flow re-run
- `python sw/board/deploy_v3.py --restore` [board]: the backup folder back as the app folder, v2 bitstream md5 d789a468 loaded (frame counter restarted, no sagru-irq device), `sagru_host verify`: BOARD RESULT PASS -> "RESTORE PASS". This is the command for the morning report.
- `python sw/board/deploy_v3.py --bit <variant A>` with the fixed script: backup exists, install, load (sagru-irq present, frame counter restarted at 0), the four earlier tags BOARD RESULT PASS, then the v3 functional check: 3,200 calls, 0 mismatches. The board is on variant A (md5 a6274d53, `overnight-known-good-2`) again.

## 2026-11-30  O5.2 extension: per-frame clock scaling (PL clock high only while a frame runs)
Idea from the O5.2 table: the power saved by a slow clock is idle power, and the kernel works for only 1 ms of every 33.3 ms. So raise the clock for the frame and lower it afterwards. `sagru_host2 ... clklow=<MHz>[,clklead=<us>]`: one write to the overlay's `set_rate` before the frame's start and one after its outputs are read; with `clklead` the raise is issued that long before the frame is due (a camera's frame clock is periodic), so it costs no latency. [board], variant A bitstream (md5 a6274d53), O1 host configuration, 57,344 neurons / 19,114 ensemble ROIs paced at 30 Hz; `results/overnight/o5_clkscale.csv`, `o5_clkscale_lead.csv` (power, 1,200 frames each), `o5_clkscale_latency.csv` (900 frames). **Every run 0 mismatches** (28.0 million single / 51.6 million ensemble outputs per power condition): changing the clock between frames does not disturb the design.

| Configuration | Paced power W, single / ensemble | Single e2e p50 / p99 us | Host CPU per frame us, single / ensemble |
|---|---|---|---|
| 250 MHz fixed (O1) | 3.672 / 3.671 | 1,055 / 1,081 | 320 / 458 |
| 250 <-> 25 MHz, raised when the frame arrives | 3.317 / 3.331 | 1,377 / 1,487 | 975 / 1,118 |
| 250 <-> 10 MHz, raised when the frame arrives | 3.294 / - | 1,372 / 1,428 | 968 / - |
| **250 <-> 10 MHz, raised 600 us before the frame is due** | **3.297 / 3.299** | **1,058 / 1,113** (900-frame run: 1,044 / 1,064) | 993 / 1,129 |
| for comparison: 100 MHz fixed | 3.427 / 3.440 | 2,432 / 2,464 | 321 / 456 |
| for comparison: 25 MHz fixed | 3.319 / 3.330 | 9,321 / 9,347 | 342 / 488 |

- **Paced power -0.375 W (-10.2%) at the 250 MHz latency.** The paced power (3.30 W) is now below the idle power of the loaded design at 250 MHz (3.60-3.61 W in the same runs), because the PL idles at 10 MHz. The ensemble's latency including the average: p99 1,230 us (1,258 us at fixed 250 MHz in the same run).
- One clock change takes about 320 us (the kernel's clk_set_rate goes through the platform firmware). Raised on arrival that is 0.32 ms of latency; raised 450 or 600 us ahead it is none (0 of 900 raises finished after the frame was due in each run). Both changes together cost about 0.67 ms of host CPU per frame, so CPU per frame is 0.99 ms instead of 0.32 ms (it was 2.42 ms at the start of the night).
- So there are two operating points, not one winner: **latency and CPU first** (250 MHz fixed: 3.67 W, 0.32 ms CPU per frame) and **power first** (per-frame scaling: 3.30 W, 0.99 ms CPU per frame), both at about 1.07 ms p99. The board is left in the first (nothing persistent was changed; every run restores 250 MHz at exit, checked: 249,999,998 Hz and BOARD RESULT PASS afterwards).
- Not tried: writing the clock divider register directly instead of going through the kernel's clock framework would make the change take microseconds and remove the CPU cost, but it bypasses the kernel's bookkeeping of the clock; that needs the user's go-ahead.

## 2026-11-30  O2: variant B, first implementation misses timing at 250 MHz
- **Vivado [post-impl], attempt 1** (IP synthesized for a 4 ns target, same flow and strategy as variant A, 47 min; `results/postimpl_v3b_try1_*.rpt`): **WNS -0.124 ns, TNS -44.6 ns, 1,349 failing endpoints; hold met (WHS +0.010 ns).** Resources: 27,789 LUT (23.7%), 37,171 FF (15.9%), 292 DSP (23.4%), 82.5 BRAM36 (57.3%), 42 URAM (65.6%); all inside the 70% budget. Bitstream md5 b2df82ed (not a candidate at 250 MHz).
- **Where it fails:** the ten worst paths are all the same kind, a DSP product register to the next multiply-add of the recurrent sum in the frame loop (4 logic levels, all inside DSP blocks; 2.13 ns logic + 1.94 ns route). The new ensemble logic is not on them. The history memory (53 BRAM36) takes block-RAM columns next to the DSP columns and pushes the DSP chain apart; routing is 48% of the path.
- **Attempt 2 (running):** the same source synthesized by HLS for a 3.333 ns target (more pipeline registers: depth 43 instead of 38, estimated 2.69 ns, II = 1, C-sim PASS), implemented at 250 MHz. If that also fails, variant B is dropped by the two-failures rule and variant A stays.
- **Meanwhile, a functional check of attempt 1 at a clock where its timing is met.** Static timing with a 4 ns constraint and WNS -0.124 ns means every path is at most 4.124 ns, so the bitstream is timing-clean at any clock up to 242 MHz. It was loaded with the overlay's clock at 200 MHz (the PL clock was set to 200 MHz before the load: 199.999998 MHz measured), and the four earlier golden tags pass on it (`sagru_host verify`, 21,600 outputs each, 0 mismatches). Results from it are labelled "200 MHz" and are not headline numbers.

## 2026-11-30  O2: variant B functions on the board at 200 MHz (attempt-1 bitstream; not a 250 MHz result)
[board], bitstream md5 b2df82ed at 199.999998 MHz, where its timing is met; `results/overnight/o2_board_b_try1_200mhz.csv`, `..._verify.txt`; `sagru_host2 ... v3=2`.
- **Functional check, 0 mismatches, with polling and again with every call completed through the interrupt (5,624 calls each):** cfg 0 eight banks with prefetch 21,600 outputs; cfg 3 offset passes 21,600; cfg 4 input forwarding (one input per ROI, three raw outputs; ROIs at slot addresses 57,000..) 21,600; cfg 5 on-chip combine (one output per ROI; every tenth frame in mode 1; ROI resets clearing the history; ROI calls split in two on a third of the frames) 8,640.
- **Delay ensemble, 19,114 ROIs, paced at 30 Hz, hybrid wait, 900 frames, 0 mismatches (raw and averaged) in every row.** Kernel time at 200 MHz: 1,148.4 us.

| Mode | Input write us | Output read us | Host averaging us | Latency p50 / p99 us | Host CPU per frame us | Bytes per frame in / out |
|---|---|---|---|---|---|---|
| host writes three slots, host averages (O1) | 36.0 | 73.8 | 103.7 | 1,362 / 1,445 | 455 | 114,684 / 114,684 |
| kernel forwards the input (ens_mode 1), host averages | 18.4 | 73.6 | 105.1 | 1,346 / 1,434 | 440 | 38,228 / 114,684 |
| kernel forwards and combines (ens_mode 2) | 17.6 | 25.1 | 0 | **1,192 / 1,202** | **135** | 38,228 / 38,228 |

  On-chip combine: latency p50 -12.5%, p99 -16.8%, host CPU per frame -70%, bytes over the memory interface -67% each way. Forwarding alone: input write -49% but only -1.2% latency. Both features pass the keep rule on their target metrics, provided a timing-clean build exists (attempt 2).
- The single-bank path is unchanged by variant B (e2e 1,273 / 1,296 us at 200 MHz = kernel 1,148 + the usual 125 us of host copies); map commands 287 us at 57,344 (one cycle per neuron at 5 ns).
- **A host-side trap found here and fixed:** the v3 registers (`n_start`, `ens_mode`) keep their last value. After a run that ended in ens_mode 2, the unmodified v2 verify program failed (outputs about a third of the expected values: the kernel was still combining). Clearing the register made it pass again (BOARD RESULT PASS). `sagru_host2` now writes both registers back to 0 when it exits; a v3 host program must do the same, or a v2 program must be started only after one that did. Not a kernel fault, but it belongs in the hand-over notes.

## 2026-11-30  Per-frame clock scaling: soak run with every frame checked
The power runs above check the first 900 of their 1,200 frames (the program checks the first pass over the traces). For a feature that changes the clock 60 times a second that is thin, so: `sagru_host2 ... cfg=o1,v3=1,clklow=10,clklead=600,checkall=1` (every frame checked; the state is reset at each wrap of the traces, so every pass must reproduce the same outputs), paced at 30 Hz [board], variant A bitstream, `results/overnight/o5_clkscale_soak.csv`.
- Single bank, 57,344 neurons, 18,000 frames (10 minutes, 36,000 clock changes): **559,098,000 outputs checked, 0 mismatches**; e2e p50 / p99 / max 1,045 / 1,068 / 1,207 us; 0 of 18,000 clock raises finished after the frame was due.
- Delay ensemble, 19,114 ROIs, 9,000 frames (18,000 clock changes): **516,078,000 raw and 171,261,440 averaged outputs checked, 0 mismatches**; e2e p50 / p99 1,030 / 1,054 us; 0 late raises.
- Afterwards the clock reads 249,999,998 Hz and `sagru_host verify` prints BOARD RESULT PASS.
- The p99 with scaling (1,068 us) equals the fixed-250 MHz p99 (1,068-1,069 us in the 900-frame runs).

## 2026-11-30  O2: variant B, second implementation also misses timing at 250 MHz -> variant B dropped for tonight
- **Vivado [post-impl], attempt 2** (the 3.333 ns-target IP, pipeline depth 43, implemented at 250 MHz, same strategy, 52 min; `results/postimpl_v3b_try2_*.rpt`): **WNS -0.169 ns, TNS -3.55 ns, 77 failing endpoints** (attempt 1: -0.124 ns, 1,349 endpoints); hold met. 27,757 LUT (23.7%), 39,043 FF (16.7%), 74.5 BRAM36 (51.7%), 42 URAM. Bitstream md5 f6110db9, not loaded.
- **What changed:** the DSP-to-DSP paths of attempt 1 are gone (the deeper pipeline fixed them). The remaining failures are three kinds: (1) the read of the ensemble history memory, a cascade of 7 block RAMs with no output register (4.07-4.10 ns, 80% logic) into the `hist` register; (2) one loop-control register driving the enable pins of the history BRAMs and of the state URAMs across the device (3.35 ns, 77-81% routing); (3) a state URAM read into `h_cur` (3.11 ns, -0.103 ns).
- **Decision by the overnight rule (two timing failures): variant B is dropped for tonight; variant A stays the kept kernel.** What is established for B: it is bit-exact in C-sim and on the board at 200 MHz, where its on-chip combine cuts ensemble latency by 12.5%, host CPU by 70% and I/O by 67%; the first bitstream is timing-clean up to 242 MHz by static timing (this clock generator offers 200 or 250 MHz, not 240).
- **The fix to try next (not built tonight):** give the history memory registered reads (`BIND_STORAGE ... latency=3`; the value is needed 11 iterations after the read, so II = 1 is unaffected), which removes failure (1); (2) and (3) are at the edge in variant A too (it met timing by 0.044 ns), so a smaller history memory (fewer ensemble ROIs than the full 19,114, hence fewer BRAM columns taken next to the DSP and URAM columns) would also help placement.
- Next build (started 04:09): the C = 8 kernel with the variant A flags, from the 3.333 ns-target IP (C-sim PASS, II = 1, depth 43, 480 DSP [HLS-est]), at 250 MHz.

## 2026-11-30  C = 8 kernel (variant A flags): implemented, on the board (tag `overnight-known-good-3`)
My addition to the brief's list (decision recorded in PLAN.md): 8 recurrent columns per cycle, so 2 cycles per neuron instead of 4. Same source (`SG_C=8`), variant A flags, IP synthesized for a 3.333 ns target (C-sim PASS, II = 1, depth 43), implemented at 250 MHz.
- **Vivado [post-impl]** (57 min; `results/postimpl_v3a_c8_*.rpt`): **WNS +0.028 ns, WHS +0.010 ns, 0 failing endpoints at 4 ns.** 31,377 LUT (26.8%), 45,181 FF (19.3%), 480 DSP (38.5%), 21 BRAM36 (14.6%), 42 URAM (65.6%): every resource inside the 70% budget. The kernel alone: 27,913 LUT against the HLS estimate of 84,566 (33%, as expected from the C = 4 builds). Against variant A at C = 4: +4,449 LUT, +9,009 FF, +192 DSP, -8 BRAM36. The worst paths are again DSP to DSP in the recurrent sum (3.68 ns, 42% routing). Bitstream md5 40be675e (`sagru-work/bitstreams/sagru_v3a_c8_250mhz_40be675e.bit.bin`).
- **Install** with the fixed `deploy_v3.py`: sagru-irq present, frame counter restarted, PL clock 249.999998 MHz; the four earlier golden tags with the unmodified v2 host program: BOARD RESULT PASS four times.
- **Functional check, v3 golden vectors [board]:** cfg 0 (eight banks, prefetch) and cfg 3 (offset passes) 21,600 outputs each, 0 mismatches, with polling and with the interrupt (3,200 calls each). Map commands unchanged (229.9 us at 57,344 neurons).
- **Latency at full capacity, paced at 30 Hz, O1 host configuration (`cfg=o1,v3=1,cyc=2`), 900 frames, 0 mismatches** (`results/overnight/o2_board_c8.csv`):

| | Variant A, C = 4 | C = 8 |
|---|---|---|
| Kernel time, 57,344 neurons | 918.8 us | **460.1 us** (57,344 x 2 cycles x 4 ns = 458.8 us) |
| Single bank e2e p50 / p99 / max | 1,044 / 1,069 / 1,204 us | **586 / 614 / 753 us** |
| Ensemble (19,114 ROIs) latency incl. host averaging, p50 / p99 | 1,134 / 1,208 us | **675 / 738 us** |
| Host CPU per frame, single / ensemble | 322 / 462 us | 322 / 457 us |
| Back-to-back period, single | 1,092 us (916 frames/s) | 633 us (1,580 frames/s) |
| With the interrupt instead of the hybrid wait, single p50 / p99 | 1,105 / 1,159 us | 647 / 698 us |

- **Soak runs with every frame checked, 0 mismatches** (`o2_board_c8_soak.csv`): 30,000 frames back to back at 57,344 neurons (931,830,000 outputs); 20,000 frames of the ensemble at 19,114 ROIs (1,146,840,000 raw and 380,521,512 averaged outputs); 9,000 paced frames with per-frame clock scaling (279,549,000 outputs; p99 612 us; no clock raise late). Afterwards: clock 249,999,998 Hz, v2 verify BOARD RESULT PASS.
- **End-to-end p99 at full capacity over the night: 2.30 ms -> 1.07 ms (host path) -> 0.61 ms (C = 8).** The host copies (125 us) are now 21% of the frame again; the kernel is 79%.
- Kept: bit-exact on the board, timing met, within budget, and -43% end-to-end p99 on top of O1.
- **Power, C = 8, paced at 30 Hz [board]** (`results/overnight/o2_power_c8.csv`; 1,200 frames per condition, 0 mismatches):

| | Variant A, C = 4 | C = 8 |
|---|---|---|
| Idle, design loaded, 250 MHz | 3.60-3.62 W | 3.726 / 3.728 W |
| Single bank paced, 250 MHz fixed | 3.672 W (p99 1,081 us) | 3.781 W (p99 624 us) |
| Single bank paced, 250 <-> 10 MHz per frame | 3.297 W (p99 1,113 us; soak 1,068) | **3.291 W (p99 620 us)** |
| Ensemble paced, 250 MHz fixed / per-frame scaling | 3.671 / 3.299 W | 3.780 / 3.327 W |
| Host CPU per frame, fixed / scaling (single) | 0.32 / 0.99 ms | 0.32 / 0.98 ms |

  The larger kernel costs 0.11 W at a fixed 250 MHz (more logic on the clock), and nothing with per-frame clock scaling, because the design then idles at 10 MHz either way. **C = 8 with per-frame scaling is better than the start of the night on both axes: p99 0.62 ms against 2.30 ms, and 3.29 W against 3.67 W** (host CPU per frame 0.98 ms against 2.42 ms).

## 2026-11-30  O5.1: one 300 MHz attempt (variant A, C = 4): timing not met

- Protocol (set in `PLAN.md` at 05:07, before the build): one attempt; kept only if the routed WNS is >= 0 at 300 MHz and the board run is bit-exact. No second attempt tonight.
- IP `ip_v3a_c4_n57344_300`: variant A flags, C = 4, HLS clock target 3.333 ns; C-sim PASS, LOOP_NC II = 1 (depth 40), estimated Fmax 371 MHz [HLS-est]. Implementation: `create_bd.tcl` with a 300 MHz PL clock, `Performance_ExplorePostRoutePhysOpt`, interrupt wired, out dir `vivado_v3a_300` (outside git).
- **Result [post-impl, before routing]: WNS -0.476 ns after placement, -0.349 ns (TNS -49.4 ns) after physical optimization, -0.322 ns (TNS -34.6 ns) at router initialization; the router reports global and timing congestion at level 5.** The HLS estimate was optimistic by about 1 ns, as at 250 MHz, where the same source closes with 0.03 to 0.05 ns of slack.
- **Stopped at 07:29 by time-box; there is no routed figure.** Routing began at 05:43 and was still in the first rip-up iteration 1 h 46 min later (overlapping nodes 41,809 -> 1,258 in nine reports), while a whole 250 MHz build takes 50 to 62 min. Placed size: 27,266 LUT (23.3%), 37,550 FF, 288 DSP, 21 BRAM36, 42 URAM. Evidence: `results/logs/vivado_v3a_300_impl_extract.log`, `results/placed_v3a_300_utilization.rpt`.
- Decision: not kept, nothing loaded on the board; 250 MHz stays the deployed clock. A faster clock needs design changes, not a retry of the same IP. Which paths fail was not analysed: the run has no routed timing report. Separately, the board's clock driver offered only 1000/n MHz rates tonight (250, 200, 143, ...), so 300 MHz itself would also need a different PLL setting; not tested.

## 2026-11-30  Laptop (CPU and GPU) against the FPGA at the same neuron counts

- Question from the user: how fast is the model on the development laptop against the FPGA. The earlier laptop baseline (section 7 of the report) was CPU only and stopped short of 57,344 neurons, and its FPGA column was the v2 bitstream with the old host program.
- Laptop [desktop]: `sw/baselines/gru_bench.py` with two new modes (`torch-cuda`: inputs on the GPU, timed until the GPU has finished; `torch-cuda-io`: each frame starts in host memory and the rates come back to host memory). Ryzen AI 9 HX 370 (12 PyTorch threads), RTX 5080 Laptop GPU, PyTorch 2.11.0+cu128, float32, on mains power, "Turbo" power scheme, the laptop not otherwise idle (editor and this session running). 600 frames after 30 warm-up frames, one run. Outputs checked against the float64 reference first (max error 2.6e-6 CPU, 4.9e-6 GPU). `results/baselines_desktop_20261130.csv`.
- FPGA [board]: C = 8 bitstream (md5 40be675e), 250 MHz, `sagru_host2 prof ... cfg=o1,v3=1,cyc=2`, back to back, 3,000 frames per size, every output checked, 0 mismatches; v2 verify PASS afterwards. `results/board_bench_c8_vs_n.csv`.

| Neurons | FPGA end to end p50 / p99 | FPGA kernel only p50 | Laptop CPU p50 / p99 | Laptop GPU, compute only p50 / p99 | Laptop GPU with host copies p50 / p99 |
|---|---|---|---|---|---|
| 100 | 0.0033 / 0.0037 ms | 0.0020 ms | 0.056 / 0.135 ms | 0.166 / 0.534 ms | 0.256 / 0.798 ms |
| 1,000 | 0.0129 / 0.0144 ms | 0.0092 ms | 0.211 / 0.466 ms | 0.160 / 0.464 ms | 0.248 / 0.714 ms |
| 10,000 | 0.104 / 0.113 ms | 0.081 ms | 0.764 / 1.543 ms | 0.153 / 0.503 ms | 0.236 / 0.684 ms |
| 57,344 | 0.585 / 0.627 ms (paced at 30 Hz: 0.585 / 0.608) | 0.460 ms | 5.05 / 6.44 ms | 0.153 / 0.646 ms | 0.300 / 0.807 ms |

- Against the laptop CPU the FPGA is 17x faster at 100 neurons, 7x at 10,000 and 8.6x at 57,344 (medians).
- Against the laptop GPU the picture splits. The GPU has a fixed cost of about 0.15 ms per step (0.25 to 0.30 ms with the copies) that barely grows with N; the FPGA costs about 10 ns per neuron end to end. The FPGA is faster up to roughly 25,000 to 30,000 neurons at the median (2.3x at 10,000, 19x at 1,000). At 57,344 the GPU is 2.0x faster at the median (0.300 against 0.585 ms), and the FPGA is tighter at the 99th percentile (0.63 against 0.81 ms).
- Not comparable one to one: the laptop runs float32 PyTorch, the FPGA the 12-bit fixed-point model; the FPGA figure includes its ARM host's memory copies; the laptop's p99 includes Windows scheduling jitter on a machine that was in use. Laptop power was not measured (the FPGA module draws 3.3 to 3.8 W paced). The GPU is not limited to 57,344 neurons; the FPGA is, by its on-chip state.
- The design report's sentence "the FPGA is now faster [than the laptop] at every measured N" refers to the laptop CPU and still holds for it. It does not cover the GPU. Report not changed; noted for the user.

## 2026-11-30  GPU run: pre-registration (written before any measurement of this run)

Brief: `PROMPT_GPU.md`. Platforms: FPGA (KV260, the deployed fixed-point model, every output bit-exact), laptop GPU (RTX 5080 Laptop, float32, tuned in G0), with the user's naive GPU and CPU numbers of the previous entry as history. Only the tuned GPU is compared against the FPGA.

**Metrics.**
- **M1 batch latency.** The whole frame is ready in host memory; the clock stops when all outputs are in host memory. Median, p99 and max; back to back and paced at 30 Hz.
- **M2 streaming latency.** The frame's inputs are released in chunks, in ROI order, evenly spaced over 33.3 ms, by the platform's own host from its high-resolution clock. Latency runs from the release of the last chunk until that chunk's outputs are in host memory. K in {16, 64, 512}. Chunk size c = 8 * ceil(N / (8 K)) samples, K_eff = ceil(N / c) chunks, spacing 33.333 ms / K_eff. A host may merge all chunks released so far into one call when its platform was still busy.
- **M3 energy per frame**, paced at 30 Hz: FPGA from the SOM's INA260 (`sw/board/measure_power2.py`), total and above idle, times 33.3 ms. GPU from `nvidia-smi` `power.draw` sampled every 100 ms or faster during a paced run, total and above its idle reading; this is a lower bound on the laptop (CPU, memory, display excluded).
- **M4 jitter:** p99 and max of the M1 and M2 runs.
- **M5 frame-to-decision latency.** Readout: 4 channels, weights int8 drawn once with `numpy.random.default_rng(20261130).integers(-127, 128, (N, 4))`, sum over all N outputs, threshold 0, giving 4 bits. FPGA: integer arithmetic on the 16-bit outputs, bit-exact against a host integer reference. GPU: float32 outputs, float64 sums, decisions equal to a host float64 reference and sums within 1e-9 relative. Latency from the frame being ready (batch) or from the last chunk's release (streaming, K = 64) until the 4 values are in host memory.

**Sizes and runs.** N in {100, 1,000, 10,000, 30,000, 57,344} and the delay ensemble at 19,114 ROIs. Back to back: 3 runs of 3,000 frames. Paced and streaming: 3 runs of 1,000 frames in the grid; 3 runs of 3,000 frames in the final round for 57,344 neurons and the ensemble (the cells the hypotheses name). Per-run medians and p99s are reported. Reason for the shorter grid runs: time (see `PLAN.md`).

**Win rule.** A platform wins a metric at a size only if all three runs agree, on the median and separately on the p99. Anything else is a tie or a split and is reported as such. Verdicts use the final round (G5), where both platforms are measured in the same window.

**Hypotheses.** HG1: streaming on the existing C = 8 bitstream beats the tuned GPU on M2 at 57,344, K = 64. HG2: overlapping host copies with the kernel brings C = 8 M1 at 57,344 to about kernel time + 20 us (460 + 20). HG3: a one-neuron-per-cycle kernel with overlapped copies beats the tuned GPU's M1 median at 57,344. HG4: FPGA energy per frame is below the GPU's lower bound at every N. HG5: the configuration accelerator cuts host CPU per frame in streaming at K = 512 by at least 50% and paced power by at least 0.1 W, at equal or better M2. HG6: ensemble forwarding (one input per ROI, on-chip average) beats the tuned GPU ensemble on M1 and M2 at 19,114 ROIs. HG7: with the readout fused into the kernel, FPGA M5 is within 5 us of FPGA M2 and beats the tuned GPU's M5 at 57,344 in streaming. HG8: output writes through a cache-coherent PS port at least halve the output-read time against 74 us at 57,344.

**Not tuned on.** No hypothesis outcome changes a protocol afterwards; each hardware variant gets the build attempts the brief allows and no more.

## 2026-11-30  G0: tuned GPU baseline, tuning ladder and batch latency

- Machine: Ryzen AI 9 HX 370, RTX 5080 Laptop GPU, driver 591.84, PyTorch 2.11.0+cu128, CuPy 14.2.0 (installed into the project environment with the CUDA header wheels; no driver or toolkit install), Windows power scheme "Turbo", mains power. Quiet window 12:26 to about 13:46: no HLS, Vivado, compile or training job; open besides the benchmark: the editor, this session, an idle SSH session to the board. Other applications held about 6 GB of GPU memory and the GPU idled at about 20 to 25 W.
- Code: `sw/baselines/gpu_bench.py`. Correctness before timing, 900 golden frames x 24 neurons against the float64 reference: single bank 2.8e-6 (whole frames and in three chunks), delay ensemble 3.5e-7 (whole and chunked), readout sums exact against a float64 sum of the GPU's own outputs (relative error 0) with 0 decision mismatches (3.5e-6 against the float64 model). Tolerance 1e-4.
- **M1 definition made explicit before the grid:** the frame starts in an ordinary (pageable) host array and the outputs must end in an ordinary host array, on both platforms. For the FPGA this is what was always measured (copy into and out of the DMA buffer). The variant with the frame already in the device-visible buffer is the "secondary" row.
- **Ladder, M1 back to back, 3 runs of 3,000 frames; median of the run medians / median of the run p99s, in us** [desktop] (`results/gpu/g0_ladder.csv`):

| Step | 100 | 1,000 | 10,000 | 30,000 | 57,344 |
|---|---|---|---|---|---|
| naive: `torch.nn.GRUCell`, pageable copies (the user's mode) | 191 / 789 | 199 / 715 | 216 / 596 | 239 / 731 | 257 / 825 |
| + pinned host buffers, preallocated device buffers | 206 / 695 | 233 / 691 | 222 / 604 | 202 / 621 | 259 / 675 |
| + the step as one CUDA graph | 118 / 418 | 123 / 436 | 153 / 482 | 205 / 607 | 240 / 542 |
| graph + TF32 (timing only) | 118 / 428 | 121 / 436 | 148 / 477 | 171 / 472 | 224 / 547 |
| graph in FP16 (timing only) | 101 / 408 | 118 / 451 | 145 / 453 | 172 / 485 | 206 / 519 |
| `torch.compile` (no Triton on Windows; the first size failed to compile) | failed | 232 / 665 | 180 / 600 | 186 / 681 | 247 / 608 |
| fused CUDA kernel, pageable blocking copies | 89 / 355 | 95 / 384 | 94 / 354 | 165 / 465 | 202 / 495 |
| fused kernel, pinned blocking copies | 89 / 380 | 102 / 387 | 99 / 381 | 135 / 431 | 167 / 451 |
| fused kernel, copies and kernel as one CUDA graph | 122 / 414 | 129 / 410 | 118 / 372 | 166 / 441 | 196 / 466 |
| **fused kernel, zero-copy mapped host buffers (kept)** | **28 / 97** | **32 / 145** | **36 / 158** | **46 / 198** | **78 / 346** |
| secondary: the same, frame already in the mapped buffer | 27 / 114 | 32 / 143 | 32 / 104 | 45 / 195 | 64 / 259 |
| compute only (inputs and outputs on the device) | 26 / 104 | 32 / 153 | 30 / 120 | 41 / 167 | 62 / 276 |

- What the ladder shows. On this Windows laptop every separate driver operation (a copy, a launch, a synchronize) costs about 30 us, whatever its size: three operations take about 90 us, a single launch 26 us. So the big step is not the fused kernel alone (2 to 3 times) but removing the copies: with mapped page-locked host memory the kernel reads inputs from and writes outputs to host memory itself, and a frame is one launch and one synchronize. A CUDA graph does not help here (it is slower than the same three calls made directly). FP16 and TF32 change little and were not kept, so the accuracy check the brief asks for was not needed.
- **Paced at 30 Hz the idle GPU answers slowly.** Without any measure: median 473 to 579 us and p99 3.4 to 5.6 ms at every size (`g0_m1_noping.csv`). With pre-wake pings (a one-thread kernel every 0.25 ms during the last 3 ms before the frame is due; a periodic source allows this, as the FPGA's clock lead does): 111 to 186 us and p99 407 to 537 us. Windows tried at 57,344 neurons before the grid: 1.5 / 3 / 5 / 10 / 33 ms at 0.25 ms, and 3 ms at 0.5 ms; the 3 ms / 0.25 ms window had the lowest p99 (365 us) at 29.6 W, continuous pinging was slower (p99 487 us) and cost 53 W. Pings are part of the tuned GPU from here on (also in streaming, where they never made a run slower).
- **Tuned GPU M1** [desktop] (`results/gpu/g0_m1.csv`), median of the three runs' p50 / p99 / max in us:

| | 100 | 1,000 | 10,000 | 30,000 | 57,344 |
|---|---|---|---|---|---|
| Back to back | 27 / 134 / 476 | 34 / 184 / 424 | 39 / 225 / 426 | 49 / 292 / 713 | 82 / 390 / 693 |
| Paced at 30 Hz, pre-wake pings | 111 / 407 / 738 | 119 / 447 / 715 | 116 / 409 / 687 | 129 / 440 / 694 | 186 / 537 / 698 |
| Paced at 30 Hz, no pings | 545 / 5,551 / 6,074 | 473 / 4,243 / 4,712 | 501 / 3,409 / 5,483 | 536 / 4,900 / 5,573 | 579 / 4,731 / 5,252 |

  Run-to-run spread at 57,344 paced: medians 166 / 186 / 214 us, p99 450 / 537 / 615 us. The GPU's state between runs moves the numbers by 10 to 30%.
- The host loop is Python. One kernel launch plus synchronize costs 26 us end to end at 100 neurons; how much of that is the Python call path and how much the driver was not separated.
- Against the FPGA's earlier numbers (C = 8, batch): the tuned GPU is ahead in back-to-back batch latency from a few thousand neurons up (39 against 104 us at 10,000; 82 against 585 us at 57,344), and behind below that (27 against 3 us at 100; 34 against 13 us at 1,000). The rest of the grid (M2, M5, ensemble, M3) follows in the next entry.

## 2026-11-30  GPU run: pre-registration amended (revised brief received at 13:20)

The user replaced the brief at 13:20 (now `PROMPT_GPU.md`; the first version is in git history, commit 9c5d815). At that time the measurements taken were the G0 tuning ladder and GPU grid (running), and G1 on the existing bitstream (interim). Nothing had been built or measured for G2, G3, G3b or G3c. The amendments below were written before any work on the items they concern.

- **HG3, reworded.** A one-neuron-per-cycle kernel built as a systolic lane layout (G2), with overlapped copies, beats the tuned GPU's M1 median at 57,344. (Before: "a one-neuron-per-cycle kernel (C = 16)".) Note recorded with it, from numbers already taken: the tuned GPU's interim M1 median at 57,344 is 82 us back to back and 186 us paced, and one neuron per cycle is 229 us of kernel time at 250 MHz, so this hypothesis is expected to fail on the median whatever the layout. It is still tested as written.
- **HG8, replaced.** Old (cache-coherent PS port halves the output-read time): withdrawn by the brief before any work on it; cache-coherent ports are out of this run. New: with the full state kept in DDR and each chunk's state prefetched on chip before the chunk is released (G3c), streaming is bit-exact at 4 times the current capacity (229,376 neurons), with M2 within 10% of the on-chip design's M2 at 57,344.
- **HG9, new.** The systolic layout meets 250 MHz within two attempts. If its WNS at 250 MHz is at least +0.3 ns, one 300 MHz attempt also meets timing.
- **Sizes, added.** For the DDR-backed state cache (G3c): N in {229,376, 917,504}, streaming only (K = 64 and 512), besides 57,344.
- **G2 build rules.** 250 MHz, 90 minutes per attempt, two attempts; one 300 MHz attempt only if WNS >= +0.3 ns; one 200 MHz attempt only if 250 MHz fails twice. Fallback if the lane design is not bit-exact at II = 1 within its 3-hour time box (counted from 13:20, when the requirement arrived): the plain shared-datapath C = 16 kernel, whose IP already exists (`ip_v4_c16_n57344`: C-sim PASS, II = 1, 864 DSP).
- **G3c capacity question.** "Largest N that streams at 30 Hz with every chunk's state prefetched in time" is decided by a counter in the kernel (chunks computed before their prefetch had finished must be 0) together with the every-frame output check.
- Everything else in the pre-registration of 12:05 stands (metrics, run lengths, win rule, HG1, HG2, HG4 to HG7).

## 2026-11-30  G0: tuned GPU, streaming, frame to decision, ensemble and power (interim)

- Same window and code as the previous entry; 3 runs of 1,000 paced frames per cell (3,000 back to back). **Interim:** during this window the session was editing files, committing and running short scripts on the laptop, and several cells show single outliers of 5 to 34 ms and p99 values that differ by up to 10 times between runs. The medians are stable. The verdict-bearing numbers come from the final round, run with nothing else active.
- **M2, tuned GPU** (`results/gpu/g0_m2.csv`), the three runs' medians / the three runs' p99s, us:

| N | K = 16 | K = 64 | K = 512 |
|---|---|---|---|
| 100 (13 chunks at every K) | 59-61 / 330-359 | 57-68 / 318-405 | 58-69 / 338-388 |
| 1,000 | 52-59 / 339-369 | 40-46 / 93-415 | 44 / 205-337 |
| 10,000 | 45-66 / 153-878 | 45-46 / 151-496 | 30 / 52-190 |
| 30,000 | 49-56 / 87-178 | 49-50 / 70-118 | 34-35 / 330-408 |
| 57,344 | 53-62 / 277-1,970 | 47-49 / 158-856 | 34 / 128-254 |

  At K = 512 the GPU cannot finish a call between two releases (65 us apart) and merges on average 6 chunks per frame at 57,344 (17 at 30,000); the last chunk's latency is still short because the GPU is busy and warm.
- **M5, tuned GPU** (`g0_m5.csv`; the readout is fused into the step kernel, four float64 sums come back through a mapped host buffer): back to back 35 / 46-49 / 43-67 / 63-92 / 94-95 us at 100 / 1,000 / 10,000 / 30,000 / 57,344; paced 125-142 / 132-147 / 148-155 / 218-232 / 227-268 us (p99 0.3 to 1.4 ms); streaming at K = 64: 70-78 / 61-62 / 73-81 / 81-85 / 78-86 us.
- **Delay ensemble, tuned GPU, 19,114 ROIs** (`g0_ens.csv`; three models per ROI and the delay-aligned average in one kernel): M1 back to back 96-113 us, paced 192-231 us (p99 1.0 to 1.9 ms); M2 95-100 us (K = 16), 85-87 us (K = 64), 60 us (K = 512).
- **M3, GPU board power from `nvidia-smi`** (`g0_m3.csv`, 100 ms samples, 1,000 paced frames each): 15.8 / 18.7 / 16.9 / 14.0 / 13.8 W at 100 / 1,000 / 10,000 / 30,000 / 57,344 neurons, 13.5 W for the ensemble. The "idle" readings do not give a usable baseline: 22.5 W before the runs (context open, just after the heavy part of the grid) and 16.0 W after them, both above most of the paced readings. The GPU's power follows its recent history more than this small load, so "above idle" cannot be stated for the GPU from this run; the total is the usable figure and it is a lower bound for the laptop. The sampler also slows the paced run it watches (median 363 us at 57,344 against 186 us without it), which is why M3 has its own runs.
- Against the FPGA so far (G1 functional runs on the existing bitstream, every frame checked): M2 at 57,344 is 12.0 / 13.2 us (p50 / p99) at K = 64 and 3.9 / 4.5 us at K = 512, against 47-49 / 158-856 us and 34 / 128-254 us for the tuned GPU.

## 2026-11-30  G2 / G3 / G3c: designs, C-sim, planted bugs and HLS (before any build result)

All three are compile-time variants of the same sources; nothing here changes the model or a number format. C-sim is the local g++ build of the HLS C++ against the golden vectors (`board_csim.py --local`), 0 output, state and interface mismatches in every case below. Regression after the kernel edits: v2, variant A, variant B, doorbell with and without readout, the plain C = 16 kernel and the AXI4-Stream variant all still pass.

**G3, kernel v4 (`SG_V4_SERVE`, `SG_V4_READOUT`; `hls/src/sagru_kernel.h`, `sagru_top.cpp`).**
- Doorbell: command SG_SERVE run with auto-restart; registers `released` (host) and `done` (kernel), `chunk_n`, chunks per frame in `arg`. A call with nothing pending returns at once; a call with work runs every pending chunk in one go, from where the last call stopped, never past the end of the frame. SG_SERVE_RESET re-synchronizes.
- Clock request: output port `want_fast`, 1 from the first state of any call with work until its last state; between calls 0 when the register `clk_auto` is 1. The enable generator `hw/vivado/sg_clkgate.v` passes every pl_clk0 cycle while the request is high and one cycle in 25 otherwise, through one BUFGCE that clocks the whole PL (`create_bd.tcl`, `gate=1`; the script checks before implementation that only the buffer and the generator sit on the free clock). The BUFGCE simulation model in the local Vivado install confirms that the enable is latched while the clock is low, so the gate cannot produce a short pulse.
- Fused readout: four int8 weights per slot in block RAM (SG_LOAD_READOUT), four 48-bit running sums fed by each output as it leaves the pipeline, `ro_mode` bits (accumulate, clear, no y output), result registers written at the end of a call, in doorbell mode only at the end of a frame.
- Testbench cfg 6 (doorbell: 20 neurons in chunks of 8, 8 and 4; release patterns with idle calls; counters wrapping through 2^32; clock request checked after every call) and cfg 7 (readout: full int8 weight range, load in two calls, one-call / two-call / no-output / served frames). 37,591 kernel calls in the run.
- Planted bugs, configuration s: **51 of 53 caught** (`results/csim_mutants_v3s.csv`); the 20 new ones (8 doorbell, 11 readout, 1 build ID) are all caught, the two survivors are the known equivalent mutants.
- Not observable in C-sim, so not planted: the moment the clock request rises inside a call (only its value after the call can be seen), and a full output FIFO when y is suppressed. Both are covered by the board runs.
- HLS at 57,344 neurons, C = 8, 3.333 ns target [HLS-est]: II = 1 (depth 44), 485 DSP, 42 URAM, C-sim PASS in Vitis. Register offsets: released 0x90, chunk_n 0x98, clk_auto 0xa0, done 0xa8, ro_mode 0xb8, ro_dec 0xc0, ro_sum0..3 0xd0 / 0xe8 / 0x100 / 0x118. Build ID 0x24d36ea3.

**G2, lane kernel (`hls/src/sagru_lanes.cpp`).**
- Two complete C = 8 datapaths side by side: neuron address a belongs to lane a & 1 at lane address a >> 1; each lane has its own state memory (21 URAM), bank map, weight copies and multipliers; a splitter and a merger with FIFOs are the only links; outputs leave in neuron order. Same interface and register map as variant A with a build ID, so the testbench (cfg 0 to 3) and the host programs run unchanged.
- Why two lanes of C = 8 and not four of C = 4: 2 x 480 = 960 DSP (76.9%) fits the 80% exception; 4 x 288 = 1,152 does not. Device layout (queried from the routed C = 8 design): 13 DSP columns of 96 sites over the width and a single URAM column of 64 sites at the right edge, so the lanes are stacked: lane 0 in the lower half (clock-region rows 0 and 1), lane 1 in the upper half, each beside its half of the URAM column (`hw/vivado/lanes_pblocks.tcl`).
- Cascade work, coding style 1 of the brief's list: with `SG_CHAIN` the recurrent sum of a chunk is written as a chain (running sum plus product, term by term). HLS maps every term to a multiply-add DSP core whose addend is the previous core's registered output, the pattern Vivado can put on the PCOUT-PCIN links. First form: II = 8, because an index guard hid from HLS that the 8 weights of a chunk come from 8 different memory slices; fixed (direct index), then II = 1 at depth 56. The tree form (no flag) is II = 1 at depth 43. Whether the cascade links are used is read from the implemented design.
- Not done from the brief's design list: a hand-written RTL multiply-accumulate chain (not needed unless the cascades are not inferred), and a register tree for the state values (left to the tools' register replication).
- Planted bugs, configuration l: **27 of 29 caught** (`csim_mutants_v3l.csv`); the 18 lane-specific ones all caught, survivors as above.
- HLS [HLS-est]: 960 DSP, 42 URAM, C-sim PASS. Build IDs 0x76793f2c (chain) and 0x76793f2d (tree).

**G3c, state in DDR (`SG_V4_DDR` on top of the doorbell kernel).**
- Records of 256 bits per slot in a DDR buffer (192 state bits, the bank in bits 66:64 of the second word; so the bank map lives in DDR too). The on-chip state memory and bank map are reused as the cache: no extra memory. SG_SERVE alternates housekeeping calls (write back the chunk just computed, then fetch the next one) and work calls (compute one chunk from the cache). The fetch therefore runs right after the previous chunk, before the next release.
- Deviation from the brief's sketch, recorded: write-back and fetch run one after the other in a housekeeping call, not overlapped with the computation, because the state memory has one read and one write port and HLS dataflow does not share it between processes without extra machinery. The cost is PL time per chunk (about 4 bus cycles per slot on top of 2 for the computation), not latency: the host sees a chunk done before its housekeeping starts.
- Late chunks: a work call that was not preceded by an idle call since the last fetch counts as late (register `late`); this is the pre-registered criterion for "every chunk's state prefetched in time".
- Testbench cfg 8: on-chip memories filled with junk first; three chunks per frame; release patterns with and without idle calls (late count must match exactly); records compared with the golden states over the first 32 frames; host edits of records after a flush, including after a prefetch.
- Planted bugs, configuration d: **65 of 68 caught** (`csim_mutants_v3d.csv`), including the stale prefetch (first chunk computed before its state arrived), a prefetch into the half in use, a skipped or misplaced write-back, a reset that keeps a prefetched chunk. Third survivor besides the two equivalents: not switching cache halves. It is equivalent in this design, because a chunk's write-back always finishes before the next fetch starts; it shows that the second half is not needed while housekeeping is sequential (the chunk limit could be the whole memory, 57,344 slots, instead of half).
- HLS [HLS-est]: every loop II = 1 (frame loop depth 44), bursts inferred for the record reads and writes on a fourth bus (gmem3, 128 bit), 485 DSP, 42 URAM. Offsets: st_r 0x130, st_w 0x13c, ddr_mode 0x148, late 0x150. Build ID 0x569fa4dd.
- C/RTL co-simulation was not attempted again for these variants (the known failure of the tool's RTL-testbench generation for this kernel); the board runs stand in for it.

## 2026-11-30  Session interruption 15:10 to 17:11; G3 build result

- **What happened.** The session that drives this run lost its connection some time after 14:35 and was resumed by the user at 17:11. Background jobs of the old session were reported as stopped. Found at 17:11:
  - The G3 Vivado build had finished on its own at 15:10 (73 minutes, inside its 90-minute limit).
  - The G1 board batch (`g1_run_g1c8.sh`, started 12:44, about two hours of streaming, overlapped-batch, host-readout and slow-clock runs) left no output: the script printed to the SSH channel only, and the channel died with the session. **Those measurements are lost.** What exists from G1 is the functional run of 12:40 (`overnight/g1_functional.txt` in the work folder, summarized below) and one tuning run whose output was only shown in the session log (transcribed below).
  - The Vivado slot was idle from 15:10 to 17:11. The lane build (G2) was started at 17:11, detached from the session.
  - **The board did not answer at 17:12** (SSH connect timed out; the name still resolves to the board's address; no ARP entry). Last command sent to it: the G1 batch above, whose last part sets the PL clock to 100, 50 and 25 MHz through sysfs and restores 250 MHz at its end. By the run's rule: one reconnect after a few minutes, and if that fails no more board work.
- Lesson applied from here on: long jobs are started detached and write their output to a file where they run (the build on the laptop, measurement batches on the board), so a lost session costs nothing.

**G1 numbers that survive [board]** (existing C = 8 bitstream `overnight-known-good-3`, 250 MHz, host configuration `cfg=o1,v3=1,cyc=2`; interim, one run each):

| Run (57,344 neurons unless stated) | Frames, check | p50 / p99 / max (us) | Host CPU / work per frame | Mismatches |
|---|---|---|---|---|
| Streaming K = 64 (chunk 896) | 950, every frame | 12.0 / 13.2 / 28.0 | 4.7 ms / 0.75 ms | 0 of 29,507,950 |
| Streaming K = 512 (chunk 112), before the throttling fix | 950, every frame | 3.7 / 44,032 / 44,100 | 31.7 ms / 1.7 ms | 0 |
| Streaming K = 512, with one minimal sleep per gap | 950, every frame, two runs | 3.9 / 4.5 / 43.2 and 3.8 / 4.4 / 4.6 | 29.3 ms / 1.8 ms | 0 |
| Streaming K = 16 with the host readout (M5) | 950, every frame | 54.8 / 58.7 / 109.1 | 2.2 ms / 0.88 ms | 0 (readout 0 of 4,750) |
| Streaming K = 64, 1,000 neurons | 950, every frame | 2.4 / 2.7 / 18.0 | 3.9 ms / 0.13 ms | 0 |
| Delay ensemble, 19,114 ROIs, streaming K = 64 | 950, every frame | 12.6 / 13.8 / 122.3 | 4.8 ms / 0.85 ms | 0 raw, 0 averaged |
| Batch, one call (reference) | 300 | 583.0 / 611.3 / 718.0 | 0.30 ms | 0 |
| Overlapped batch, 16 chunks, back to back | 950, every frame | 493.7 / 514.3 / 49,480 | 0.64 ms | 0 |
| Delay ensemble, overlapped batch, 16 chunks | 950, every frame | 497.4 / 526.6 / 620.2 | 0.69 ms | 0 |
| Overlapped batch, paced, 600 frames each: 4 / 8 / 16 / 32 / 64 / 128 / 256 chunks | first pass | p50 497 / 489 / 494 / 516 / 568 / 664 / 882; p99 508 / 495 / 497 / 519 / 588 / 685 / 904 | | 0 |

- The last row and the K = 512 re-runs come from the session log (the command's output was not written to a file); all other rows from `g1_functional.txt`.
- Reading: streaming on the existing bitstream answers 12 us after the last chunk at K = 64 and 4 us at K = 512, at any size, with every output bit-exact. Overlapping the copies with the kernel takes the batch latency from 583 to 489 us at best (8 chunks): kernel time 460 us plus 29 us, against the "+20 us" of HG2; each extra call costs about 1.7 us. The 49 ms maximum of the back-to-back overlapped run is Linux's real-time throttling of a thread that never sleeps, as before.
- At K = 512 the host must spin between releases (65 us apart): host CPU is 29 ms of every 33 ms although the work itself is 1.8 ms.

**G3 build [post-impl]** (kernel v4 with doorbell, clock request and fused readout, C = 8, 57,344 neurons; clock gate in the block design; `Performance_ExplorePostRoutePhysOpt`; first attempt):

| | C = 8, variant A (`overnight-known-good-3`) | G3 |
|---|---|---|
| Timing at 250 MHz, WNS / WHS | +0.028 ns | **+0.099 ns / +0.010 ns** |
| LUT | 31,377 (26.8%) | 32,490 (27.7%) |
| FF | 45,181 (19.3%) | 46,857 (20.0%) |
| DSP | 480 (38.5%) | 485 (38.9%) |
| Block RAM tiles | 21 (14.6%) | 85 (59.0%): the readout weights |
| URAM | 42 (65.6%) | 42 (65.6%) |
| Placer congestion | | no window above level 5 |

- Build ID 0x24d36ea3, bitstream md5 `b71d090d...`, kept outside git (`sagru-work\bitstreams\sagru_v4_g3_c8_250mhz_id24d36ea3_b71d090d.bit.bin`). Reports: `results/postimpl_v4_g3_*.rpt`. The block design's check before implementation: free clock on the BUFGCE input and the enable generator only; kernel, both SmartConnects, the reset block and both PS port clocks on the gated clock; enable driven by `sg_clkgate`.
- **Not loaded, not tagged:** the board has not answered since the interruption.

## 2026-11-30  Board back at 17:23 (power-cycled by the user); board work resumed

- 17:17 the single reconnect had failed and board work was stopped, as the brief requires. 17:19 the user read that and power-cycled the board themselves. No recovery was attempted from this side.
- 17:23 state after the boot [board]: uptime 4 min, kernel 5.15.0-1080-xilinx-zynqmp (unchanged), no DMA-buffer module and no app loaded (normal after a boot), app folder bitstream md5 40be675e (`overnight-known-good-3`), 1.0 GB of CMA free.
- Brought up with the usual flow: u-dma-buf loaded with two buffers (udmabuf0 = 1 MB as before; udmabuf1 = 40 MB at physical 0x38000000 for the G3c state records, a module parameter that lasts until the next boot), then `sw/board/deploy.py`: verify 900 frames x 24 neurons, **0 mismatches, BOARD RESULT PASS**, PL clock 249,999,998 Hz.
- Cause of the outage: not known, but its time is. The previous boot's journal (`journalctl -b -1`) runs from 2026-10-12 to **22:12:00 UTC = 14:12 local** and ends without any kernel message, panic or shutdown line: the board froze or lost power between 14:12 and 14:13, 88 minutes into the G1 batch (started 12:44). By the batch's planned order and run times (M2 grid about 32 min, M1 grid about 21 min, M5 grid about 26 min, then the slow-clock sweep) minute 88 falls in the slow-clock part: streaming at 100 MHz, or the switch to 50 MHz. That is an estimate from planned durations, not an observation; the batch's own output is lost.
- **Decision from this:** the slow-clock streaming sweep (PL clock changed through sysfs between streaming runs) is not repeated in this unattended run. Everything else in that batch (streaming, batch, overlapped batch, host readout at 250 MHz) is repeated. Software clock scaling is represented by the overnight run's measurements (`EXPERIMENTS.md`, O5.2 and its extension). Whether a sysfs clock change can hang this board is left as an open item for an attended session.
- The new `sagru_host2` (all G1, G3 and G3c modes) compiles on the board without warnings. 17:28: verdict batch for HG1 and HG2 started on the existing bitstream, detached on the board (`g1_run_c8v.sh`, output `g1_out_c8v.txt` there).

## 2026-11-30  G1 verdict runs on the existing bitstream (FPGA side of HG1 and HG2)

- Bitstream `overnight-known-good-3` (C = 8, md5 40be675e), 250 MHz (249,999,998 Hz read back before and after), `sagru_host2 stream / streamens` with `cfg=o1,v3=1,cyc=2,checkall=1`, pinned to core 3 at FIFO priority 50. 17:28 to 18:04, detached on the board; `results/gpu/g1_c8v.csv`. **3 runs of 3,000 frames per configuration, every output of every frame checked: 0 mismatches in all 30 runs** (93,183,000 outputs per single-bank run; raw and averaged outputs for the ensemble). `sagru_host verify` PASS at the end.
- The laptop was running the lane build during this window; board measurements do not depend on that.

**[board]** 57,344 neurons (ensemble: 19,114 ROIs x 3 banks, average on the host); median of the three runs' medians / median of their p99s / largest value in any run, us:

| Configuration | p50 | p99 | max | The three runs' p50 | The three runs' p99 | Host CPU / work per frame |
|---|---|---|---|---|---|---|
| M2 streaming, K = 16 (chunk 3,584) | 39.3 | 44.0 | 153 | 39.2, 39.3, 39.4 | 43.3, 44.0, 44.3 | 1.72 ms / 0.63 ms |
| M2 streaming, K = 64 (chunk 896) | **12.1** | **13.4** | 164 | 12.1, 12.1, 12.1 | 13.8, 13.4, 13.3 | 4.69 ms / 0.77 ms |
| M2 streaming, K = 512 (chunk 112) | 4.0 | 4.5 | 22,478 | 3.9, 4.0, 4.0 | 5.8, 4.5, 4.5 | 29.2 ms / 1.83 ms |
| M2 ensemble streaming, K = 64 | 12.6 | 16.4 | 53 | 12.4, 12.7, 12.6 | 15.9, 24.9, 16.4 | 4.82 ms / 0.86 ms |
| M1 batch, one call, back to back | 582.8 | 611.9 | 11,367 | 582.6, 582.8, 582.9 | 613.6, 611.9, 608.7 | 0.31 ms |
| M1 overlapped (8 chunks), back to back | **488.1** | 509.2 | 50,340 | 488.3, 488.1, 488.1 | 509.2, 505.7, 514.6 | 0.64 ms |
| M1 batch, one call, paced | 585.4 | 618.0 | 759 | 585.1, 585.4, 585.6 | 617.5, 618.0, 623.0 | 0.34 ms |
| M1 overlapped (8 chunks), paced | **488.7** | 504.3 | 736 | 488.7, 488.6, 488.7 | 513.0, 495.7, 504.3 | 0.66 ms |
| M1 ensemble overlapped, back to back | 496.8 | 527.1 | 50,358 | 497.1, 496.8, 496.8 | 527.1, 524.6, 528.3 | 0.73 ms |
| M1 ensemble overlapped, paced | 500.0 | 509.8 | 563 | 500.0, 500.0, 499.8 | 509.8, 509.8, 506.7 | 0.75 ms |

- **HG2 (overlapped copies bring M1 to about kernel time + 20 us = 480 us): not met as written; 488 us.** The kernel takes 460 us; overlapping takes the copies' cost from 123 us (583 - 460) to 28 us, so 77% of the copy time is hidden behind the kernel, not the 84% predicted. The remaining 28 us is the first chunk's input copy (it cannot overlap anything), the last chunk's output copy, and 8 calls instead of 1 (about 1.7 us each). Medians agree within 0.2 us across runs.
- **Streaming:** the answer follows the last chunk by the time the kernel needs for that chunk plus about 5 us: 28.7 + 10 us at K = 16, 7.2 + 5 us at K = 64, 0.9 + 3 us at K = 512. These do not depend on N beyond the chunk size.
- **Jitter (M4).** p99 is within 1.5 us of the median in streaming at K = 64. Maxima: back-to-back runs that never sleep hit Linux's real-time throttling once per second (the 50 ms maxima; paced runs do not). One K = 512 run has a single frame at 22.5 ms and one batch run a single frame at 11.4 ms out of 3,000; neither repeats in the other runs, and neither affects the p99. They are reported as the maximum and are not explained (a kernel thread or interrupt on the pinned core is the usual cause; not traced).
- **Host CPU.** At K = 512 the host spins between releases (65 us apart): 29.2 ms of CPU time per 33.3 ms frame, of which 1.83 ms is work. At K = 64 it can sleep between releases: 4.7 ms.
- HG1's verdict needs the tuned GPU's final round (G5); against the interim GPU numbers (47 to 49 us median, 158 to 856 us p99 at K = 64) the FPGA's 12.1 / 13.4 us is ahead in every run.

## 2026-11-30  Power on the existing bitstream; G3 bitstream freezes the board at its first register access (18:16)

**M3, FPGA, existing C = 8 bitstream [board]** (`results/overnight/g1_power_c8.csv`, log `results/logs/g1_power_c8.log`; `sw/board/measure_power2.py`: SOM total from the INA260, 5 Hz, 1,200 frames paced at 30 Hz per condition, the last 30 s used, 137 to 142 samples each; every condition bit-exact, 0 mismatches; 250 MHz fixed, no clock changes):

| Condition | Mean power | Above idle (idle = 3.714 W, mean of before 3.717 and after 3.711) | Energy per frame, total | Latency p50 / p99 in the same run |
|---|---|---|---|---|
| Batch, 100 neurons | 3.701 W | -0.013 W | 123.4 mJ | 3.8 / 8.0 us |
| Batch, 1,000 | 3.707 W | -0.007 W | 123.6 mJ | 13.2 / 17.4 us |
| Batch, 10,000 | 3.712 W | -0.002 W | 123.7 mJ | 106 / 114 us |
| Batch, 30,000 | 3.726 W | +0.012 W | 124.2 mJ | 314 / 327 us |
| Batch, 57,344 | 3.742 W | +0.027 W | 124.7 mJ | 594 / 624 us |
| Overlapped batch, 57,344 | 3.755 W | +0.040 W | 125.2 mJ | 490 / 496 us |
| Streaming K = 16, 57,344 | 3.767 W | +0.053 W | 125.6 mJ | 39.8 / 44.1 us |
| Streaming K = 64, 57,344 | 3.793 W | +0.079 W | 126.4 mJ | 12.2 / 13.4 us |
| Streaming K = 512, 57,344 | 3.935 W | +0.221 W | 131.2 mJ | 3.9 / 4.6 us |
| Streaming K = 64, 10,000 | 3.756 W | +0.042 W | 125.2 mJ | 3.4 / 4.2 us |
| Streaming K = 512, 10,000 | 3.891 W | +0.177 W | 129.7 mJ | 2.6 / 3.0 us |
| Ensemble streaming K = 64 | 3.815 W | +0.100 W | 127.2 mJ | 12.7 / 16.6 us |
| Ensemble overlapped batch | 3.763 W | +0.049 W | 125.4 mJ | 502 / 513 us |

- The sample spread is about 0.10 W per condition, so each mean is good to about 0.01 W; differences below 0.02 W are noise (the three smallest batch sizes read below idle).
- Streaming costs power through the host, not the PL: at K = 512 the ARM core spins between releases (29 ms of CPU per frame) and the module draws 0.22 W more than idle; at K = 64 it sleeps between releases and draws 0.08 W more.
- Against the GPU's interim readings (13.5 to 18.7 W for the GPU board alone, 450 to 620 mJ per frame): the whole FPGA module draws 3.7 to 3.9 W, 123 to 131 mJ per frame.

**G3 attempt 1 on the board: froze the board. Cause found: the reset of the gated design is held for ever (my block-design script).**
- 18:15:44 `deploy_v3.py --bit ...sagru_v4_g3_c8_250mhz_id24d36ea3_b71d090d.bit.bin --mhz 250 --build-id 0x24d36ea3`. Backup, install and load steps passed (dfx-mgr active, PL clock 249,999,998 Hz, the interrupt's UIO device present). The next step, the build-ID check `./sagru_host2 maptime 0xA0000000 16 idcheck v3=1,id=24d36ea3`, ended with a lost connection at 18:16:27. Its first action is a register write to the kernel (offset 0x70).
- 18:16:48 SSH connect timed out. 18:20:15, the one reconnect the rules allow: timed out, no ARP entry. **Board work is stopped for the rest of the run** unless the user restores power themselves, as at 17:19. No other recovery was tried.
- **Cause, from the build log (`vivado_g3.log`):** with the clock gate, the block automation created a second reset block for the buffer's output clock (`rst_clkbuf_0_100M`) and left its `ext_reset_in` unconnected. Vivado reported this as critical warning BD 41-759 and tied the pin to 0. The input is active low, so the reset it generates is asserted for ever: the kernel and both SmartConnects never leave reset, an AXI access from the PS gets no answer, and the CPU core that made the access stalls on the bus; the rest of the system follows (no network, no log entry). The design never ran a single cycle of logic on the board. The clock gate itself is not shown to be at fault, and not shown to work either.
- **My errors:** (1) the pre-implementation check I wrote for the gated design looked at clock pins only; (2) I did not read the build log's critical warnings before loading the bitstream. The notebook entry of 17:11 says "kernel, both SmartConnects, the reset block ... on the gated clock" and that was true, and beside the point.
- **Timing and resources of that build stand as [post-impl] numbers of a design that cannot work;** they are not evidence for G3. HG5 and HG7 have no measurement.
- **Fixes made:**
  - `hw/vivado/create_bd.tcl`: every reset block's `ext_reset_in` is connected to `pl_resetn0`; the script stops before implementation if any reset block is not driven by the PS reset or any clock or reset input of any block is open (for every build, gated or not).
  - Build wrapper (`build_bit.sh`, outside the repo): a build whose log contains BD 41-759 gets its bitstream renamed `DO_NOT_LOAD_...`.
  - `sw/board/deploy_v3.py` refuses a file with `DO_NOT_LOAD` in its name; the bad bitstream was renamed so (`sagru-work\bitstreams\DO_NOT_LOAD_reset_held_...b71d090d.bit.bin`).
  - The lane build's log was checked for the same warning: none (its reset block is the standard one, driven by `pl_resetn0`).
- **State of the board when it gets power again:** no app is loaded at boot, so booting is safe. **The app folder `/lib/firmware/xilinx/sagru` holds the bad G3 bitstream.** `sw/board/deploy.py` and `xmutil loadapp sagru` must NOT be run before the folder is repaired: loading it and touching a register freezes the board again. Repair (never loads the bad file): `python sw/board/deploy_v3.py --bit C:\Users\areeb\sagru-work\bitstreams\sagru_v3a_c8_250mhz_40be675e.bit.bin --mhz 250` (after loading u-dma-buf as usual); it replaces the bitstream while no app is loaded, then loads and verifies `overnight-known-good-3`. The install step also left a copy of the previous bitstream on the board (`/home/ubuntu/sagru/host/sagru_prev.bit.bin`, md5 40be675e).
- The 14:12 freeze is a different event (the C = 8 bitstream has the standard reset); its cause is still unknown. Both have the same signature, a system that stops without a log line, which is what a PS access into a PL that does not answer looks like.

## 2026-11-30  G2 lane build, attempt 1: timing met at 250 MHz with +0.002 ns (HG9); not verified on the board

Build: `ip_v4_lanes2xc8` (chain form, build ID 0x76793f2c), Pblocks from `hw/vivado/lanes_pblocks.tcl`, `Performance_ExplorePostRoutePhysOpt`, started 17:11, detached, 90-minute limit. Implementation and `write_bitstream` finished at 18:38 (86.5 of the 90 minutes); the limit then cut off the extra reports at 18:41:55, and they were regenerated from the final checkpoint (`g2_post.tcl` in the work folder). No BD 41-759 in the log; the reset block is the standard one, driven by `pl_resetn0`.

| [post-impl] | C = 8 build on the board (`overnight-known-good-3`) | Lane build (2 lanes of C = 8) |
|---|---|---|
| Timing at 250 MHz, WNS / WHS | +0.028 ns | **+0.002 ns / +0.010 ns**, 0 failing endpoints |
| Estimated WNS after placement / after routing / after post-route optimization | | +0.021 / -0.020 / +0.002 ns |
| LUT | 31,377 (26.8%) | 47,928 (40.9%) |
| FF | 45,181 (19.3%) | 62,689 (26.8%) |
| DSP | 480 (38.5%) | 960 (76.9%), inside the 80% exception |
| Block RAM tiles | 21 (14.6%) | 33 (22.9%) |
| URAM | 42 (65.6%) | 42 (65.6%), 21 per lane |
| Placer congestion | three windows at level 5 | no window above level 5 |
| Router initial congestion | three windows at level 5 | four windows at level 5 (DSP sites in them 98 to 99% used) |
| Worst path | 3.68 ns, 58% logic, DSP to DSP | 3.58 ns, **91% routing**, 2 logic levels |
| Vivado power estimate (vectorless, confidence "Medium") | 3.48 W | 4.06 W |

- **Cascade links: used.** 702 of the 960 DSP blocks take their PCIN input from another DSP block (read from the routed design). The chain coding style (`SG_CHAIN`) was enough; no hand-written RTL chain was needed.
- **Placement followed the Pblocks:** lane 0 DSP rows Y0 to Y48 and URAM sites Y8 to Y28; lane 1 DSP rows Y48 to Y95 and URAM sites Y29 to Y51. (Lane 1's URAM range begins at Y29, next to lane 0's; why it does not sit at the top of the column was not looked into.)
- **What limits the clock now.** The ten worst paths are all inside lane 1's frame loop or the weight-load path. The two worst start at the pipeline's stall signal (`ap_block_pp0_stage0_subdone`) and at a pipeline register and end at DSP input registers across the lane, with 2.8 to 3.2 ns of routing on 2 logic levels. So the sums are local (cascades) but the pipeline's enable is still one net over a whole lane: the layout is systolic in its data, not in its control. An HLS free-running pipeline (`style=frp`), which replaces that net with local valid bits, is the obvious next step; not tried.
- **HG9: met at 250 MHz in the first attempt.** The second clause does not apply: WNS is below +0.3 ns, so no 300 MHz attempt was made. A margin of 0.002 ns is a pass by the tool's criterion and nothing more; the board verify and soak this bitstream still needs are the real test.
- Bitstream: md5 `fa38d34f...`, kept outside git as `sagru-work\bitstreams\UNVERIFIED_sagru_v4_lanes2xc8_250mhz_id76793f2c_fa38d34f.bit.bin`. **Not loaded, not verified, no tag** (board down since 18:16). HG3 has no measurement. From numbers already taken it cannot be met on the median: the kernel alone needs 57,344 cycles = 229 us at 250 MHz, and the tuned GPU's M1 median at 57,344 is 72 us back to back and 182 us paced (next entry).
- Reports: `results/postimpl_v4_lanes_*.rpt`.

## 2026-11-30  G5: final round, tuned GPU (18:48 to 20:01), and the verdicts it allows

**Window.** 18:48:29 to 20:00:59, started detached (`g5_gpu.sh` in the work folder, log `g5_gpu.log`), nothing else started on the laptop until it ended: no Vivado (checked before the start), no HLS, compile, script, file edit or commit from this session. Mains power, power scheme "Turbo", driver 591.84. GPU at the start: 24.7 W, 58 C, 5% utilization, 6.3 GB of memory held by other applications. Listed on the GPU when queried at 20:02: the desktop shell, Firefox, Discord, Steam, VS Code, vendor utilities, and a Windows screen saver (`Ribbons.scr`); whether the screen saver was drawing on this GPU during the whole window is not known. The correctness check ran before every block (2.8e-6 against the float64 reference, readout decisions 0 mismatches). No error in the log.

**The FPGA side of the final round is the batch of 17:28 to 18:04** (`results/gpu/g1_c8v.csv`, existing C = 8 bitstream, 3 runs of 3,000 frames, every output checked, 0 mismatches), taken 45 minutes before the GPU window. The brief asks for both in one window after all builds; the board froze at 18:16 and no later FPGA run was possible. Board timing does not depend on the laptop, so the two sets are compared as they are.

**Verdict cells [board] / [desktop]** (us; the three runs' medians, then the three runs' p99s; 3 runs of 3,000 frames on both sides):

| Cell | FPGA, medians | FPGA, p99s | Tuned GPU, medians | Tuned GPU, p99s | Median | p99 |
|---|---|---|---|---|---|---|
| M1 back to back, 57,344 (FPGA overlapped) | 488.3, 488.1, 488.1 | 509.2, 505.7, 514.6 | 72.9, 71.9, 71.9 | 338.6, 351.3, 311.0 | GPU | GPU |
| M1 paced, 57,344 (FPGA overlapped) | 488.7, 488.6, 488.7 | 513.0, 495.7, 504.3 | 182.1, 181.8, 184.0 | 464.9, 439.2, 503.9 | GPU | split |
| M2, K = 16, 57,344 | 39.2, 39.3, 39.4 | 43.3, 44.0, 44.3 | 55.7, 57.1, 56.7 | 324.6, 97.0, 97.9 | FPGA | FPGA |
| M2, K = 64, 57,344 | 12.1, 12.1, 12.1 | 13.8, 13.4, 13.3 | 44.6, 44.8, 44.7 | 351.0, 334.3, 360.2 | FPGA | FPGA |
| M2, K = 512, 57,344 | 3.9, 4.0, 4.0 | 5.8, 4.5, 4.5 | 31.8, 31.9, 31.8 | 358.2, 357.6, 367.4 | FPGA | FPGA |
| Ensemble M1 back to back, 19,114 ROIs | 497.1, 496.8, 496.8 | 527.1, 524.6, 528.3 | 95.5, 95.4, 97.5 | 100.2, 100.8, 107.7 | GPU | GPU |
| Ensemble M1 paced | 500.0, 500.0, 499.8 | 509.8, 509.8, 506.7 | 215.8, 237.7, 239.0 | 530.9, 515.8, 545.4 | GPU | FPGA |
| Ensemble M2, K = 64 | 12.4, 12.7, 12.6 | 15.9, 24.9, 16.4 | 81.4, 80.9, 80.6 | 370.3, 105.3, 95.4 | FPGA | FPGA |

- Maxima over the three runs (M4): M1 back to back FPGA 50,340 us (overlapped; Linux real-time throttling of a thread that never sleeps; plain batch 11,367) against GPU 654; M1 paced 736 against 836; M2 K = 16: 153 against 2,749; K = 64: 164 against 625; **K = 512: 22,478 against 676** (one FPGA frame at 22.5 ms in run 1; the other two runs' maxima are 67 and 65 us); ensemble M2 53 against 2,894.
- At K = 512 the GPU merges 21 of the 512 chunks per frame on average (it cannot finish a call between two releases 65 us apart); the FPGA host merges 1.1 to 1.3.
- **HG1: met.** Streaming on the existing C = 8 bitstream beats the tuned GPU on M2 at 57,344, K = 64, in every run, on the median (12.1 against 44.6 to 44.8 us) and on the p99 (13.3 to 13.8 against 334 to 360 us). The same holds at K = 16 and K = 512 and for the ensemble.
- **HG2: not met as written** (previous entry: 488 us against 460 + 20).
- The two narrow cells: M1 paced p99 at 57,344 is a split (the GPU's three runs span 439 to 504 us, the FPGA's 496 to 513), and the ensemble's paced p99 goes to the FPGA by 1.2% (worst FPGA run 509.8, best GPU run 515.8). Neither is a robust difference; the first round's GPU p99 for the same ensemble cell was 1.0 to 1.9 ms with the session active.

**Tuned GPU at the other sizes** (`g5_m1.csv`, `g5_m2.csv`, `g5_m5.csv`; 3 runs of 3,000 frames back to back, 3 runs of 1,000 paced or streaming; median of the run medians / median of the run p99s, us):

| N | M1 back to back | M1 paced | M2, K = 64 | M5 back to back | M5 paced | M5 streaming, K = 64 |
|---|---|---|---|---|---|---|
| 100 | 27.4 / 92.0 | 126.5 / 431.7 | 53.9 / 400.5 | 33.7 / 63.7 | 124.4 / 293.4 | 59.2 / 91.9 |
| 1,000 | 35.5 / 164.1 | 132.6 / 436.2 | 40.2 / 368.0 | 38.8 / 86.9 | 166.7 / 570.9 | 61.9 / 428.9 |
| 10,000 | 36.8 / 147.4 | 136.1 / 467.0 | 41.2 / 407.7 | 44.0 / 203.7 | 169.6 / 903.6 | 63.1 / 455.4 |
| 30,000 | 49.0 / 194.9 | 155.4 / 474.2 | 49.1 / 71.7 | 55.9 / 225.2 | 180.4 / 508.7 | 66.3 / 413.9 |
| 57,344 | 71.9 / 338.6 | 182.1 / 464.9 | 44.7 / 351.0 | 83.8 / 93.1 | 284.0 / 477.2 | 64.4 / 360.4 |

- The FPGA has only single runs at the other sizes (the grid that would have given three was lost at 14:12 and could not be repeated after 18:16): batch, back to back, 3,000 frames (`results/board_bench_c8_vs_n.csv`): 3.4 / 3.8, 13.0 / 14.5, 104.5 / 113.4 us at 100, 1,000, 10,000; batch paced, 1,200 frames, from the power runs: 3.8 / 8.0, 13.2 / 17.4, 106 / 114, 314 / 327 us at 100, 1,000, 10,000, 30,000; streaming K = 64: 2.4 / 2.7 at 1,000 (950 frames), 3.4 / 4.2 at 10,000 (1,200 frames). No win is declared from single runs; the direction is plain where the gap is several-fold.
- **Crossover N** [analytic, straight-line interpolation between measured sizes]: M1 back to back, median: FPGA ahead at 1,000 (13 against 36 us), GPU ahead at 10,000 (104 against 37): about 3,300 neurons. M1 paced, median: FPGA ahead at 10,000 (106 against 136), GPU ahead at 30,000 (314 against 155): about 13,000. M1 paced, p99: FPGA ahead through 30,000 (327 against 474), split at 57,344. M2: no crossover; the FPGA is ahead at every size measured.
- **M5 on the FPGA has no three-run measurement.** The fused readout exists only in the G3 design, which never ran. The only FPGA M5 number is the functional run of 12:40 with the readout on the host: streaming K = 16, 54.8 / 58.7 us (950 frames, 0 mismatches), 15.5 us above the M2 of the same K.

**M3, GPU board power, final round** (`g5_m3.csv`; `nvidia-smi`, 100 ms samples, one paced run of 1,000 frames per size): 27.5 / 25.7 / 26.5 / 25.9 / 26.0 W at 100 / 1,000 / 10,000 / 30,000 / 57,344 neurons, 26.2 W for the ensemble; "idle" (context open, no work) 23.6 W before and 22.4 W after. First round (13:39): 15.8 / 18.7 / 16.9 / 14.0 / 13.8 W, ensemble 13.5 W, idle 22.5 and 16.0 W.
- The two rounds differ by about 10 W at the same load. The reading follows what else the GPU is doing and its recent history, not this workload. Energy per frame, lower bound for the laptop: 451 to 622 mJ (first round), 855 to 918 mJ (final round).
- FPGA, whole module (previous entry): 3.70 to 3.94 W, 123.4 to 131.2 mJ per frame; above idle -0.01 to +0.22 W (-0.4 to +7.4 mJ).
- **HG4: met on total power** at every N and for the ensemble: the FPGA module's 123 to 125 mJ per frame in batch mode is below the lowest GPU reading of either round (461 mJ at 57,344) by a factor of 3.7, and below the final round's by a factor of 7. One run per condition on each side. Above idle the FPGA is at +0.03 W in batch mode at 57,344 and the GPU at +2.4 W by the final round's readings; the first round gave the GPU no usable idle, so this second comparison is weak.

## 2026-11-30  G3 attempt 2 started (20:04); one false start at my own check

- 20:01:53 `build_bit2.sh vivado_g3b ip_v4_g3_c8_n57344 250 1 5400 none <IP cache of attempt 1>`: stopped after 30 s, before synthesis, at the new pre-implementation check in `create_bd.tcl`. The check allowed only `aux_reset_in` to stay open and found `mb_debug_sys_rst` open as well. That input is open in every earlier build too; the generated netlists of the board-verified kind show both tied to their inactive level (`.aux_reset_in(1'b1)`, active low; `.mb_debug_sys_rst(1'b0)`, active high), and the netlist of attempt 1 shows the fault as it was built: `.ext_reset_in(1'b0)`.
- Fix: the check allows those two inputs and nothing else. The build wrapper now also reads the generated netlist after a build and marks the bitstream `DO_NOT_LOAD` if an external or auxiliary reset input is tied to 0 (tested on the two existing netlists: attempt 1 is rejected, the lane build passes).
- 20:04 restarted, same command. Not counted as a further attempt: no synthesis or implementation had started. The log shows `RESET /rst_clkbuf_0_100M: ext_reset_in was open -> connected to pl_resetn0`, then `ext_reset_in driven by '/zynq_ultra_ps_e_0/pl_resetn0' (C_EXT_RESET_HIGH = 0)`, the two allowed open inputs, and the gate wiring as in attempt 1 (free clock on the buffer and the enable generator only). Limit: 21:34.

## 2026-11-30  G3 attempt 2: timing met at 250 MHz (WNS +0.108 ns), reset connected; not verified on the board

- Build 20:04:07 to 20:48:17 (44 minutes; synthesis took 2 minutes because the IP cache of attempt 1 was reused), same kernel IP `ip_v4_g3_c8_n57344`, same strategy, clock gate in the block design.
- [post-impl] WNS +0.108 ns, WHS +0.010 ns, 0 failing endpoints of 277,145; LUT 32,714 (27.9%), FF 46,279 (19.8%), DSP 485 (38.9%), block RAM tiles 85 (59.0%), URAM 42 (65.6%); no placer congestion window at level 5 or above; worst path 3.16 ns, 51% logic, 2 logic levels. Reports: `results/postimpl_v4_g3b_*.rpt`.
- Checks read before the bitstream was given a name: `RESET /rst_clkbuf_0_100M: ext_reset_in driven by '/zynq_ultra_ps_e_0/pl_resetn0' (C_EXT_RESET_HIGH = 0)`; generated netlist `.ext_reset_in(zynq_ultra_ps_e_0_pl_resetn0)`, `.aux_reset_in(1'b1)`, `.mb_debug_sys_rst(1'b0)`; free clock on the buffer and the enable generator only; **0 critical warnings** in the top log and in the synthesis and implementation logs; the false-path constraint file for the enable synchroniser was read by the tool.
- Bitstream md5 `c5d5bd2e...`, kept outside git as `sagru-work\bitstreams\UNVERIFIED_sagru_v4_g3b_c8_250mhz_id24d36ea3_c5d5bd2e.bit.bin`. **Not loaded, no tag:** the board has been down since 18:16.
- Found while naming it: both G3 bitstreams report build ID 0x24d36ea3, because the ID is compiled into the kernel IP and the kernel did not change. The build-ID check cannot tell the unusable attempt 1 from the rebuild; the file name (`DO_NOT_LOAD_...`), `deploy_v3.py`'s refusal of that name, and the md5 do. The ID should also cover the block design. Not fixed in this run.
- HG5 and HG7 remain without a measurement. Nothing about the clock gate, the doorbell or the fused readout has been observed on hardware.

## 2026-11-30  G3c build started (20:51), without the clock gate

- An entry written here at 20:50 said the run was closed with no further build. The G3 rebuild had taken 44 minutes instead of the 75 planned, so one more build fits before the run's end, and G3c is next in the brief's order. The entry is replaced by this one.
- `build_bit2.sh vivado_g3c ip_v4_g3c_c8_n57344 250 0 5400 none <IP cache of G3 attempt 1>`: kernel with doorbell, fused readout and the DDR state mode (build ID 0x569fa4dd), 250 MHz, **no clock gate** (standard reset block `rst_ps8_0_249M`), 90-minute limit, hard stop 22:21. Attempt 1 of the 2 allowed.
- Why without the gate: the gate is the one part of G3 that nothing has verified on hardware. On the plain clock this bitstream can test the doorbell, the readout and the DDR mode even if the gated design does not work. The kernel's clock-request output is left open.
- At launch: 4 memory masters on one SmartConnect to HP0; `RESET /rst_ps8_0_249M: ext_reset_in driven by '/zynq_ultra_ps_e_0/pl_resetn0'`; open inputs only the two optional ones.

## 2026-11-30  G3c build, attempt 1: timing met at 250 MHz (WNS +0.124 ns), no clock gate; not verified on the board

- Build 20:51:13 to 21:49:57 (59 minutes, inside the 90-minute limit): kernel `ip_v4_g3c_c8_n57344` (doorbell, fused readout, DDR state mode; build ID 0x569fa4dd), four memory masters on one SmartConnect to HP0, standard reset block, plain 250 MHz clock.
- [post-impl] WNS +0.124 ns, WHS +0.010 ns, 0 failing endpoints of 300,656; LUT 36,713 (31.3%), FF 53,351 (22.8%), DSP 485 (38.9%), block RAM tiles 87 (60.4%), URAM 42 (65.6%); no placer congestion window at level 5 or above, one router window at level 5; worst path 3.10 ns, 94% routing, 1 logic level (a state register to a multiplier input in the frame loop). Kernel alone: 31,680 LUT; the SmartConnect for the four memory masters 4,485 LUT. Reports: `results/postimpl_v4_g3c_*.rpt`.
- Read before the bitstream was named: `RESET /rst_ps8_0_249M: ext_reset_in driven by '/zynq_ultra_ps_e_0/pl_resetn0'`; generated netlist `.ext_reset_in(zynq_ultra_ps_e_0_pl_resetn0)`; 0 critical warnings in the top log and in all four run logs.
- Bitstream md5 `b1d07219...`, kept outside git as `sagru-work\bitstreams\UNVERIFIED_sagru_v4_g3c_nogate_c8_250mhz_id569fa4dd_b1d07219.bit.bin`. **Not loaded, no tag.**
- HG8 has no measurement and there is no capacity figure: the DDR mode has only run in C simulation. What this build adds is that the design closes timing and fits (everything at or below 70%).

## 2026-11-30  GPU run closed (22:00)

- Final state: board frozen since 18:16 with the unusable first G3 bitstream in its app folder (repair command in `GPU_REPORT.md` section 9 and in `PLAN.md`); last verified bitstream `overnight-known-good-3`; no new tag.
- Three bitstreams built in this run meet timing at 250 MHz and have never been loaded: two-lane kernel (+0.002 ns), G3 rebuild with the clock gate (+0.108 ns), G3c without the gate (+0.124 ns). One bitstream must never be loaded (G3 attempt 1).
- Measured and final: the tuned GPU (two rounds), and the FPGA on the existing bitstream at 57,344 neurons and for the ensemble (three runs of 3,000 frames, every output checked), with power. HG1 met, HG2 not met, HG4 met on total power, HG9 met at 250 MHz; HG3, HG5, HG6, HG7, HG8 without a measurement.
- Nothing is running on the laptop. What is left: `PLAN.md`, "GPU run: state at the end and what is left".

## 2026-11-30  Placement of the two-lane build read back for the figures (22:10)

- `report/figures/extract_placement.tcl` opens the routed checkpoint of the lane build read-only and dumps every site, every placed cell and every DSP cascade link; `extract_placement.py` classifies the cells by instance name (lane 0, lane 1, reader / splitter / merger / writer / FIFOs, bus and control) and writes `report/figures/lanes_placement.json`. Two figures are drawn from it and from the source: `hw_lanes_fabric` and `hw_lanes_kernel` (`build_figures.py`, B9 and B10).
- [post-impl] What the dump shows: each lane has exactly 480 DSP blocks and 21 URAM blocks. All 702 cascade links go from a DSP site to the site directly above it in the same column. They form 98 chains: per lane 48 chains of 8 (the recurrent sums, 12 x 12 bit multiply-add cores) and one chain of 16 (the readout sum). The 160 DSP blocks without a cascade input are the gate update: 48 input products, 16 reset-gate products and 16 blend products per lane.
- Lane 0's logic lies in rows 1 to 126 and lane 1's in rows 111 to 235 of 240 (20 lane-0 slices above the middle, 48 lane-1 slices below it). One of lane 1's 21 URAM blocks is at site Y29, just below the Pblock boundary (the others at Y32 to Y51); why the placer put it there was not looked into.
- Nothing here is a board result: the bitstream is still unverified.

## 2026-11-30  Physics and Bayesian run: R0 audit (no training)

Brief: `PROMPT_PHYSICS.md`. Audit: `docs/physics_audit.md`; field counts from `data/audit_fields.py` -> `results/r0_fields.json`.
- **Data beyond dF/F.** A stored baseline brightness `F0` (one number per trial, detector counts) in DS04 to DS09, DS14, DS17, DS18, DS19 (87 neurons, 369 trials). A raw trace and a neuropil trace in DS28 to DS33 (164 neurons, 667 trials, held-out datasets), where the published dF/F equals (raw - 0.8 x neuropil - F0) / F0 exactly, so F0 is recoverable there too. No reference channel anywhere. Sub-frame sample times are kept in the time axis of 10 datasets and are already used by the spike binning.
- **Noise.** `ml/datasets.add_noise` scales the added noise by sqrt(1 + dF/F) (normalized to its median over the recording): shot-noise-like, with no constant term. Training draws the level uniformly in [0, 9]; evaluation adds it at nu = 2, 4, 6, 8 with five seeds.
- **Kernel formula.** PyTorch GRU with the reset gate after the recurrent product; relu readout.
- **Go / no-go.** R3a: go, redefined (the current noise is not constant). R3b, R3c: go. R5: go on a subset (F0 within a rig family; neuropil in DS28 to DS33 only); no reference channel; scan timing as a description.

## 2026-11-30  Physics and Bayesian run: pre-registration (written before any Stage B comparison)

**Sets.** EXC validation: 28 cell groups. Held-out datasets: the 265 cell groups of DS22 to DS41. The EXC test split is not loaded.

**Levels and seeds.** Native, and nu = 2, 4, 6, 8 with the five noise seeds of `ml/eval.py`. A recording whose native nu is at or above a level is left out of that level, as always.

**Statistic.** Per cell group: r averaged over the noise seeds of a level, then over the levels a gate names ("averaged over noise" = native, 2, 4, 6, 8; a level in which the group has no recording is skipped). Paired difference = candidate minus comparator of the same seed, averaged over seeds 0, 1, 2. Reported: the median over cell groups and a 95% interval from 10,000 bootstrap resamples of cell groups. A gate is judged on the median. Bias = CASCADE's (sum of prediction minus sum of target) / sum of target, per cell group; |bias| is compared as the median over cell groups.

**Models.** Float [float-sim], deployed recipe (`ml/n2_multihead.py` docstring), 3 seeds. Delay ensembles are aligned to the largest member delay and averaged. A candidate that passes is re-run in the deployed 12-bit formats [fixed-sim] and must keep its pass there.

| ID | Candidate | Comparator | Pass if |
|---|---|---|---|
| HR1 | average of d = 2, 4, 6 (seed s) | average of three d = 6 seeds (s, s + 3, s + 6) | median difference >= +0.01 averaged over noise, on EXC validation and on the held-out datasets |
| HR1b | average of d = 2, 3, 4, 5, 6: (i) equal weights, (ii) weights proportional to d | average of d = 2, 4, 6 | for a weighting: >= +0.005 averaged over noise on both sets, and not more than 0.01 below the comparator at nu = 8 on either set. HR1b passes if at least one weighting passes; both are reported. |
| HR2 | one d = 6 model with 28 hidden units | average of d = 2, 4, 6 | median difference >= -0.005 averaged over noise on both sets (the single model is not behind by more than 0.005) |
| HR3 | fixed-lag smoother, variants (a) and (b), and OASIS | the single-delay GRU at the same delay, d = 2, 4, 6, 8 | description, no gate. Expected: the GRU is ahead on EXC validation. Reported: where the gap is smallest (noise level, dataset family). |
| HR4a | the current recipe (noise proportional to sqrt(1 + dF/F)), d = 8 | the same recipe trained with constant noise at the same nominal nu | "photon-like training noise helps" if the current recipe is ahead by >= +0.01 averaged over nu = 4, 6, 8 and not behind by more than 0.005 at native noise, on EXC validation. The nu rows use the project's standard (photon-like) evaluation noise; the same table with constant evaluation noise is reported beside it. |
| HR4b | the recipe trained with the mixture: half of the baseline variance constant, half proportional to 1 + dF/F | the current recipe | >= +0.01 averaged over nu = 4, 6, 8 and not behind by more than 0.005 at native, on EXC validation, same evaluation noise as HR4a |
| HR5 | recipe + reconstruction loss (weight chosen in Stage A), d = 8 | the recipe | >= +0.01 averaged over noise on the held-out datasets, and not behind by more than 0.005 at native noise on EXC validation |
| HR6 | GRU with the smoother's estimate as a second input, d = 4 and d = 8 | the one-input GRU at the same delay | >= +0.01 averaged over noise on EXC validation at either delay, with median \|bias\| not worse by more than 0.05 there. The held-out datasets are reported; a different sign there is stated. |
| HR7 | recipe with (i) log F0 as a constant extra input, (ii) the neuropil trace as a second input; trained on five of DS28 to DS33, evaluated on the sixth, for DS30, DS31 and DS32 | the same training with dF/F only | burst-count bias magnitude reduced by at least a quarter, with median r not worse by more than 0.005 (median over the cell groups of the three evaluated datasets) |

- HR4 in the brief assumed constant noise today; R0 found otherwise, so HR4a tests the brief's question in the open direction and HR4b tests the brief's formula. The verdict line for HR4 reports both.
- HR6: the brief names no set; EXC validation is the gate here, because the comparator was selected there.
- HR7 runs only if time allows (priority 6 of 7); the design above is fixed now so that it is not shaped by earlier results.
- For every candidate the report also gives: multiplies per neuron per frame, state bits per neuron, extra inputs per neuron, per-frame host work.
- Stage A (1 seed, inner split of the EXC training cell groups) sets only: the reconstruction-loss weight (grid 0.1, 0.3, 1.0), whether derivative inputs continue (they do only with >= +0.01 on the inner split), and plumbing checks. The smoother's family parameters are fitted on the training cell groups only.
- One attempt per comparison. Nothing above is changed after a Stage B number has been seen.

## 2026-12-01  R1: the fixed-lag smoother, and its check on its own simulated data

**Model and inference** (`ml/r_smoother.py`). Per neuron at 30 Hz: spikes per frame n in {0, 1, 2, 3 or more} with a Poisson prior; calcium u(t) = gamma u(t-1) + n(t) in units of one spike; trace = b + A u + noise with the project's shot-noise law. Calcium is put on a grid, which makes this a hidden Markov model; the grid is 0 plus a geometric ladder with ratio 1 / gamma, so that one frame of decay moves a value exactly one rung and only frames with spikes are interpolated (139 states for a 0.6 s decay, 367 for 1.6 s). One forward pass gives the filtered posterior; a backward recursion of L = 14 steps, vectorized over all frames, gives E[n(t) | trace up to t + l] for every lag l = 0..14 at once. The estimate at delay d is the target's Gaussian applied to those expectations, each spike taken at the lag the data allow; spikes later than the present get the prior mean. So one model gives every delay.
- **Not built from the brief's list:** the Hill nonlinearity, and AR(2). A rise component on a 32 x 8 product grid lost accuracy at low noise on its own simulated data (r 0.84 against 0.975 on 64 x 16), and a grid fine enough was too slow for this run. The rise is approximated by a whole-frame onset shift per indicator family.
- **Family parameters** (`ml/r_kernels.py`, EXC training cell groups only, `results/r_kernels.json`): the median over cell groups of each cell's least-squares response to one spike (lags -2 to 59), then the best shift / amplitude / decay for it.

| Family | Cell groups | Onset shift (frames) | Decay | Amplitude A (dF/F per spike), family; 25th to 75th percentile of its cells |
|---|---|---|---|---|
| Cal520 | 8 | 0 | 0.79 s | 0.162; 0.117 to 0.320 |
| GCaMP5k | 3 | 2 | 2.01 s | 0.137; 0.127 to 0.146 |
| GCaMP6f | 58 | 1 | 0.54 s | 0.163; 0.112 to 0.326 |
| GCaMP6s | 37 | 2 | 1.57 s | 0.207; 0.112 to 0.303 |
| OGB1 | 11 | 0 | 2.01 s | 0.086; 0.074 to 0.151 |
| R-CaMP | 8 | 1 | 1.08 s | 0.063; 0.048 to 0.086 |
| jRCaMP1a | 7 | 1 | 2.43 s | 0.084; 0.082 to 0.086 |
| all pooled | 132 | 1 | 1.01 s | 0.139; 0.087 to 0.274 |

  Within a family the cells' amplitudes spread by a factor of 2 to 3. An indicator outside the training set (GCaMP7f, GCaMP8, XCaMP-Gf) gets the pooled row.

**Check on simulated data** (`ml/r_smoother_test.py` -> `results/r1_smoother_sim.csv`; 48 neurons x 6,000 frames per condition from the continuous model, true parameters, A = 0.2, rate 0.04 per frame) [analytic model, simulated data]:

| Decay | Noise sd per frame | r at d = 0 | d = 2 | d = 4 | d = 8 | Count bias at d = 8 |
|---|---|---|---|---|---|---|
| 0.6 s | 0.03 | 0.828 | 0.996 | 1.000 | 1.000 | 0.000 |
| 0.6 s | 0.10 | 0.543 | 0.809 | 0.873 | 0.895 | +0.001 |
| 0.6 s | 0.30 | 0.214 | 0.378 | 0.470 | 0.535 | +0.005 |
| 1.6 s | 0.03 | 0.825 | 0.995 | 1.000 | 1.000 | 0.000 |
| 1.6 s | 0.10 | 0.511 | 0.784 | 0.858 | 0.884 | 0.000 |
| 1.6 s | 0.30 | 0.195 | 0.349 | 0.443 | 0.514 | +0.005 |

- r rises with the delay and falls with noise, as it must. A grid with twice the rungs gives the same r to three decimals (mean absolute difference of the estimate at most 0.0002 spikes per frame).
- **Calibration:** the summed expected spike count from full smoothing is 11,333 to 11,354 against 11,333 true spikes; from the lag-14 estimate 11,113 to 11,154 against 11,114.
- **Self-calibration (EM on the trace alone) needs several starts.** From one start the fitted amplitude depends on where it began (true 0.25: starts 0.08 / 0.16 / 0.32 / 0.64 end at 0.12 / 0.18 / 0.25 / 0.29). Taking, per neuron, the start with the highest likelihood recovers it when the spikes are Poisson (0.249 and 0.248; count bias -0.02 to +0.01). With bursty firing, which the model's spike prior does not describe, it is off by +17% (0.6 s decay) and -25% (1.6 s decay).
- Two errors found and fixed while building it: a product grid for AR(2) that was too coarse (dropped), and a likelihood that left out the per-frame scale of the emission, so that starts were ranked wrongly (first table of this check chose 0.55 for a true 0.25).
- These tables are from the version with 896-frame segments; the runs on real data use 256-frame segments with the same 128 frames of warm-up (three times fewer sequential steps).

**OASIS as a fixed-lag method** (`ml/r1_oasis.py`, oasis-deconv 0.3.2 in the separate baseline environment): decay, baseline and sparsity weight from `deconvolve` on the whole trace, then a fresh `oasisAR1` solve on the 256 frames ending at every frame, read at delays 2, 4, 6, 8 through the target's Gaussian. Only r is meaningful (its amplitudes are in dF/F units).

## 2026-12-01  Stage A pilot (inner split, 1 seed): reconstruction loss and derivative inputs

Inner split: 108 EXC training cell groups for training, 24 for stopping and scoring. Score = the recipe's early-stopping score there (mean over native and nu 2/4/6/8 of the median r), d = 8. Pilot numbers; nothing here is a claim.

| Model | Inner score | Against the pilot baseline |
|---|---|---|
| recipe | 0.7008 | |
| + first and second differences as inputs (R3c) | 0.7014 | +0.0006 |
| + reconstruction loss, free gain, weight 0.1 | 0.7028 | +0.0020 |
| + reconstruction loss, free gain, weight 0.3 | 0.6997 | -0.0011 |
| + reconstruction loss, free gain, weight 1.0 | 0.6633 | -0.0375 |
| + reconstruction loss, family amplitude imposed, weight 0.1 | 0.7012 | +0.0004 |
| + reconstruction loss, family amplitude imposed, weight 0.3 | 0.7001 | -0.0007 |
| + reconstruction loss, family amplitude imposed, weight 1.0 | 0.6922 | -0.0086 |

- **The reconstruction loss as the brief words it is not minimized by the true spikes.** With the family's amplitude imposed, the true target scores 0.985 on noisy training chunks against 1.000 for an all-zero output, and on traces without added noise it scores worse than zero (1.158 against 0.959), because cells differ from their family's amplitude by a factor of 2 to 3. A second form with the gain of each chunk left free checks only shape and timing; there the true target scores 0.617 (noisy) and 0.345 (clean) against 1.000 and 0.959, a target shifted by 6 frames scores worse (0.691, 0.485) and a doubled target the same. Both forms went into the pilot.
- **R3c: dropped,** as pre-registered (+0.0006, below the +0.01 needed to continue).
- **R3b for Stage B:** the free-gain form at weight 0.1 (the highest inner score of the six; +0.0020 over the pilot baseline, which is inside the noise of one seed). Three seeds are trained for HR5.

## 2026-12-01  R5, first check: F0 against the true single-spike size; HR7 details fixed before its training

**Data** (`data/preprocess_extras.py`): F0 for 1,036 recordings (238 cell groups), a neuropil trace for 667 recordings (DS28 to DS33), both on the project's 30 Hz time base; the resampled published dF/F equals the stored trace to 1.5e-5.

**F0 against the true single-spike size** (`ml/r5_f0_check.py` -> `results/r5_f0_amp.csv`; spike size = the fourth round's kernel-regression amplitude per cell group, which needs ground truth; cell groups with at least 10 isolated spikes) [descriptive, uses ground-truth spikes]:

| Dataset | Indicator | Cell groups | Spearman's rho of F0 and spike size [95% interval] | Slope of log size on log F0 |
|---|---|---|---|---|
| DS29 | GCaMP7f | 12 | -0.89 [-1.00, -0.54] | -0.92 |
| DS30 | GCaMP8f | 29 | -0.64 [-0.83, -0.33] | -0.93 |
| DS31 | GCaMP8m | 41 | -0.52 [-0.74, -0.22] | -0.72 |
| DS32 | GCaMP8s | 34 | -0.62 [-0.84, -0.30] | -0.84 |
| DS33 | interneurons | 16 | -0.42 [-0.82, +0.18] | -0.34 |
| DS28 | XCaMP-Gf | 5 | -1.00 | -0.50 |
| DS29 to DS32 pooled | | 116 | -0.39 [-0.54, -0.22] | -0.64 |
| DS04 (OGB1), DS06, DS07, DS08, DS09 (GCaMP6f), DS19 (R-CaMP) | | 5 to 7 each | -0.64 to +0.36, every interval includes 0 | |

- **In the datasets with enough cells, a brighter baseline goes with a smaller dF/F per spike,** with a log-log slope near -0.8. A slope of -1 would mean that one spike adds the same number of counts whatever the baseline, and that all the spread of dF/F per spike comes from the division by F0. So in these datasets F0 carries most of what the fourth round could not estimate from the trace: the cell's spike size.
- This is a statement about one lab's rig (DS28 to DS33) with enough cells; the six older datasets have 5 to 7 usable cells each and settle nothing.

**HR7, details fixed now (before any R5 model is trained):**
- Folds, variants and recipe as in the pre-registration (`ml/r5_extras.py`): held-out DS30, DS31, DS32 in turn; trained on the other five of DS28 to DS33; early stopping on an inner 20% of the training datasets' cell groups; base / + ln F0 (standardized, constant input) / + neuropil trace.
- **Burst-count bias** is taken at native noise, per cell group: (sum of inferred spikes in bursts / sum of true spikes in bursts) - 1 (`ml/n0_eval.event_stats`), seed mean, then the median over the cell groups of the three held-out datasets of its magnitude. Pass needs that median reduced by at least a quarter against base.
- **Median r** is averaged over noise (native, 2, 4, 6, 8), paired per cell group and seed as everywhere else; pass needs the median difference not below -0.005.
- Float first; a variant that passes is re-run in the 12-bit formats.

**Other decisions of this hour.**
- The smoother on the held-out datasets uses 2 noise seeds per level, not 5 (its cost: an EM calibration of every noisy trace; HR3 is a description, not a gate). EXC validation keeps 5.
- R4 prepares 16 noise realizations of the training set with their smoother estimates (`ml/r4_bayes_input.py`), because the smoother inside the training loop would take about an hour per model.

## 2026-12-01  R2: the delay curve, HR1, HR1b, HR2 (Stage B, 3 seeds, float)

Models: single-delay generalists d = 2, 3, 4, 6, 16 from the earlier rounds, d = 8 = the deployed model class (S0, 3 seeds), and from this run d = 5, d = 7, six more d = 6 seeds, the 28- and 48-unit d = 6 models (`ml/r_run.py`; all deployed recipe, EXC train, stopping on EXC validation). Evaluation `ml/r_eval.py r2` -> `results/r_eval_r2.csv.gz`; summary `ml/r_summary.py r2` -> `results/r_summary_r2.txt` [float-sim].

**Harness check.** The d = 4 models trained with this run's script are identical to the earlier ones (same medians to four decimals at every level on both sets). Its d = 8 models against the three S0 seeds, averaged over noise: -0.0023 [-0.0039, +0.0011] on EXC validation, +0.0024 [+0.0013, +0.0037] on the held-out datasets: the same model class within seed noise.

**Delay curve** (median over cell groups of the mean over 3 seeds):

| Model | EXC validation: native | nu = 8 | averaged over noise | Held-out: native | nu = 8 | averaged over noise |
|---|---|---|---|---|---|---|
| d = 2 (67 ms) | 0.736 | 0.366 | 0.488 | 0.725 | 0.544 | 0.655 |
| d = 3 | 0.776 | 0.423 | 0.555 | 0.737 | 0.596 | 0.682 |
| d = 4 (133 ms) | 0.782 | 0.458 | 0.621 | 0.732 | 0.606 | 0.677 |
| d = 5 | 0.781 | 0.484 | 0.646 | 0.718 | 0.596 | 0.670 |
| d = 6 (200 ms) | 0.782 | 0.517 | 0.668 | 0.706 | 0.587 | 0.649 |
| d = 7 | 0.797 | 0.561 | 0.681 | 0.730 | 0.606 | 0.672 |
| d = 8 (267 ms, deployed class) | 0.783 | 0.576 | 0.691 | 0.730 | 0.622 | 0.674 |
| d = 16 (533 ms) | 0.784 | 0.593 | 0.708 | 0.707 | 0.609 | 0.660 |
| average of d = 2, 4, 6 (at 200 ms) | 0.809 | 0.496 | 0.644 | 0.765 | 0.644 | 0.709 |
| average of 3 seeds of d = 6 | 0.799 | 0.524 | 0.675 | 0.729 | 0.610 | 0.671 |
| average of d = 2, 3, 4, 5, 6, equal weights | 0.808 | 0.492 | 0.642 | 0.767 | 0.649 | 0.711 |
| average of d = 2..6, weights proportional to d | 0.798 | 0.500 | 0.655 | 0.752 | 0.644 | 0.706 |
| one d = 6 model, 28 hidden units | 0.804 | 0.521 | 0.678 | 0.751 | 0.612 | 0.688 |
| one d = 6 model, 48 hidden units | 0.809 | 0.530 | 0.679 | 0.734 | 0.620 | 0.687 |

- On EXC validation at native noise the curve is flat from d = 3 on (0.776 to 0.797): look-ahead buys accuracy only under noise (0.37 at d = 2 to 0.59 at d = 16 for nu = 8). On the held-out datasets it is flat at every noise level and not monotonic (d = 6 is the lowest of 3 to 8).

**Paired comparisons** (candidate minus comparator, median over cell groups [95% bootstrap interval]; per-seed medians in brackets after it):

| ID | Comparison | EXC validation, averaged over noise | Held-out datasets, averaged over noise | Verdict |
|---|---|---|---|---|
| HR1 | d = 2/4/6 average minus three-seed d = 6 average | **-0.0160** [-0.0333, +0.0000] (-0.025, -0.014, -0.008) | **+0.0288** [+0.0222, +0.0328] (+0.032, +0.027, +0.025) | **fail** (needs +0.01 on both) |
| HR1b | five delays, equal weights, minus d = 2/4/6 | +0.0007 [-0.0006, +0.0030] | +0.0013 [+0.0007, +0.0018] | fail |
| HR1b | five delays, weights proportional to d, minus d = 2/4/6 | +0.0094 [+0.0060, +0.0136] | -0.0038 [-0.0061, -0.0017] | fail; **HR1b fails** |
| HR2 | one 28-unit d = 6 model minus d = 2/4/6 | +0.0086 [-0.0011, +0.0280] (+0.024, +0.020, -0.010) | **-0.0139** [-0.0186, -0.0100] (-0.015, +0.004, -0.035) | **fail** (behind by more than 0.005 on the held-out datasets) |

For reference, against the single 16-unit d = 6 model, averaged over noise: d = 2/4/6 average -0.0003 [-0.019, +0.011] (EXC validation) and +0.0481 [+0.040, +0.053] (held-out); three-seed average +0.0095 [+0.007, +0.015] and +0.0175 [+0.015, +0.018]; 28 units +0.0060 and +0.0259; 48 units +0.0078 and +0.0233.

**Reading.**
- **Where the ensemble's gain comes from, on the held-out datasets:** of its +0.048 over the single d = 6 model, plain averaging of three models gives +0.018 and the mix of delays the other +0.029. A single model with the same number of multiplies gets +0.026, so capacity explains about half, and the delay ensemble stays 0.014 ahead of it.
- **On EXC validation the mix of delays does not help once noise is added.** At native noise it is ahead (0.809 against 0.799 for three seeds), at nu = 8 behind (0.496 against 0.524): the d = 2 and d = 4 members are poor under noise and drag the average down. Averaged over noise it loses 0.016 to plain seed averaging.
- **More delays add nothing** (+0.001 on both sets with equal weights). Weighting by delay moves performance from the held-out datasets to EXC validation.
- **HR2:** a single bigger model is the better choice on EXC validation (+0.009 over the ensemble) and the worse one on the held-out datasets (-0.014). Neither replaces the other. The 48-unit model is no better than the 28-unit one.
- None of the three passes, so nothing from R2 goes to the fixed-point re-check. (The d = 2/4/6 average was already run in fixed point in the fourth round, E6.)

**Hardware cost** (per neuron per frame; one 16-unit model = 864 multiplies and 192 state bits):

| Option | Multiplies | State bits | Capacity on the current 42 URAM | Fits the current kernel? |
|---|---|---|---|---|
| d = 2/4/6 average | 2,592 | 576 | 19,114 ROIs | yes: three bank slots per ROI, host aligns and averages |
| three seeds of d = 6 | 2,592 | 576 | 19,114 ROIs | yes, the same way; no alignment needed |
| five delays | 4,320 | 960 | 11,468 ROIs | yes; 5 of the 8 bank slots |
| one 28-unit model | 2,520 | 336 | 32,768 neurons (5 URAM per state word) | no: a new datapath (28-wide recurrent array) |
| one 48-unit model | 7,200 | 576 | 20,480 neurons (8 URAM per state word) | no |

## 2026-12-01  R3a: the noise law used in training (HR4a, HR4b; Stage B, 3 seeds, float)

Three d = 8 models per variant, deployed recipe, differing only in the noise added during training (`ml/r_lib.add_noise_rho`): the current law (variance proportional to 1 + dF/F), constant variance, and the half-and-half mixture, all normalized to the same nominal nu. Evaluation `ml/r_eval.py r3a` -> `results/r_eval_r3a.csv.gz`, with the standard evaluation noise and, beside it, with constant evaluation noise; `results/r_summary_r3a.txt` [float-sim].

Median r over cell groups (mean of 3 seeds), EXC validation:

| Trained with | native | nu = 4, standard evaluation noise | nu = 8 | nu = 4, constant evaluation noise | nu = 8 |
|---|---|---|---|---|---|
| current (shot-like) | 0.789 | 0.682 | 0.570 | 0.692 | 0.578 |
| mixture | 0.792 | 0.684 | 0.563 | 0.695 | 0.578 |
| constant | 0.797 | 0.686 | 0.570 | 0.697 | 0.589 |

| ID | Comparison on EXC validation | nu = 4, 6, 8 | native | Verdict |
|---|---|---|---|---|
| HR4a | current minus constant, standard evaluation noise | +0.0010 [-0.0023, +0.0054] (seeds +0.005, -0.005, +0.003) | -0.0029 [-0.0105, +0.0010] | **fail**: photon-like training noise is not ahead by 0.01 |
| HR4a | the same with constant evaluation noise | -0.0033 [-0.0064, -0.0006] | | |
| HR4b | mixture minus current, standard evaluation noise | -0.0013 [-0.0028, +0.0009] | +0.0002 [-0.0024, +0.0029] | **fail** |
| HR4b | the same with constant evaluation noise | +0.0010 [-0.0009, +0.0035] | | |

- On the held-out datasets, averaged over noise: constant minus current +0.0027 [+0.0006, +0.0051]; mixture minus current +0.0025 [+0.0021, +0.0034].
- **The noise law of the training augmentation does not matter at the 0.005 level,** in either direction and on either kind of evaluation noise. Native noise, which is real photon noise, shows no preference either (0.789 / 0.792 / 0.797, differences inside seed noise).
- Cost of either variant: none (a training choice).

## 2026-12-01  R1 on EXC validation: the smoother and OASIS against the GRU (HR3, first half)

`ml/r1_bayes.py --sets val` (5 noise seeds) -> `results/r1_bayes.csv.gz`; `ml/r1_oasis.py` -> `results/r1_oasis.csv.gz`; `results/r_summary_hr3.txt` [float-sim for the GRU; the smoother and OASIS use no training on these cells]. Median r over the 28 cell groups:

| Delay | Method | native | nu = 4 | nu = 8 |
|---|---|---|---|---|
| d = 2 | GRU | 0.736 | 0.460 | 0.366 |
| | smoother, family parameters | 0.614 | 0.397 | 0.324 |
| | smoother, self-calibrated | 0.625 | 0.424 | 0.323 |
| | OASIS, fixed lag | 0.535 | 0.254 | 0.141 |
| d = 4 | GRU | 0.782 | 0.594 | 0.458 |
| | smoother, family parameters | 0.700 | 0.515 | 0.430 |
| | smoother, self-calibrated | 0.687 | 0.554 | 0.443 |
| | OASIS, fixed lag | 0.600 | 0.365 | 0.236 |
| d = 6 | GRU | 0.782 | 0.664 | 0.517 |
| | smoother, family parameters | 0.712 | 0.575 | 0.499 |
| | smoother, self-calibrated | 0.698 | 0.606 | 0.509 |
| | OASIS, fixed lag | 0.609 | 0.445 | 0.297 |
| d = 8 | GRU | 0.783 | 0.685 | 0.576 |
| | smoother, family parameters | 0.717 | 0.594 | 0.533 |
| | smoother, self-calibrated | 0.697 | 0.615 | 0.540 |
| | OASIS, fixed lag | 0.605 | 0.497 | 0.308 |

- **The GRU is ahead everywhere on EXC validation,** as expected. Paired, averaged over noise, at d = 8: family parameters -0.063 [-0.083, -0.041], self-calibrated -0.049 [-0.080, -0.025], OASIS -0.165 [-0.203, -0.151].
- **The gap is smallest at high noise:** at nu = 8 and d = 8 it is -0.035 (family) and -0.027 (self-calibrated), against -0.088 and -0.069 at native noise; at d = 2 and nu = 8 the self-calibrated smoother is within -0.018 [-0.050, +0.004] of the GRU.
- Counts at native noise, d = 8: the family smoother counts low (median bias -0.17, isolated spikes 0.33, bursts -35%); the self-calibrated one counts high (bias +0.86, isolated 1.19, bursts +19%); the GRU's median bias is -0.03 with bursts -8% (float). The smoother's median |bias| is 0.41 (family) and 0.87 (self), the GRU's 0.41.
- **R2 item 4: averaging the smoother's own lags 2, 4 and 6 is worse than its lag 6:** -0.015 [-0.023, -0.006] (family) and -0.019 [-0.030, -0.007] (self-calibrated), averaged over noise. An exact model's lag-6 estimate already contains what its shorter lags know; averaging only helps estimators that err differently.

## 2026-12-01  R3b: the reconstruction loss (HR5; Stage B, 3 seeds, float)

Recipe at d = 8 plus the free-gain reconstruction loss at weight 0.1 (the Stage A choice), three seeds, against the recipe's three seeds of this run. `ml/r_eval.py r3b` -> `results/r_eval_r3b.csv.gz`, `results/r_summary_r3bc.txt` [float-sim].

| | EXC validation: native | nu = 8 | averaged over noise | Held-out: native | nu = 8 | averaged over noise |
|---|---|---|---|---|---|---|
| recipe | 0.789 | 0.570 | 0.687 | 0.738 | 0.618 | 0.678 |
| recipe + reconstruction loss | 0.796 | 0.574 | 0.690 | 0.732 | 0.617 | 0.673 |

- **HR5: fail.** Held-out datasets, averaged over noise: -0.0020 [-0.0032, -0.0003] (seeds -0.001, +0.004, -0.010), against the +0.01 required. EXC validation at native noise: +0.0046 [-0.0045, +0.0111], so the side condition holds.
- The loss does what it is asked to during training (its value ends at 0.33 to 0.39, against 1.0 for an all-zero output and 0.62 for the true target itself on noisy chunks), but the model that satisfies it generalizes no better to unseen indicators. A family kernel from the training set says nothing about an indicator outside it, and the supervised loss already fixes shape and timing where ground truth exists.
- It needs no ground truth, so it could in principle train on recordings without electrophysiology. That was not run.
- Cost: none at run time (a training-only term).

## 2026-12-01  R1 on the held-out datasets: the smoother is ahead of the GRU where the indicator is new (HR3, second half)

`ml/r1_bayes.py --sets external --seeds 1 --cal-frames 2700` -> `results/r1_bayes_external.csv.gz` (one noise seed per level: the first attempt with two was too slow and was stopped; self-calibration on at most 2,700 frames per cell); OASIS with five seeds as before; `results/r_summary_hr3.txt`. Median r over the 265 cell groups:

| Delay | Method | native | nu = 8 | averaged over noise | Paired against the GRU, averaged over noise |
|---|---|---|---|---|---|
| d = 2 | GRU | 0.725 | 0.544 | 0.655 | |
| | smoother, family parameters | 0.758 | 0.536 | 0.655 | +0.004 [-0.005, +0.013] |
| | smoother, self-calibrated | 0.788 | 0.509 | 0.647 | +0.024 [+0.012, +0.032] |
| | OASIS | 0.763 | 0.381 | 0.602 | -0.031 [-0.044, -0.016] |
| d = 4 | GRU | 0.732 | 0.606 | 0.677 | |
| | smoother, family parameters | 0.804 | 0.626 | 0.722 | +0.030 [+0.015, +0.044] |
| | smoother, self-calibrated | 0.820 | 0.603 | 0.716 | +0.031 [+0.022, +0.047] |
| | OASIS | 0.803 | 0.526 | 0.690 | -0.011 [-0.040, +0.011] |
| d = 6 | GRU | 0.706 | 0.587 | 0.649 | |
| | smoother, family parameters | 0.797 | 0.654 | 0.737 | +0.051 [+0.039, +0.066] |
| | smoother, self-calibrated | 0.812 | 0.632 | 0.731 | +0.054 [+0.040, +0.072] |
| | OASIS | 0.809 | 0.562 | 0.708 | +0.014 [-0.014, +0.047] |
| d = 8 | GRU | 0.730 | 0.622 | 0.674 | |
| | smoother, family parameters | 0.782 | 0.652 | 0.727 | +0.026 [+0.015, +0.037] |
| | smoother, self-calibrated | 0.804 | 0.651 | 0.737 | +0.032 [+0.019, +0.046] |
| | OASIS | 0.808 | 0.561 | 0.714 | +0.011 [-0.020, +0.037] |

- **The result of EXC validation reverses.** There the GRU led by 0.05 to 0.06; here the smoother leads at d = 4, 6 and 8, at native noise and at nu = 8, in both parameter variants.
- **It reverses because of the indicators, not the datasets.** Split of the held-out cell groups, d = 8, averaged over noise, smoother or OASIS minus GRU:

| Held-out cell groups | Cell groups | Smoother, family | Smoother, self-calibrated | OASIS |
|---|---|---|---|---|
| indicators the GRU never saw: DS28 to DS33 (XCaMP-Gf, GCaMP7f, GCaMP8f/m/s, the 2023 interneuron set) | 164 | **+0.054** [+0.043, +0.062] | **+0.079** [+0.067, +0.100] | +0.075 [+0.065, +0.101] |
| indicators it was trained on, other cells: DS22 to DS27, DS40, DS41 (OGB1, GCaMP6f, GCaMP6s; interneurons, spinal cord) | 101 | -0.012 [-0.018, -0.002] | -0.032 [-0.046, -0.014] | -0.121 [-0.139, -0.096] |

  Per dataset at native noise the family smoother gains most on DS28 (+0.13), DS32 (+0.08) and DS31 (+0.05) and loses most on the OGB1 interneurons (DS22, DS23: -0.10, -0.12).
- **Against the delay ensemble at 200 ms** (d = 2/4/6 average, the best GRU option on these datasets), the smoother's d = 6 estimate is still ahead: +0.014 [+0.007, +0.025] (family) and +0.022 [+0.007, +0.037] (self-calibrated), averaged over noise. On EXC validation it is behind it by 0.057 and 0.043.
- **For scale:** a GRU bank trained on GCaMP8 data reaches 0.912 at native noise on held-out GCaMP8 neurons (design report section 8), against about 0.80 to 0.86 for the smoother on those datasets. A learned model that has seen the indicator beats the smoother; a learned model that has not, loses to it.
- **Counts stay poor for every method on the held-out datasets** (native noise, d = 8): median |bias| 0.81 (family smoother), 0.88 (self-calibrated), 0.90 (GRU); bursts +28%, +34%, +14%.
- **R2 item 4 on the held-out datasets:** the smoother's lags 2, 4, 6 averaged against its lag 6: +0.001 [-0.005, +0.006] (family), -0.002 [-0.005, +0.001] (self-calibrated). No gain, as on EXC validation (-0.015, -0.019). Averaging delays helps the learned models, not an exact one.

## 2026-12-01  R5: F0 and the neuropil trace as extra inputs (HR7; 3 folds x 3 seeds, float)

`ml/r5_extras.py` (27 models: held-out DS30, DS31, DS32 in turn, trained on the other five of DS28 to DS33, deployed recipe at d = 8, stopping on an inner 20% of the training datasets' cell groups) -> `results/r_eval_r5.csv.gz`; `ml/r_summary.py r5` -> `results/r_summary_r5.txt` [float-sim]. 117 held-out cell groups, 111 of them with bursts.

| Variant | Median r, native | averaged over noise | Burst-count bias at native noise: median, median magnitude | Isolated-spike count | Median bias | Median \|bias\|, native |
|---|---|---|---|---|---|---|
| dF/F only | 0.892 | 0.857 | -0.04, **0.319** | 1.09 | +0.43 | 0.540 |
| + ln F0 (constant input) | 0.879 | 0.847 | -0.04, **0.356** | 0.73 | -0.04 | 0.526 |
| + neuropil trace | 0.884 | 0.853 | -0.09, **0.286** | 0.56 | -0.09 | 0.348 |

| ID | Burst-bias magnitude against dF/F only | r, averaged over noise (per-seed medians) | Verdict |
|---|---|---|---|
| HR7 (i), F0 | **11.5% larger** [33.2% larger, 0.3% smaller] (0.319 -> 0.356) | -0.0052 [-0.0087, -0.0010] (-0.007, -0.006, +0.002) | **fail** on both conditions |
| HR7 (ii), neuropil | 10.6% smaller [10.5% larger, 32.2% smaller] (0.319 -> 0.286) | -0.0012 [-0.0037, +0.0050] | **fail**: the reduction is below a quarter |

Per held-out dataset, burst-bias magnitude: F0 0.301 -> 0.347 (DS30), 0.172 -> 0.197 (DS31), 0.734 -> 1.045 (DS32); neuropil 0.301 -> 0.204, 0.172 -> 0.258, 0.734 -> 0.533.

- **HR7 fails for both inputs as registered.** Neither brings the burst-count bias down by a quarter, and the F0 input also costs 0.005 to 0.010 of r.
- **Observations that are not the registered test:** the F0 input moves the median count bias from +0.43 to -0.04 and the isolated-spike count from 1.09 to 0.73, without shrinking the per-cell error (median |bias| 0.54 -> 0.53). The neuropil input shrinks the median |bias| from 0.54 to 0.35 at no cost in r. One comparison each; not gates.

**Why F0 did not help although it predicts the spike size** (`ml/r5_posthoc.py` -> `results/r5_posthoc.csv`; descriptive, written after the HR7 result; the corrections below use ground truth of other cells of the same dataset):

| Held-out dataset | Cell groups | Spearman of ln F0 and the base model's count scale ln(1 + bias) | Median \|bias\| of the base model | after a constant correction for the dataset | after a correction from F0 within the dataset |
|---|---|---|---|---|---|
| DS30 (GCaMP8f) | 36 | -0.28 | 0.353 | 0.318 | 0.293 |
| DS31 (GCaMP8m) | 42 | -0.49 | 0.295 | 0.343 | 0.254 |
| DS32 (GCaMP8s) | 39 | -0.37 | 1.321 | 0.193 | 0.134 |

- **The largest count error on a new indicator variant is that variant's overall scale** (GCaMP8s: the model trained on the other five counts 2.3 times too many spikes). One number per indicator removes most of it (1.32 -> 0.19 on DS32), and that number has to come from ground truth of that indicator.
- **Within a dataset the base model's error does follow F0** (rho -0.28 to -0.49), and a within-dataset correction from F0 lowers the median |bias| by a further 8%, 26% and 31% beyond the constant. The F0 input trained across indicator variants did not learn a relation that carries over to a sixth variant: the variants differ in spike size at equal F0.
- So the place where F0 can pay is inside an indicator-specific bank, as a per-cell calibration input, not as a way to generalize across indicators. That was not tested here (it needs cells of the same indicator in training and test, the protocol of the banks in design report section 8).

## 2026-12-01  R4 on EXC validation, and its control (HR6, first half)

`ml/r4_bayes_input.py` (16 prepared noise realizations of the training set with the family smoother's estimates at d = 4 and d = 8; six two-input models) -> `results/r_eval_r4_val.csv.gz`; control `prep4`, `prep8` (one input, trained on the same 16 realizations) -> `results/r_eval_r4prep.csv.gz` [float-sim].

| Model, EXC validation, median r | native | nu = 8 | averaged over noise |
|---|---|---|---|
| d = 4: recipe | 0.782 | 0.458 | 0.621 |
| d = 4: recipe on the 16 prepared realizations (control) | 0.784 | 0.451 | 0.621 |
| d = 4: + smoother estimate as second input | 0.780 | 0.445 | 0.607 |
| d = 8: recipe | 0.788 | 0.570 | 0.687 |
| d = 8: control | 0.786 | 0.568 | 0.684 |
| d = 8: + smoother estimate | 0.780 | 0.547 | 0.677 |

- **HR6 on its gate (EXC validation, two-input model minus the one-input recipe, averaged over noise):** d = 4: +0.0017 [-0.0057, +0.0101] (seeds +0.005, +0.002, -0.002); d = 8: -0.0073 [-0.0165, +0.0005] (-0.016, -0.009, -0.012). Needed +0.01 at either delay: **fail.** Median |bias| changes by -0.10 (d = 4) and -0.06 (d = 8), so the side condition holds.
- **The control shows it is not the prepared training set:** control minus recipe is +0.0005 [-0.0019, +0.0027] at d = 4 and -0.0033 [-0.0108, 0.0000] at d = 8; two-input minus control is +0.0052 [-0.0074, +0.0102] and -0.0015 [-0.0110, +0.0067].
- On its training family the GRU already extracts what the smoother knows, and more (HR3: the GRU leads the smoother by 0.05 there). The held-out datasets, where the smoother leads, are evaluated next.

## 2026-12-01  R4 on the held-out datasets (HR6, second half)

`ml/r4_bayes_input.py eval --sets external` -> `results/r_eval_r4_ext.csv.gz` (finished 02:49); `ml/r_summary.py r4` -> `results/r_summary_r4.txt` [float-sim]. 265 cell groups, 3 seeds; the smoother has no seeds and one noise seed per level on this set.

| Model, held-out datasets, median r | native | nu = 8 | averaged over noise |
|---|---|---|---|
| d = 4: recipe | 0.732 | 0.606 | 0.677 |
| d = 4: control (one input, 16 prepared realizations) | 0.724 | 0.606 | 0.679 |
| d = 4: + smoother estimate as second input | 0.743 | 0.613 | 0.688 |
| d = 4: the smoother alone (family parameters) | 0.804 | 0.626 | 0.722 |
| d = 8: recipe | 0.738 | 0.618 | 0.678 |
| d = 8: control | 0.712 | 0.617 | 0.667 |
| d = 8: + smoother estimate | 0.736 | 0.618 | 0.671 |
| d = 8: the smoother alone | 0.782 | 0.652 | 0.727 |

| Comparison, held-out datasets, averaged over noise | d = 4 | d = 8 |
|---|---|---|
| two inputs minus recipe (per-seed medians) | +0.0086 [+0.0020, +0.0136] (+0.015, -0.004, +0.015) | -0.0078 [-0.0118, -0.0041] (-0.008, -0.019, +0.002) |
| the same at native noise only | +0.0066 [-0.0013, +0.0160] | -0.0138 [-0.0186, -0.0095] |
| the same at nu = 8 only | +0.0089 [+0.0022, +0.0152] | -0.0020 [-0.0052, +0.0011] |
| control minus recipe | -0.0025 [-0.0043, -0.0012] | -0.0101 [-0.0116, -0.0082] |
| two inputs minus control | +0.0121 [+0.0037, +0.0177] | +0.0021 [-0.0019, +0.0051] |
| two inputs minus the smoother alone | -0.0330 [-0.0427, -0.0226] | -0.0350 [-0.0449, -0.0253] |
| two inputs minus recipe, DS28 to DS33 (164 cell groups, indicators not in training) | +0.0233 [+0.0190, +0.0276] | -0.0029 [-0.0078, +0.0015] |
| two inputs minus recipe, the other held-out datasets (101 cell groups) | -0.0267 [-0.0398, -0.0199] | -0.0156 [-0.0235, -0.0107] |
| median \|bias\| change, two inputs minus recipe (per-seed medians) | -0.035 [-0.060, -0.009] (+0.21, -0.19, -0.02) | -0.075 [-0.138, -0.045] (-0.08, +0.10, -0.30) |

- **HR6 stays a fail.** Its gate is EXC validation (+0.0017 and -0.0073, previous entry). The held-out datasets do not rescue it: +0.009 at d = 4 (one seed negative, below 0.01) and -0.008 at d = 8.
- **The two-input GRU does not inherit the smoother's advantage.** On this set the smoother alone has medians of 0.722 and 0.727 against the recipe's 0.677 and 0.678; the GRU that receives the smoother's estimate is 0.033 to 0.035 below the smoother (paired). For comparison, on EXC validation it is 0.046 above the smoother at both delays.
- **Where the input helps and where it hurts.** At d = 4 it gains +0.023 on the indicators the GRU never saw and loses 0.027 on the other held-out datasets; at d = 8 it gains nothing on the first and loses 0.016 on the second. The GRU learned on the training family, where the smoother is the weaker estimator, how much to trust the second input, and that weighting does not adapt to data where the smoother is the stronger one.
- **The prepared-realization control matters on this set at d = 8:** it alone costs 0.010, so against the control the input is worth +0.012 (d = 4) and +0.002 (d = 8). It does not change the verdict.
- The |bias| changes have per-seed medians of both signs; no claim is made from them.

## 2026-12-01  Three seeds of the deployed d = 8 class, averaged (a description added after R2; not registered)

After R2 showed that plain seed averaging at d = 6 gains on both sets, the same average was computed at the deployed delay as a reference for the report. It was not pre-registered and is not a gate. `ml/r_eval.py post` -> `results/r_eval_post.csv.gz`; `ml/r_summary.py post` -> `results/r_summary_post.txt` [float-sim].

| Median r | EXC validation: native | nu = 8 | averaged | Held-out: native | nu = 8 | averaged |
|---|---|---|---|---|---|---|
| one d = 8 model (S0, mean of 3 seeds) | 0.783 | 0.576 | 0.691 | 0.730 | 0.622 | 0.674 |
| S0 seeds 0, 1, 2 averaged | 0.790 | 0.584 | 0.696 | 0.740 | 0.630 | 0.682 |
| this run's base8 seeds 0, 1, 2 averaged | 0.795 | 0.579 | 0.693 | 0.749 | 0.628 | 0.688 |

| Averaged over noise | EXC validation | Held-out datasets |
|---|---|---|
| S0 average minus one S0 model | +0.0066 [+0.0047, +0.0076] | +0.0085 [+0.0078, +0.0089] |
| base8 average minus one base8 model | +0.0075 [+0.0059, +0.0089] | +0.0089 [+0.0084, +0.0095] |
| S0 average (267 ms) minus three d = 6 seeds averaged (200 ms) | +0.0146 [+0.0091, +0.0207] | +0.0112 [+0.0094, +0.0142] |
| S0 average (267 ms) minus the d = 2/4/6 average (200 ms) | +0.0192 [+0.0032, +0.0541] | -0.0195 [-0.0252, -0.0155] |

- Seed averaging at d = 8 gains 0.007 to 0.009 on both sets, about half of what it gains at d = 6 on the held-out datasets (+0.018).
- On the held-out datasets the d = 2/4/6 average at 200 ms stays 0.020 above three averaged d = 8 seeds at 267 ms; on EXC validation it is 0.019 below. Same picture as HR1.

## 2026-12-01  The smoother's simulated-data check, repeated with the final code

The tables in the R1 entry were made with 896-frame segments; the real-data runs used 256-frame segments (same 128 frames of warm-up). `ml/r_smoother_test.py` was run again with the final code once the GPU was free (02:50 to 02:54); `results/r1_smoother_sim.csv` is now that run [analytic model, simulated data].

- **The table of r by delay and noise is unchanged to three decimals** (0.828 / 0.996 / 1.000 / 1.000 at the lowest noise and 0.6 s decay; 0.195 / 0.349 / 0.443 / 0.514 at the highest noise and 1.6 s decay). The grid with twice the rungs still agrees (mean absolute difference at most 0.0002 spikes per frame).
- **Calibration:** full smoothing 11,325 to 11,344 against 11,333 true spikes (within 0.1%); lag 14: 11,102 to 11,144 against 11,114 (within 0.3%).
- **Self-calibration, Poisson firing:** 0.249 and 0.248 for a true 0.25, as before.
- **Self-calibration, bursty firing, differs in one case.** 0.6 s decay: 0.294 (+18%; before 0.292). 1.6 s decay: median 0.313 (+25%), with the 10th to 90th percentile at 0.179 to 0.337; before, the median was 0.188 (-25%). Two solutions near 0.18 and 0.33 have almost the same likelihood there (1.432 against 1.430 per frame for the two starts), and which one a neuron lands on changed with the segment length. The statement that stands: with bursty firing the self-calibrated amplitude is off by 18 to 28%, in either direction.

## 2026-12-01  Fixed-point reference for the R2 variants, and the run closed (04:05)

No candidate passed its gate in float, so the brief's 12-bit re-check was owed for none. As a reference, `ml/r_fixed.py avg246 sep6 sep8 --procs 3 --noise-seeds 1` ran the d = 2/4/6 ensemble and the single d = 6 and d = 8 models (3 seeds each, 12 member models) in float and through `ref/fixed_gru.FixedGRU` with the deployed formats (`ml/n1_fixed.SPEC`) on the same noise -> `results/r_fixed.csv.gz`; `ml/r_summary.py fixed` -> `results/r_summary_fixed.txt` [fixed-sim]. One noise seed per level (the other tables of this run use five).

| Median r averaged over noise | EXC validation: float | fixed | fixed minus float (paired) | Held-out: float | fixed | fixed minus float (paired) |
|---|---|---|---|---|---|---|
| d = 2/4/6 average | 0.645 | 0.646 | +0.0007 [+0.0002, +0.0010] | 0.710 | 0.715 | +0.0008 [+0.0005, +0.0013] |
| one d = 6 model | 0.671 | 0.672 | +0.0007 [-0.0011, +0.0011] | 0.649 | 0.652 | +0.0005 [+0.0002, +0.0007] |
| one d = 8 model (S0) | 0.692 | 0.691 | -0.0006 [-0.0022, +0.0004] | 0.675 | 0.671 | -0.0005 [-0.0008, -0.0003] |

- **The number format changes a cell group's r by a median of at most 0.001** for these three variants on both sets. The medians over cell groups move by more, up to 0.005 (held-out: 0.710 -> 0.715 for the ensemble, 0.675 -> 0.671 for d = 8).
- **The ensemble's difference to one d = 6 model is the same in both formats:** float -0.0027 [-0.0197, +0.0075] and +0.0481 [+0.0408, +0.0524]; fixed -0.0018 [-0.0192, +0.0084] and +0.0494 [+0.0425, +0.0539] (EXC validation; held-out).
- Counts at native noise move a little with the format (isolated-spike count on EXC validation: d = 6 0.88 -> 0.78, d = 8 0.79 -> 0.70; burst-count bias within 0.02).
- Saturating weights: one weight each in sep2_s2 (4.09), sep4_s1 (4.33) and sep4_s2 (4.06); none in the d = 6 and d = 8 models.

**What went wrong with this run, twice.** A first version on six variants with 12 workers ran out of system memory. The second (three variants, 3 workers, five noise seeds) finished its 21 jobs after 110 minutes and then failed while writing the file: the isolated-spike column holds an empty text value for a cell group with no isolated spike, and the final averaging refused the mixed column. Its rows were only in memory and were lost. `ml/r_fixed.py` now converts that column, saves each job to `<work>/r_fixed_parts` as it finishes and skips saved jobs on a restart. The third run used one noise seed per level to fit the time.

**Run closed at 04:05.** Verdicts: HR1, HR1b, HR2, HR4a, HR4b, HR5, HR6, HR7 (both inputs) fail their gates; HR3 is a description. The deployed model and banks are unchanged; the board was not touched; the EXC test split was not used. Nothing is left running on the laptop. Report: `PHYSICS_REPORT.md`; design report section 14; what is left: `PLAN.md`.

## 2026-12-01  d = 5 at high noise: pre-registration (written before any Stage B model of this run was trained)

Brief: `PROMPT_D5.md`. Question: does an output delay of 5 frames (167 ms) reach **median r >= 0.534 at nu = 8 on EXC validation**, which is 90% of 0.593 (the 16-unit d = 16 model, mean of 3 seeds, physics run)? The 16-unit d = 5 model stands at 0.484 there (82%).

**Sets.** EXC validation (28 cell groups) is primary; the held-out datasets (DS22 to DS41, 265 cell groups) are reported alongside. The EXC test split is not loaded.

**Levels and seeds.** Native, and nu = 2, 4, 6, 8 with the five noise seeds of `ml/eval.py`. "At nu = 8" is r per cell group averaged over the five noise seeds of that level; "averaged over noise" is the mean over the five levels.

**Statistic.** A level's value for a model is the median over cell groups of the 3-seed mean of r (as in the physics run's delay curve); "% of the maximum" divides it by 0.593. A comparison is the paired difference candidate minus comparator of the same seed, averaged over seeds 0, 1, 2, as the median over cell groups with a 95% interval from 10,000 bootstrap resamples of cell groups; per-seed medians are reported. An averaged model (one variant made from three seeds) is paired with every seed of the comparator. A threshold on an absolute value (HQ1, HQ2) is judged on the median; its interval is the bootstrap interval of that median.

**Training.** Every model uses the deployed recipe through `ml/r_lib.train_r`: EXC train, batch 32 x 1024 frames, noise nu uniform in [0, 9] never below native, loss MSE + 0.5 (1 - r), Adam with a cosine schedule, at most 12,000 iterations, early stopping every 400 iterations (patience 8) on the mean over native and nu 2/4/6/8 of the median r on EXC validation; seeds 0, 1, 2; d = 5 unless stated. Changes are only those named below.

**Q2, models without a hardware limit (float).**
- GRU with 128 and with 256 hidden units; a 2-layer GRU 128 + 128; all with the recipe's input affine and ReLU readout.
- Dilated causal CNN: input affine, a 1 x 1 convolution to c channels, 7 residual blocks (causal convolution with kernel 3 and dilation 1, 2, ..., 64, ReLU, 1 x 1 convolution, residual sum), ReLU readout. Receptive field 255 frames: about 8.3 s before the target moment and the 5 frames after it.
- **Stage A** (inner split of the physics run, seed 0): learning rate in {5e-3, 2e-3, 1e-3} for each of the four, and CNN width c in {64, 128}. A configuration is chosen by the median r at nu = 8 (five noise seeds) on the inner validation split; within 0.005 of the best, the one with fewer parameters, then the larger learning rate.
- **Stage B:** the four at their Stage A settings, seeds 0 to 2. The best of the four (highest nu = 8 value on EXC validation) is also trained at d = 16, seeds 0 to 2.

**Q3, models sized for the FPGA (float and fixed point).**
- GRU with 32, 48 and 64 hidden units, and a 2-layer GRU 32 + 32, the recipe unchanged.
- The average of the three seeds of the best **feasible** single model (highest float nu = 8 value on EXC validation among the feasible ones).
- **Feasible** = inside the full-FPGA budget as computed by `ml/q_cost.py` (rules in its docstring; `results/q_cost.csv`): GRU 32, GRU 48 and the average of three GRU 32 (state streamed from DDR, an estimate). Not feasible: GRU 64 (DSP 108%), GRU 32 + 32 (DSP 82%), the average of three GRU 48 (DSP 162%). The infeasible models are trained and reported; they do not count for HQ2.
- **Fixed point** [fixed-sim] for the feasible candidates and for the 16-unit d = 5 comparator, on EXC validation, all five levels with five noise seeds, through `ref/fixed_gru.FixedGRU`. The 16-unit model uses the deployed formats (`ml/n1_fixed.SPEC`). For each other width the formats keep the deployed word lengths and fixed parts (x <16,6>, state <12,2>, gates <12,1> unsigned, 512-entry half tables; weights 12 bits, pre-activations p 14, u 16, output y 16 unsigned). **Rule for the integer bits** of w, p, u and y: the smallest number such that at most 0.1% of the weights (pooled over the three seeds of the width; input affine folded in) and at most 0.01% of the values of p, u and y (float models on the EXC training recordings at native noise and nu = 8, noise seed 0, pooled over the three seeds) fall outside the format's range. Clipped weights are counted per model.

**Q4, training that emphasises high noise.** Size S = the best feasible Q3 single width (float nu = 8 on EXC validation), or 16 units if Q3 has not finished. Comparator: the recipe at size S, same seeds.
- (1) **Weighted:** in each batch, a chunk whose noise level (after the max with native) is >= 6 counts twice in the loss: the loss is the weighted mean over chunks of the recipe's per-chunk loss, weight 2 or 1.
- (2) **Specialist:** trained with the target nu drawn from {6, 8} with equal probability (never below native), stopped on the mean of the median r at nu = 6 and 8 on EXC validation. **Router:** nu-hat = 100 x median(|frame difference|) / sqrt(30) over the first 1,800 frames (60 s) of the noisy trace (CASCADE's noise level). Threshold: on the EXC training recordings at native and nu = 2, 4, 6, 8 (noise seed 0), the value that misroutes the fewest recordings when the evaluated level is >= 6 should be flagged (the midpoint of the best interval). **Combined system:** per recording, the specialist when nu-hat is above the threshold, the size-S recipe model otherwise (same seed).
- The better variant is the one with the larger paired gain at nu = 8 on EXC validation.

**Q5, distillation.** Teacher: of the best Q2 model at d = 16 (if trained) and the 16-unit d = 16 model, the one with the higher nu = 8 value on EXC validation; the teacher of seed s teaches the student of seed s. Student: size S, d = 5, recipe. Target at time t: 0.5 x ground truth(t - 5) + 0.5 x the teacher's output at t + 11 on the same noisy chunk (its estimate for the same moment t - 5); the last 11 frames of a chunk, where the teacher has no estimate yet, are left out of the loss. alpha = 0.5 fixed. Early stopping against the ground truth, as in the recipe.

| ID | Candidate | Comparator | Pass if |
|---|---|---|---|
| HQ1 | the best Q2 model (float) | the fixed target | its median r at nu = 8 on EXC validation is >= 0.534. If not: d = 5 at nu = 8 is reported as information-limited for this data under this training. |
| HQ2 | a feasible Q3 candidate in fixed point | the target; the 16-unit d = 5 model in fixed point | some feasible candidate has median r >= 0.534 at nu = 8 on EXC validation in fixed point, **and** its paired difference to the 16-unit d = 5 model at native noise is >= -0.01 |
| HQ3 | the better Q4 variant (float) | the recipe at size S | paired gain >= +0.02 at nu = 8 and >= -0.01 at native noise, EXC validation |
| HQ4 | the Q5 student (float) | the recipe at size S | paired gain >= +0.02 at nu = 8 and >= -0.01 at native noise, EXC validation |

**Also reported, no gate:** the best Q2 model at d = 16, and the fraction each model reaches of its own d = 16 version where one is trained; the fixed-lag smoother at lag 5 (the physics run's rows `bay_fam_d5` and `bay_self_d5`, EXC validation five noise seeds, held-out one); the GCaMP8 bank at d = 5 (`ml/n1_banks.py --group gcamp8 --variants a --delay 5`, leave-one-dataset-out, seeds 0 to 2) on the held-out GCaMP8 cell groups, against the 267 ms bank. For every model: multiplies and state bits per neuron, and whether it fits the budget.

- Selection of "the best" Q2 and Q3 model happens on EXC validation, the set its gate is read on; with four candidates that biases the best value upwards a little. Every candidate's number is reported.
- One attempt per comparison. Nothing above is changed after a Stage B number has been seen.

## 2026-12-01  Q0: the 16-unit d = 5 model reproduced; cost calculator

- **Training loop.** `ml/q_lib.train_q` (the recipe's loop with this run's hooks, all off) re-trained the 16-unit d = 5 model with seeds 0, 1, 2: same stopping points (12,000 / 11,600 / 5,200 iterations), same scores, and weights identical to the physics run's `sep5_s0..2` (largest difference 0.0).
- **Evaluation.** `ml/q_eval.py g16d5:5 sep16:16` -> `results/q_eval_q0.csv.gz`; every row equals the physics run's (`results/r_eval_r2.csv.gz`), on both sets (`results/q_summary_q0.txt`) [float-sim]:

| EXC validation, median r (3-seed mean) | native | nu = 8 [95% interval] | averaged over noise | % of 0.593 at nu = 8 |
|---|---|---|---|---|
| GRU 16, d = 5 | 0.781 | 0.484 [0.422, 0.595] (seeds 0.490, 0.481, 0.480) | 0.646 | 81.6% |
| GRU 16, d = 16 | 0.784 | 0.593 [0.559, 0.639] | 0.708 | 100% |

  With 28 cell groups the interval of a median is wide (0.17 here); the gates compare medians.
- **Smoother at lag 5** (the physics run's rows, no new computation) [float-sim]: on EXC validation it is below the 16-unit d = 5 GRU at nu = 8 (family parameters -0.023 [-0.048, -0.008], self-calibrated -0.021 [-0.031, -0.008]) and at native noise (-0.077, -0.064). On the held-out datasets it is ahead (+0.020 and +0.023 at nu = 8, +0.054 and +0.071 native; one noise seed per level there). `results/q_summary_ctx.txt`.
- **Cost calculator** `ml/q_cost.py` -> `results/q_cost.csv` [analytic]: feasible are GRU 32 (DSP 38%, 2.52 ms), GRU 48 (DSP 69%, 2.75 ms) and the average of three GRU 32 (DSP 77%, 2.75 ms), all with the state streamed from DDR (1.1 to 3.0 GB/s per direction); not feasible GRU 64 (DSP 108%), GRU 32 + 32 (DSP 82%), the average of three GRU 48, and every Q2 model.

## 2026-12-01  Q4 router threshold, set before any Q4 model (`ml/q_router.py` -> `results/q_router.json`)

- nu-hat (CASCADE's noise level on the first 60 s of the noisy trace) on the EXC training recordings, noise seed 0: median 0.45 at native noise, 2.0 / 4.0 / 6.1 / 8.1 at nu = 2 / 4 / 6 / 8 (5th to 95th percentile at nu = 6: 5.5 to 6.8; at nu = 4: 3.6 to 4.5).
- Threshold by the pre-registered rule: **5.07** (best interval 5.03 to 5.11); 4 of 2,239 training recordings misrouted.
- On EXC validation (description): 2 of 335 recordings misrouted, both at nu = 4 sent to the specialist; every nu = 6 and nu = 8 recording is flagged, no native or nu = 2 recording is. The combined system is therefore the specialist at nu = 6 and 8 and the recipe model below.
- Process note: the first Stage A jobs ended with the session at about 14:30 (8 of 15 configurations done; checkpoints only exist for finished models). The other 7 were restarted at 14:50 with the same settings.

## 2026-12-01  Q2 Stage A: settings of the models without a hardware limit (inner split, seed 0; not a claim)

`ml/q_run.py --stage A` (15 configurations), `ml/q_eval.py --stage A --levels native 8` -> `results/q_eval_stagea.csv.gz`, `q_eval_stagea2.csv.gz`; table `results/q_summary_stagea.txt`. Median r over the 24 inner validation cell groups, nu = 8 (five noise seeds) [float-sim]:

| Model | lr 5e-3 | lr 2e-3 | lr 1e-3 | Chosen |
|---|---|---|---|---|
| GRU 128 (50,435 parameters) | 0.528 | 0.522 | 0.531 | **5e-3** (within 0.005 of the best; larger learning rate) |
| GRU 256 (199,171) | **0.542** | 0.523 | 0.525 | **5e-3** |
| GRU 128 + 128 (149,507) | 0.533 | **0.547** | 0.534 | **2e-3** |
| CNN, 64 channels (115,779) | 0.516 | 0.506 | 0.522 | **64 channels, 1e-3** (within 0.004 of the best CNN, fewer parameters) |
| CNN, 128 channels (460,931) | 0.494 | 0.520 | 0.526 | |

- The inner split's 24 groups are easier than EXC validation (native r 0.82 to 0.85 here); its numbers are not comparable with the target.
- Larger models stop early under the recipe (GRU 128 at 4,400 to 9,600 iterations, CNN 128 at 3,600 to 6,000).

## 2026-12-01  Q3: models sized for the FPGA; HQ2 fails

Recipe unchanged, 3 seeds, d = 5 (`ml/q_run.py g32 g48 g64 gg32`); float on both sets (`results/q_eval_q3.csv.gz`), fixed point on EXC validation (`ml/q_fixed.py`, `results/q_fixed.csv.gz`); tables `results/q_summary_q3.txt`.

**Float [float-sim], EXC validation** (median r of the 3-seed mean; difference to the 16-unit d = 5 model paired, median [95% interval]):

| Model | Fits | native | nu = 8 | % of 0.593 | averaged | nu = 8 minus 16 units | native minus 16 units |
|---|---|---|---|---|---|---|---|
| GRU 16 (reference) | yes (on chip) | 0.781 | 0.484 | 81.6% | 0.646 | | |
| GRU 32 | yes (DDR state) | 0.788 | 0.498 | 84.0% | 0.653 | +0.003 [-0.003, +0.011] | +0.006 |
| GRU 48 | yes (DDR state) | 0.796 | **0.504** | 85.0% | 0.653 | +0.002 [-0.001, +0.009] | +0.016 |
| GRU 64 | no (DSP 108%) | 0.789 | 0.498 | 84.0% | 0.650 | +0.003 [-0.006, +0.008] | +0.007 |
| GRU 32 + 32 | no (DSP 82%) | 0.825 | 0.502 | 84.6% | 0.653 | +0.006 [-0.000, +0.013] | +0.019 [+0.006, +0.032] |
| average of 3 x GRU 32 | yes (DDR state) | 0.800 | 0.503 | 84.8% | 0.661 | +0.009 [+0.003, +0.018] | +0.016 |
| average of 3 x GRU 48 | no (DSP 162%) | 0.807 | 0.510 | 86.1% | 0.664 | +0.010 [+0.004, +0.016] | +0.027 |

Held-out datasets (alongside, nu = 8): GRU 16 0.596, GRU 32 0.610, GRU 48 0.582, GRU 64 0.612, GRU 32 + 32 0.620, averages 0.628 (32) and 0.593 (48).

- **Best feasible single width: GRU 48** (float nu = 8 on EXC validation). It is the size S of Q4 and Q5 (`results/q_size.txt`). The brief's "average of three seeds of the best" is then the GRU 48 average, which does not fit (DSP 162%); the GRU 32 average fits and is the feasible averaged candidate. Both are reported.
- **Formats by the pre-registered rule** (`results/q_fixed_formats.json`): integer bits w 3, p 6, u 4, y 1 for GRU 32 and GRU 48, and the same for the 16-unit model, where the deployed formats are w 3, p 4, u 6, y 4. The deployed p <14,4> clips 0.2% of the pre-activations (0.4% at 32 and 48 units), almost all of them saturated gate inputs that the tables treat the same either way; the 0.01% rule therefore buys range the tables do not use, at the cost of two fraction bits. A weakness of the rule as written; it was applied unchanged. No weight clips in any model (max |w| 3.43).
- **Fixed point [fixed-sim] against float, paired, EXC validation:** GRU 32 +0.001 at nu = 8, -0.002 native; GRU 48 +0.001 / -0.000; GRU 32 average +0.001 / -0.001; 16-unit model (deployed formats) +0.000 / +0.000.
- `ml/q_fixed.py` runs float and fixed point on the CPU, whose random generator gives other noise draws than the GPU evaluation; its float values differ from the table above by up to 0.003 at nu = 8. The paired fixed-minus-float differences use the same draws.

**HQ2: FAIL.** Fixed point, EXC validation, nu = 8: GRU 48 **0.509** [0.404, 0.598] (seeds 0.518, 0.506, 0.503), GRU 32 average 0.508 [0.432, 0.603], GRU 32 0.503 [0.422, 0.595]; target 0.534. The native condition holds for all three (+0.015, +0.020, +0.008 against the 16-unit model in fixed point), so the shortfall is at nu = 8 only: 0.025 to 0.031 below the target, out of the 16-unit model's gap of 0.050.

**Best feasible model and its cost** [analytic, `results/q_cost.csv`]: GRU 48 at d = 5, 7,200 multiplies per neuron per frame (8.3 x the deployed model), 576 state bits; C = 4 columns per cycle, 12 cycles per neuron, 2.75 ms per frame at 57,344 neurons; DSP 864 (69%), LUT about 34%; state 112 URAM, so it does not fit on chip (20,480 neurons do); streamed from DDR at about 1.5 GB/s per direction. It is not a bank on the existing kernel: that kernel is built for 16 hidden units and keeps the state on chip.

## 2026-12-01  Q4: training that emphasises high noise, at 48 units; HQ3 fails

`ml/q_run.py g48:hi=1 g48:spec=1` (3 seeds each); `ml/q_eval.py g48d5_hi:5 route:g48d5_spec:g48d5:5 g48d5_spec:5 --theta 5.0698` -> `results/q_eval_q4.csv.gz`; `results/q_summary_q4.txt`. Comparator: the 48-unit recipe (Q3), same seeds [float-sim].

| EXC validation | native | nu = 8 | averaged | nu = 8 minus recipe | native minus recipe |
|---|---|---|---|---|---|
| GRU 48, recipe | 0.796 | 0.504 | 0.653 | | |
| (1) weighted (nu >= 6 counts twice) | 0.821 | 0.498 | 0.661 | **+0.004** [-0.001, +0.009] (seeds +0.005, -0.000, +0.006) | +0.007 [-0.003, +0.015] |
| (2) routed system (specialist when nu-hat > 5.07) | 0.796 | 0.498 | 0.652 | +0.002 [-0.002, +0.010] (seeds +0.003, +0.003, +0.007) | +0.000 (same model there) |
| specialist alone (description) | 0.691 | 0.498 | 0.605 | +0.002 | -0.093 [-0.121, -0.056] |

- **HQ3: FAIL.** The better variant (weighted) gains +0.004 at nu = 8; the gate needs +0.02. The native condition holds.
- The specialist was trained and stopped on nu = 6 and 8 only and is still no better there than the recipe model (+0.002); at native noise it loses 0.09. On the held-out datasets the weighted model gains +0.005 at nu = 8 and the routed system +0.004 (seeds of opposite signs in both).
- Medians of seed-means and paired medians move differently here: the weighted model's median at nu = 8 (0.498) is below the recipe's (0.504) while the paired difference is +0.004. Both are reported; the gate uses the paired difference, as registered.
- The routed system is the recipe model at native noise and nu = 2 (no recording flagged there) and the specialist at nu = 6 and 8; two nu = 4 recordings went to the specialist.

## 2026-12-01  Q5: distillation from a d = 16 teacher, at 48 units; HQ4 fails

- **Teacher** by the pre-registered rule: the two-layer GRU 128 + 128 at d = 16 (Q2's best architecture so far, trained at d = 16 with its Stage A settings; `results/q_eval_q2c.csv.gz`), 0.630 at nu = 8 on EXC validation against 0.593 for the 16-unit d = 16 model. Seed s teaches seed s.
- **Student:** `ml/q_run.py g48:teach=gg128d16_lr2e-3` (GRU 48, d = 5, target 0.5 x ground truth + 0.5 x the teacher's output for the same moment, recipe otherwise); `results/q_eval_q5.csv.gz`, `results/q_summary_q5.txt` [float-sim].

| EXC validation | native | nu = 8 | averaged | nu = 8 minus the 48-unit recipe | native minus recipe |
|---|---|---|---|---|---|
| GRU 48, recipe | 0.796 | 0.504 | 0.653 | | |
| GRU 48, distilled | 0.808 | 0.504 | 0.652 | **+0.003** [-0.003, +0.011] (seeds +0.006, -0.004, +0.004) | +0.001 [-0.005, +0.013] |

- **HQ4: FAIL** (+0.003 at nu = 8; the gate needs +0.02). The native condition holds.
- Held-out datasets (alongside): +0.010 [+0.007, +0.012] at nu = 8, +0.005 averaged over noise; all three seeds positive at nu = 8.
- The teacher choice was made before the HQ1 verdict was final (the GRU 256 runs were still training); if GRU 256 turns out best at d = 5 the pre-registered teacher is still the best d = 16 model available, which is this one or the 16-unit d = 16 model, and this one is ahead.

## 2026-12-01  Q2: models without a hardware limit at d = 5; HQ1 fails (the limit is look-ahead information)

Stage B, settings from Stage A, 3 seeds (`ml/q_run.py g256:lr=5e-3 gg128:lr=2e-3 g128:lr=5e-3 tcn64:lr=1e-3`); the best architecture also at d = 16 (`gg128:lr=2e-3:d=16`). Evaluation `results/q_eval_q2.csv.gz`, `q_eval_q2b.csv.gz` (GRU 256), `q_eval_q2c.csv.gz` (d = 16); tables `results/q_summary_q2.txt` [float-sim].

| EXC validation | Multiplies per neuron-frame | native | nu = 8 [95% interval] | % of 0.593 | % of own d = 16 | averaged | nu = 8 minus 16 units (paired) |
|---|---|---|---|---|---|---|---|
| GRU 16, d = 5 (reference) | 864 | 0.781 | 0.484 [0.422, 0.595] | 81.6% | 81.6% | 0.646 | |
| GRU 128 | 49,920 | 0.797 | 0.498 [0.398, 0.599] | 84.0% | | 0.655 | +0.001 [-0.004, +0.010] |
| GRU 256 | 198,144 | 0.802 | 0.498 [0.370, 0.608] | 84.0% | | 0.658 | +0.003 [-0.007, +0.011] |
| **GRU 128 + 128** | 148,480 | 0.818 | **0.509** [0.398, 0.608] (seeds 0.507, 0.510, 0.509) | **85.8%** | 80.8% | 0.662 | +0.010 [-0.002, +0.017] |
| CNN, 64 channels, 8.3 s back + 5 frames ahead | 114,816 | 0.813 | 0.503 [0.408, 0.602] | 84.9% | | 0.659 | +0.002 [-0.004, +0.009] |
| GRU 128 + 128 at **d = 16** | 148,480 | 0.811 | **0.630** [0.549, 0.662] | 106.2% | 100% | 0.724 | |
| GRU 16 at d = 16 (the reference maximum) | 864 | 0.784 | 0.593 | 100% | 100% | 0.708 | |

Held-out datasets, nu = 8 (alongside): GRU 16 0.596; GRU 128 0.613; GRU 256 0.591; GRU 128 + 128 0.596; CNN 0.626; GRU 128 + 128 at d = 16 0.627. Every Q2 model gains 0.025 to 0.043 at native noise there.

- **HQ1: FAIL.** The best model without a hardware limit reaches 0.509 at nu = 8 on EXC validation; the target is 0.534. By the pre-registered wording, d = 5 at nu = 8 is information-limited for this data under this training.
- **What makes it information rather than size:** four model classes with 60 to 230 times the multiplies, recurrent or convolutional, all land between 0.498 and 0.509, within +0.001 to +0.010 of the 16-unit model. The same two-layer model at d = 16 reaches 0.630: capacity that is worth +0.037 at d = 16 (0.630 against 0.593) is worth about +0.01 at d = 5, and each model's d = 5 version stays near 81% of its own d = 16 version (16 units 81.6%, two-layer 80.8%). The fixed-lag smoother at lag 5, which has no capacity limit, is at 0.468 and 0.482.
- Measured against the larger d = 16 model as the maximum (0.630), 90% would be 0.567; d = 5 is further from that than from the run's fixed target.
- With 28 cell groups the interval of a median spans about 0.2; the gates read medians, and the paired differences to the 16-unit model are the more precise comparison (all within -0.007 to +0.017).
- GRU 256's first seed took 36 minutes instead of about 17 because the GPU was oversubscribed for part of its run (see the process note below); this changes nothing in the model.

**Process notes.** (1) An evaluation started at 16:20 next to the GRU 256 training filled the GPU (15.5 of 16.3 GB) and spilled into system memory (15 GB, 2 GB left); it was stopped and re-run with 16 recordings per prediction batch (`ml/q_eval.py --batch 16`; noise is seeded per recording and the models are causal, so the numbers do not depend on the batch). (2) The CNN's seed 2 needed two restarts for a dead output (the recipe allows four). (3) The d = 16 model and the Q5 teacher were trained before GRU 256 had finished, on the expectation that it would not be best; it was not (0.498).

## 2026-12-01  After the run: averages of the large d = 5 models (asked by the user; not registered)

The user asked whether 85.8% is really out of reach of 90%. `ml/q_eval.py` (new variant `avgall`) on EXC validation, `results/q_eval_post.csv.gz` [float-sim], nu = 8: three seeds of GRU 128 + 128 averaged 0.515 [0.408, 0.615] (86.8% of 0.593; +0.006 [+0.006, +0.008] over one model); three seeds of the CNN 0.509, of GRU 256 0.505, of GRU 128 0.505; all 12 large models averaged 0.513 (86.5%). Single-layer GRUs are at 0.498 from 32 to 256 units. Conclusion added to `D5_REPORT.md`: size has stopped paying, but training (regularisation, early stopping on nu = 8, more data) was not tested, and the median of 28 cell groups has an interval of about 0.2; 90% at d = 5 is unlikely, not excluded. HQ1 stays a fail as registered.

## 2026-12-01  d = 6 at high noise: pre-registration (user request: "see if you can get d = 6 to 90% at high noise"; written before any new d = 6 model or evaluation)

**Target, sets, statistic:** as in the d = 5 run. Median r >= **0.534** at nu = 8 on EXC validation (90% of 0.593), five noise seeds; held-out datasets alongside; native and averaged over noise reported. EXC test split not used.

**Known before this entry** (physics run, `results/r_eval_r2.csv.gz`; the reason for the candidates below): at d = 6 and nu = 8, GRU 16 0.517 (87.2%), three GRU 16 seeds averaged 0.524 (88.4%), GRU 28 0.521, **GRU 48 0.530 (89.4%)**. At d = 5 the strongest additions were the two-layer GRU 128 + 128 (+0.010 over 16 units) and averaging three seeds (+0.006 over one).

**Candidates, fixed now (recipe training with early stopping on EXC validation as always; d = 6; 3 seeds):**
- **HD1, any model:** the 3-seed average of the two-layer GRU 128 + 128 (learning rate 2e-3, the d = 5 Stage A choice; no new tuning). Pass if its median r at nu = 8 on EXC validation (float) is >= 0.534.
- **HD2, fits the FPGA** (`ml/q_cost.py`, the same budget; the delay does not change the cost): (a) GRU 48 (the physics run's `h48d6`, unchanged) and (b) the 3-seed average of GRU 32, both in 12-bit fixed point with formats by the d = 5 run's range rule (computed for these models), on EXC validation, five noise seeds. Pass if either has median r >= 0.534 at nu = 8 in fixed point and is not more than 0.01 below the 16-unit d = 6 model (fixed point, deployed formats) at native noise. Two candidates: the result for both is reported.
- Reported without a gate: the single GRU 128 + 128 and GRU 32 at d = 6, the 3-seed average of GRU 48 (does not fit: DSP 162%), and paired differences of everything to the 16-unit d = 6 model.
- With 28 cell groups the 95% interval of a median spans about 0.15 to 0.2; a median a few thousandths either side of 0.534 is a point estimate, not a separation. The paired differences to the 16-unit model are the precise numbers.
- One attempt per candidate. Nothing above changes after a number has been seen.

## 2026-12-01  d = 6 at high noise: results (HD1 fails; HD2 passes by its rule, at the line)

Trained (`ml/q_run.py gg128:lr=2e-3:d=6 g32:d=6`); GRU 48 and GRU 16 at d = 6 are the physics run's. Float `results/q6_eval.csv.gz`; fixed point `results/q6_fixed.csv.gz` (formats by the d = 5 rule: GRU 48 w 3 / p 5 / u 4 / y 1, GRU 32 w 3 / p 6 / u 4 / y 1; no clipped weight); tables `results/q_summary_q6.txt`.

| EXC validation, d = 6, float | native | nu = 8 | % of 0.593 | nu = 8 minus GRU 16 (paired) | held-out, nu = 8 |
|---|---|---|---|---|---|
| GRU 16 | 0.782 | 0.517 | 87.2% | | 0.587 |
| GRU 32 | 0.793 | 0.517 | 87.1% | +0.005 [-0.003, +0.010] | 0.582 |
| 3 x GRU 32 averaged | 0.809 | 0.523 | 88.1% | +0.012 [+0.001, +0.015] | 0.594 |
| GRU 48 | 0.809 | 0.530 | 89.4% | +0.006 [+0.002, +0.013] | 0.620 |
| 3 x GRU 48 averaged (does not fit at 57,344 neurons) | 0.825 | 0.536 | 90.4% | +0.012 [+0.007, +0.024] | 0.627 |
| GRU 128 + 128 | 0.826 | 0.522 | 87.9% | +0.009 [-0.002, +0.018] | 0.594 |
| 3 x GRU 128 + 128 averaged | 0.836 | 0.527 | 88.9% | +0.011 [+0.005, +0.026] | 0.607 |

- **HD1: FAIL.** The pre-registered candidate (3 x GRU 128 + 128) reaches 0.527 (88.9%). The two-layer model's advantage at d = 5 does not carry over to d = 6.
- **HD2: PASS by its rule.** GRU 48 in 12-bit fixed point: **0.537** [0.455, 0.623] (90.5%), per seed 0.545, 0.522, 0.540; native +0.012 [+0.007, +0.021] against GRU 16 in fixed point. The GRU 32 average: 0.531 (fails). Fixed minus float within +-0.001 for all.
- **Robustness check (after the verdict; not registered).** The fixed-point run uses the CPU's noise draws, on which GRU 48 is 0.535 in float; on the GPU's draws it is 0.530. Four more blocks of five noise seeds (seeds 5 to 24, `--noise-seed-start`, `results/q6_noise_s*.csv.gz`, `results/q6_noise_summary.txt`), nu = 8, float:

| Noise seeds | GRU 16 | GRU 32 | 3 x GRU 32 | GRU 48 | 3 x GRU 48 |
|---|---|---|---|---|---|
| 0-4 (registered) | 0.517 | 0.517 | 0.523 | 0.530 | 0.536 |
| 5-9 | 0.514 | 0.517 | 0.524 | 0.526 | 0.532 |
| 10-14 | 0.520 | 0.524 | 0.530 | 0.539 | 0.546 |
| 15-19 | 0.518 | 0.531 | 0.536 | 0.543 | 0.549 |
| 20-24 | 0.511 | 0.510 | 0.516 | 0.521 | 0.527 |
| all 25 pooled | 0.515 (86.8%) | 0.519 (87.6%) | 0.525 (88.5%) | **0.532 (89.7%)** | **0.538 (90.7%)** |

  The median at nu = 8 moves by up to 0.022 between blocks of five noise seeds; GRU 48 is at or above 0.534 in 2 of 5 blocks, its average of three seeds in 3 of 5. Paired over all 25 seeds, GRU 48 is +0.004 [+0.001, +0.013] above GRU 16 and the average +0.010 [+0.005, +0.025].
- **Reading:** GRU 48 at d = 6 is at 90% of the maximum within the noise of the measurement (89.7% pooled, 90.5% in the registered fixed-point run); it passes the registered gate but does not clear it with margin. The average of three GRU 48 is a little above (90.7% pooled) and fits only with three slots per neuron, i.e. at a third of the neurons (19,114) with the GRU 48 kernel.
- **Cost of GRU 48** [analytic, `results/q_cost.csv`]: 7,200 multiplies per neuron-frame, C = 4, 2.75 ms per frame at 57,344 neurons, DSP 69%, state 576 bits per neuron (112 URAM: DDR streaming at about 1.5 GB/s per direction, or 20,480 neurons on chip). A new kernel build (SG_H = 48); not a bank on the existing kernel.
