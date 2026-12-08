# Physics and Bayesian run: which of these ideas work in general?

Run of 2026-11-30 23:07 to 2026-12-01 04:05 (`PROMPT_PHYSICS.md`, milestones R0 to R6). Offline and algorithm-only: no board work, no change to the deployed model or banks, the EXC test split not used. The record is in `EXPERIMENTS.md` (entries from "Physics and Bayesian run" on), the decisions in `PLAN.md`.

Every number below is [float-sim] unless it says otherwise (the one [fixed-sim] table is in section 7): floating-point models on EXC validation (28 cell groups) and on the held-out datasets (DS22 to DS41, 265 cell groups), at native noise and at ν = 2, 4, 6, 8 with five noise seeds. "Averaged over noise" is the mean over those five levels. A difference is the median over cell groups of the paired difference (candidate minus comparator, same seed, mean of 3 seeds), with a 95% interval from 10,000 bootstrap resamples of cell groups.

## 1. One line per hypothesis

| ID | Question | Verdict | Key number |
|---|---|---|---|
| HR1 | Does mixing delays matter, beyond averaging? | **Fail** | d = 2/4/6 average against three averaged d = 6 seeds: **+0.029** on the held-out datasets, **-0.016** on EXC validation (needs +0.01 on both) |
| HR1b | Do more, closer-spaced delays help? | **Fail** | five delays against three: +0.001 on both sets with equal weights; +0.009 and -0.004 with weights proportional to the delay |
| HR2 | Is the ensemble's gain really capacity? | **Fail** | one 28-unit model against the d = 2/4/6 average: +0.009 on EXC validation, **-0.014** on the held-out datasets (limit -0.005) |
| HR3 | Where does a Bayesian smoother stand? | Description | at 267 ms the GRU leads by 0.05 to 0.06 on EXC validation; **on the held-out datasets the smoother leads by 0.03**, and by 0.05 to 0.08 on the indicators the GRU never saw |
| HR4 | Does photon-like training noise help? | **Fail**, both forms | the current (already photon-like) noise against constant noise: +0.001 at ν = 4 to 8; the shot-plus-read mixture against the current noise: -0.001 (each needs +0.01) |
| HR5 | Does a physics-consistency loss help generalization? | **Fail** | -0.002 on the held-out datasets (needs +0.01) |
| HR6 | Does a Bayesian input help the GRU? | **Fail** | EXC validation: +0.002 at d = 4, -0.007 at d = 8 (needs +0.01 at either); on the held-out datasets +0.009 and -0.008, and 0.03 below the smoother alone |
| HR7 | Does information outside ΔF/F help counting? | **Fail**, both inputs | burst-count bias magnitude against the ΔF/F-only model: F₀ input 12% larger, neuropil input 11% smaller (needs 25% smaller); yet F₀ does predict the spike size (ρ = -0.5 to -0.9 per dataset) |

**In one paragraph.** No idea passed its pre-registered gate. Three things were learned that hold beyond one comparison. (1) Averaging GRUs at different delays is a real gain only on datasets unlike the training set (+0.048 over one model there, of which +0.018 is plain averaging); on the training family it is no better than one model once noise is added. (2) A model-based smoother that calibrates itself to each trace beats the generalist GRU on indicators the GRU has never seen (+0.05 to +0.08) and loses to it on indicators it has seen (-0.01 to -0.06); a bank trained on the indicator still beats both. (3) Physics put into training changes nothing measurable: the noise law, a reconstruction loss, derivative inputs and the smoother's estimate as an input all land within 0.01 of the plain recipe. The one physical quantity that clearly carries information is the baseline brightness F₀, which predicts a cell's spike size within an indicator; as an extra input across indicator variants it did not help.

## 2. The delay curve

![Delay curve](report/figures/phys_delay_curve.png)

Median r over cell groups (GRU rows: mean of 3 seeds). The figure shows d = 2 to 8; the 16-frame model, from the earlier rounds, is in the table only.

| Method | EXC validation: native | ν = 8 | averaged | Held-out: native | ν = 8 | averaged |
|---|---|---|---|---|---|---|
| GRU, d = 2 (67 ms) | 0.736 | 0.366 | 0.488 | 0.725 | 0.544 | 0.655 |
| GRU, d = 3 | 0.776 | 0.423 | 0.555 | 0.737 | 0.596 | 0.682 |
| GRU, d = 4 (133 ms) | 0.782 | 0.458 | 0.621 | 0.732 | 0.606 | 0.677 |
| GRU, d = 5 | 0.781 | 0.484 | 0.646 | 0.718 | 0.596 | 0.670 |
| GRU, d = 6 (200 ms) | 0.782 | 0.517 | 0.668 | 0.706 | 0.587 | 0.649 |
| GRU, d = 7 | 0.797 | 0.561 | 0.681 | 0.730 | 0.606 | 0.672 |
| GRU, d = 8 (267 ms, the deployed class) | 0.783 | 0.576 | 0.691 | 0.730 | 0.622 | 0.674 |
| GRU, d = 16 (533 ms) | 0.784 | 0.593 | 0.708 | 0.707 | 0.609 | 0.660 |
| GRU, average of d = 2, 4, 6 (200 ms) | 0.809 | 0.496 | 0.644 | 0.765 | 0.644 | 0.709 |
| GRU, average of three seeds at d = 6 | 0.799 | 0.524 | 0.675 | 0.729 | 0.610 | 0.671 |
| GRU, average of d = 2, 3, 4, 5, 6 | 0.808 | 0.492 | 0.642 | 0.767 | 0.649 | 0.711 |
| GRU, average of three seeds at d = 8 (added after R2, not a registered comparison) | 0.790 | 0.584 | 0.696 | 0.740 | 0.630 | 0.682 |
| GRU, one model, 28 hidden units, d = 6 | 0.804 | 0.521 | 0.678 | 0.751 | 0.612 | 0.688 |
| Smoother, family parameters, d = 2 / 4 / 6 / 8 | 0.614 / 0.700 / 0.712 / 0.717 | 0.324 / 0.430 / 0.499 / 0.533 | 0.414 / 0.497 / 0.558 / 0.589 | 0.758 / 0.804 / 0.797 / 0.782 | 0.536 / 0.626 / 0.654 / 0.652 | 0.655 / 0.722 / 0.737 / 0.727 |
| Smoother, self-calibrated, d = 2 / 4 / 6 / 8 | 0.625 / 0.687 / 0.698 / 0.697 | 0.323 / 0.443 / 0.509 / 0.540 | 0.446 / 0.560 / 0.603 / 0.619 | 0.788 / 0.820 / 0.812 / 0.804 | 0.509 / 0.603 / 0.632 / 0.651 | 0.647 / 0.716 / 0.731 / 0.737 |
| OASIS as a fixed-lag method, d = 2 / 4 / 6 / 8 | 0.535 / 0.600 / 0.609 / 0.605 | 0.141 / 0.236 / 0.297 / 0.308 | 0.305 / 0.400 / 0.470 / 0.495 | 0.763 / 0.803 / 0.809 / 0.808 | 0.381 / 0.526 / 0.562 / 0.561 | 0.602 / 0.690 / 0.708 / 0.714 |

- **For the GRU on its training family, look-ahead only pays under noise.** At native noise the curve is flat from d = 3 on (0.776 to 0.797); at ν = 8 it climbs from 0.37 (d = 2) to 0.59 (d = 16).
- **On the held-out datasets the GRU's curve is flat at every noise level** and not even monotonic: d = 6 is the lowest of d = 3 to 8.
- **The model-based methods gain from look-ahead up to about 4 to 6 frames and then level off,** at every noise level.
- **Which method leads depends on the data.** On EXC validation the GRU is above the smoother everywhere; on the held-out datasets the smoother is above the GRU from d = 4 on, and above the delay ensemble at d = 6.
- The smoother rows on the held-out datasets use one noise seed per level (five everywhere else).

## 3. The verdicts in detail

### 3.1 Several delays in parallel (R2)

| ID | Comparison | EXC validation, averaged over noise (per-seed medians) | Held-out datasets (per-seed medians) | Verdict |
|---|---|---|---|---|
| HR1 | d = 2/4/6 average minus three-seed d = 6 average | -0.0160 [-0.0333, +0.0000] (-0.025, -0.014, -0.008) | +0.0288 [+0.0222, +0.0328] (+0.032, +0.027, +0.025) | fail |
| HR1b | five delays, equal weights, minus d = 2/4/6 | +0.0007 [-0.0006, +0.0030] | +0.0013 [+0.0007, +0.0018] | fail |
| HR1b | five delays, weights proportional to d, minus d = 2/4/6 | +0.0094 [+0.0060, +0.0136] | -0.0038 [-0.0061, -0.0017] | fail |
| HR2 | one 28-unit d = 6 model minus d = 2/4/6 average | +0.0086 [-0.0011, +0.0280] (+0.024, +0.020, -0.010) | -0.0139 [-0.0186, -0.0100] (-0.015, +0.004, -0.035) | fail |

Against the single 16-unit d = 6 model, averaged over noise:

| | EXC validation | Held-out datasets |
|---|---|---|
| d = 2/4/6 average | -0.0003 [-0.019, +0.011] | +0.0481 [+0.040, +0.053] |
| three seeds of d = 6, averaged | +0.0095 [+0.007, +0.015] | +0.0175 [+0.015, +0.018] |
| one model, 28 hidden units | +0.0060 [+0.002, +0.011] | +0.0259 [+0.022, +0.031] |
| one model, 48 hidden units | +0.0078 [+0.001, +0.017] | +0.0233 [+0.016, +0.027] |

- **Where the ensemble's gain comes from.** On the held-out datasets the delay ensemble gains 0.048 over one d = 6 model. Plain averaging of three models explains 0.018 of that; the mix of delays adds 0.029 on top. A single model with the same number of multiplies gets 0.026, so capacity explains about half, and the ensemble stays 0.014 ahead of it.
- **On EXC validation the mix of delays does not survive noise.** At native noise it is ahead of three averaged seeds (0.809 against 0.799); at ν = 8 it is behind (0.496 against 0.524), because its short-delay members are poor under noise. Averaged over noise it loses 0.016.
- **More delays add nothing.** Five members in place of three change r by 0.001 and cost 5 state slots per ROI (11,468 ROIs at full capacity instead of 19,114).
- **Three seeds at the deployed d = 8, averaged** (computed after R2 as a reference; not registered): +0.0066 [+0.0047, +0.0076] on EXC validation and +0.0085 [+0.0078, +0.0089] on the held-out datasets over one d = 8 model. Against the d = 2/4/6 average, which answers 67 ms sooner, it is +0.019 on EXC validation and -0.020 on the held-out datasets.
- **HR2 fails in the direction that keeps the ensemble:** the bigger single model is better on EXC validation and worse on unseen datasets. Neither replaces the other.
- The fourth round's figure for this ensemble (+0.027 on EXC validation, +0.042 on held-out, against one d = 6 model) was at native noise and for seed 0. With 3 seeds, at native noise, it is +0.027 and +0.059 (0.809 against 0.782; 0.765 against 0.706).

### 3.2 The Bayesian smoother and OASIS (R1, HR3)

**What was built** (`ml/r_smoother.py`). A generative model per neuron (Poisson spikes per frame, AR(1) calcium, linear indicator, shot-noise variance), made exact by putting calcium on a grid: a hidden Markov model with 126 to 557 states, depending on the indicator's decay. One forward pass and a 14-step backward recursion, vectorized over all frames, give the expected spike count at every lag from 0 to 14 frames; the estimate at delay d applies the target's Gaussian to those. One model therefore answers at every delay. Two parameter sets:
- **(a) family:** decay, onset shift and spike amplitude of the recording's indicator family, fitted on the EXC training cell groups; an indicator outside the training set gets the pooled values. Baseline, noise and firing rate are fitted to each trace.
- **(b) self-calibrated:** amplitude and rate per cell, baseline and noise per recording, by EM on the traces alone from six starting points, keeping the likeliest.

Not built: the Hill nonlinearity, and AR(2) (tried on a product grid, too coarse to be accurate at a size that was affordable; the rise is approximated by a whole-frame onset shift per family).

**Check on its own simulated data** (`results/r1_smoother_sim.csv`): r rises with the delay and falls with noise as it must (0.83 at d = 0 to 1.00 at d = 4 at low noise; 0.21 to 0.54 at high noise); a grid with twice the states gives the same r to three decimals; the summed expected count is within 0.3% of the true spike count. Self-calibration recovers the amplitude when the simulated spikes are Poisson (0.249 for a true 0.25) and is off by 18 to 28%, in either direction, when they come in bursts. The check was repeated with the final code at the end of the run and gave the same table.

**OASIS** (`ml/r1_oasis.py`): the standard package, run as a fixed-lag method: a fresh solve on the 256 frames ending at each frame, read at the delay through the target's Gaussian. Only its r is meaningful.

**Against the GRU at the same delay** (smoother or OASIS minus GRU, averaged over noise; the smoother has no seeds, so it is paired with each GRU seed):

| Delay | EXC validation: family smoother | self-calibrated | OASIS | Held-out: family smoother | self-calibrated | OASIS |
|---|---|---|---|---|---|---|
| d = 2 | -0.053 [-0.077, -0.026] | -0.035 [-0.063, -0.016] | -0.171 | +0.004 [-0.005, +0.013] | +0.024 [+0.012, +0.032] | -0.031 |
| d = 4 | -0.046 [-0.076, -0.015] | -0.032 [-0.070, -0.012] | -0.187 | +0.030 [+0.015, +0.044] | +0.031 [+0.022, +0.047] | -0.011 |
| d = 6 | -0.048 [-0.071, -0.028] | -0.041 [-0.068, -0.016] | -0.172 | +0.051 [+0.039, +0.066] | +0.054 [+0.040, +0.072] | +0.014 |
| d = 8 | -0.063 [-0.083, -0.041] | -0.049 [-0.080, -0.025] | -0.165 | +0.026 [+0.015, +0.037] | +0.032 [+0.019, +0.046] | +0.011 |

- **On EXC validation the GRU is ahead everywhere,** as expected. The gap is smallest at high noise: at d = 8 it is -0.088 (family) and -0.069 (self-calibrated) at native noise, -0.035 and -0.027 at ν = 8.
- **On the held-out datasets the smoother is ahead from d = 4 on,** at native noise (+0.027 and +0.043 at d = 8) and at ν = 8 (+0.019 and +0.020). OASIS is ahead only at native noise (+0.038 at d = 8) and falls behind under noise (-0.018 at ν = 8).
- **The split that explains it** (d = 8, averaged over noise):

| Held-out cell groups | Cell groups | Family smoother minus GRU | Self-calibrated minus GRU | OASIS minus GRU |
|---|---|---|---|---|
| indicators the GRU never saw (DS28 to DS33: XCaMP-Gf, GCaMP7f, GCaMP8f/m/s, the 2023 interneuron set) | 164 | **+0.054** [+0.043, +0.062] | **+0.079** [+0.067, +0.100] | +0.075 [+0.065, +0.101] |
| indicators it was trained on, in other cell types (DS22 to DS27, DS40, DS41) | 101 | -0.012 [-0.018, -0.002] | -0.032 [-0.046, -0.014] | -0.121 [-0.139, -0.096] |

  A method that calibrates itself to each trace does not need to have seen the indicator; a learned model does. Where the GRU has seen the indicator, it wins even on cell types it has not seen.
- **Against the delay ensemble at 200 ms,** the best GRU option on the held-out datasets, the smoother at d = 6 is still ahead there: +0.014 [+0.007, +0.025] (family) and +0.022 [+0.007, +0.037] (self-calibrated). On EXC validation it is behind it by 0.057 and 0.043.
- **For scale:** a GRU bank trained on GCaMP8 data reaches 0.912 on held-out GCaMP8 neurons at native noise (design report, section 8); the family smoother reaches 0.80 to 0.86 on those datasets. So the order on a new indicator is: bank trained on it, then the smoother, then the generalist GRU.
- **Counts.** At native noise and d = 8 the family smoother counts low on EXC validation (median bias -0.17; isolated spikes 0.33; bursts -35%) and the self-calibrated one high (+0.86; 1.19; +19%); the GRU's median bias there is -0.03 (float). On the held-out datasets every method counts badly: median |bias| 0.81, 0.88 and 0.90.
- **Averaging the smoother's own delays does nothing** (R2, item 4): its lags 2, 4, 6 averaged against its lag 6 give -0.015 and -0.019 on EXC validation and +0.001 and -0.002 on the held-out datasets. An exact model's lag-6 estimate already contains what its shorter lags know. Averaging helps estimators that err differently, which is what the GRUs at different delays are.
- **Its cost** is in section 4: 14 to 106 times the GRU's multiplies and 260 to 2,000 times its state.

### 3.3 Physics-informed training (R3)

**The noise law (HR4).** The audit found that the project's noise is already photon-like: its standard deviation follows sqrt(1 + ΔF/F). So the question was tested in both open directions, at d = 8, on EXC validation:

| ID | Comparison | ν = 4, 6, 8 (per-seed medians) | native | Verdict |
|---|---|---|---|---|
| HR4a | current (photon-like) minus constant training noise | +0.0010 [-0.0023, +0.0054] (+0.005, -0.005, +0.003) | -0.0029 [-0.0105, +0.0010] | fail (needs +0.01) |
| HR4b | shot-plus-read mixture minus current | -0.0013 [-0.0028, +0.0009] | +0.0002 [-0.0024, +0.0029] | fail |

- With constant noise at evaluation instead: -0.0033 [-0.0064, -0.0006] and +0.0010 [-0.0009, +0.0035]. On the held-out datasets, averaged over noise: constant minus current +0.0027, mixture minus current +0.0025.
- **The noise law of the augmentation does not matter at the 0.005 level,** in either direction, on either kind of evaluation noise, and at native noise (real photon noise: 0.789 / 0.792 / 0.797 for current / mixture / constant).

**The reconstruction loss (HR5).** The loss asks that the predicted spikes, convolved with the indicator family's single-spike response, reproduce the observed trace.
- **As the brief words it, the loss is not minimized by the true spikes.** With the family's amplitude imposed, the true target scores worse than an all-zero output on clean training traces (1.16 against 0.96), because cells differ from their family's amplitude by a factor of 2 to 3. A form that leaves the gain of each chunk free (shape and timing only) behaves correctly (0.34 for the true target against 0.96). Both went into the pilot; the free-gain form at weight 0.1 had the best inner-split score (+0.002 over the pilot baseline, inside one seed's noise).
- **Stage B, 3 seeds:** held-out datasets, averaged over noise, **-0.0020 [-0.0032, -0.0003]** (seeds -0.001, +0.004, -0.010), against the +0.01 required. EXC validation at native noise +0.0046 [-0.0045, +0.0111].
- The loss needs no ground truth, so it could train on recordings without electrophysiology. That was not run.

**Derivative inputs (R3c, pilot only).** First and second frame differences as extra inputs: +0.0006 on the inner split. Dropped, as pre-registered.

### 3.4 The smoother's estimate as a GRU input (R4, HR6)

**What was run.** A GRU with two inputs: the trace, and the family smoother's estimate at the model's own delay (so the combined delay stays d). The smoother inside the training loop would have taken about an hour per model, so 16 noise realizations of the training set were prepared with their smoother estimates, and training drew its chunks from those (`ml/r4_bayes_input.py`). A control, a one-input GRU trained on the same 16 realizations, separates the effect of the prepared data from the effect of the extra input.

| Median r, averaged over noise | EXC validation, d = 4 | d = 8 | Held-out, d = 4 | d = 8 |
|---|---|---|---|---|
| recipe (one input) | 0.621 | 0.687 | 0.677 | 0.678 |
| control: one input, prepared realizations | 0.621 | 0.684 | 0.679 | 0.667 |
| two inputs: trace and smoother estimate | 0.607 | 0.677 | 0.688 | 0.671 |
| the smoother alone (family parameters) | 0.497 | 0.589 | 0.722 | 0.727 |

| Comparison, averaged over noise (per-seed medians) | d = 4 | d = 8 |
|---|---|---|
| **HR6 gate: two inputs minus recipe, EXC validation** | +0.0017 [-0.0057, +0.0101] (+0.005, +0.002, -0.002) | -0.0073 [-0.0165, +0.0005] (-0.016, -0.009, -0.012) |
| two inputs minus control, EXC validation | +0.0052 [-0.0074, +0.0102] | -0.0015 [-0.0110, +0.0067] |
| control minus recipe, EXC validation | +0.0005 [-0.0019, +0.0027] | -0.0033 [-0.0108, 0.0000] |
| two inputs minus recipe, held-out datasets | +0.0086 [+0.0020, +0.0136] (+0.015, -0.004, +0.015) | -0.0078 [-0.0118, -0.0041] (-0.008, -0.019, +0.002) |
| two inputs minus control, held-out datasets | +0.0121 [+0.0037, +0.0177] | +0.0021 [-0.0019, +0.0051] |
| two inputs minus the smoother alone, held-out datasets | -0.0330 [-0.0427, -0.0226] | -0.0350 [-0.0449, -0.0253] |

- **HR6 fails:** +0.002 and -0.007 on EXC validation against the +0.01 required. Median |bias| moves by -0.10 and -0.06 there, so the side condition holds.
- **It is not an artefact of the prepared training data:** the control is within 0.003 of the recipe on EXC validation.
- **On the held-out datasets the sign differs by delay:** +0.009 at d = 4, -0.008 at d = 8 (the control itself loses 0.010 there at d = 8, so against the control the input is worth +0.012 and +0.002).
- **The combination does not inherit the smoother's strength.** On the held-out datasets the two-input GRU is 0.033 to 0.035 below the smoother on its own. On the indicators the GRU never saw it gains +0.023 at d = 4 and nothing at d = 8; on the others it loses 0.027 and 0.016. Trained on a family where the smoother is the weaker estimator, the GRU learns to lean on the trace, and it keeps doing so where the smoother would have been the better guide.

### 3.5 Clues outside the ΔF/F trace (R5, HR7)

**What the data hold** (`docs/physics_audit.md`). A baseline brightness F₀ for 251 neurons: as a stored number in 10 older datasets (87 neurons), and exactly recoverable in DS28 to DS33 (164 neurons, one lab), where the files also carry the raw trace and a neuropil trace and the published ΔF/F equals (raw - 0.8 x neuropil - F₀) / F₀. No dataset has a reference channel. Sub-frame sample times are kept in the time axis of 10 datasets and are already used.

**F₀ predicts the single-spike size** [descriptive; the spike size needs ground truth]:

| Dataset | Indicator | Cell groups | Spearman's ρ of F₀ and spike size [95% interval] | Slope of log size on log F₀ |
|---|---|---|---|---|
| DS29 | GCaMP7f | 12 | -0.89 [-1.00, -0.54] | -0.92 |
| DS30 | GCaMP8f | 29 | -0.64 [-0.83, -0.33] | -0.93 |
| DS31 | GCaMP8m | 41 | -0.52 [-0.74, -0.22] | -0.72 |
| DS32 | GCaMP8s | 34 | -0.62 [-0.84, -0.30] | -0.84 |
| DS33 | interneurons | 16 | -0.42 [-0.82, +0.18] | -0.34 |
| six older datasets | | 5 to 7 each | -0.64 to +0.36, every interval includes 0 | |

- A brighter baseline goes with a smaller ΔF/F per spike, with a log-log slope near -0.8. A slope of -1 would mean that a spike adds the same number of counts whatever the baseline. So in these datasets most of the cell-to-cell spread of the spike size, which the fourth round could not estimate from the trace, comes from the division by F₀, and F₀ is measured, not inferred.

**The test (HR7).** Held-out DS30, DS31 and DS32 in turn; models trained on the other five of DS28 to DS33 with the deployed recipe at d = 8, three seeds; 117 held-out cell groups (`ml/r5_extras.py`).

| Variant | Median r: native | averaged over noise | Burst-count bias magnitude, native noise | Isolated-spike count | Median bias | Median \|bias\| |
|---|---|---|---|---|---|---|
| ΔF/F only | 0.892 | 0.857 | 0.319 | 1.09 | +0.43 | 0.540 |
| + ln F₀ as a constant input | 0.879 | 0.847 | 0.356 | 0.73 | -0.04 | 0.526 |
| + neuropil trace as a second input | 0.884 | 0.853 | 0.286 | 0.56 | -0.09 | 0.348 |

| ID | Burst-count bias magnitude against ΔF/F only | r averaged over noise (per-seed medians) | Verdict |
|---|---|---|---|
| HR7, F₀ | 11.5% larger [33% larger, 0.3% smaller] | -0.0052 [-0.0087, -0.0010] (-0.007, -0.006, +0.002) | fail on both conditions |
| HR7, neuropil | 10.6% smaller [10.5% larger, 32% smaller] | -0.0012 [-0.0037, +0.0050] | fail: less than a quarter |

- **Neither input passes.** Per held-out dataset the burst-bias magnitude moves in both directions (F₀: 0.30 to 0.35, 0.17 to 0.20, 0.73 to 1.05; neuropil: 0.30 to 0.20, 0.17 to 0.26, 0.73 to 0.53).
- **Two observations outside the registered test.** The F₀ input moves the median count bias from +0.43 to -0.04 without shrinking the error per cell (median |bias| 0.54 to 0.53). The neuropil input shrinks the median |bias| from 0.54 to 0.35 at no cost in r. Each is one comparison and neither was a gate.

**Why F₀ did not help although it predicts the spike size** [descriptive, done after the result; `results/r5_posthoc.csv`]:

| Held-out dataset | Spearman of ln F₀ and the ΔF/F-only model's count scale | Its median \|bias\| | after one scale factor for the dataset | after a correction from F₀ within the dataset |
|---|---|---|---|---|
| DS30 (GCaMP8f) | -0.28 | 0.353 | 0.318 | 0.293 |
| DS31 (GCaMP8m) | -0.49 | 0.295 | 0.343 | 0.254 |
| DS32 (GCaMP8s) | -0.37 | 1.321 | 0.193 | 0.134 |

- **The largest count error on a new indicator variant is that variant's overall scale.** The model trained on the other five counts 2.3 times too many spikes on GCaMP8s. One number per indicator removes most of that, and it has to come from ground truth of that indicator.
- **Within a dataset the model's error does follow F₀,** and a within-dataset correction from F₀ lowers the median |bias| by a further 8%, 26% and 31%. Both corrections use ground truth of other cells of the same dataset, so they describe what a calibration could gain, not a deployed result.
- **So F₀ belongs inside an indicator-specific bank,** as a per-cell calibration input. Trained across indicator variants, as here, the relation does not carry over to a new variant, because the variants differ in spike size at equal F₀. That use was not tested.

## 4. What works in general, and what it would cost

**Nothing passed its gate, so nothing is recommended for a new datapath.** What the run does support:

- **Plain seed averaging works everywhere, modestly.** Three seeds of one delay gain +0.010 (EXC validation) and +0.018 (held-out) at d = 6, and +0.007 and +0.009 at the deployed d = 8 (the last pair computed after the fact as a reference). It needs no hardware change (three bank slots per ROI) and costs two thirds of the ROI capacity, which the gain does not justify by default.
- **A larger single model also gains on both sets:** 28 units against 16 at d = 6 give +0.006 and +0.026 (48 units: +0.008 and +0.023), for 2.9 times the multiplies and 1.75 times the state. It needs a wider recurrent array and would cut the capacity to 32,768 neurons. Not tested at d = 8.
- **The delay ensemble is a tool for data unlike the training set.** There it gains +0.048 over one model and +0.029 over three seeds; on the training family it gains nothing over one model once noise is added. It already fits the kernel as banks. A reasonable use: the fallback for an indicator that has no bank yet.
- **The smoother is the best method tried for an indicator the GRU has not seen,** short of training a bank on that indicator. It is far too expensive for this FPGA at scale (table below). On the host it could serve a few hundred neurons, or run offline; whether its output can stand in for ground truth to train a bank for a new indicator was not tested.
- **F₀ is real information about the spike size** (ρ = -0.5 to -0.9 within a dataset). It failed as an input across indicator variants. The use that the data point to, a per-cell calibration input inside an indicator-specific bank, would cost 48 multiplies and one constant per neuron, and is untested.

**Cost per neuron per frame** (one 16-unit GRU = 864 multiplies and 192 state bits):

| Option | Multiplies | State bits | Extra inputs | Capacity on the 42 URAM in use | Fits the current kernel? |
|---|---|---|---|---|---|
| three seeds of d = 6, averaged | 2,592 | 576 | none | 19,114 ROIs | yes: three bank slots per ROI, the host averages |
| d = 2/4/6 average | 2,592 | 576 | none | 19,114 ROIs | yes: three bank slots per ROI, the host aligns and averages |
| five delays | 4,320 | 960 | none | 11,468 ROIs | yes: 5 of the 8 bank slots |
| one 28-unit model | 2,520 | 336 | none | 32,768 neurons | no: a wider recurrent array |
| one 48-unit model | 7,200 | 576 | none | 20,480 neurons | no |
| GRU + ln F₀ input | 912 | 192 | one constant per neuron and session | 57,344 neurons | no: a second input column (48 more multiplies); or, with no hardware change, folded into per-neuron biases, which the kernel does not have either |
| GRU + neuropil input | 912 | 192 | one 16-bit sample per neuron per frame | 57,344 neurons | no: a second input stream |
| fixed-lag smoother, d = 2 | 12,000 to 55,000 | 50 to 220 kbit | none | | no |
| fixed-lag smoother, d = 8 | 21,000 to 91,000 | 86 to 383 kbit | none | | no |
| GRU + smoother input | the smoother's plus 912 | the smoother's plus 192 | | | no |

- **The smoother on the FPGA** (an estimate from its operation count, not a design). Per neuron and frame it needs about 10 G multiplies for the forward step and 11 G per lag step, with G = 126 to 557 grid states (set by the indicator's decay) and d + 6 lag steps: 14 to 106 times the GRU's arithmetic. Its state is the posterior over G values plus the last d + 6 frames of posteriors and likelihoods: 260 to 2,000 times the GRU's 192 bits. On the present 42 URAM that is room for 30 to 240 neurons, against 57,344. A coarser grid would shrink both, at an accuracy cost that was not measured. As it stands it is not plausible on this device, and on EXC validation it is also the less accurate method.

## 5. Negative results, stated plainly

- **Mixing delays is not a general improvement.** It helps on unseen datasets and hurts on the training family under noise (HR1).
- **More delays, a bigger model: no.** Five delays add nothing over three (HR1b); a single model with the same multiplies does not match the ensemble on unseen datasets (HR2).
- **The training noise law does not matter** (HR4): constant, photon-like and mixed noise give the same accuracy within 0.005.
- **The physics-consistency loss does not help generalization** (HR5), and in the form the brief describes it is not even minimized by the true spikes.
- **Derivative inputs add nothing** (R3c pilot).
- **The smoother's estimate as a GRU input does not help** (HR6): the GRU ignores it where the smoother is right and the GRU is not.
- **F₀ and the neuropil trace as inputs do not reduce the burst-count bias by a quarter** (HR7), trained across indicator variants.
- **Averaging an exact model's delays does nothing** (R2, item 4).
- **Self-calibration of the smoother fixes its accuracy on new indicators, not its counts:** median |bias| stays at 0.8 to 0.9 on the held-out datasets for every method.
- **Could not be tested:** a calcium-insensitive reference channel (no dataset has one); F₀ and neuropil outside one lab's six datasets (the older datasets with a stored F₀ have 5 to 7 usable cells each and different rigs); the Hill nonlinearity and an AR(2) rise in the smoother (not built).

## 6. What went wrong

1. **The brief's premise for the noise test was wrong, and R0 caught it:** the current noise is not constant Gaussian. HR4 was redefined before any training (`docs/physics_audit.md`, section 2).
2. **The smoother's first two versions were wrong or unusable.** A two-component (rise and decay) grid was too coarse to be accurate (r 0.84 against 0.975 on a finer grid, on its own simulated data) and was dropped. The likelihood used to choose among self-calibration starts left out a per-frame scale term and ranked the starts wrongly (it chose an amplitude of 0.55 for a true 0.25); found on simulated data and fixed before any real-data run.
3. **The smoother is slow.** Self-calibrating every noisy trace made the held-out run take far longer than planned; it was restarted with one noise seed per level instead of five (EXC validation keeps five). Its check on simulated data was first made with longer segments than the real-data runs use; repeated with the final code, the accuracy table is the same to three decimals, and one self-calibration case with bursty firing landed on a different solution (amplitude 25% high where it had been 25% low).
4. **The GPU was shared with other applications holding 6.8 of its 16 GB,** and my jobs saturated it twice; everything slowed several-fold until I ran fewer at once.
5. **The fixed-point reference run failed twice.** The first, on the main R2 variants, ran out of system memory (12 workers, 18 models each). The second, on three variants with 3 workers, finished all 21 jobs after 110 minutes and then stopped while writing its file, on a blank text value in a numeric column; its rows existed only in memory and were lost. The script now saves each job as it finishes. A third, smaller run (one noise seed per level in place of five) gave the numbers in section 7.
6. **Two commands failed on shell quoting** and wrote nothing; redone through files.
7. **R4's training used 16 prepared noise realizations of the training set,** because the smoother inside the training loop would have taken about an hour per model. A control trained on the same realizations shows that this did not change the outcome on EXC validation (within 0.003 of the recipe); on the held-out datasets at d = 8 the prepared data alone cost 0.010.
8. **One capacity figure in the notebook was wrong** (a 48-unit model holds 20,480 neurons on the present memory, not 16,384) and was corrected.

## 7. Method notes

- **Stage A** (pilot, 1 seed): 108 EXC training cell groups for training, 24 for stopping and scoring. It chose the reconstruction-loss form and weight and dropped the derivative inputs. Its numbers are not claims.
- **Stage B:** deployed recipe unchanged (EXC train, early stopping on EXC validation, seeds 0 to 2). The single-delay models for d = 2, 3, 4, 6, 16 and the deployed class at d = 8 are the earlier rounds' checkpoints; d = 5, d = 7, six more d = 6 seeds and every variant model were trained in this run with `ml/r_lib.py`, which reproduces the earlier d = 4 models exactly and the d = 8 class within seed noise (-0.002 on EXC validation, +0.002 on held-out).
- **Pre-registration** in `EXPERIMENTS.md`, before any Stage B comparison; one attempt each.
- **Fixed point.** The brief asks for a 12-bit re-check of every candidate that passes in float. No candidate passed in float, so no re-check was owed. As a reference, the d = 2/4/6 ensemble and the single d = 6 and d = 8 models (3 seeds each) were run through the bit-exact model of the deployed number formats (`ml/r_fixed.py`, `results/r_summary_fixed.txt`; one noise seed per level, float and fixed on the same noise) **[fixed-sim]**:

  | Fixed minus float, r averaged over noise | EXC validation | Held-out datasets |
  |---|---|---|
  | d = 2/4/6 average | +0.0007 [+0.0002, +0.0010] | +0.0008 [+0.0005, +0.0013] |
  | one d = 6 model | +0.0007 [-0.0011, +0.0011] | +0.0005 [+0.0002, +0.0007] |
  | one d = 8 model (the deployed class) | -0.0006 [-0.0022, +0.0004] | -0.0005 [-0.0008, -0.0003] |

  The ensemble's difference to one d = 6 model is the same in both formats: -0.003 and +0.048 in float, -0.002 and +0.049 in fixed point (EXC validation and held-out, on this run's single noise seed). A typical cell group changes by less than 0.001; the medians over cell groups move by more, up to 0.005 (held-out: 0.710 to 0.715 for the ensemble, 0.675 to 0.671 for d = 8). The ensemble's gain over one d = 6 model does not depend on the format. Three of the nine ensemble members have one weight just outside the ±4 range of the weight format (largest 4.33), which saturates.

## 8. Files

- Audit: `docs/physics_audit.md`, `data/audit_fields.py`, `results/r0_fields.json`.
- Smoother: `ml/r_smoother.py`, `ml/r_smoother_test.py`, `ml/r_kernels.py`, `ml/r1_bayes.py`, `ml/r1_oasis.py`.
- Training and evaluation: `ml/r_lib.py`, `ml/r_run.py`, `ml/r_eval.py`, `ml/r_summary.py`, `ml/r_fixed.py`, `ml/r3_physics.py`, `ml/r4_bayes_input.py`, `ml/r5_extras.py`, `ml/r5_f0_check.py`, `ml/r5_posthoc.py`, `data/preprocess_extras.py`.
- Results: `results/r_eval_*.csv.gz`, `results/r1_bayes*.csv.gz`, `results/r1_oasis.csv.gz`, `results/r1_smoother_sim.csv`, `results/r_summary_*.txt` (every table and comparison of this report), `results/r5_f0_amp.csv`, `results/r5_posthoc.csv`, `results/r_kernels.json`.
- Figure: `report/figures/phys_delay_curve.svg` and `.png` (`ml/r_plot.py`).
