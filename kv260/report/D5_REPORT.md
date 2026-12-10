# d = 5 run: can a 167 ms delay reach 90% of the maximum at the highest noise?

> **d = 5 (167 ms) does not reach 90% of the maximum at the highest noise; the limit is information.** Models of every size, recurrent or convolutional, end up at 84 to 86% of the maximum at ν = 8. The same model given 16 frames of look-ahead goes past the maximum.

> **How firm this is.** It is an inference from where the gains stop, not a proof:
> - **Size has stopped paying.** One-layer GRUs score 0.498 at ν = 8 from 32 to 256 units, and averaging the best models reaches only 0.515 (86.8%).
> - **Training was not tested.** Better regularisation, early stopping on ν = 8, or more training data might add 0.01 to 0.02; the large models used the 16-unit recipe.
> - **Statistics.** The medians come from 28 cell groups, and their 95% intervals span about 0.2.
> 90% at d = 5 is unlikely with this data, but the run does not exclude it.

Run of 2026-12-01, 14:00 to 17:10 (`PROMPT_D5.md`, milestones Q0 to Q6). Offline and algorithm-only: no board access, no change to the deployed model or banks, the EXC test split not used. The record is in `EXPERIMENTS.md` (entries from "d = 5 at high noise: pre-registration" on), the decisions in `PLAN.md`.

Every number is [float-sim] unless labelled otherwise.
- **Sets.** EXC validation (28 cell groups) is primary; the held-out datasets (DS22 to DS41, 265 cell groups) are alongside.
- **Levels.** Native noise and ν = 2, 4, 6, 8, five noise seeds each.
- **Value of a model.** The median over cell groups of the 3-seed mean of r.
- **Comparisons.** Paired per cell group and seed: the median of the seed-averaged difference, with a 95% bootstrap interval.
- **Target.** 0.534 at ν = 8 on EXC validation: 90% of 0.593, the 16-unit d = 16 model.

## 1. One line per hypothesis

| ID | Question | Verdict | Key number |
|---|---|---|---|
| HQ1 | Is 90% at d = 5 reachable at all? | **Fail** | best model without a hardware limit (GRU 128 + 128): **0.509** at ν = 8 (85.8%); target 0.534 |
| HQ2 | Can a model that fits the FPGA reach it? | **Fail** | best feasible model in 12-bit fixed point (GRU 48): **0.509** at ν = 8 [fixed-sim] |
| HQ3 | Does training that emphasises high noise help? | **Fail** | weighted loss **+0.004** at ν = 8 over the same-size recipe; routed high-noise specialist +0.002; gate +0.02 |
| HQ4 | Does distillation from a long-delay teacher help? | **Fail** | **+0.003** at ν = 8; gate +0.02 |

**In one paragraph.** The 16-unit d = 5 model sits at 0.484 at ν = 8 (81.6% of the maximum), 0.050 short of the target. Nothing tried closes more than a fifth of that gap.
- **Size:** 4 to 230 times the multiplies adds 0.001 to 0.010.
- **Training aimed at high noise:** adds 0.002 to 0.004.
- **Distillation from a d = 16 teacher:** adds 0.003.
- **A model-based smoother with no capacity limit:** does worse than the GRU at lag 5.

The capacity is not useless, it just cannot act without look-ahead. The best d = 5 architecture, given 16 frames of look-ahead, reaches 0.630, which is 106% of the maximum. Both models trained at both delays reach about 81% of their own d = 16 value at d = 5 (16 units 81.6%, GRU 128 + 128 80.8%).

## 2. Every model

EXC validation, median r (3-seed mean). "Fits" is the full-FPGA budget of the brief, computed by `ml/q_cost.py` [analytic]:
- DSP at most 80%, LUT at most 70%;
- state within 70% of URAM, or streamed from DDR (estimate);
- at most 3.3 ms per frame at 57,344 neurons and 250 MHz.

| Model at d = 5 | native | ν = 8 | % of 0.593 | % of own d = 16 | averaged over noise | Held-out, ν = 8 | Multiplies per neuron-frame | State bits per neuron | Fits |
|---|---|---|---|---|---|---|---|---|---|
| GRU 16 (deployed size, reference) | 0.781 | 0.484 | 81.6% | 81.6% | 0.646 | 0.596 | 864 | 192 | yes, on chip |
| GRU 32 | 0.788 | 0.498 | 84.0% | | 0.653 | 0.610 | 3,264 | 384 | yes, DDR state |
| GRU 48 | 0.796 | 0.504 | 85.0% | | 0.653 | 0.582 | 7,200 | 576 | yes, DDR state |
| GRU 64 | 0.789 | 0.498 | 84.0% | | 0.650 | 0.612 | 12,672 | 768 | no (DSP 108%) |
| GRU 32 + 32 (2 layers) | 0.825 | 0.502 | 84.6% | | 0.653 | 0.620 | 9,472 | 768 | no (DSP 82%) |
| average of 3 x GRU 32 | 0.800 | 0.503 | 84.8% | | 0.661 | 0.628 | 9,792 | 1,152 | yes, DDR state |
| average of 3 x GRU 48 | 0.807 | 0.510 | 86.1% | | 0.664 | 0.593 | 21,600 | 1,728 | no (DSP 162%) |
| GRU 48, ν ≥ 6 weighted twice (Q4) | 0.821 | 0.498 | 84.0% | | 0.661 | 0.601 | 7,200 | 576 | yes, DDR state |
| GRU 48, routed to a ν 6 / 8 specialist (Q4) | 0.796 | 0.498 | 84.0% | | 0.652 | 0.599 | 7,200 (two banks) | 576 | yes, DDR state |
| GRU 48, distilled from the d = 16 teacher (Q5) | 0.808 | 0.504 | 85.0% | | 0.652 | 0.614 | 7,200 | 576 | yes, DDR state |
| GRU 128 | 0.797 | 0.498 | 84.0% | | 0.655 | 0.613 | 49,920 | 1,536 | no |
| GRU 256 | 0.802 | 0.498 | 84.0% | | 0.658 | 0.591 | 198,144 | 3,072 | no |
| **GRU 128 + 128 (2 layers)** | 0.818 | **0.509** | **85.8%** | 80.8% | 0.662 | 0.596 | 148,480 | 3,072 | no |
| CNN, 64 channels, 8.3 s back, 5 frames ahead | 0.813 | 0.503 | 84.9% | | 0.659 | 0.626 | 114,816 | about 198,000 | no |
| *Smoother at lag 5, family parameters* | 0.708 | 0.468 | 78.9% | | 0.530 | 0.655 | | | no |
| *Smoother at lag 5, self-calibrated* | 0.696 | 0.482 | 81.3% | | 0.587 | 0.622 | | | no |
| *For scale, at d = 16:* GRU 16 | 0.784 | 0.593 | 100% | 100% | 0.708 | 0.609 | 864 | 192 | yes |
| *For scale, at d = 16:* GRU 128 + 128 | 0.811 | 0.630 | 106.2% | 100% | 0.724 | 0.627 | 148,480 | 3,072 | no |

- **The ν = 8 column moves by 0.026 across a 230-fold range of model cost.** Native noise moves more (0.78 to 0.83): extra capacity helps where the signal is clear, not where the noise hides the spikes that are about to come.
- **Held-out datasets:** most larger models are higher there at ν = 8 (medians 0.613 for GRU 128, 0.626 for the CNN, 0.628 for 3 x GRU 32, against 0.596 for GRU 16; paired, GRU 128 +0.015 and the CNN +0.007), but not consistently (GRU 48 and GRU 256 are lower). Every Q2 model gains 0.025 to 0.043 at native noise there.
- **The smoother's held-out figures** use one noise seed per level (physics run).
- The medians' intervals over 28 cell groups span about 0.2 (for example 0.398 to 0.608 for the best model). The paired differences in section 3 are the precise comparison.

## 3. The verdicts in detail

**HQ1, the ceiling (Q2).**
- **Stage A** (inner split of the training groups, seed 0) set the learning rate and the CNN width: GRU 128 and GRU 256 at 5e-3, GRU 128 + 128 at 2e-3, the CNN at 64 channels and 1e-3.
- **Stage B** trained 3 seeds of each at d = 5.

| Against the 16-unit d = 5 model, paired, EXC validation | ν = 8 (per-seed medians) | native |
|---|---|---|
| GRU 128 | +0.001 [-0.004, +0.010] (+0.003, +0.002, +0.004) | +0.011 |
| GRU 256 | +0.003 [-0.007, +0.011] (+0.003, +0.002, +0.006) | +0.016 |
| GRU 128 + 128 | +0.010 [-0.002, +0.017] (+0.006, -0.000, +0.014) | +0.027 [+0.016, +0.036] |
| CNN 64 | +0.002 [-0.004, +0.009] (-0.001, -0.000, +0.008) | +0.016 [+0.006, +0.021] |

Best: GRU 128 + 128, **0.509** [0.398, 0.608] at ν = 8, per seed 0.507, 0.510, 0.509. **Fail** against 0.534.

Averages of the large models (computed after the verdict on request, not a registered comparison; `results/q_eval_post.csv.gz`), ν = 8 on EXC validation:

| Average | ν = 8 | % of 0.593 | native |
|---|---|---|---|
| 3 seeds of GRU 128 + 128 | 0.515 [0.408, 0.615]; +0.006 [+0.006, +0.008] over one model | 86.8% | 0.834 |
| 3 seeds of the CNN / GRU 256 / GRU 128 | 0.509 / 0.505 / 0.505 | 85.8% / 85.1% / 85.1% | |
| all 12 large models (4 architectures x 3 seeds) | 0.513 [0.415, 0.622]; +0.008 over one GRU 128 + 128 | 86.5% | 0.829 |

**HQ2, models that fit (Q3).** GRU 32, 48, 64 and 32 + 32 with the recipe unchanged, plus three-seed averages.
- **Number formats** follow the pre-registered rule: integer bits are chosen so that at most 0.1% of weights and 0.01% of activations fall outside the range. Every width got the same formats: weights 3 integer bits as deployed, pre-activations 6, u 4, output 1. No weight clips.
- **Fixed point against float** [fixed-sim], paired: within +0.001 at ν = 8 and −0.002 to +0.000 at native noise for every candidate.

| Feasible candidate, fixed point, EXC validation | ν = 8 [95% interval] (per seed) | native against 16 units, both in fixed point |
|---|---|---|
| GRU 48 | **0.509** [0.404, 0.598] (0.518, 0.506, 0.503) | +0.015 |
| average of 3 x GRU 32 | 0.508 [0.432, 0.603] | +0.020 [+0.011, +0.031] |
| GRU 32 | 0.503 [0.422, 0.595] (0.499, 0.490, 0.505) | +0.008 |

**Fail:** the native condition holds, the ν = 8 target does not, by 0.025 to 0.031. The fixed-point run draws its noise on the CPU, whose generator gives different draws from the GPU evaluation, so its float values differ from section 2's by up to 0.003. Each fixed-minus-float difference uses one set of draws for both.

**HQ3, training aimed at high noise (Q4, 48 units).** Paired against the 48-unit recipe, EXC validation:

| Variant | ν = 8 (per-seed medians) | native |
|---|---|---|
| ν ≥ 6 counts twice in the loss | **+0.004** [-0.001, +0.009] (+0.005, -0.000, +0.006) | +0.007 |
| routed system: specialist trained on ν ∈ {6, 8}, used when ν̂ > 5.07 | +0.002 [-0.002, +0.010] (+0.003, +0.003, +0.007) | +0.000 |

- **The router works:** the threshold, set on the training recordings, misroutes 2 of 335 validation recordings.
- **The specialist is the problem:** trained and stopped on ν = 6 and 8 only, it is still no better there than the general model (+0.002), and it loses 0.09 at native noise.
- **Fail** (gate +0.02).

**HQ4, distillation (Q5, 48 units).**
- **Teacher:** GRU 128 + 128 at d = 16 (0.630 at ν = 8).
- **Target:** half ground truth, half the teacher's estimate of the same moment.
- **EXC validation:** **+0.003** [-0.003, +0.011] at ν = 8 (per seed +0.006, -0.004, +0.004); +0.001 at native noise. **Fail.**
- **Held-out datasets:** +0.010 [+0.007, +0.012] at ν = 8, positive for every seed. The teacher's look-ahead transfers a little where the training set does not reach, but not where the gate is measured.

## 4. Hardware: what a d = 5 model would cost

No feasible model passed, so nothing is proposed for the kernel. For the record, the best feasible model:

| GRU 48 at d = 5 [analytic, `results/q_cost.csv`] | |
|---|---|
| Accuracy | 0.509 at ν = 8 in fixed point (86% of the maximum), against 0.484 for the deployed size at d = 5 |
| Multiplies per neuron per frame | 7,200 (8.3 x the deployed model) |
| Kernel | 4 columns per cycle, 12 cycles per neuron, 2.75 ms per frame at 57,344 neurons, 250 MHz |
| DSP / LUT | 864 (69%) / about 34% |
| State | 576 bits per neuron: 112 URAM blocks, more than the device has, so it must stream from DDR (about 1.5 GB/s each way); on chip it holds 20,480 neurons |
| As a bank on the existing kernel | no: the kernel is built for 16 hidden units with the state on chip |

The gain over the deployed size at d = 5 is +0.002 paired in float (+0.021 between the medians, +0.027 in fixed point), for 8 times the compute and a new kernel. It does not pay.

## 5. Context: the smoother at lag 5 and the GCaMP8 bank at d = 5

- **Fixed-lag smoother at lag 5** (the physics run's rows, no new computation).
  - **EXC validation:** below the 16-unit GRU at ν = 8 (family parameters −0.023 [−0.048, −0.008], self-calibrated −0.021 [−0.031, −0.008]) and at native noise (−0.077, −0.064).
  - **Held-out datasets:** ahead (+0.020 and +0.023 at ν = 8), as at every delay in the physics run.
  - **What it adds here:** a method with no capacity limit and an explicit model of the calcium dynamics does not find more at lag 5 than the GRU does.
- **GCaMP8 bank at d = 5** (`ml/n1_banks.py --group gcamp8 --variants a --delay 5`, leave-one-dataset-out, 3 seeds; 117 held-out GCaMP8 cell groups, seed-matched against the 267 ms bank):

  | GCaMP8 bank delay | native | ν = 8 | averaged over noise |
  |---|---|---|---|
  | d = 8 (deployed bank) | 0.912 | 0.820 | 0.880 |
  | d = 5 | 0.918, **+0.005** [+0.004, +0.006] | 0.811, **−0.007** [−0.009, −0.004] | 0.879, −0.000 [−0.001, +0.001] |
  | d = 4 (earlier, re-read) | 0.916, +0.004 | 0.805, −0.015 | 0.874, −0.003 |

  For the fast indicator, 167 ms costs 0.007 at ν = 8 and nothing on average: **d = 5 is close to free for GCaMP8 cells.** The generalist's ν = 8 problem is specific to the slower indicators that make up EXC validation. There is no GCaMP8 bank at d = 16, so its fraction of its own maximum cannot be given.

## 6. Negative results, stated plainly

1. **More model does not buy look-ahead.** Four architectures with 60 to 230 times the multiplies gain at most 0.010 at ν = 8. Size is not the limit.
2. **An FPGA-sized model cannot reach the target either.** The best feasible one is 0.025 short in fixed point, and it would need a new kernel with DDR state.
3. **Training for high noise does not help:** weighting high noise twice, or a dedicated high-noise model with a near-perfect router, adds 0.002 to 0.004.
4. **Distillation from a model that sees 11 more frames does not transfer that knowledge** to a model that cannot see them (+0.003).
5. **Not tested:**
   - regularisation (dropout, weight decay), early stopping on ν = 8, longer training or other optimisers for the large models (Stage A tuned only the learning rate; the recipe's early stopping ended them after 5,000 to 11,000 iterations);
   - inputs beyond ΔF/F (the physics run tested F₀ and neuropil at d = 8, and they did not help);
   - data from faster or less noisy recordings, which is what the GCaMP8 result suggests would matter.

## 7. What went wrong

1. **The session ended at about 14:30 and took both Stage A jobs with it.** They had been started detached from the shell and did not survive. 8 of 15 configurations had finished. The rest restarted cleanly, because checkpoints are written only at the end of training. Since then every job runs as a tracked background task.
2. **Too much at once on the GPU.** An evaluation started next to the GRU 256 training filled the GPU (15.5 of 16.3 GB). The overflow went to system memory (15 GB, 2 GB left), which slowed the training to half speed. The evaluation was stopped and re-run with smaller prediction batches, which give the same numbers.
3. **The same argument-order mistake as in the physics run:** `--seeds` before the job names swallowed them. The first launch failed at once, and nothing was trained wrong.
4. **A command hung on the `python3` stub** of Windows (it waits on input). It was stopped before it changed anything, and the edit was redone with the edit tools.
5. **A filter in the summary script dropped the routed system from the HQ3 gate,** because its name ends in "_spec". It was caught and fixed, and the verdict was unchanged (the weighted variant was the better one either way).
6. **The pre-registered format rule chose pre-activations with 6 integer bits** (deployed: 4) to keep 99.99% of values in range. Almost all of the values it saves are saturated gate inputs, which the tables treat the same either way, so the rule spends two fraction bits on nothing. Applied as written, fixed point still matched float within 0.002.
7. **The d = 16 model and the distillation teacher were trained before GRU 256 had finished,** to use a free GPU slot, on the expectation that GRU 256 would not be the best. It was not (0.498 against 0.509), so nothing had to be redone.

## 8. Method notes and files

- **Recipe.** Every model was trained with the deployed recipe through `ml/q_lib.train_q`, which re-trained the 16-unit d = 5 model with weights identical to the physics run's. The only deviations are the hooks named in the pre-registration: architecture, learning rate (Q2), loss weights and noise levels (Q4), teacher targets (Q5).
- **Early stopping** used EXC validation, as the recipe always has. Choosing "the best" model on the set the gates are read on biases the best value up a little; every model's number is in section 2.
- **Files:**
  - code: `ml/q_lib.py`, `ml/q_run.py`, `ml/q_eval.py`, `ml/q_fixed.py`, `ml/q_cost.py`, `ml/q_router.py`, `ml/q_summary.py`;
  - evaluation rows: `results/q_eval_*.csv.gz`, `results/q_fixed.csv.gz`;
  - tables: `results/q_summary_*.txt`, `results/q_cost.csv`, `results/q_fixed_formats.json`, `results/q_router.json`;
  - GCaMP8 bank rows: `results/n1_eval.csv.gz`;
  - checkpoints: `<work>/ckpt/q/`.

## 9. Follow-up: d = 6 (200 ms) at the same target

Asked after the run: can d = 6 reach 90% (0.534 at ν = 8 on EXC validation)? Pre-registered in `EXPERIMENTS.md` before any new model ("d = 6 at high noise"). Details and tables are in the notebook entry "d = 6 at high noise: results".

- **HD1 fails.** The fixed candidate, the 3-seed average of GRU 128 + 128, reaches 0.527 (88.9%). The two-layer model's lead at d = 5 does not carry over.
- **HD2 passes by its rule, but only just.** GRU 48 in 12-bit fixed point reaches **0.537 (90.5%)** [fixed-sim], and it is +0.012 above 16 units at native noise. The 3-seed average of GRU 32 reaches 0.531.
- **The pass sits inside the measurement noise.** Over 25 noise seeds (five blocks of five), GRU 48's median at ν = 8 ranges from 0.521 to 0.543 between blocks, and is **0.532 (89.7%) pooled**. Three GRU 48 seeds averaged reach 0.538 (90.7%) pooled, but they fit only at a third of the neurons.
- **The 16-unit model stays at 86.8%** pooled; its blocks range from 0.511 to 0.520.

**Reading.** At d = 6 a 48-unit GRU is at the 90% line, not clearly above it. Unlike d = 5, d = 6 is not limited by information at this target: 48 units are enough to reach it within noise. It would need a new kernel build with 48 hidden units. At full capacity (57,344 neurons, 2.75 ms per frame, DSP 69%) the state has to stream from DDR; on chip it holds 20,480 neurons [analytic].

