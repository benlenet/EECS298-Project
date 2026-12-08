# Fourth round, hardware design (phase E6)

Written for the fourth round (`PROMPT_ENSEMBLE.md`, phase E6). It covers what phases E2 to E5 kept, how each maps onto the existing kernel, and the costs. Evidence labels as in the design report. Nothing here has run on the board: board work waits for the user's go-ahead.

## What was kept

| Item | Status | Hardware consequence |
|---|---|---|
| Delay ensemble (HE4, second attempt): average of the generalist at delays 2, 4 and 6 frames, output at 6 frames (200 ms) | kept | 3 neuron slots per ROI on the existing kernel; host-side averaging |
| Learned convex stacker (the gated HE4 candidate) | passed the gate, but worse than the plain average on held-out datasets | not built; cost given below for completeness |
| Disagreement flag (HE3, NCL λ = 1, frames only) | passed narrowly; not used by any kept policy | paper only: 4 slots per ROI |
| Fast-rate banks and the hand-off (HE5) | HE5 passed, but active sensing failed its gates and fast sampling gained no accuracy | paper only |
| Gain correction (E2), scale estimators | not kept | none |

## 1. Banks and slots

- **Formats.** The delay experts are N2's separate single-delay generalists (seed 0). In the deployed formats they have 0 clipped weights and need at most 9 of the accumulator's 21 integer bits. Their header constants are identical to the deployed kernel's, so they are plain LOAD_BANK payloads (`ref/golden/txt_h16d8relu_w12h12_e6/`).
- **Slot use.** An EXC session uses 3 of the 4 slots for the ensemble (d = 2, 4, 6). The fourth slot can hold one specialist bank, such as interneurons or GCaMP8, or serve as the shadow slot. A session needing the ensemble, two specialists and a shadow slot would need NBANK = 8. That is a compile-time define (`SG_NBANK`; banks live in LUTRAM, element dimension partitioned), but no studied policy needs it, so no rebuild was costed.
- **Indicator banks are not ensembled.** The ensemble was trained and evaluated as EXC generalists. On GCaMP8 neurons the single GCaMP8 bank is still better: median r 0.912 against 0.810 for the delay ensemble, paired +0.11 on 117 held-out groups [float-sim]. Indicator choice matters more than look-ahead diversity. A GCaMP8 delay ensemble would need GCaMP8 banks at 2 / 4 / 6 frames, and the 2-frame GCaMP8 bank failed (section 9).

## 2. State cost of ensembles (70% URAM budget; deployed: 57,344 neurons in 42 of 64 URAM)

| Layout | ROIs within the budget | Notes |
|---|---|---|
| (i) separate state per expert (K slots per ROI, used here) | 57,344 / 3 = **19,114** (K = 3); 14,336 for K = 4 | no kernel change; the input is written K times |
| (ii) shared pool of ensemble states for flagged neurons only | N (1 + f (K − 1)) ≤ 57,344, e.g. 47,787 ROIs at f = 10% | needs a per-neuron flag, but disagreement does not identify bad neurons (E3: AUROC 0.41–0.61), and a slot-indirection table in the kernel; not useful |
| (iii) shared-core experts (one state, several heads) | 57,344 | N2: sharing the state costs 0.012–0.021 r, which is about the ensemble's gain; not useful |

[analytic]. A 9-bit state, or H = 8, would double the URAM capacity (report section 16), which is the way to recover ROIs if the ensemble is wanted at scale.

## 3. Several passes per frame (fast sampling)

The kernel processes neurons 0 to n − 1 per RUN_FRAME (`n_neurons` register), with no start offset.

- **Static fast set:** a host that places fast-rate ROIs first can call RUN_FRAME again with a smaller `n_neurons`, with no kernel change.
- **Dynamic fast set:** active sensing switches different neurons over time. That needs a start-offset register or an index list, plus moving a neuron's hidden state between slots, which the kernel has no command for.
- **Busy time** if all neurons ran at 120 Hz: the kernel computes 0.92 ms per 30 Hz frame, so 4 passes per 33.3 ms take about 3.7 ms of kernel time (11%). End to end, including the host copies (2.32 ms p99 per pass), about 9.3 ms (28%) [analytic from board numbers].

Not built, because active sensing was not kept.

## 4. Where the second stage runs

- **Plain average (kept):** per ROI and frame, 3 reads from a ring buffer, 2 adds and 1 multiply. That is about 19,114 × 30 × 6 = 3.4 M operations/s on the A53 [analytic], negligible next to the 2.3 ms host copy per frame.
- **Convex gating stacker (not kept):** a GRU with H = 8 over 5 inputs plus 3 gate logits is about 336 MACs per ROI and frame, i.e. 0.19 GMAC/s for 19,114 ROIs. That is about one A53 core with NEON [analytic]. In spare PL logic it would be a second small GRU per ROI, with its own state (8 × 12 bits per ROI).

## 5. Interfaces

- **Output alignment.** The kernel does not know a bank's delay. The host keeps, per ROI, a ring buffer of the last 5 outputs of each expert slot. The estimate for frame t − 6 is the mean of: the d = 6 slot's output at t, the d = 4 slot's output at t − 2, and the d = 2 slot's output at t − 4. Delays are recorded per bank in `ref/golden/bank_library.json`.
- **Bank map.** ROI r uses slots 3r, 3r + 1 and 3r + 2, bank-mapped to the d = 2 / 4 / 6 banks; RESET_STATE resets all three together.
- **Logging.** The session log records the bank map, each bank's delay and the averaging rule, so the decoded stream can be replayed offline.
- **Microscope trigger.** Not needed (active sensing not kept); see `docs/microscope_requirements.md`.

## 6. Checks run

- **C-sim** of a golden stream with 6 ROIs × 4 slots on identical inputs: generalist plus the three delay banks, banks 2 and 3 used after the testbench's shadow prefetches. Result: 0 output mismatches and 0 state mismatches on the deployed kernel [fixed-sim] (`hls/scripts/board_csim.py --local --tag h16d8relu_w12h12_e6`).
- **Timing** is unchanged at 250 MHz: same bitstream, no kernel change.
- **Fixed-point accuracy** of the averaged ensemble (`ml/e6_ensemble.py`, `results/e6_ensemble_summary.csv`): float minus fixed r is +0.0004 (EXC validation) and −0.0002 (held-out datasets) at native noise, and at most 0.0034 at any level [fixed-sim].
- **Against the deployed model** (267 ms, bit-exact): +0.015 at native noise and +0.039 averaged on the held-out datasets. On EXC validation it is +0.002 [−0.007, +0.017] at native noise and −0.034 at ν = 8. So the ensemble is worth its cost for data unlike the EXC training set, not as a general replacement.

## 7. Reconfiguration levels after the fourth round

| Level | Used? | For |
|---|---|---|
| L0 bank map | yes | 3 slots per ROI for the delay ensemble; specialist banks per ROI, as before |
| L0 per-bank delay | yes, on the host | aligning the ensemble's outputs and the optional 133 ms GCaMP8 bank |
| L1 bank prefetch | yes, at session start | the delay banks come from the library like any bank |
| Rate banks / passes per frame | no | active sensing not kept |
| L3 full reload | no | |
| L2 / DFX | still not needed | |
