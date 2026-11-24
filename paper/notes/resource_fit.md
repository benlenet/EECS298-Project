# Resource fit: GRU kernel vs. hidden size

How much of the KR260's chip the GRU kernel uses at each hidden size H, and how long it takes per frame.
Feeds Step 2.5 / Step 6 in [ROADMAP.md](../../ROADMAP.md).

## Kernel versions (merge into `ben/training`, Nov 24)

The tables below were measured on the **sequential** kernel from `e12a7d5`: a `NEURON` loop that runs the pipelined `ROW` loop once per neuron. `ben/training` has since **interleaved neurons**: one II = 1 `STEP` loop walks every (neuron, gate row) pair, so the row pipeline fills once per frame instead of once per neuron ([hls/README.md](../../hls/README.md)). The `BIND_STORAGE` line from this branch is merged into that kernel. Where the two differ:

| Item | This note (sequential kernel) | `ben/training` (interleaved kernel), H = 16 |
|---|---|---|
| Cycles per neuron | ≈ H + 26 (42 at H = 16) | ≈ H: 16 (16,401 cycles for 1,024 neurons) |
| Time for 1,024 neurons at 250 MHz | 0.17 ms at H = 16 | 0.066 ms |
| DSP | ≈ 4H + 6 (71 at H = 16) | 56: the output layer takes one product per row instead of H at once, so ≈ 3H + 8 (checked at H = 16 only) |
| BRAM_18K | ≈ H + 4 (20 at H = 16) | 20, unchanged |
| Timing | -0.47 ns HLS slack; read as 295 MHz, above target | same HLS estimate; out-of-context place and route meets 4 ns with WNS +0.147 ns (H = 16 only) |
| Weights | random | deployed model `runs/H16_all_s1`; resources do not depend on weight values (they are loaded at run time), and the sequential kernel with these weights reproduced the H = 16 row below exactly |
| `w_hh` in LUTRAM | added in this branch | kept; at H = 16 the merged kernel synthesizes identically with or without it (16 cycles, DSP 56, BRAM 20, LUT 9,851, FF 9,349) |

Consequences for the text below:

- **"Small H stops paying off in time"** no longer holds: with the fixed overhead paid once per frame, time per frame scales with H.
- **The DSP rule of thumb** describes the sequential kernel only. The interleaved H = 8, 32 and 64 points have not been synthesized; the BRAM fix at H = 64 is expected to carry over, since `w_hh` is read the same way (one row per cycle), but that is unchecked.
- **Timing:** HLS's -0.47 ns is the 3.39 ns estimate against the 2.92 ns left after its 1.08 ns uncertainty. Place and route, not the HLS estimate, is the check; it passed at H = 16 with a thin margin.
- **The H choice:** the Step 3 sweep picked H = 16 (`ben/training`, ROADMAP Results), so H = 64 matters for Step 2.5 cells and design-space points, not the deployed GRU.

## Setup

- Vitis HLS 2026.2, part `xck26-sfvc784-2LV-c`, 4 ns clock (250 MHz), default 27% clock uncertainty.
- Kernel from `base-scaffolding` (`e12a7d5`), N_MAX = 1024 neurons, random weights:
  `python -m quant.export_hls --random-hidden H`, then C simulation and C synthesis with [hls/hls_config.cfg](../../hls/hls_config.cfg).
- C simulation: **0 mismatches** against the bit-exact reference at every size (8 neurons x 200 frames).
- All numbers are C-synthesis estimates. Not yet checked with co-simulation or a Vivado build.

## Results

Chip totals: 1,248 DSP, 288 BRAM_18K, 117,120 LUT, 234,240 FF.

| H | `w_hh` in LUTRAM | DSP | BRAM_18K | LUT | FF | Cycles per neuron | Time for 1,024 neurons |
|---|---|---|---|---|---|---|---|
| 8 | yes | 39 (3%) | 12 (4%) | 6,696 (6%) | 5,624 (2%) | 33 | 0.14 ms |
| 16 | no | 71 (6%) | 20 (7%) | 9,317 (8%) | 8,530 (4%) | 42 | 0.17 ms |
| 32 | no | 135 (11%) | 36 (13%) | 15,337 (13%) | 14,375 (6%) | 59 | 0.24 ms |
| 64 | no | 263 (21%) | **269 (93%)** | 25,022 (21%) | 21,972 (9%) | 90 | 0.37 ms |
| 64 | yes | 263 (21%) | **77 (27%)** | 28,096 (24%) | 25,044 (11%) | 90 | 0.37 ms |

`w_hh` in LUTRAM = built with the `BIND_STORAGE` line described below.

- Cycles per neuron = one pass of the `NEURON` loop. Neurons run one after another.
- Time for 1,024 neurons = cycles x 1,024 at 250 MHz. The budget is 33.3 ms per frame (30 frames/s).
- Every build reports -0.47 ns slack (estimated Fmax 295 MHz). The slow path is one subtract + multiply in
  `gru_math.h` line 35, the same at every H. 295 MHz is still above the 250 MHz target.

## What the numbers say

**Rules of thumb (N_MAX = 1024):**

- DSP ≈ 4H + 6: about 3H + 6 for the gate-row loop plus H for the rest of the step.
- BRAM_18K ≈ H + 4: one block per hidden unit for the hidden state (1,024 neurons x 16 bits fills one block),
  plus 4 for the memory interface and the step function. At H = 64 the 9 input-weight and bias arrays
  also land in BRAM, giving H + 13 = 77.
- Cycles per neuron ≈ H + 26.

**Small H stops paying off in time.** At H = 8, only 8 of the 33 cycles are the row loop; the rest is fixed per-neuron overhead.

**Compute is not the limit.** Even at H = 64, 1,024 neurons take about 1% of the frame budget and 21% of the DSPs.

**Memory is the limit, and at H = 64 the original kernel wasted it.** `ARRAY_PARTITION` splits `w_hh` into
3 x H small arrays so the row loop can read a whole row per cycle. At H = 16 and 32, Vitis put them in LUTRAM.
At H = 64 it gave each one its own BRAM: 192 blocks, each about 6% full, holding ~200 kb of weights.
That left almost no BRAM for hidden state, so N_MAX could not grow.

**Fix (this branch):** in `hls/src/gru_kernel.cpp`,

```cpp
#pragma HLS BIND_STORAGE variable=w_hh type=ram_1p impl=lutram
```

BRAM 269 -> 77 for +3,074 LUTs (2.6% of the chip). Same cycles, still 0 mismatches.
H = 16 and 32 were built without the line; Vitis already used LUTRAM there, so they should not change.

## Next

- [ ] Larger N_MAX (`--n-max`) at H = 32 and 64, to find where hidden state runs out of BRAM.
      The kernel uses no UltraRAM yet; moving `h_state` there is the next lever.
- [ ] Co-simulation at each size.
