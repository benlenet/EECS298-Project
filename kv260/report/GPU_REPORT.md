# GPU run report: where the FPGA beats the tuned laptop GPU, and where it does not

Run of 2026-11-30, 12:05 to about 22:00 (`PROMPT_GPU.md`, milestones G0 to G6). The record is in `EXPERIMENTS.md` (entries from "GPU run: pre-registration" on) and the decisions are in `PLAN.md`.

**The board is frozen and needs a power cycle. After it has power, do not run `sw/board/deploy.py` and do not run `xmutil loadapp sagru`: the app folder on the board holds a bitstream that freezes it. Run the repair command in section 9 first.**

## Summary

- **Streaming is where the FPGA wins.** With the frame's inputs arriving in chunks over the 33.3 ms period, the existing C = 8 bitstream answers 12.1 µs after the last chunk at 57,344 neurons (K = 64); the tuned GPU needs 44.7 µs, and its p99 is 351 µs against 13.4 µs. The FPGA wins every streaming cell that was measured three times, on the median and on the p99. No new bitstream was needed for this.
- **Whole-frame batches at full capacity go to the tuned GPU.** At 57,344 neurons it is 72 µs back to back and 182 µs paced, against 488 µs for the FPGA with overlapped copies. The FPGA is ahead in batch mode only below about 3,300 neurons (back to back) or about 13,000 (paced at 30 Hz).
- **Tuning the GPU mattered.** The tuned baseline is 3 to 7 times faster than the plain PyTorch version it started from, which moved the batch crossover from about 25,000 to 30,000 neurons down to the figures above.
- **Energy:** the whole FPGA module draws 3.7 to 3.9 W (123 to 131 mJ per frame). The GPU board alone draws 13.5 to 27.5 W (451 to 918 mJ per frame), which is a lower bound for the laptop.
- **New hardware was built but none of it ran.** The two-lane, one-neuron-per-cycle kernel met timing at 250 MHz with a margin of 0.002 ns and is unverified. The configuration accelerator's first bitstream froze the board through a wiring error of mine (section 12, item 3); its rebuild met timing (+0.108 ns) and is unverified too. The DDR state cache was built last, without the clock gate, met timing (+0.124 ns) and is unverified as well.
- **Five of nine hypotheses have no measurement** (HG3, HG5, HG6, HG7, HG8). HG1, HG4 and HG9 are met; HG2 is not.

Notation: a cell reads "median / p99" in µs. For three-run cells it is the median of the three runs' medians and the median of the three runs' p99s; per-run values are in section 5 and in the result files. FPGA numbers are [board], measured on the existing C = 8 bitstream (`overnight-known-good-3`) with every output compared against the golden outputs and 0 mismatches. GPU and CPU numbers are [desktop]. "1 run" marks an FPGA cell with a single run: it shows the direction but carries no verdict under the win rule.

---

## 1. M1, batch latency

The whole frame is ready in host memory; the clock stops when all outputs are in host memory.

**Back to back** (FPGA 3 runs of 3,000 frames at 57,344 and for the ensemble, otherwise 1 run of 3,000; tuned GPU 3 runs of 3,000):

| N | FPGA (best) | Tuned GPU | Naive GPU (user's run) | CPU (user's run) | Median | p99 |
|---|---|---|---|---|---|---|
| 100 | 3.4 / 3.8 (1 run) | 27.4 / 92.0 | 256 / 798 | 56 / 135 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 1,000 | 13.0 / 14.5 (1 run) | 35.5 / 164.1 | 248 / 714 | 211 / 466 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 10,000 | 104.5 / 113.4 (1 run) | 36.8 / 147.4 | 236 / 684 | 764 / 1,543 | GPU ahead, no verdict | FPGA ahead, no verdict |
| 30,000 | not measured | 49.0 / 194.9 | 239 / 731 (this run's re-measurement) | not measured | | |
| 57,344 | **488.1 / 509.2** (overlapped copies; plain batch 582.8 / 611.9) | **71.9 / 338.6** | 300 / 807 | 5,050 / 6,440 | **GPU** | **GPU** |
| Ensemble, 19,114 ROIs | 496.8 / 527.1 (overlapped, average on the host) | 95.5 / 100.8 | not measured | not measured | **GPU** | **GPU** |

**Paced at 30 Hz** (FPGA 3 runs of 3,000 frames at 57,344 and for the ensemble, otherwise 1 run of 1,200 taken during the power measurement; tuned GPU 3 runs of 3,000 at 57,344 and for the ensemble, 3 runs of 1,000 otherwise):

| N | FPGA (best) | Tuned GPU | Median | p99 |
|---|---|---|---|---|
| 100 | 3.8 / 8.0 (1 run) | 126.5 / 431.7 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 1,000 | 13.2 / 17.4 (1 run) | 132.6 / 436.2 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 10,000 | 106 / 114 (1 run) | 136.1 / 467.0 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 30,000 | 314 / 327 (1 run) | 155.4 / 474.2 | GPU ahead, no verdict | FPGA ahead, no verdict |
| 57,344 | **488.7 / 504.3** (overlapped; plain batch 585.4 / 618.0) | **182.1 / 464.9** | **GPU** | **split** |
| Ensemble, 19,114 ROIs | 500.0 / 509.8 | 237.7 / 530.9 | **GPU** | **FPGA**, by 1.2% |

- The naive GPU and the CPU were not measured paced. The user's numbers are one run of 600 frames each with the laptop in use; they are history and are not compared with the FPGA.
- Paced, an idle GPU answers slowly. The tuned GPU's paced numbers already include "wake" pings during the last 3 ms before each frame; without them its median is 473 to 579 µs and its p99 3.4 to 5.6 ms at every size (first round).
- The two narrow p99 cells are not robust. At 57,344 the GPU's three runs span 439 to 504 µs and the FPGA's 496 to 513 µs. For the ensemble the FPGA's worst run (509.8 µs) is just below the GPU's best (515.8 µs).

## 2. M2, streaming latency

The frame's inputs are released in K chunks spread evenly over 33.3 ms; the clock runs from the release of the last chunk until that chunk's outputs are in host memory. FPGA: streaming through the start-offset register of the existing bitstream.

**At 57,344 neurons and for the ensemble** (3 runs of 3,000 frames on both platforms):

| Configuration | FPGA | Tuned GPU | Median | p99 | FPGA host CPU per frame | GPU host CPU per frame |
|---|---|---|---|---|---|---|
| K = 16 (chunks of 3,584) | **39.3 / 44.0** | 56.7 / 97.9 | **FPGA** | **FPGA** | 1.7 ms | 33.6 ms |
| K = 64 (chunks of 896) | **12.1 / 13.4** | 44.7 / 351.0 | **FPGA** | **FPGA** | 4.7 ms | 33.5 ms |
| K = 512 (chunks of 112) | **4.0 / 4.5** | 31.8 / 358.2 | **FPGA** | **FPGA** | 29.2 ms | 33.5 ms |
| Ensemble, 19,114 ROIs, K = 64 | **12.6 / 16.4** | 80.9 / 105.3 | **FPGA** | **FPGA** | 4.8 ms | 33.6 ms |

**K = 64 at the other sizes** (FPGA 1 run; tuned GPU 3 runs of 1,000 frames):

| N | FPGA | Tuned GPU | Median | p99 |
|---|---|---|---|---|
| 100 | not measured | 53.9 / 400.5 | | |
| 1,000 | 2.4 / 2.7 (1 run, 950 frames) | 40.2 / 368.0 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 10,000 | 3.4 / 4.2 (1 run, 1,200 frames) | 41.2 / 407.7 | FPGA ahead, no verdict | FPGA ahead, no verdict |
| 30,000 | not measured | 49.1 / 71.7 | | |

- The naive GPU and the CPU were not measured in streaming.
- At K = 512 a chunk arrives every 65 µs. The GPU cannot finish a call in that time and processes 21 of the 512 chunks per frame merged with a neighbour; the FPGA host merges about 1 per frame. The FPGA host has to spin between releases, so it uses 29 ms of one ARM core per frame, although the work itself is 1.8 ms. The GPU host spins for the whole frame at every K.
- At 10,000 neurons and K = 512 the FPGA measured 2.6 / 3.0 µs (1 run).
- **Slow clocks while streaming (G1, item 3) were not measured.** The batch that contained the sweep was lost at 14:12 and the sweep was not repeated (section 12, item 2). From the chunk sizes alone, a 50 MHz clock would put K = 64 at about 41 µs or more, at best just under the GPU's median, and 25 MHz would not beat it [analytic, not measured].

## 3. M3, energy per frame at 30 Hz

FPGA: the whole module from its power sensor, 5 Hz, last 30 s of a 1,200-frame paced run per condition, 250 MHz fixed; idle is 3.714 W (mean of the readings before and after). GPU: board power from `nvidia-smi` every 100 ms during a 1,000-frame paced run, in two rounds (13:39 and 19:57). One run per condition on each platform.

| N | FPGA total | FPGA energy per frame | FPGA above idle | GPU board, first / final round | GPU energy per frame, **lower bound** |
|---|---|---|---|---|---|
| 100 | 3.701 W | 123.4 mJ | -0.013 W (-0.4 mJ) | 15.8 / 27.5 W | 528 / 918 mJ |
| 1,000 | 3.707 W | 123.6 mJ | -0.007 W (-0.2 mJ) | 18.7 / 25.7 W | 622 / 855 mJ |
| 10,000 | 3.712 W | 123.7 mJ | -0.002 W (-0.1 mJ) | 16.9 / 26.5 W | 563 / 885 mJ |
| 30,000 | 3.726 W | 124.2 mJ | +0.012 W (+0.4 mJ) | 14.0 / 25.9 W | 466 / 864 mJ |
| 57,344, batch | 3.742 W | 124.7 mJ | +0.027 W (+0.9 mJ) | 13.8 / 26.0 W | 461 / 868 mJ |
| 57,344, overlapped batch | 3.755 W | 125.2 mJ | +0.040 W (+1.3 mJ) | | |
| 57,344, streaming K = 16 / 64 / 512 | 3.767 / 3.793 / 3.935 W | 125.6 / 126.4 / 131.2 mJ | +0.053 / +0.079 / +0.221 W | not measured | |
| 10,000, streaming K = 64 / 512 | 3.756 / 3.891 W | 125.2 / 129.7 mJ | +0.042 / +0.177 W | not measured | |
| Ensemble, overlapped batch | 3.763 W | 125.4 mJ | +0.049 W (+1.6 mJ) | 13.5 / 26.2 W | 451 / 872 mJ |
| Ensemble, streaming K = 64 | 3.815 W | 127.2 mJ | +0.100 W (+3.3 mJ) | not measured | |

- **The GPU figure is a lower bound for the laptop:** it leaves out the CPU (one core is busy 4.5 ms per frame paced, and the whole frame in streaming), memory and the display.
- **The GPU has no usable "above idle".** Its idle reading was 22.5 W before and 16.0 W after the first round, both above most readings under load, and 23.6 and 22.4 W around the final round. The two rounds differ by about 10 W at the same load. The reading follows what else the GPU is doing and its recent history, not this workload. Other applications held 6.3 GB of GPU memory throughout.
- FPGA sample spread is about 0.10 W per condition, so each mean is good to about 0.01 W; the three smallest batch sizes read below idle, which is noise.
- On the FPGA, streaming costs power through the host, not the PL: at K = 512 the ARM core spins between releases and the module draws 0.22 W more than idle.
- The naive GPU and the CPU were not measured for power.

## 4. M4, jitter

p99 and maximum over the three runs of 3,000 frames (the p99 is the median of the three runs' p99s, the maximum is the largest of all 9,000 frames):

| Configuration | FPGA p99 | FPGA max | Tuned GPU p99 | Tuned GPU max |
|---|---|---|---|---|
| M1 back to back, 57,344, plain batch | 611.9 | 11,367 | 338.6 | 654 |
| M1 back to back, 57,344, overlapped | 509.2 | 50,340 | | |
| M1 paced, 57,344, overlapped | 504.3 | 736 | 464.9 | 836 |
| M2, K = 16 | 44.0 | 153 | 97.9 | 2,749 |
| M2, K = 64 | 13.4 | 164 | 351.0 | 625 |
| M2, K = 512 | 4.5 | **22,478** | 358.2 | 676 |
| Ensemble M1 back to back | 527.1 | 50,358 | 100.8 | 542 |
| Ensemble M1 paced | 509.8 | 563 | 530.9 | 2,524 |
| Ensemble M2, K = 64 | 16.4 | 53 | 105.3 | 2,894 |

- **The FPGA's maxima are worse than the GPU's in three configurations.**
  - Overlapped batch, back to back: about 50 ms in every run. This is Linux's real-time throttling of a host thread that never sleeps (50 ms out of every second). It does not occur paced.
  - Plain batch, back to back: one frame of 11.4 ms in 9,000. Not explained.
  - Streaming at K = 512: one frame of 22.5 ms in 9,000 (the other two runs' maxima are 67 and 65 µs). Not explained; the host spins for 29 of every 33 ms in this mode, so the same throttling is the likely cause. For a closed loop this matters more than the p99.
- In the other configurations the FPGA's maximum is the lower one: by 1.1 times for M1 paced, and by 4 to 55 times in streaming at K = 16 and K = 64 and for the ensemble.
- The GPU's p99 is 2 to 11 times its median in paced and streaming modes (the FPGA's is 1.02 to 1.3 times). My reading is that a few frames in a hundred meet a GPU that has dropped to a slower state in spite of the pings; this was not examined further.

## 5. M5, frame to decision

A 4-channel linear readout over all outputs with int8 weights, then a threshold; the clock stops when the 4 values are in host memory.

| N | FPGA | Tuned GPU, back to back | Tuned GPU, paced | Tuned GPU, streaming K = 64 |
|---|---|---|---|---|
| 100 | not measured | 33.7 / 63.7 | 124.4 / 293.4 | 59.2 / 91.9 |
| 1,000 | not measured | 38.8 / 86.9 | 166.7 / 570.9 | 61.9 / 428.9 |
| 10,000 | not measured | 44.0 / 203.7 | 169.6 / 903.6 | 63.1 / 455.4 |
| 30,000 | not measured | 55.9 / 225.2 | 180.4 / 508.7 | 66.3 / 413.9 |
| 57,344 | 54.8 / 58.7 at K = 16 with the readout on the host (1 run of 950 frames; 0 mismatches) | 83.8 / 93.1 | 284.0 / 477.2 | 64.4 / 360.4 |

- **There is no verdict for M5.** The fused readout exists only in the G3 design, which never ran on the board. The one FPGA number is a functional run with the readout computed on the ARM, at a different K than the GPU's streaming number; it is 15.5 µs above the FPGA's M2 at the same K.
- GPU: the readout is fused into the step kernel and only the four sums come back (3 runs of 3,000 frames back to back and at 57,344; 3 runs of 1,000 otherwise). The naive GPU and the CPU were not measured.
- In a real closed loop the decision could drive a stimulation trigger from the PL directly, with no host in the path. That was not built or measured.

### Per-run values of the verdict cells

Three runs' medians, then three runs' p99s (µs):

| Cell | FPGA medians | FPGA p99s | GPU medians | GPU p99s |
|---|---|---|---|---|
| M1 back to back, 57,344 (overlapped) | 488.3, 488.1, 488.1 | 509.2, 505.7, 514.6 | 72.9, 71.9, 71.9 | 338.6, 351.3, 311.0 |
| M1 paced, 57,344 (overlapped) | 488.7, 488.6, 488.7 | 513.0, 495.7, 504.3 | 182.1, 181.8, 184.0 | 464.9, 439.2, 503.9 |
| M2, K = 16 | 39.2, 39.3, 39.4 | 43.3, 44.0, 44.3 | 55.7, 57.1, 56.7 | 324.6, 97.0, 97.9 |
| M2, K = 64 | 12.1, 12.1, 12.1 | 13.8, 13.4, 13.3 | 44.6, 44.8, 44.7 | 351.0, 334.3, 360.2 |
| M2, K = 512 | 3.9, 4.0, 4.0 | 5.8, 4.5, 4.5 | 31.8, 31.9, 31.8 | 358.2, 357.6, 367.4 |
| Ensemble M1 back to back | 497.1, 496.8, 496.8 | 527.1, 524.6, 528.3 | 95.5, 95.4, 97.5 | 100.2, 100.8, 107.7 |
| Ensemble M1 paced | 500.0, 500.0, 499.8 | 509.8, 509.8, 506.7 | 215.8, 237.7, 239.0 | 530.9, 515.8, 545.4 |
| Ensemble M2, K = 64 | 12.4, 12.7, 12.6 | 15.9, 24.9, 16.4 | 81.4, 80.9, 80.6 | 370.3, 105.3, 95.4 |

Files: FPGA `results/gpu/g1_c8v.csv`, single runs at the other sizes `results/board_bench_c8_vs_n.csv`; GPU `results/gpu/g5_m1.csv`, `g5_m2.csv`, `g5_ens.csv`, `g5_m5.csv`, `g5_m3.csv`; FPGA power `results/overnight/g1_power_c8.csv`; first GPU round `results/gpu/g0_*.csv`.

## 6. Who wins, and the crossover

**By the win rule** (all three runs of one platform better than all three of the other; median and p99 separately):

| Metric | 57,344 neurons | Ensemble, 19,114 ROIs |
|---|---|---|
| M1 back to back | GPU / GPU | GPU / GPU |
| M1 paced | GPU / split | GPU / FPGA |
| M2, K = 16 | FPGA / FPGA | not measured |
| M2, K = 64 | FPGA / FPGA | FPGA / FPGA |
| M2, K = 512 | FPGA / FPGA | not measured |
| M3, total energy per frame | FPGA (1 run each; section 3) | FPGA (1 run each) |
| M5 | no verdict | not measured |

At 100 to 30,000 neurons the FPGA has single runs only, so no cell there has a verdict; the direction is in sections 1 and 2.

**Crossover N** [analytic: straight-line interpolation between the measured sizes on either side]:

| Metric | FPGA ahead up to | Measured points on either side |
|---|---|---|
| M1 back to back, median | about 3,300 neurons | 1,000: 13 against 36 µs; 10,000: 104 against 37 µs |
| M1 back to back, p99 | about 14,000 | 10,000: 113 against 147 µs; 30,000 (FPGA paced run): 327 against 195 µs |
| M1 paced, median | about 13,000 | 10,000: 106 against 136 µs; 30,000: 314 against 155 µs |
| M1 paced, p99 | about 43,000 with plain batch; a split at 57,344 with overlapped copies | 30,000: 327 against 474 µs; 57,344: 504 against 465 µs |
| M2 | no crossover: the FPGA is ahead at every size measured | 1,000, 10,000 and 57,344 |

The two sides still scale as the brief describes: the FPGA costs about 10 ns per neuron in batch mode (8.5 ns with overlapped copies), the tuned GPU a fixed 27 µs back to back or 125 µs paced plus under 1 ns per neuron. Streaming removes the per-neuron term from the FPGA's answer time, because only the last chunk is left when the last input arrives.

## 7. Forwarding steps, before and after

| Step | Before | After | State |
|---|---|---|---|
| Overlapped copies (G1): the host writes and reads in 8 chunks while the kernel runs | M1 at 57,344: 582.8 / 611.9 back to back, 585.4 / 618.0 paced | 488.1 / 509.2 and 488.7 / 504.3 | measured, 3 runs of 3,000, bit-exact |
| Streaming through the start offset (G1): chunks computed as they arrive | answer 585 µs after the frame is ready | 39.3 / 12.1 / 4.0 µs after the last chunk at K = 16 / 64 / 512 | measured, 3 runs of 3,000, bit-exact |
| Ensemble, overlapped and streaming, average on the host | 675 / 738 (batch, overnight run) | 500.0 / 509.8 paced; 12.6 / 16.4 streaming K = 64 | measured, 3 runs of 3,000, bit-exact |
| Doorbell (G3): one register write per chunk, no start and done handshake | host CPU 29.2 ms per frame at K = 512, of which 1.8 ms is work; M2 4.0 / 4.5 | not measured | see below |
| Hardware clock gate (G3): fast clock only while work is pending | 3.793 W at K = 64, 3.935 W at K = 512, clock fixed at 250 MHz | not measured | see below |
| Fused readout (G3b item 2): outputs forwarded into the readout sums | M5 54.8 / 58.7 at K = 16 with the readout on the host, 15.5 µs above M2 | not measured | see below |
| Ensemble forwarding on chip (G3b item 1, variant B) | ensemble with the average on the host, as above | not built | no build slot |
| State prefetched from DDR (G3c) | capacity 57,344 neurons | not measured | built, timing met, never loaded (section 8) |

**G3 (doorbell, clock gate, fused readout), build attempts** [post-impl]:

| | C = 8 build on the board | G3, attempt 1 | G3, attempt 2 (rebuild, 20:04 to 20:48) |
|---|---|---|---|
| Reset of the PL design | standard reset block | **reset input left open and tied to 0: the design is held in reset and cannot work** | connected to the PS reset; confirmed in the script's log and in the generated netlist |
| Critical warnings in the build log | | BD 41-759 (the open reset input) | none |
| Timing at 250 MHz, WNS / WHS | +0.028 ns | +0.099 / +0.010 ns | **+0.108 / +0.010 ns**, 0 failing endpoints |
| LUT | 31,377 (26.8%) | 32,490 (27.7%) | 32,714 (27.9%) |
| FF | 45,181 (19.3%) | 46,857 (20.0%) | 46,279 (19.8%) |
| DSP | 480 (38.5%) | 485 (38.9%) | 485 (38.9%) |
| Block RAM tiles | 21 (14.6%) | 85 (59.0%): the readout weights | 85 (59.0%) |
| URAM | 42 (65.6%) | 42 (65.6%) | 42 (65.6%) |
| Placer congestion | three windows at level 5 | none at level 5 or above | none at level 5 or above |
| Build time | | 73 min | 44 min (IP cache of attempt 1 reused) |
| Bitstream | md5 `40be675e`, `overnight-known-good-3` | md5 `b71d090d`, renamed `DO_NOT_LOAD_...` | md5 `c5d5bd2e`, kept as `UNVERIFIED_sagru_v4_g3b_c8_250mhz_id24d36ea3_c5d5bd2e.bit.bin` |

- **The rebuild met timing and has never been loaded.** HG5 and HG7 still have no measurement.
- What is checked for the rebuild: the reset block takes the PS reset; only the clock buffer and the enable generator sit on the free clock; the build log has no critical warning. What only the board can show: that the PS's AXI ports work on a clock that passes one cycle in 25 when idle, and that the doorbell and the readout behave as in simulation.
- **Both G3 bitstreams report the same build ID (0x24d36ea3),** because the ID belongs to the kernel IP and the kernel is the same. The build-ID check therefore cannot tell them apart; the file name and the md5 do. The ID should also cover the block design; this is not fixed yet.
- This is G3's second and last attempt under the brief. A first start of it stopped after 30 seconds, before synthesis, at my own pre-build check (section 12, item 4); I did not count that as an attempt.

## 8. The lane layout against the C = 8 build, and capacity

**Two-lane kernel (G2)** [post-impl]. Two complete C = 8 datapaths, each with its own half of the state memory, weights and multipliers; neuron address a goes to lane a & 1; a splitter and a merger with FIFOs are the only links. Together they finish one neuron per cycle.

| | C = 8 build (on the board) | Two-lane build |
|---|---|---|
| Timing at 250 MHz, WNS | +0.028 ns | **+0.002 ns** (WHS +0.010 ns, 0 failing endpoints) |
| LUT | 31,377 (26.8%) | 47,928 (40.9%) |
| FF | 45,181 (19.3%) | 62,689 (26.8%) |
| DSP | 480 (38.5%) | 960 (76.9%), inside the 80% exception |
| Block RAM tiles | 21 (14.6%) | 33 (22.9%) |
| URAM | 42 (65.6%) | 42 (65.6%) |
| Placer congestion | three windows at level 5 | none at level 5 or above |
| Router initial congestion | three windows at level 5 | four windows at level 5 |
| Worst path | 3.68 ns, 58% logic, DSP to DSP | 3.58 ns, 91% routing, 2 logic levels |
| DSP blocks fed through the cascade link | not counted | 702 of 960 |
| Vivado power estimate (vectorless) | 3.48 W | 4.06 W |
| Kernel time at 57,344 neurons | 460 µs [board] | 229 µs [analytic], not measured |

- **Timing was met on the first attempt, with no margin to speak of.** Implementation took 86.5 of the 90 minutes allowed.
- **The cascade links were used** with the chain coding style in HLS; no hand-written RTL was needed. Placement followed the two Pblocks.
- **What limits the clock is control, not data.** The worst paths start at the HLS pipeline's stall signal and end at DSP registers across the lane, with about 3 ns of routing. The sums are local; the pipeline enable is still one net over a whole lane. An HLS free-running pipeline, which replaces that net with local valid bits, is the next thing to try. It was not tried.
- The bitstream has never been loaded: no verify, no soak, no measurement, no tag.

**Capacity (G3c).** There is no new capacity yet: the DDR state cache was built at the end of the run and has never been loaded.

| [post-impl] | C = 8 build on the board | G3c build (doorbell, fused readout, DDR state mode; no clock gate), 20:51 to 21:50 |
|---|---|---|
| Timing at 250 MHz, WNS / WHS | +0.028 ns | **+0.124 / +0.010 ns**, 0 failing endpoints |
| LUT | 31,377 (26.8%) | 36,713 (31.3%) |
| FF | 45,181 (19.3%) | 53,351 (22.8%) |
| DSP | 480 (38.5%) | 485 (38.9%) |
| Block RAM tiles | 21 (14.6%) | 87 (60.4%) |
| URAM | 42 (65.6%) | 42 (65.6%): the state memory, reused as the cache |
| Placer congestion | three windows at level 5 | none at level 5 or above |
| Critical warnings in the build log | | none |
| Bitstream | md5 `40be675e` | md5 `b1d07219`, build ID 0x569fa4dd, kept as `UNVERIFIED_sagru_v4_g3c_nogate_c8_250mhz_id569fa4dd_b1d07219.bit.bin` |

- It is the first of G3c's two attempts, and it met timing with the standard reset block and the plain 250 MHz clock. I left the clock gate out on purpose: on the plain clock this bitstream can test the doorbell, the readout and the DDR mode even if the gated G3 design does not work.
- Before the build the design had passed C simulation bit-exact (including a planted stale prefetch, which is caught) and HLS at II = 1; the host program has the mode.
- Which limit comes first (kernel time, DDR bandwidth or the host) is not known, because nothing has run. From the design alone [analytic, not measured]: DDR mode costs about 6 clock cycles per neuron (2 to compute, 4 bus beats to write back and fetch a 256-bit record), so the PL would need 22 of the 33.3 ms at 917,504 neurons; a 40 MB record buffer, the size used on the board today, holds 1.31 million.

## 9. Board state, repair, and decisions for the user

**Board state.**
- Frozen since 18:16:27. It needs a power cycle. Nothing was reflashed or changed outside the app folder.
- After a boot no app is loaded, so booting is safe.
- **The app folder `/lib/firmware/xilinx/sagru` holds the first G3 bitstream (md5 `b71d090d`), which freezes the board at the first register access.** Until the folder is repaired, do not run `sw/board/deploy.py` and do not run `xmutil loadapp sagru`.
- The PL clock was 250 MHz at the last reading and no sysfs clock change was made after the 17:19 power cycle. The repair sets 250 MHz.
- The last verified bitstream is still `overnight-known-good-3` (C = 8). No new tag was given in this run.

**Repair** (never loads the bad file; replaces the bitstream while no app is loaded, then loads and verifies `overnight-known-good-3` on four golden tags):

```
KRIA_PW=<board password> python sw/board/deploy_v3.py --bit C:/Users/areeb/sagru-work/bitstreams/sagru_v3a_c8_250mhz_40be675e.bit.bin --mhz 250
```

It must end with `DEPLOY V3 PASS`. Afterwards delete `/home/ubuntu/sagru/host/sagru_prev.bit.bin` on the board: the install step keeps a copy of the bitstream it replaces, which this time is the bad one. On the laptop the bad file is named `DO_NOT_LOAD_...` and `deploy_v3.py` refuses it.

**Decisions for the user.**

1. **Power-cycle the board,** then run the repair or tell me to.
2. **Load the two-lane bitstream?** It is an ordinary design with the standard reset, so the worst expected outcome is output mismatches. With 0.002 ns of margin I would verify and soak it but not make it the default. Recommended next: one rebuild with a free-running pipeline for margin.
3. **Load the rebuilt G3 bitstream (md5 `c5d5bd2e`)?** It would be the first design with a gated clock to run on this board, and its predecessor froze it. I recommend an attended session: someone at the board, the short smoke test first (`g3_smoke.sh`), measurements only after that.
4. **The 14:12 freeze is unexplained.** By its planned timing the board was in the slow-clock sweep (PL clock changed through sysfs between streaming runs). The overnight run changed the clock through sysfs more than 54,000 times in its soak runs without trouble, so this is a suspicion only. Whether to test it attended is your call; I did not repeat the sweep unattended.
5. **A C++ CUDA host for the GPU?** The tuned GPU's host loop is Python. A launch plus synchronize costs 26 µs at 100 neurons, and I could not separate Python's share from the driver's. A C++ host needs the CUDA toolkit and a compiler installed on the laptop, which this run did not allow. If the batch comparison matters, this is the remaining fairness question, and it can only help the GPU.
6. **Re-run the GPU round with the screen saver off?** A Windows screen saver was on the GPU's process list at 20:02. The final round's latencies agree with the first round's, so I do not think it changed the timing, but the GPU's power reading was 10 W higher than in the first round. Changing that setting is yours to do.
7. **Which unverified bitstream first?** Three are waiting. I would load the G3c one first: it has the ordinary clock and reset, and it covers the doorbell, the fused readout (HG7, and the host-CPU half of HG5) and the DDR mode (HG8). Then the two-lane kernel (HG3). The gated G3 last, attended (the power half of HG5). The only build of the brief not yet made is variant B (HG6).
8. **About 1.5 hours of board time** would fill the gaps that need no new bitstream: three runs at 100 to 30,000 neurons for M1 and M2, and M5 with the readout on the host.

## 10. Hypotheses

| ID | Verdict | Evidence |
|---|---|---|
| HG1 | **Met** | M2 at 57,344, K = 64: FPGA 12.1 / 13.4 µs against 44.7 / 351.0 µs; every FPGA run beats every GPU run on both. Also met at K = 16 and K = 512. |
| HG2 | **Not met as written** | Overlapped M1 is 488 µs: kernel 460 µs plus 28 µs, against the "about 20 µs" predicted. 77% of the 123 µs of copies is hidden, not 84%. |
| HG3 | **Not measured** | The two-lane bitstream exists and met timing; the board was down. It cannot be met on the median as worded: one neuron per cycle is 229 µs of kernel time, and the tuned GPU's median is 72 µs back to back and 182 µs paced. |
| HG4 | **Met on total power**, 1 run per condition | FPGA module 123 to 125 mJ per frame in batch mode at every N; lowest GPU reading of either round 451 mJ. Above idle the comparison is weak, because the GPU has no stable idle. |
| HG5 | **Not measured** | The first G3 bitstream cannot work (reset held). The rebuild met timing and has not run on the board. |
| HG6 | **Not run** | Variant B was not rebuilt: the build slots went to G3, G2, the G3 rebuild and G3c, in the brief's order, and two hours of build time were lost to the disconnect. |
| HG7 | **Not measured** | The fused readout is in the G3 and G3c bitstreams, and neither has run on the board. |
| HG8 | **Not measured** | G3c was built (timing met at 250 MHz, WNS +0.124 ns) and has not run on the board. |
| HG9 | **Met at 250 MHz** in the first attempt (WNS +0.002 ns) | The 300 MHz clause does not apply: WNS is below +0.3 ns, so no 300 MHz attempt was made. |

## 11. Status of every track

| Track | Status | What exists, and why the rest is missing |
|---|---|---|
| G0, tuned GPU | **Done** | Tuning ladder, correctness check, M1 to M5 and the ensemble at every N, two rounds. The host is Python (decision 5). |
| G1, streaming and overlapped batch on the existing bitstream | **Partial** | Done: host modes, bit-exact; three runs of 3,000 frames at 57,344 and for the ensemble; power. Missing: three-run grid at the other sizes and M5 with the host readout (the first batch's output was lost at the disconnect and the board froze again before the repeat got that far); the slow-clock sweep (not repeated, decision 4). |
| G2, two-lane kernel | **Partial** | Done: design, C simulation bit-exact at II = 1, 27 of 29 planted bugs caught (the 2 survivors are equivalent mutants), one build with timing met. Missing: every board step. |
| G3, configuration accelerator | **Partial** | Done: doorbell, clock gate and fused readout designed; C simulation bit-exact; 51 of 53 planted bugs caught (same 2 equivalents); HLS at II = 1; host modes compiled. Attempt 1 built and unusable; attempt 2 built with the reset fixed, timing met (WNS +0.108 ns), no critical warnings. Missing: every board step. |
| G3b, forwarding | **Not run** (item 1) / **partial** (item 2) | Variant B: not rebuilt, no build slot. Fused readout: built inside G3, never ran. |
| G3c, DDR state cache | **Partial** | Done: design, C simulation bit-exact, 65 of 68 planted bugs caught (3 equivalent in this design), HLS at II = 1, host mode compiled, one build without the clock gate with timing met (WNS +0.124 ns). Missing: every board step, so no capacity figure. |
| G4, precomputation analysis | **Done** | `docs/precompute_analysis.md`. Recommendation: do not build it. |
| G5, final round | **Partial** | GPU: done in a quiet window, 18:48 to 20:01. FPGA: the batch of 17:28 to 18:04 on the existing bitstream stands in, because the board froze at 18:16. No new bitstream was measured. |
| G6, report | **Done** | This file; design report section 7 updated; what is left is listed in `PLAN.md`. |

Co-simulation was again not possible for these kernels (the tool fails while generating its RTL test bench, as in earlier runs); C simulation with planted bugs stands in, and for G2, G3 and G3c nothing has yet replaced the board check.

## 12. What went wrong

1. **The session was disconnected from about 15:10 to 17:11.** Everything it had started in the background stopped with it. Cost: two hours of build time, and the output of a two-hour board batch that was printed only to the lost connection. Since then builds and board batches are started detached and write to a file where they run.
2. **The board froze at 14:12.** Its system log ends at that minute without an error line. It was 88 minutes into the first measurement batch, which by its plan was then in the slow-clock sweep. It came back when the user power-cycled it at 17:19. The cause is not known.
3. **The first G3 bitstream froze the board at 18:16, and this was my error.** With the clock gate, Vivado's block automation added a second reset block and left its reset input unconnected; Vivado tied the input to 0, which for this active-low input holds the whole PL design in reset. The first register access from the host then never completed and the board stopped. Vivado had reported it as a critical warning in the build log. I did not read the log's critical warnings before loading, and the check I had written before the build covered clock pins only. The one reconnect the rules allow failed, so board work ended there.
   - Fixed: the block-design script connects every reset block to the PS reset and stops on any open clock or reset input; the build wrapper reads the build log and the generated netlist and renames an affected bitstream `DO_NOT_LOAD_...`; `deploy_v3.py` refuses such a file.
   - Consequence: the timing and resource numbers of that build describe a design that cannot work.
4. **The G3 rebuild stopped after 30 seconds at my new check,** which was too strict: it rejected an optional reset input that is open and tied to its inactive level in every earlier build. Corrected and restarted three minutes later.
5. **The first GPU grid was disturbed by this session's own activity** on the laptop (file edits, commits, short scripts): single outliers of 5 to 34 ms and p99 values that differed up to ten times between runs. Those numbers are interim; the verdicts use the final round, during which nothing else was started.
6. **The FPGA and GPU final rounds are not in one window,** as the brief asks: the FPGA numbers are from 17:28 to 18:04, the GPU's from 18:48 to 20:01. Board timing does not depend on the laptop, so I compared them as they are.
7. **GPU power is not repeatable** between rounds (section 3).
8. **The lane build's extra reports were cut off by the 90-minute limit** after implementation and the bitstream had finished. They were regenerated from the final checkpoint.
9. **A scripted edit of the host program broke its string literals once** (a newline escape was expanded by the shell). The compile on the board failed and the old binary stayed in place; fixed and recompiled.
10. **The lane kernel's chain form came out at II = 8 on the first try,** because an index guard hid from HLS that the eight weights of a slice come from eight different memories. Fixed by indexing directly; II = 1.
11. **A host thread that only spins is throttled by Linux for 44 ms every second** in streaming at K = 512. One minimal sleep per gap removed that; one unexplained 22.5 ms frame in 9,000 remains (section 4).
12. **A notebook entry called the board's system log volatile;** it is not, and the log is what dated the 14:12 freeze. Corrected in the notebook.

Deviations from the brief, each recorded in `PLAN.md` when it was decided:
- Paced and streaming cells at the sizes without a hypothesis use 3 runs of 1,000 frames, not 3,000 (time).
- The clock switch is a glitch-free gate on one clock (every cycle while work is pending, one in 25 otherwise), not a multiplexer between two clocks. The clock never stops.
- In G3c, write-back and fetch run one after the other between chunks, not overlapped with the computation.
- G3c was built on the doorbell kernel although G3 has not passed on the board (the design needs the doorbell), and without the clock gate.
- G3 was built before G2, because its source was ready first and the Vivado slot was free.
- M5 streaming was measured at K = 64 only.

## 13. How the numbers were taken

**Platforms.**
- **FPGA:** Kria KV260, the deployed fixed-point model (GRU, 16 hidden units, 12-bit weights and state), existing C = 8 bitstream at 250 MHz. The host is a C++ program on the board's ARM cores, pinned to one core at real-time priority (`sw/board/sagru_host2.cpp`).
- **Tuned GPU:** the development laptop (Ryzen AI 9 HX 370, RTX 5080 Laptop GPU, driver 591.84, Windows 11, power scheme "Turbo", mains power), float32. The host is a Python loop (`sw/baselines/gpu_bench.py`). Outputs are checked against the float64 reference before every block (error 2.8e-6, tolerance 1e-4).
- **Naive GPU and CPU:** the user's numbers from the brief (`torch.nn.GRUCell` with ordinary copies; 12 CPU threads; one run of 600 frames).

**What "tuned" means.** One hand-written CUDA kernel does the whole step and reads its inputs from, and writes its outputs to, page-locked host memory mapped into the GPU's address space. A frame is then one kernel launch and one synchronize, with no separate copies. For paced and streaming runs the host also sends a tiny "wake" kernel every 0.25 ms during the last 3 ms before work is due, because an idle GPU answers three to ten times slower than a busy one. A real system with a periodic camera could do all of this, so it is part of the baseline.

**Metrics** were fixed in `EXPERIMENTS.md` before any measurement. On both platforms a frame starts in an ordinary host array and its outputs must end in one. Chunks are multiples of 8 neurons: chunk size 8 x ceil(N / 8K), released 33.333 ms / (number of chunks) apart. A host may process all chunks released so far in one call when its platform is still busy.

**Win rule.** A platform wins a cell only if each of its three runs beats each of the other platform's three runs, separately for the median and for the p99. Anything else is a split.

**Quiet window for the final GPU round:** 18:48:29 to 20:00:59, no Vivado, HLS, compile, script, edit or commit on the laptop. Open besides the benchmark: the editor, this session (idle), Firefox, Discord, Steam, vendor utilities, and a screen saver.

## 14. The GPU tuning ladder (G0)

M1 back to back, 3 runs of 3,000 frames, median / p99 in µs [desktop], first round (`results/gpu/g0_ladder.csv`):

| Step | 100 | 1,000 | 10,000 | 30,000 | 57,344 |
|---|---|---|---|---|---|
| naive: `torch.nn.GRUCell`, ordinary copies | 191 / 789 | 199 / 715 | 216 / 596 | 239 / 731 | 257 / 825 |
| + pinned host buffers, preallocated device buffers | 206 / 695 | 233 / 691 | 222 / 604 | 202 / 621 | 259 / 675 |
| + the step as one CUDA graph | 118 / 418 | 123 / 436 | 153 / 482 | 205 / 607 | 240 / 542 |
| graph + TF32 (timing only) | 118 / 428 | 121 / 436 | 148 / 477 | 171 / 472 | 224 / 547 |
| graph in FP16 (timing only) | 101 / 408 | 118 / 451 | 145 / 453 | 172 / 485 | 206 / 519 |
| `torch.compile` | failed | 232 / 665 | 180 / 600 | 186 / 681 | 247 / 608 |
| fused CUDA kernel, ordinary blocking copies | 89 / 355 | 95 / 384 | 94 / 354 | 165 / 465 | 202 / 495 |
| fused kernel, pinned blocking copies | 89 / 380 | 102 / 387 | 99 / 381 | 135 / 431 | 167 / 451 |
| fused kernel, copies and kernel as one CUDA graph | 122 / 414 | 129 / 410 | 118 / 372 | 166 / 441 | 196 / 466 |
| **fused kernel, zero-copy mapped host buffers (kept)** | **28 / 97** | **32 / 145** | **36 / 158** | **46 / 198** | **78 / 346** |
| compute only (inputs and outputs stay on the device) | 26 / 104 | 32 / 153 | 30 / 120 | 41 / 167 | 62 / 276 |
| kept configuration, final round | 27 / 92 | 36 / 164 | 37 / 147 | 49 / 195 | 72 / 339 |

- **Kept:** the fused kernel, zero-copy mapped host buffers, the state on the device, and the wake pings for paced and streaming runs.
- **Not kept:** pinned copies, the CUDA graph, TF32, FP16 and `torch.compile`; each was slower than the fused kernel. FP16 and TF32 were therefore not taken to the accuracy check. `torch.compile` has no Triton backend on Windows.
- On this laptop every separate driver operation (a copy, a launch, a synchronize) costs about 30 µs whatever its size. The gain comes from removing the copies, not from the arithmetic.
- The tuned GPU's compute-only time at 57,344 is 62 µs, against 153 µs in the user's measurement.
