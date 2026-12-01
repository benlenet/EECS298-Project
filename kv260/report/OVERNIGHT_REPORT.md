# Overnight report, 2026-11-30

Unattended run of `PROMPT_OVERNIGHT.md` (milestones O0 to O6), 00:40 to 07:30. Evidence labels as in the design report: [board], [post-impl], [HLS-est], [fixed-sim], [float-sim]. Every board number below comes from a run that matched the golden outputs with 0 mismatches. Commands, file names and the full tables are in `EXPERIMENTS.md` (entries dated 2026-11-30, "O0" to "O5" and "C = 8"); the design report has the short version in section 13.

## 1. What changed, and the new headline numbers

All at full capacity (57,344 neurons, or 19,114 delay-ensemble ROIs), paced at 30 Hz, measured on the KV260 [board] unless marked.

| | Start of the night | Now | How |
|---|---|---|---|
| **End-to-end p99, 57,344 neurons** (write inputs, run the kernel, read outputs) | 2.30 ms | **0.61 ms** | host data path: 2.30 -> 1.07 ms; new bitstream with 2 cycles per neuron instead of 4: 1.07 -> 0.61 ms |
| Latency p99 of the delay ensemble, 19,114 ROIs, including alignment and averaging | 2.32 ms | **0.74 ms** | same two steps |
| **Host CPU per frame** | 2.42 ms | **0.32 ms** | the host sleeps until just before the kernel finishes instead of busy-polling |
| **Paced SOM power** | 3.67 W | 3.78 W as left on the board; **3.29 W** with per-frame clock scaling (same p99; host CPU per frame then 0.98 ms) | the faster kernel costs 0.11 W at a fixed 250 MHz; raising the PL clock only while a frame runs saves 0.49 W from there |
| **Capacity** | 57,344 neurons / 19,114 ensemble ROIs | unchanged | the 9-bit state failed its accuracy gate [fixed-sim] |
| Kernel time per frame, 57,344 neurons | 0.919 ms | 0.460 ms | 8 recurrent columns per cycle (C = 8) |
| SET_BANKMAP / RESET_STATE, 57,344 neurons | 1.91 ms | 0.23 ms | 128-bit map port |
| Weight-bank slots; commands on a subset of neurons | 4; no | 8; yes | kernel v3 |
| **Bit-exact status** | | 0 mismatches everywhere | all five golden tags; soak runs with every frame checked: 2.4 billion outputs on the final bitstream, 1.1 billion with per-frame clock scaling on the previous one |

Accuracy is unchanged: no weights and no number formats were touched.

## 2. Board state

- **Loaded now:** kernel v3 variant A with C = 8, bitstream md5 `40be675e...`, tag `overnight-known-good-3`, PL clock fixed at 250 MHz (249.999998). Re-checked at 07:26 after all other work: same md5, same clock, `sagru_host verify` PASS with 0 mismatches. Timing met (WNS +0.028 ns); 26.8% LUT, 38.5% DSP, 14.6% BRAM, 65.6% URAM [post-impl]. The unmodified v2 host program runs on it (`sagru_host verify`: all four earlier golden tags PASS); the new host program is `~/sagru/host/sagru_host2` (source `sw/board/sagru_host2.cpp`; the kept configuration is `cfg=o1,v3=1,cyc=2`).
- **Also verified tonight and kept outside git** in `C:\Users\areeb\sagru-work\bitstreams\`: variant A with C = 4 (md5 `a6274d53...`, tag `overnight-known-good-2`, WNS +0.044 ns). Install either with `python sw/board/deploy_v3.py --bit <file>`.
- **Previous known-good app folder** (the v2 bitstream md5 `d789a468...`): `/lib/firmware/xilinx/sagru_known_good_20261130` on the board.
- **Restore command** (tested tonight, "RESTORE PASS"), from the repository on the laptop:

  ```
  KRIA_PW=<board password> python sw/board/deploy_v3.py --restore
  ```

  or on the board itself:

  ```
  sudo sh -c 'xmutil unloadapp; systemctl stop dfx-mgr; rm -rf /lib/firmware/xilinx/sagru; cp -a /lib/firmware/xilinx/sagru_known_good_20261130 /lib/firmware/xilinx/sagru; systemctl start dfx-mgr; sleep 15; xmutil unloadapp; xmutil loadapp sagru'
  ```

  Always unload the app before stopping dfx-mgr (section 7).
- Nothing outside `/lib/firmware/xilinx/sagru` and that backup folder was changed. No packages, services, boot files or persistent system settings were touched. The PL clock changes were run-time writes that each run undid; the clock reads 249,999,998 Hz.

## 3. Decisions for you

1. **Which bitstream to deploy.** My recommendation: the C = 8 build that is loaded now. It halves the kernel time, passed every check, and old host software runs on it unchanged. Its costs: 0.11 W more at a fixed 250 MHz, 480 instead of 288 DSP, and timing slack of 0.028 ns instead of 0.044 ns. If you prefer the smaller change, variant A at C = 4 is verified too.
2. **Operating mode: CPU first or power first.** Fixed 250 MHz (as left): 3.78 W, 0.32 ms host CPU per frame. Per-frame clock scaling (`clklow=10,clklead=600`): 3.29 W, the same p99, 0.98 ms host CPU per frame. Writing the clock divider register directly, instead of going through the kernel's clock framework, would remove that CPU cost; I did not do it without your go-ahead.
3. **One more build for variant B (on-chip ensemble combine)?** It is bit-exact on the board at 200 MHz and worth having for ensembles (latency -12.5%, host CPU -70%, I/O -67%), but it missed timing at 250 MHz twice, so I stopped, as the brief says. The cause is known (the history memory's block-RAM read is not registered); the fix is one storage directive and one build of about 50 minutes.
4. **Interrupt or hybrid wait.** The interrupt works but is slower (p99 +8%) and saves only 5% host CPU. I kept the hybrid loop as the default.
5. **9-bit state.** It failed on count bias, not on correlation. A fine-tune with the 9-bit state in the loop might pass; that would be a new pre-registered experiment. Until then capacity stays at 57,344 neurons.
6. **Still open from before:** C5 (timing the session indicator check on the A53) was not approved and not run. Confirming the delay ensemble on the EXC test split would be the split's third use. The 200 ms-target GCaMP8 bank is not exported. No pull request was opened for the hardware branch in the team repository.
7. **Two leads from the algorithm track** (section 6), each needing its own pre-registered round: per-cell spike size as a model input, and a windowed model for cross-indicator generalization.

## 4. Every track

| Track | Status | Result in one line |
|---|---|---|
| 200 ms bank test (your request) | done | our GCaMP8 bank trained on the 200 ms target is level with the team model on its own metric (0.941 vs 0.941 on GCaMP8s); the team model's lead was its training target [float-sim] |
| O0 ensemble on the board + baseline profile | done | delay-ensemble golden stream PASS; profile at 57,344 neurons and 19,114 ROIs |
| O1 host data path | done | p99 2.30 -> 1.07 ms, host CPU per frame -87%; tag `overnight-known-good-1` |
| O2 variant A (interrupt, wide map port, start offset, 8 banks) | done, on the board | bit-exact; map commands 8.3x faster; the interrupt is not better than the hybrid loop; tag `overnight-known-good-2` |
| O2 variant B (input forwarding, on-chip combine) | partial: verified on the board at 200 MHz; **dropped at 250 MHz after two timing failures** | WNS -0.124 and -0.169 ns |
| O2 frame-boundary pipelining | not built, by measurement | per-call overhead is 1.2 us of 919 us; at most 0.14 us to gain |
| C = 8 kernel (my addition; decision recorded in `PLAN.md`) | done, on the board | kernel 919 -> 460 us, p99 1.07 -> 0.61 ms; tag `overnight-known-good-3` |
| O3 9-bit state | accuracy done; hardware not built | gate fails: the median r is kept (drop at most 0.006), count bias moves by up to 0.31 |
| O4 8.1 burst diagnostic | done | neither oracle context (-14%) nor look-ahead (-15%) brings bursts within +-10% |
| O4 8.2 windowed CNN | done | gate fails on EXC validation at high noise |
| O4 8.3 GCaMP8 delay ensemble | done | +0.006 r, below the +0.01 gate |
| O5 300 MHz attempt | one attempt, timing not met; nothing loaded on the board | variant A (C = 4) from an IP synthesized for 3.333 ns: WNS -0.349 ns estimated after placement and physical optimization, -0.322 ns when routing started, routing congestion level 5 [post-impl, before routing]. I stopped the build at 07:29: the router had spent 1 h 46 min in its first rip-up pass, against 50 to 62 min for a whole 250 MHz build, so there is no routed figure. 250 MHz stays the clock. |
| O5 power at lower clocks | done, extended to per-frame clock scaling | -0.24 W at a fixed 100 MHz; -0.375 W (-10.2%) with per-frame scaling at the 250 MHz latency |
| O5 routing report | done | congestion, worst paths and power estimate saved for every build from variant B on (`results/postimpl_*`) |
| O6 this report, design report section 13 | done | |

## 5. Before / after tables

### 5.1 Host data path (O1) [board], the v2 bitstream

Where a frame's time went at the start (median, 57,344 neurons): input write 547 us (ensemble 217), kernel 919 us, output read 782 us, ensemble de-interleave and average 326 us.

| Change (one at a time) | Effect | Kept |
|---|---|---|
| Output buffer cacheable, invalidated from user space after each kernel call | output read 782 -> 74 us | yes |
| Input buffer cacheable, cleaned before each call | input write slower (547 -> 599 us) | no: the input stays write-combining |
| Prepared int16 frame, one memcpy | input 547 -> 49 us | yes |
| Ensemble: the producer writes each ROI straight into its three slots | input 217 -> 36 us | yes |
| Compile with -O3 (the compiler vectorizes the averaging loop) | averaging 326 -> 84-105 us | yes |
| Hand-written NEON averaging | 106 us, slower than the compiler's | no |
| Outputs processed in place | 0.5% | no (below the 10% rule) |
| Hybrid wait: sleep until 40 us before the expected finish, then poll | host CPU per frame 1,210 -> 320 us at the same latency; the 50 ms real-time throttling stalls of long back-to-back runs disappear | yes |
| Double buffering (the host prepares frame t+1 and reads t-1 while the kernel runs t) | throughput +13%, latency doubles | available, not used at 30 Hz |

| Paced at 30 Hz | Start | After O1 |
|---|---|---|
| Single bank e2e p50 / p99 / max | 2,248 / 2,300 / 2,381 us | 1,045 / 1,068 / 1,204 us |
| Ensemble latency p50 / p99 | 2,258 / 2,316 us | 1,135 / 1,216 us |
| Host CPU per frame, single / ensemble | 2,416 / 2,232 us | 321 / 459 us |
| Paced power, single / ensemble | 3.673 / 3.679 W | 3.655 / 3.661 W |

### 5.2 Kernel v3 (O2 and C = 8) [board], [post-impl]

| | v2 | v3 variant A, C = 4 | v3 variant A, C = 8 (loaded) |
|---|---|---|---|
| Timing at 250 MHz (WNS) | +0.054 ns | +0.044 ns | +0.028 ns |
| LUT / FF / DSP / BRAM36 / URAM | 26,329 / 35,743 / 288 / 27.5 / 42 | 26,928 / 36,172 / 288 / 29 / 42 | 31,377 / 45,181 / 480 / 21 / 42 |
| Largest share of the device | URAM 65.6% | URAM 65.6% | URAM 65.6% (DSP 38.5%) |
| Kernel time, 57,344 neurons | 919 us | 919 us | 460 us |
| Single bank e2e p50 / p99, O1 host | 1,045 / 1,068 us | 1,044 / 1,069 us | 586 / 614 us |
| Ensemble latency p50 / p99 | 1,135 / 1,216 us | 1,134 / 1,208 us | 675 / 738 us |
| Back-to-back frames per second, 57,344 neurons | 912 | 916 | 1,580 |
| SET_BANKMAP, RESET_STATE at 57,344 neurons | 1,915 us | 230 us | 230 us |
| Bank slots | 4 | 8 | 8 |
| Commands on a subset (start offset) | no | yes; 1,024 neurons: 4.6 us | yes |
| Completion interrupt | not wired | wired (UIO) | wired |
| Paced power at a fixed 250 MHz | 3.67 W | 3.67 W | 3.78 W |

Checks behind this table: C-sim with 0 mismatches for every flag combination; 17 new planted bugs, all caught (the only survivors are the two known equivalent mutants of the v2 suite); on the board, for each of the two v3 bitstreams, the four earlier golden tags with the old host program, eight banks with shadow-slot prefetch, and the stream at the top of the address range in up to three passes per frame, with polling and with the interrupt; soak runs on the C = 8 bitstream with every frame checked (30,000 frames at 57,344 neurons, 20,000 ensemble frames, 9,000 paced frames with clock scaling).

Interrupt against the hybrid wait (variant A, 57,344 neurons, paced): e2e p99 1,159 vs 1,069 us; host CPU per frame 304 vs 322 us; paced power 3.666 vs 3.688 W (a difference at the sensor's resolution). The hybrid loop is awake before the kernel finishes; the interrupt wakes the host afterwards.

### 5.3 Variant B (ensemble forwarding and on-chip combine)

- One input per ROI is forwarded to its three slots; the delay-aligned average is computed on chip, one output per ROI, bit-identical to the host's average. C-sim passes; 41 of 43 planted bugs are caught (the same two equivalents); II = 1 [fixed-sim], [HLS-est].
- **Timing: missed at 250 MHz twice, so the variant is dropped for now.** First implementation: WNS -0.124 ns, 1,349 failing endpoints, on DSP-to-DSP routes of the recurrent sum (the 53 BRAM36 of the history memory push the DSP chain apart). Second, from an IP with a deeper pipeline: the DSP paths are fixed, but WNS is -0.169 ns on 77 endpoints, mainly the history memory's read through a cascade of 7 block RAMs with no output register [post-impl]. Resources were inside the budget both times (BRAM 52-57%).
- **Function, on the board at 200 MHz** (where the first bitstream's timing is met; not a headline number) [board]: forwarding and combine are bit-exact (21,600 and 8,640 outputs, with polling and with the interrupt). For 19,114 ROIs the on-chip combine cuts the ensemble latency by 12.5% (p99 by 16.8%), host CPU per frame by 70% (455 -> 135 us) and the bytes moved by 67% each way. Forwarding alone halves the input write but moves latency by only 1%.

### 5.4 PL clock and power (O5) [board]

Fixed clock, v2 bitstream, O1 host configuration (one write to `/sys/devices/platform/axi/axi:clocking0/set_rate`, no rebuild, not persistent):

| PL clock | Idle W | Paced W, 57,344 neurons | e2e p99 | Share of the 33.3 ms frame |
|---|---|---|---|---|
| 250 MHz | 3.62 | 3.668 | 1.08 ms | 3.2% |
| 143 MHz | 3.45 | 3.510 | 1.78 ms | 5.3% |
| 100 MHz | 3.38 | 3.427 | 2.46 ms | 7.4% |
| 50 MHz | 3.30 | 3.358 | 4.76 ms | 14.3% |
| 25 MHz | 3.27 | 3.319 | 9.35 ms | 28.0% |

The saving is idle power (the clock tree); running the kernel costs about 0.05 W on top at any rate. Since the kernel works for under 1 ms of every 33.3 ms, the clock can be high only then (`sagru_host2 ... clklow=10,clklead=600`):

| Configuration | Paced W, single / ensemble | Single e2e p50 / p99 | Host CPU per frame |
|---|---|---|---|
| Variant A, C = 4, 250 MHz fixed | 3.672 / 3.671 | 1,055 / 1,081 us | 0.32 ms |
| Variant A, C = 4, 250 <-> 10 MHz, raised when the frame arrives | 3.294 / - | 1,372 / 1,428 us | 0.97 ms |
| Variant A, C = 4, 250 <-> 10 MHz, raised 0.6 ms before the frame is due | 3.297 / 3.299 | 1,058 / 1,113 us | 0.99 ms |
| C = 8, 250 MHz fixed (as left on the board) | 3.781 / 3.780 | 596 / 624 us | 0.32 ms |
| **C = 8, 250 <-> 10 MHz, raised 0.6 ms before the frame is due** | **3.291 / 3.327** | **595 / 620 us** | 0.98 ms |

A clock change takes 0.32 ms through the kernel's clock framework; issued ahead of a periodic frame it costs no latency, only host CPU time. Soak runs with every frame checked and the clock changing twice per frame: 27,000 paced frames on variant A (1.07 billion raw and 171 million averaged outputs) and 9,000 on the C = 8 bitstream, 0 mismatches, no clock raise late.

### 5.5 9-bit state (O3) [fixed-sim]

State `<9,1>` against the deployed `<12,2>`, same weights, one pre-registered comparison. Drop of the median r averaged over noise levels: at most 0.006. Median bias at native noise: generalist on EXC validation -0.07 -> +0.25; delay ensemble on held-out data +0.27 -> +0.17; GCaMP8 bank: r at native noise -0.0053 against a limit of 0.005. Three of five model-and-set pairs fail, so the gate fails and no 2-column URAM packing was built.

## 6. Algorithm track (O4) [float-sim], one pre-registered attempt each

| Experiment | Gate | Result | Outcome |
|---|---|---|---|
| 8.1 Burst diagnostic, EXC validation, native noise | burst count bias within +-10% | deployed recipe -23.8% (isolated-spike count 1.17); with the oracle single-spike size as an input -13.8% [-23.6, +4.5] (isolated 1.02, r unchanged); CNN with about 1 s of look-ahead -14.9% [-29.4, +14.6] (isolated 1.39) | **neither fixes it** by the rule. The oracle input removes the isolated-spike over-count and about 0.10 of the 0.24 burst deficit; the CNN only counts everything higher. About -0.14 remains with both. |
| 8.2 Windowed causal CNN (48 frames back, d ahead) against the GRU at the same delay | at least +0.02 median r at nu 6 and nu 8, EXC validation | d = 8: +0.002 / -0.006; d = 16: +0.003 / +0.003 (native noise: +0.036 at both delays) | **fail.** It costs 11x the MACs and 36x the per-neuron buffer of the GRU. On held-out datasets (description only) the d = 16 CNN is ahead by +0.03 to +0.05 at every level. |
| 8.3 GCaMP8 delay ensemble (d = 4 / 6 / 8) against the d = 8 bank | at least +0.01, mean over levels | +0.0061 [+0.0054, +0.0067]; +0.008 native, +0.003 at nu 8 | **fail.** Real but small, and it costs three slots per ROI. |

## 7. What went wrong

- **A false PASS from my deploy script.** The first install of variant A stopped dfx-mgr (for the backup copy) while the app was loaded. That leaves the app's device-tree overlay applied; the restarted daemon does not know it, and `xmutil loadapp` then prints "loaded to slot 0" while the kernel refuses the overlay, so the old bitstream kept running. The script's check passed because the old bitstream also passes the old golden tags. I caught it from the kernel log and the frame counter before recording any v3 number, recovered with a plain `xmutil unloadapp; xmutil loadapp sagru`, and fixed the script: it unloads before stopping the daemon and requires proof that the new design is in the PL.
- **Variant B missed timing at 250 MHz in both builds** and was dropped (section 5.3). About 100 minutes of build time went into it.
- **The 300 MHz attempt did not close and ran long.** It was 0.35 ns short after placement, and I stopped it at 07:29 with the router still in its first pass after 1 h 46 min. It held the one Vivado slot from 05:07, so nothing else was built after the C = 8 kernel; I should have set a time limit for it when it started.
- **A register left set.** After a run in ensemble mode the unmodified v2 verify program failed, because the new `ens_mode` and `n_start` registers keep their values between programs. `sagru_host2` now clears them when it exits. Any v3 host program must do the same.
- **The first O0 profile was built with -O2**, the later runs with -O3. Where host CPU time matters, the tables compare against the -O3 rebuild of the baseline (2.42 ms per frame; 3.22 ms as first profiled).
- **The power runs check the first 900 of their 1,200 frames.** The soak runs with every frame checked were added for that reason.
- The 150 MHz request gives 142.857 MHz on this clock generator; the row is labelled with the actual rate.
- Three algorithm gates and the 9-bit gate failed. They are results, reported as such; nothing was re-run.
