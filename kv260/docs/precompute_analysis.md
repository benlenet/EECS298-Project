# Idle-time precomputation: analysis (GPU run, G4)

Analysis only; nothing here was built. Question: the fabric is idle for about 98% of every frame. Could it use that time to do most of a neuron's work before the next input arrives, so that less is left on the latency-critical path?

**Recommendation: do not build it.** It would cut batch latency about 4 to 10 times, but only for at most about 8,000 neurons (14% of today's capacity), and for that use streaming already answers in 4 to 12 µs on the existing bitstream.

## 1. The kernel's GRU formula

From `hls/src/sagru_core.h` (`sg_update`) and `ref/fixed_gru.py`:

```
a_r = Q_p(W_ir x + W_hr h + b_r)        r = sigmoid(a_r)
a_z = Q_p(W_iz x + W_hz h + b_z)        z = sigmoid(a_z)
u   = Q_u(W_hn h + b_hn)
a_n = Q_p(W_in x + b_in + r * u)        n = tanh(a_n)
h'  = Q_h(n + z * (h - n))
y   = Q_y(relu(Q_p(w_o . h' + b_o)))
```

The reset gate is applied after the recurrent product, as in PyTorch. So all three recurrent products (`W_hr h`, `W_hz h`, `W_hn h`) depend only on the previous state `h`, which is known as soon as the previous frame has been processed.

## 2. Multiplies before and after the input arrives

Per neuron, H = 16:

| Part | Multiplies | Needs the new input? |
|---|---|---|
| Recurrent products, 48 gate rows × 16 state values | 768 | no: can be done in the idle time after the previous frame |
| Input products `W_i x` (48 rows, one input) | 48 | yes |
| `r * u` | 16 | yes |
| `z * (h - n)` | 16 | yes |
| Readout `w_o . h'` | 16 | yes |
| **On the critical path** | **96 of 864 (11%)** | |

Two table look-ups per hidden unit (sigmoid twice, tanh once: 48 in total) also stay on the critical path.

## 3. Memory to keep the precomputed values bit-exactly

The quantisers `Q_p` round the exact sum of the input part and the recurrent part. Rounding the two parts separately gives different bits, so the recurrent sums of the r and z rows must be stored exactly:

- weights `<12,3>` (9 fraction bits) times state `<12,2>` (10 fraction bits): 19 fraction bits;
- 16 products and the bias: at most 9 integer bits (the bound proved in `fixed_gru.acc_report`);
- so 28 bits per value, 32 values: **896 bits**.

The n rows are easier: `u` is itself quantised (16 bits) before it is used, so storing `u` is exact: 16 values, **256 bits**.

The state `h` is still needed for the blend (192 bits). Total per neuron: 896 + 256 + 192 = **1,344 bits, 7 times today's 192**.

## 4. Capacity and projected latency

- A URAM block holds 4,096 words of 72 bits. 1,344 bits need 19 blocks side by side; the 70% budget allows 44 blocks, so two rows fit: **8,192 neurons** (38 blocks). Spilling into the free block RAM (about 79 BRAM36 inside the budget) would add roughly 2,000 more.
- The idle-time pass (768 multiplies per neuron on the existing 8-column array, 2 cycles per neuron) takes 8,192 × 8 ns = 66 µs after each frame. That fits easily.
- The critical path needs 96 multipliers per neuron. With one neuron per cycle: 8,192 × 4 ns = **33 µs** per frame. With four neurons per cycle (384 multipliers, as many as the 8-column array uses today): **8 µs**. Add about 10 µs for the first input chunk, the control calls and the last output chunk when the copies overlap the kernel (measured overheads of G1) [analytic].

## 5. Comparison at that size

Nearest measured size: 10,000 neurons.

| Batch latency (M1), median | Back to back | Paced at 30 Hz | Evidence |
|---|---|---|---|
| FPGA today, 8-column kernel, 10,000 neurons | 104 µs | 105 µs | [board] |
| FPGA today, scaled to 8,192 neurons | about 85 µs | about 85 µs | [analytic] from the line above |
| Tuned GPU, 10,000 neurons | 39 µs | 116 µs | [desktop], G0 |
| Precomputation, 8,192 neurons, one neuron per cycle | about 43 µs | about 43 µs | [analytic] |
| Precomputation, 8,192 neurons, four neurons per cycle | about 18 µs | about 18 µs | [analytic] |

So precomputation would move the FPGA from behind the tuned GPU to level with it (one neuron per cycle) or ahead of it (four per cycle) in back-to-back batch latency, at 8,192 neurons. Paced at 30 Hz the FPGA is already ahead at this size, because the GPU answers more slowly after idling.

The price is capacity: 8,192 neurons instead of 57,344. And when the inputs arrive spread over the frame, as from a scanning microscope, the existing bitstream already answers 4 to 12 µs after the last chunk at any size up to 57,344 (G1). Precomputation would only help a user who has few neurons, gets whole frames at once, and needs a batch latency under about 85 µs.

## 6. Precomputed values through the G3c cache

G3c keeps the state in DDR and fetches each chunk's state into an on-chip cache before the chunk is released. Could the same prefetch also bring the precomputed recurrent sums, so that only the 96 input-dependent multiplies are left when a chunk arrives?

- **Record size.** State plus sums are 1,344 bits per neuron (section 3): 11 bus words of 128 bits instead of G3c's 2.
- **Where the sums come from.** After a chunk has been computed, its new state is known; the existing 8-column array can then compute the next frame's recurrent sums in idle time (2 cycles per neuron) and write them back with the state.
- **Traffic.** 11 words in and 11 words out per neuron and frame: 352 bytes. At 57,344 neurons and 30 Hz that is 0.6 GB/s on average, against 0.11 GB/s for G3c. At one bus word per clock cycle the housekeeping of a chunk takes 22 cycles per neuron (88 ns) instead of G3c's 4 (16 ns) [analytic; G3c's measured rate is in `GPU_REPORT.md` if that phase ran].
- **Cache size.** The 42 URAM blocks hold 57,344 words of 216 bits. At 1,344 bits per slot that is 9,216 slots, 4,608 per cache half, so a chunk can have at most 4,608 neurons (at 57,344 neurons: K of 13 or more).
- **What it would save.** After the prefetch, a chunk needs one cycle per neuron on a 96-multiplier datapath instead of two cycles on the 384-multiplier array. For the K = 64 chunk of 896 neurons that is 3.6 us instead of 7.2 us of kernel time. The measured streaming latency at K = 64 is 12 us, of which the rest is the host's write, the control access and the read, so the latency would fall to about 8.5 us; with four neurons per cycle to about 6 us. At K = 512 a chunk's kernel time is already 0.9 us of 3.9 us, so nothing is gained [analytic, from the G1 measurements].
- **Capacity by time.** Each neuron would cost about 88 ns of housekeeping, 8 ns of precomputation and 4 ns of critical-path work per frame: about 330,000 neurons at 30 Hz, less than G3c's state-only cache can reach [analytic].

So the G3c prefetch could carry the precomputed sums, and every fetch would still be a hit. It would buy 4 to 6 us of streaming latency at K = 64 and nothing at K = 512, for 5.5 times the DDR traffic, a second datapath, and a lower capacity than G3c alone. The recommendation at the top stands.

This is an estimate. The unknowns are the sustained two-way burst rate on the HP port with 11-word records and the DDR controller's arbitration against the A53.
