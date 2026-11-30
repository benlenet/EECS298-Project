# Assigning weight banks to cells

The kernel holds four weight banks on chip and runs every neuron (ROI) with the bank its bank-map entry names. Banks
differ only in weights, so switching costs nothing at run time. Choosing the right bank does matter: a bank trained for
another indicator or cell type can be much worse than the generalist (table below).

## The four banks (N1, `results/n1_gate.csv`, `results/n1_cross.csv`)

Golden stream and payloads for C-sim: `ref/golden/txt_h16d8relu_w12h12_n1/`.

| Bank | Model | Use for | Held-out gain over the generalist (median r, native) |
|---|---|---|---|
| 0 | generalist (deployed S0) | excitatory cortical / hippocampal neurons with GCaMP6f/6s, GCaMP5k, OGB-1, Cal-520, R-CaMP, jRCaMP; anything not listed below | reference |
| 1 | GCaMP8 bank (`gcamp8_all_a_s0`, full fine-tune on DS30-32) | GCaMP8f/m/s; also GCaMP7f and XCaMP-Gf (never trained on, still better) | GCaMP8 +0.135 [0.119, 0.144]; GCaMP7f +0.14; XCaMP-Gf +0.25 |
| 2 | interneuron bank (`interneurons_all_b_s0`, shared core on DS22-27 and DS33) | cortical PV / SST / VIP interneurons (OGB-1 or GCaMP6f) | +0.021 [0.009, 0.041] (+0.035 averaged over noise levels); bias -0.82 -> +0.11 |
| 3 | spinal cord bank (`spinal_all_b_s0`, shared core on DS40-41) | spinal cord neurons (GCaMP6s, excitatory or inhibitory) | +0.046 [0.034, 0.064]; r stays low (about 0.45) |

The cost of the wrong bank is large. On EXC validation neurons, at native noise, compared with the generalist:

| Bank used by mistake on EXC neurons | Change in median r |
|---|---|
| GCaMP8 bank | −0.16 |
| interneuron bank | −0.09 |
| spinal cord bank | −0.18 |

GCaMP8-recorded interneurons (DS33) gain nothing from any bank. Use the generalist or the interneuron bank for them.

On GCaMP7f, a bank trained only on GCaMP7f was about 0.03 better than bank 1 on 4 held-out cell groups. That is too few
groups to deploy it.

## Output delay

All four deployed banks output the estimate for frame t − 8 at frame t (267 ms), so outputs line up across banks.

A GCaMP8 bank trained at a 4-frame delay (133 ms) matches the 8-frame bank at native noise (+0.004 [0.003, 0.005]) and
loses 0.015 at ν = 8. It is in the bank library as an **optional** bank (`gcamp8_d4` in `ref/golden/bank_library.json`,
payload row 1 of `ref/golden/txt_h16d8relu_w12h12_n1d4/`), not loaded by default. Its fixed-point accuracy equals float
(−0.0004 at native noise), and it runs bit-exactly on the existing kernel (C-sim PASS). Use it for GCaMP8 experiments
at low noise when the shorter latency matters. The 2-frame version does not hold (−0.014) and is not in the library.

When the optional 133 ms bank is loaded next to 267 ms banks, the delay is a per-bank property that the kernel does
not know about. The host must shift each ROI's output stream by its bank's `delay_frames` (from
`ref/golden/bank_library.json`) before using it alongside other ROIs.

## How banks are chosen: from experiment metadata, never inferred

Banks are assigned from what the experimenter knows: indicator, cell type (from labelling) and region. They are not
inferred from the fluorescence. Keep a per-session table that maps each ROI to a bank, for example `session_banks.csv`:

```
roi,bank,why
0,1,jGCaMP8m
1,1,jGCaMP8m
...
212,2,SST-Cre;tdTomato+ (labelled interneuron)
```

## Session start: what the host does

The register-level commands are those of `sw/board/spikgru_host.cpp`.

1. **Load the banks.** Load bank 0 (the generalist) and each specialist the session uses with `LOAD_BANK`: write the
   897-word payload to the payload buffer, set `arg` = bank number, start. Each load takes 5.5 µs of kernel time.
2. **Write the bank map.** Write the bank map, one byte per ROI with the bank number in bits 1:0, then run
   `SET_BANKMAP` once. It takes 1.93 ms for 57,344 ROIs.
3. **Reset the state.** Run `RESET_STATE` with bit 7 set for every ROI.
4. **Run.** Run `RUN_FRAME` every frame. The bank map stays as it is until it is written again.

## Typical cases

| Case | What to do |
|---|---|
| One indicator, one cell class (most experiments) | Every ROI gets the same bank. Load that bank into any slot and write a bank map with one value. This is equivalent to L1 (one load at the start). |
| Dual-indicator imaging, or a labelled cell class within a GCaMP population | A per-ROI map, e.g. pyramidal cells on bank 0 and tdTomato-labelled interneurons on bank 2. This is the case the per-neuron bank map exists for. |
| Indicator not covered | Use bank 0. |

## Evidence and limits

- **Scope of the gains.** They are leave-one-dataset-out results on CASCADE ground truth recorded in anaesthetised
  mice with cell-attached ephys. Other preparations (awake, other brain areas, other labs' dF/F pipelines) may
  differ.
- **Weak evidence.** The GCaMP7f-only bank was tested on 4 held-out cell groups (one dataset) and is not used. Bank 1
  covers GCaMP7f instead, with a gain measured on all 22 GCaMP7f groups.
- **Bias.** Calibration improves with every kept bank, but the interneuron bank's bias still scatters between
  datasets (from −0.5 to +2.1). Treat interneuron spike counts as relative, not absolute.
- **Hardware.** Every bank uses the deployed formats: the header constants are identical, no weights clip, and the
  accumulator needs at most 9 of its 21 integer bits. The existing kernel runs a mixed four-bank stream bit-exactly in
  C-sim (`results/csim_runs.csv`, `n1_mixed_banks_local`).
