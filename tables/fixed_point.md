# Float vs. fixed point (Step 4)

Deployed model `runs/H16_all_s1`, evaluated on the bit-exact fixed-point reference ([hls/include/gru_ref.h](../hls/include/gru_ref.h)). Source: `runs/H16_all_s1/fixed_accuracy.csv` (`python -m quant.accuracy --ladder`).

Formats (total bits, integer bits): data 16,6; weight 16,4; state 16,2; activation 16,2; output 16,8; accumulator 32,12. They pass at the first step of the ladder.

| Split | Bin | Float | Fixed | Drop |
|---|---|---|---|---|
| val | all | 0.8035 | 0.8034 | 0.0001 |
| val | low | 0.7460 | 0.7456 | 0.0004 |
| val | medium | 0.8781 | 0.8779 | 0.0001 |
| val | high | 0.8653 | 0.8652 | 0.0001 |
| test | all | 0.8590 | 0.8588 | 0.0001 |
| test | low | 0.8152 | 0.8150 | 0.0001 |
| test | medium | 0.8641 | 0.8640 | 0.0001 |
| test | high | 0.8639 | 0.8638 | 0.0001 |

Largest drop: 0.0004 (validation, low noise). Rerun Nov 25 on the rebuilt data's noise bins; under the earlier bins the largest drop was 0.0006. The HLS kernel matches this reference exactly in C simulation (0 mismatches, 1,000 neurons × 200 frames), so the board should give the fixed-point column.

## Conv front end (not deployed)

The GRU with the causal 5-tap, 8-channel conv front end ([training_options.md](training_options.md)), H = 16, all 3 seeds (`runs/H16_all_s<seed>_conv5/fixed_accuracy.csv`). The bit-exact reference implements the front end (`gru_ref_step_conv` in [hls/include/gru_ref.h](../hls/include/gru_ref.h), built when the exported header sets `GRU_CONV_TAPS`); the kernel does not yet, and refuses to build with it. Conv weights use weight_t; the conv output after ReLU is a new format, feat 16,8, since it was profiled at 0 to about 103 on training data. Its 4 past samples are kept as data_t.

| Seed | val float → fixed (all) | Largest val drop (bin) | Largest test drop (bin) |
|---|---|---|---|
| s0 | 0.8062 → 0.8059 | 0.0003 (all) | 0.0002 (low) |
| s1 | 0.8077 → 0.8076 | 0.0001 (all, high) | 0.0000 (medium) |
| s2 | 0.8021 → 0.8026 | 0.0003 (low) | 0.0002 (high) |

It passes at the first step of the ladder, with the same 16-bit formats as the deployed GRU plus feat 16,8. Adding the front end to the reference left the deployed model's fixed-point numbers bit-identical (rerun Nov 26).

## Native-rate winner: GRU, H = 64

`gru_H64_wnmse_s10000_d0` seed 0 on the same bit-exact reference with the same formats (feature format 16,8 unused: no conv). The pass rule (drop < 0.01 in every bin) is checked on CV fold 1's held-out neurons; the test fold is reported only. Output due 100 ms after the target; median Pearson per bin. Source: `runs/native-grid/gru_H64_wnmse_s10000_d0/seed0/{cv1,test}/fixed_accuracy.json` (`python -m quant.native_fixed --part cv1|test --ladder`). Passes at the first step of the ladder.

| Split | Bin | Float | Fixed | Drop |
|---|---|---|---|---|
| CV fold 1 (101) | all | 0.7193 | 0.7195 | -0.0002 |
| CV fold 1 | low | 0.3997 | 0.3991 | 0.0006 |
| CV fold 1 | medium | 0.6942 | 0.6939 | 0.0004 |
| CV fold 1 | high | 0.8418 | 0.8417 | 0.0001 |
| test fold 5 (100) | all | 0.7067 | 0.7069 | -0.0002 |
| test fold 5 | low | 0.4335 | 0.4333 | 0.0002 |
| test fold 5 | medium | 0.7365 | 0.7367 | -0.0003 |
| test fold 5 | high | 0.8382 | 0.8382 | 0.0001 |

Largest |fixed - float| rate: 0.87 Hz (CV fold 1), 3.89 Hz (test). Input saturation: none on CV fold 1; 0.12% of test samples have |ΔF/F| ≥ 32 and clip, with no visible effect on the score. No output saturation.