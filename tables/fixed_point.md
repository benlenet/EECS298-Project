# Float vs. fixed point (Step 4)

Deployed model `runs/H16_all_s1`, evaluated on the bit-exact fixed-point reference ([hls/include/gru_ref.h](../hls/include/gru_ref.h)). Source: `runs/H16_all_s1/fixed_accuracy.csv` (`python -m quant.accuracy --ladder`).

Formats (total bits, integer bits): data 16,6; weight 16,4; state 16,2; activation 16,2; output 16,8; accumulator 32,12. They pass at the first step of the ladder.

| Split | Bin | Float | Fixed | Drop |
|---|---|---|---|---|
| val | all | 0.8035 | 0.8034 | 0.0001 |
| val | low | 0.7233 | 0.7227 | 0.0006 |
| val | medium | 0.8237 | 0.8235 | 0.0002 |
| val | high | 0.8653 | 0.8652 | 0.0001 |
| test | all | 0.8590 | 0.8588 | 0.0001 |
| test | low | 0.8293 | 0.8289 | 0.0004 |
| test | medium | 0.8599 | 0.8602 | −0.0003 |
| test | high | 0.8639 | 0.8638 | 0.0001 |

Largest drop: 0.0006 (validation, low noise). The HLS kernel matches this reference exactly in C simulation (0 mismatches, 1,000 neurons × 200 frames), so the board should give the fixed-point column.
