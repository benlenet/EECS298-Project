# Tables

Accuracy results ready to drop into the paper. `runs/` is git-ignored, so these files are the committed copy of the numbers; each table names the run files it was read from.

| File | Contents |
|---|---|
| [h_sweep.md](h_sweep.md) | Step 3: GRU accuracy vs. hidden size H, and the knee-rule choice |
| [baselines.md](baselines.md) | GRU H = 16 vs. OASIS, raw ΔF/F and the non-causal CASCADE ceiling, per noise bin |
| [lookahead.md](lookahead.md) | The GRU retrained with CASCADE's lookahead (D = 31): how much of CASCADE's lead is lookahead |
| [candidates.md](candidates.md) | Step 2.5: every candidate cell's validation accuracy against the GRU guardrail, and the decision |
| [training_options.md](training_options.md) | Neuron-weighted training and a causal conv front end, on the main split and by dataset-fold cross-validation |
| [fixed_point.md](fixed_point.md) | Step 4: float vs. 16-bit fixed point on the deployed model (30 Hz H = 16, and the native-rate H = 64 winner) |
| [native_grid.md](native_grid.md) | Native-rate protocol: the 72-config selection grid by 4-fold CV, the top 2 at 3 seeds, and the choice |
| [native_test.md](native_test.md) | Native-rate protocol: the chosen GRU H = 64 vs. raw ΔF/F on test fold 5 at 0/100/200 ms, and split by sample rate |

**Native-rate protocol (from Nov 29):** the two `native_*` tables and the native section of `fixed_point.md` use all 503 CASCADE neurons at their native sample rate, with Yue's five noise-stratified neuron folds (fold 5 = test). The 30 Hz description below applies to every other table. The two protocols' numbers are not comparable.

**Metric** (decided Nov 23, [ROADMAP.md](../ROADMAP.md)): Pearson correlation between predicted and ground-truth spike rate for each neuron, reported as the median across neurons, per noise bin. H is chosen on validation; test is reported only.

**Data:** CASCADE at 30 Hz (`data/processed/cascade_30hz.npz`), target delay D = 3 frames. Validation has 34 neurons (low 14 / medium 9 / high 11), test 61 (low 25 / medium 17 / high 19).

**Noise bins** come from each recording's noise level, measured at its original frame rate before resampling to 30 Hz (the rebuilt pipeline from `aidan/training-improvements`, merged Nov 25). The earlier pipeline measured it after resampling; 9 of the 95 validation and test neurons are in a different bin under the new measure (7 moved down a bin, mostly medium to low, and 2 moved up). The traces themselves are bit-identical between the two builds (every neuron is recorded at 30 Hz or faster), so the "all" columns did not change; finished runs were rescored with `python -m train.rescore` rather than retrained. Per-bin differences under 0.01 flipped between the two builds, so do not read them as meaningful.

Numbers as of Nov 25, 2026 (`ben/training`).
