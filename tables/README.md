# Tables

Accuracy results ready to drop into the paper. `runs/` is git-ignored, so these files are the committed copy of the numbers; each table names the run files it was read from.

| File | Contents |
|---|---|
| [h_sweep.md](h_sweep.md) | Step 3: GRU accuracy vs. hidden size H, and the knee-rule choice |
| [baselines.md](baselines.md) | GRU H = 16 vs. OASIS, raw ΔF/F and the non-causal CASCADE ceiling, per noise bin |
| [lookahead.md](lookahead.md) | The GRU retrained with CASCADE's lookahead (D = 31): how much of CASCADE's lead is lookahead |
| [candidates.md](candidates.md) | Step 2.5: every candidate cell's validation accuracy against the GRU guardrail, and the decision |
| [fixed_point.md](fixed_point.md) | Step 4: float vs. 16-bit fixed point on the deployed model |

**Metric** (decided Nov 23, [ROADMAP.md](../ROADMAP.md)): Pearson correlation between predicted and ground-truth spike rate for each neuron, reported as the median across neurons, per noise bin. H is chosen on validation; test is reported only.

**Data:** CASCADE at 30 Hz (`data/processed/cascade_30hz.npz`), target delay D = 3 frames. Validation has 34 neurons (low 13 / medium 10 / high 11), test 61 (low 21 / medium 21 / high 19).

Numbers as of Nov 24, 2026 (`ben/training`).
