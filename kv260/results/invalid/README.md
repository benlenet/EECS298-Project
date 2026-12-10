# Invalid results (kept for the record, not used)
`phase2_final_*`: finalist and cell-comparison runs started on 2026-11-24 before the padded-noise fix
(`ml/test_noise.py`). Their scores used inflated evaluation noise for short recordings, and they were
stopped part-way. They were rerun from scratch with the fixed code.
