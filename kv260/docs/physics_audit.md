# Physics and Bayesian run: data and code audit (R0)

Written 2026-11-30, before any training of this run. Everything here was read from the files or the code; nothing was trained. Source of the field counts: `data/audit_fields.py` on the CASCADE ground-truth folder (repository commit 5c5ccef3), output in `results/r0_fields.json`.

**Go / no-go from this audit**

| Item | Verdict | Reason |
|---|---|---|
| R3a, photon-like noise (HR4) | **Go, but redefined** | The current noise is already signal-dependent (section 2). The test becomes: current noise against constant noise, and against a shot-plus-read mixture. |
| R3b, physics-consistency loss (HR5) | Go | Needs only ΔF/F, spikes and a per-family kernel, all available. |
| R3c, derivative inputs (pilot) | Go | The fixed-point reference and the training code already take more than one input. |
| R5, F₀ as an extra input (HR7) | **Go, on a subset** | A baseline brightness exists for 251 neurons: as a stored scalar in 10 training-family datasets, and computable from the raw trace in 6 held-out datasets. Its units differ between rigs, so it can only be used within a rig family. |
| R5, neuropil trace as a second input (HR7) | **Go, on a subset** | A neuropil trace exists only in DS28 to DS33 (164 neurons, 667 trials), all held-out datasets from one lab. |
| R5, reference channel | No-go | No dataset has a calcium-insensitive channel. |
| R5, scan-line timing | Description only | 10 datasets keep the sample time within the frame in their time axis (section 1.4). |

---

## 1. What the ground-truth files hold besides ΔF/F

Every file is one neuron: a cell array `CAttached` of trials. The project has used three fields so far: `fluo_time` (s), `fluo_mean` (ΔF/F) and `events_AP` (spike times). Many files declare more fields; most of those are empty arrays. The counts below are fields that actually hold data.

### 1.1 Baseline brightness F₀

| Datasets | Form | Neurons / trials | Split in this project |
|---|---|---|---|
| DS04, DS05, DS06, DS07, DS08, DS09, DS14, DS17, DS18, DS19 | `F0`: one number per trial, in detector counts | 87 / 369 | EXC (train, validation and test cell groups) |
| DS28, DS29, DS30, DS31, DS32, DS33 | not stored, but exactly recoverable from `fluo_raw`, `neuropil` and `fluo_mean` | 164 / 667 | held-out ("external") |
| all others (DS03, DS10 to DS13, DS15, DS16, DS20, DS22 to DS27, DS40, DS41) | none | | |

- **What the scalar is.** In DS04, DS09 and DS19 the stored `F0` correlates 0.92 to 0.97 with the mean image (`AVG_movie`) inside the ROI mask (`ROI_map_input`): it is the ROI's resting brightness in raw detector counts.
- **Its units are not comparable between datasets:** the median is 222 in DS09, 535 in DS04 and 12,283 in DS19. It depends on the detector, the gain and the laser power, none of which is recorded. Any use has to be within a dataset or a rig family.
- **In DS28 to DS33 the published ΔF/F is exactly** `(fluo_raw - 0.8 x neuropil - F0) / F0` with one F₀ per trial (fit error 0 on every trial checked; F₀ about 73 to 122 counts). So these six datasets give the raw trace, the neuropil trace and F₀, all from one lab and one type of rig.

### 1.2 Neuropil or surround traces

- **A neuropil time trace:** only DS28 (XCaMP-Gf, 8 neurons / 18 trials), DS29 (GCaMP7f, 22 / 65), DS30 (GCaMP8f, 36 / 140), DS31 (GCaMP8m, 42 / 191), DS32 (GCaMP8s, 39 / 184) and DS33 (interneurons, 17 / 69): 164 neurons, 667 trials, 122 Hz. The published trace already has 0.8 of it subtracted.
- **A static surround:** the 10 datasets of section 1.1 with a stored `F0` also store the mean image and the ROI mask, so a surround brightness could be computed. It is one number per neuron, not a trace. Not used in this run.
- DS10 to DS13 are named "neuropil-corrected" and their raw counterparts (`X-DS09` to `X-DS12`) are in the folder, so "corrected minus raw" would give a neuropil-related trace for 80 neurons. The project excluded the raw variants as duplicates; not used in this run.

### 1.3 Reference channel

None. No file has a second (calcium-insensitive) channel.

### 1.4 Scan-line or sub-frame timing

The files have no explicit field for it, but the time axis carries it in some datasets: the first sample of a trial sits at a fraction of a frame period that differs from trial to trial.

| Datasets | First sample, in frame periods | Reading |
|---|---|---|
| DS04, DS05, DS09, DS14, DS17, DS18, DS19 | 0.27 to 0.80, different for nearly every trial | the ROI's sample time within the frame is kept |
| DS06, DS07, DS08 | 0.5 to 2.3 (one DS07 trial starts 40 s late), different per trial | the same, plus a start offset |
| DS03, DS10 to DS13, DS15, DS16, DS22 to DS33 | exactly 0 or exactly 1 (DS22, DS23: one shared value) | index times frame period only: no sub-frame information |
| DS40, DS41 | negative, per trial | time is relative to a stimulus |

- `data/preprocess.py` bins spikes on the trace's own time axis, so where the sample time is kept, the target is already aligned to it. No separate input is needed for these datasets, and none is possible for the others.

### 1.5 Frame rate, indicator, expression method

- **Frame rate:** from the time axis; listed per dataset in `data/DATASETS.md` (8 to 500 Hz native; everything is resampled to 30 Hz).
- **Indicator:** from the dataset name (`data/DATASETS.md`). DS33 does not name one.
- **Cell type:** a `cell_type` field holds data in DS28 to DS33 only.
- **Expression method** (dye loading, virus, transgenic line): not recorded in any file. Not audited further.

### 1.6 What is in the training-family and held-out sets (after this project's preprocessing)

| Set | Cell groups | Recordings | Minutes at 30 Hz |
|---|---|---|---|
| EXC train | 132 | 449 | 721 |
| EXC validation | 28 | 67 | 124 |
| EXC test (not used in this run) | 28 | 119 | 168 |
| Held-out datasets (DS22 to DS41) | 265 | 992 | 3,142 |

---

## 2. How noise is added now

One function serves training and evaluation, `ml/datasets.add_noise`:

```python
add = torch.clamp(target_nu ** 2 - base_nu ** 2, min=0.0).sqrt()      # nu units
sd = add * np.sqrt(fs) / (100.0 * MAD_DIFF)
lvl = torch.sqrt(torch.clamp(torch.abs(x + 1.0), min=1e-6))
med = lvl if valid is None else torch.where(valid, lvl, torch.full_like(lvl, float("nan")))
lvl = lvl / med.nanmedian(dim=1, keepdim=True).values
return x + sd[:, None] * lvl * eps
```

- **It is not constant Gaussian noise.** The standard deviation at each frame is proportional to sqrt(1 + ΔF/F), normalized to its median over the recording. That is the shot-noise law for a trace whose brightness is F₀(1 + ΔF/F): variance proportional to brightness. It follows CASCADE's own noise model.
- **It has no constant part:** no read noise, no background.
- **Level.** ν is CASCADE's noise measure (100 x median |frame difference| / sqrt(frame rate)). Noise is added in quadrature to raise a recording from its native ν to the target; a recording is never made cleaner.
- **Training** (`ChunkSampler.batch`, deployed recipe): the target ν of each chunk is uniform in [0, 9], never below the recording's native ν.
- **Evaluation** (`ml/metrics.predict`): "native" uses the traces as recorded, which carry real photon noise. The rows ν = 2, 4, 6 and 8 add noise with the function above, seeded per recording; recordings whose native ν is already at or above the level are left out of that row. Five noise seeds per level (`ml/eval.py`).

**Consequence for HR4.** The brief's R3a starts "if R0 shows the current noise is constant". It is not. The question "does photon-like training noise help?" is therefore tested in the direction that is still open: the current (photon-like) recipe against the same recipe trained with constant noise of the same nominal ν. The brief's formula σ²(F) = a + b·F is kept as a second variant: a mixture with half of the baseline variance from a constant (read-noise) term. In ΔF/F units, with ρ the constant share at baseline: σ²(x) proportional to ρ + (1 - ρ)(1 + x); the current recipe is ρ = 0, constant noise is ρ = 1, the mixture is ρ = 0.5.

---

## 3. The kernel's GRU formula

From `ref/fixed_gru.py` (the bit-exact reference) and `hls/src/sagru_core.h` (the kernel), for one neuron and one frame, with state h (16 values) and input x (one ΔF/F sample):

```
r  = sigmoid(W_ir x + W_hr h + b_r)
z  = sigmoid(W_iz x + W_hz h + b_z)
u  = W_hn h + b_hn
n  = tanh(W_in x + b_in + r * u)
h' = n + z * (h - n)
y  = max(w_o . h' + b_o, 0)
```

- **The reset gate acts after the recurrent product:** r multiplies u = W_hn h + b_hn, as in PyTorch's GRU. All three recurrent products depend only on the previous state.
- Number formats: x <16,6>, weights <12,3>, state <12,2>, gates <12,1> unsigned, pre-activations <14,4>, u <16,6>, y <16,4> unsigned; sigmoid and tanh from tables with 512 entries per half.
- A model with more than one input per neuron fits the same formula (W_i gets more columns). The built kernels have one input.

---

## 4. The fixed-point evaluation path

- `ref/fixed_gru.FixedGRU(sd, spec)` is the integer model; `sd` holds float arrays `W_ih`, `W_hh`, `b_ih`, `b_hh`, `w_o`, `b_o`, for any hidden size and any number of inputs.
- `ml/n1_fixed.SPEC` is the deployed format set; `ml/n1_fixed.arrays(state)` turns a trained model's weights into `sd` (input gain and offset folded in); `ml/n1_fixed.clipped(sd)` counts weights beyond the ±4 range of the 12-bit weight format.
- `ref/final_test.FixedModule(fx)` wraps the integer model so that `ml/metrics.predict` can run it like any other model. It runs in numpy on the CPU; `ml/e6_ensemble.py` shows the pattern for running it over noise levels and seeds in a process pool.
- Burst and isolated-spike counts: `ml/n0_eval.event_stats(preds, store, delay)`.

A candidate of this run that passes in float is re-run through this path before it is called a pass.
