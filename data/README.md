# Data (Step 2)

Source: the CASCADE ground-truth database (Rupprecht et al., 2021), folder [`Ground_truth/`](https://github.com/HelmchenLabSoftware/Cascade/tree/master/Ground_truth) of HelmchenLabSoftware/Cascade. Each `DSxx-*/` folder is one dataset; each `.mat` file is one neuron holding one or more recordings (`CAttached`) with `fluo_time` (s), `fluo_mean` (ΔF/F) and `events_AP` (spike times in 10 kHz ephys samples).

Download only that folder into `data/raw/` (it is git-ignored):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/HelmchenLabSoftware/Cascade.git data/raw/Cascade
```

```bash
git -C data/raw/Cascade sparse-checkout set Ground_truth
```

Then build the dataset and the exit-check plot. The defaults build the `gcamp-cortex` preset (DS09–DS16, DS29–DS32) with DS10 and DS32 held out as the test set, the scope decided Nov 23 and argued in [paper/notes/realtime_use_cases.md](../paper/notes/realtime_use_cases.md):

```bash
python -m data.pipeline
```

```bash
python -m data.plot_examples
```

Every CASCADE dataset (a generalization check only; the held-out datasets stay DS10 and DS32):

```bash
python -m data.pipeline --datasets all --out data/processed/all
```

## What the pipeline does

0. Reads the 35 `DSxx-*` datasets and skips the `X-*` folders, which sit outside CASCADE's database: X-DS09…X-DS12 are the neurons of DS10…DS13 without neuropil correction (they would leak the same neuron across splits), X-DS00 is an older S1 set and X-NAOMi is simulated. Skipped folders are listed in `meta.json`. Quirks of the real files handled while loading: 3 DS03 recordings with ephys only (skipped), 2 recordings in DS04/DS05 with more `fluo_mean` samples than `fluo_time` stamps (cut to `fluo_time`, as CASCADE's loader does), and 37 recordings in DS24–DS27 that repeat their last time stamp (dropped). One neuron is left out on purpose (`EXCLUDED_NEURONS`): DS32 `jGCaMP8s_472182_7`, whose ΔF/F reaches ≈ 460 and would set the input scale on its own. Excluded neurons are listed in `meta.json`.
1. Resamples every recording to 30 Hz: frames are averaged when the original rate is higher (like a camera integrating over its exposure) and linearly interpolated when it is lower. The original rate is kept in `manifest.csv`.
2. Bins spike times onto the same 30 Hz grid and smooths with a Gaussian (σ = 0.2 s) to get a rate in Hz.
3. Computes CASCADE's noise level, `median(|ΔF/F[t+1] − ΔF/F[t]|) / sqrt(fs) × 100`, per recording; a neuron's level is the median over its recordings. Neurons are binned low / medium / high at the terciles.
4. Splits by neuron. Test is exactly the datasets in `--holdout-datasets` (default DS10, DS32: 61 neurons never trained on, about a third per noise bin); the rest splits 70 : 15 into train and val (seeded). `--holdout-datasets none` gives a random 70 / 15 / 15 split instead.
5. Computes one input scale (std of training ΔF/F). No per-trace normalization, because inference must be causal.

## Outputs (`data/processed/`, git-ignored)

| File | Contents |
|---|---|
| `cascade_30hz.npz` | All recordings concatenated (`dff`, `rate`, `offsets`) with per-recording `neuron_id`, `dataset`, `noise_level`, `noise_bin`, `split` |
| `manifest.csv` | One row per neuron with its split: the Step 2 split manifest |
| `meta.json` | Frame rate, σ, noise cut-offs, input scale, seed, counts |
