"""CASCADE ground truth -> fixed-rate (dF/F, spike-rate) sequences, split by neuron.

Research guide, Step 2. Usage (from the repo root):

    python -m data.pipeline                      # gcamp-cortex preset -> data/processed
    python -m data.pipeline --datasets all --out data/processed/all

Writes:
    cascade_30hz.npz   every recording resampled to FS_TARGET, with its target rate
    manifest.csv       one row per neuron: dataset, noise level, noise bin, split
    meta.json          every choice that affects the data (rate, sigma, cut-offs, scale, seed)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d

FS_TARGET = 30.0          # Hz, the paper's real-time frame rate
SIGMA_S = 0.2             # s, std of the Gaussian that smooths binned spikes into a rate
EPHYS_RATE = 1e4          # Hz, CASCADE stores events_AP in ephys samples at 10 kHz
NOISE_BINS = ("low", "medium", "high")
SPLITS = ("train", "val", "test")
REQUIRED_FIELDS = {"fluo_time", "fluo_mean", "events_AP"}
# CASCADE's X- folders are outside its 35 ground-truth datasets: X-DS09..X-DS12 hold the
# neurons of DS10..DS13 without neuropil correction (same neurons, so they would leak
# across splits), X-DS00 is an older S1 set and X-NAOMi is simulated.
SKIP_PREFIX = "X-"
# Named dataset selections for --datasets. gcamp-cortex: GCaMP indicators in mouse cortex,
# in vivo, excitatory neurons; the setting of the closed-loop studies the paper motivates
# (paper/notes/realtime_use_cases.md).
DATASET_PRESETS = {
    "gcamp-cortex": ("DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16",
                     "DS29", "DS30", "DS31", "DS32"),
}
# Neurons left out of every build, as (DSxx id, file stem). Decided Nov 23:
# DS32 jGCaMP8s_472182_7 reaches dF/F ~ 460 (std 46 in one recording, against <= 6 for
# every other neuron) and alone moved the input scale from 0.73 to 2.44.
EXCLUDED_NEURONS = {("DS32", "CAttached_jGCaMP8s_472182_7_mini")}
# Test set (decided Nov 23): whole datasets the model never trains on. DS10 (GCaMP6f, the
# closed-loop studies' indicator) and DS32 (GCaMP8s): 61 neurons, 21 low / 21 medium / 19 high
# noise. The most even noise bins of any 15-25 % holdout that keeps every GCaMP generation in training.
# With noise measured at each recording's original frame rate and cut-offs from training neurons
# only (Nov 24), the same 61 neurons fall 25 low / 17 medium / 19 high.
HOLDOUT_DATASETS = ("DS10", "DS32")


def load_cascade_file(path):
    """Return the recordings in one CASCADE ground-truth .mat file (one neuron).

    Each recording is a dict with fluo_time (s), dff (dF/F) and spike_times (s).
    Handles the quirks of the real files: recordings with ephys only are skipped,
    fluo_mean is cut to the length of fluo_time (as CASCADE's own loader does), and
    repeated time stamps are dropped so time strictly increases.
    """
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    recs = np.atleast_1d(mat["CAttached"])
    out = []
    for rec in recs:
        if not REQUIRED_FIELDS <= set(rec._fieldnames):
            continue
        fluo_time = np.asarray(rec.fluo_time, dtype=np.float64).ravel()
        dff = np.asarray(rec.fluo_mean, dtype=np.float64).ravel()[:len(fluo_time)]
        fluo_time = fluo_time[:len(dff)]
        events = np.asarray(rec.events_AP, dtype=np.float64).ravel()
        events = events[~np.isnan(events)]
        ok = ~np.isnan(dff) & ~np.isnan(fluo_time)
        fluo_time, dff = fluo_time[ok], dff[ok]
        rising = np.concatenate([[True], fluo_time[1:] > np.maximum.accumulate(fluo_time)[:-1]])
        fluo_time, dff = fluo_time[rising], dff[rising]
        if len(fluo_time) < 2:
            continue
        out.append({
            "fluo_time": fluo_time,
            "dff": dff,
            "spike_times": events / EPHYS_RATE,
        })
    return out


def resample_recording(rec, fs=FS_TARGET, sigma_s=SIGMA_S):
    """Put dF/F and the spike-rate target on one fs grid, causally.

    Frame k covers [edges[k], edges[k+1]) and may use only samples taken before it ends.
    Downsampling averages the samples inside each frame, like a camera integrating over
    its exposure; a frame with no sample (a gap) repeats the previous frame. Upsampling
    holds the newest sample: linear interpolation would blend in the next sample, which
    lies up to one original frame in the future (400 ms for the 2.5 Hz recordings).
    """
    t, dff = rec["fluo_time"], rec["dff"]
    orig_rate = 1.0 / np.median(np.diff(t))
    n = int(np.floor((t[-1] - t[0]) * fs))
    edges = t[0] + np.arange(n + 1) / fs

    if orig_rate > fs:
        idx = np.digitize(t, edges) - 1
        keep = (idx >= 0) & (idx < n)
        sums = np.bincount(idx[keep], weights=dff[keep], minlength=n)
        counts = np.bincount(idx[keep], minlength=n)
        filled = counts > 0
        last = np.maximum.accumulate(np.where(filled, np.arange(n), 0))   # frame 0 always holds t[0]
        dff_rs = (sums / np.maximum(counts, 1))[last]
    else:
        dff_rs = dff[np.searchsorted(t, edges[1:], side="left") - 1]

    spikes, _ = np.histogram(rec["spike_times"], bins=edges)
    rate = gaussian_filter1d(spikes.astype(np.float64) * fs, sigma=sigma_s * fs, mode="constant")
    return dff_rs.astype(np.float32), rate.astype(np.float32), float(orig_rate)


def noise_level(dff, fs=FS_TARGET):
    """CASCADE's standardized noise level, in % / sqrt(Hz). Pass the recording at its original
    frame rate: resampling changes frame-to-frame differences (holding a slow recording at
    30 Hz makes most of them zero), so a resampled trace understates its noise."""
    return float(np.nanmedian(np.abs(np.diff(dff))) / np.sqrt(fs) * 100)


def dataset_folds(dataset_sizes, n_folds):
    """Split datasets into n_folds groups with about equal neuron counts: largest dataset first,
    each into the group with the fewest neurons so far (ties go to the lower group). Used for
    test sets made of whole datasets, so test indicators and preparations are never trained on."""
    folds, counts = [[] for _ in range(n_folds)], [0] * n_folds
    for ds, size in sorted(dataset_sizes.items(), key=lambda kv: (-kv[1], kv[0])):
        k = int(np.argmin(counts))
        folds[k].append(ds)
        counts[k] += size
    return [sorted(f) for f in folds]


def assign_splits(neuron_ids, datasets, seed, fractions=(0.70, 0.15, 0.15), holdout_datasets=()):
    """Split by neuron so no neuron appears in two partitions.

    With holdout_datasets (DSxx ids), test is exactly those datasets' neurons, recordings
    the model never trains on, and the rest splits train / val in the ratio of
    fractions[0] : fractions[1]. Without them, the split is fractions at random.
    """
    if holdout_datasets:
        fractions = (fractions[0] / (fractions[0] + fractions[1]), 1 - fractions[0] / (fractions[0] + fractions[1]), 0.0)
    rng = np.random.default_rng(seed)
    split = {}
    pool = []
    for nid, ds in zip(neuron_ids, datasets):
        if dataset_id(ds) in holdout_datasets:
            split[nid] = "test"
        else:
            pool.append(nid)
    pool = sorted(pool)
    rng.shuffle(pool)
    n_train = int(round(fractions[0] * len(pool)))
    n_val = int(round(fractions[1] * len(pool))) if fractions[2] > 0 else len(pool) - n_train
    for i, nid in enumerate(pool):
        split[nid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return split


def dataset_id(folder):
    """'DS09-GCaMP6f-m-V1' -> 'DS09'."""
    return folder.split("-")[0]


def build(raw_dir, out_dir, fs=FS_TARGET, sigma_s=SIGMA_S, seed=0, holdout_datasets=(), datasets=(),
          fold=None, n_folds=5):
    """datasets: DSxx ids (or a DATASET_PRESETS name) to keep; empty keeps every DS folder.
    holdout_datasets: DSxx ids (or folder names) that form the whole test set.
    fold=k: the test set is instead the k-th of n_folds groups of whole datasets (dataset_folds),
    for cross-validation over datasets."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = {d for name in datasets for d in DATASET_PRESETS.get(name, (name,))}
    present = {dataset_id(p.name) for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(SKIP_PREFIX)}
    unknown = sorted(keep - present)
    if unknown:
        raise SystemExit(f"--datasets: no folder for {', '.join(unknown)} under {raw_dir}")
    holdout_datasets = () if fold is not None else tuple(sorted({dataset_id(d) for d in holdout_datasets}))
    not_kept = sorted(set(holdout_datasets) - (keep or present))
    if not_kept:
        raise SystemExit(f"--holdout-datasets: {', '.join(not_kept)} not among the datasets being built")

    recordings = []   # (neuron_id, dataset, dff, rate, orig_rate, noise level at orig_rate)
    skipped = sorted({p.parent.name for p in raw_dir.glob(f"{SKIP_PREFIX}*/*.mat")})
    excluded = []
    for mat_path in sorted(raw_dir.glob("*/*.mat")):
        dataset = mat_path.parent.name
        if dataset in skipped or (keep and dataset_id(dataset) not in keep):
            continue
        neuron_id = f"{dataset}/{mat_path.stem}"
        if (dataset_id(dataset), mat_path.stem) in EXCLUDED_NEURONS:
            excluded.append(neuron_id)
            continue
        for rec in load_cascade_file(mat_path):
            dff, rate, orig_rate = resample_recording(rec, fs, sigma_s)
            if len(dff) < 2:
                continue
            recordings.append((neuron_id, dataset, dff, rate, orig_rate, noise_level(rec["dff"], orig_rate)))
    if not recordings:
        raise SystemExit(f"no recordings found under {raw_dir} (expected <dataset>/<neuron>.mat)")

    neurons = {}
    for nid, ds, dff, _, orig_rate, noise in recordings:
        info = neurons.setdefault(nid, {"dataset": ds, "noise": [], "frames": 0, "rates": []})
        info["noise"].append(noise)
        info["frames"] += len(dff)
        info["rates"].append(orig_rate)
    for info in neurons.values():
        info["noise_level"] = float(np.median(info["noise"]))

    ids = sorted(neurons)
    if fold is not None:
        sizes = {}
        for i in ids:
            ds = dataset_id(neurons[i]["dataset"])
            sizes[ds] = sizes.get(ds, 0) + 1
        holdout_datasets = tuple(dataset_folds(sizes, n_folds)[fold])
    split = assign_splits(ids, [neurons[i]["dataset"] for i in ids], seed, holdout_datasets=holdout_datasets)

    # Noise bins from terciles of the training neurons' noise level, so the cut-offs, like the
    # input scale, never depend on validation or test data.
    cutoffs = np.quantile([neurons[i]["noise_level"] for i in ids if split[i] == "train"], [1 / 3, 2 / 3])
    for info in neurons.values():
        info["noise_bin"] = NOISE_BINS[int(np.searchsorted(cutoffs, info["noise_level"], side="right"))]

    # One global input scale from training frames only, so inference stays causal.
    train_dff = np.concatenate([r[2] for r in recordings if split[r[0]] == "train"])
    input_scale = float(np.std(train_dff))

    lengths = np.array([len(r[2]) for r in recordings])
    np.savez_compressed(
        out_dir / "cascade_30hz.npz",
        dff=np.concatenate([r[2] for r in recordings]),
        rate=np.concatenate([r[3] for r in recordings]),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        neuron_id=np.array([r[0] for r in recordings]),
        dataset=np.array([r[1] for r in recordings]),
        noise_level=np.array([r[5] for r in recordings], dtype=np.float32),
        noise_bin=np.array([neurons[r[0]]["noise_bin"] for r in recordings]),
        split=np.array([split[r[0]] for r in recordings]),
    )

    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["neuron_id", "dataset", "n_recordings", "n_frames", "orig_rate_hz", "noise_level", "noise_bin", "split"])
        for nid in ids:
            v = neurons[nid]
            w.writerow([nid, v["dataset"], len(v["noise"]), v["frames"], f"{np.median(v['rates']):.2f}",
                        f"{v['noise_level']:.3f}", v["noise_bin"], split[nid]])

    meta = {
        "fs": fs,
        "sigma_s": sigma_s,
        "ephys_rate": EPHYS_RATE,
        "noise_cutoffs": [float(c) for c in cutoffs],
        "input_scale": input_scale,
        "seed": seed,
        "fold": fold,
        "n_folds": n_folds if fold is not None else None,
        "holdout_datasets": list(holdout_datasets),
        "resampling": "causal: average within frame (downsampling), hold newest sample (upsampling)",
        "noise_level": "CASCADE's, at each recording's original frame rate; cutoffs from training neurons",
        "datasets": sorted({v["dataset"] for v in neurons.values()}),
        "skipped_datasets": skipped,
        "excluded_neurons": excluded,
        "n_neurons": {s: sum(split[i] == s for i in ids) for s in SPLITS},
        "n_recordings": len(recordings),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_processed(path):
    """Read cascade_30hz.npz back as a list of recording dicts, plus meta.json."""
    path = Path(path)
    with np.load(path) as npz:
        z = {k: npz[k] for k in npz.files}   # each npz[k] decompresses the whole array: read once
    meta = json.loads((path.parent / "meta.json").read_text())
    off = z["offsets"]
    recs = []
    for i in range(len(off) - 1):
        recs.append({
            "neuron_id": str(z["neuron_id"][i]),
            "dataset": str(z["dataset"][i]),
            "dff": z["dff"][off[i]:off[i + 1]],
            "rate": z["rate"][off[i]:off[i + 1]],
            "noise_level": float(z["noise_level"][i]),
            "noise_bin": str(z["noise_bin"][i]),
            "split": str(z["split"][i]),
        })
    return recs, meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/raw/Cascade/Ground_truth", help="CASCADE Ground_truth folder")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--fs", type=float, default=FS_TARGET)
    p.add_argument("--sigma", type=float, default=SIGMA_S, help="target smoothing std in seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout-datasets", default=",".join(HOLDOUT_DATASETS),
                   help="comma-separated DSxx ids that form the whole test set; 'none' for a random 70/15/15 split")
    p.add_argument("--datasets", default="gcamp-cortex",
                   help=f"comma-separated DSxx ids or presets ({', '.join(DATASET_PRESETS)}), or 'all' "
                        "(default: gcamp-cortex, the scope chosen Nov 23)")
    p.add_argument("--fold", type=int, default=None,
                   help="test = the k-th group of whole datasets (0 .. n-folds - 1) instead of --holdout-datasets")
    p.add_argument("--n-folds", type=int, default=5)
    a = p.parse_args()
    holdout = () if a.holdout_datasets == "none" else tuple(d for d in a.holdout_datasets.split(",") if d)
    datasets = () if a.datasets == "all" else tuple(d for d in a.datasets.split(",") if d)
    meta = build(a.raw, a.out, a.fs, a.sigma, a.seed, holdout, datasets, a.fold, a.n_folds)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
