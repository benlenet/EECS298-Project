"""Build a native-sample or legacy 30 Hz dataset with a fixed neuron-level split."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.ndimage import gaussian_filter1d

from data.download_cascade import SOURCE_MANIFEST


FRAME_HZ = 30.0
SMOOTHING_S = 0.2
EPHYS_HZ = 10_000
SPLIT_SEED = 0
SPLITS = ("train", "val", "test")
NOISE_GROUPS = ("low", "medium", "high")
SPLIT_MODES = ("noise-stratified", "reference", "real-grouped")
SIMULATED_DATASET = "X-NAOMi-GCaMP6f-simulated"
ALLEN_CORRECTION = "_neuropil_subtracted"


@dataclass
class Recording:
    neuron: str
    dataset: str
    trial_index: int
    dff: np.ndarray
    rate: np.ndarray
    noise: float
    time_s: np.ndarray | None = None


def read_trial(trial):
    times = np.asarray(trial.fluo_time, dtype=np.float64).ravel()
    dff = np.asarray(trial.fluo_mean, dtype=np.float64).ravel()
    spikes = np.asarray(trial.events_AP, dtype=np.float64).ravel()
    if times.size != dff.size:
        raise ValueError(f"{times.size} timestamps for {dff.size} fluorescence samples")
    valid = np.isfinite(times) & np.isfinite(dff)
    times, dff = times[valid], dff[valid]
    if len(times) < 2:
        raise ValueError("fewer than two finite fluorescence samples")
    intervals = np.diff(times)
    if np.any(intervals <= 0) or not np.isfinite(intervals).all():
        raise ValueError("fluorescence timestamps are not finite and strictly increasing")
    return times, dff, spikes[np.isfinite(spikes)] / EPHYS_HZ


def benchmark_grid(times, dff):
    """Resample fluorescence for the legacy 30 Hz benchmark."""
    duration = (times[-1] - times[0]) * FRAME_HZ
    if not np.isfinite(duration) or duration < 2:
        raise ValueError("duration does not span two complete 30 Hz frames")

    n_frames = int(np.floor(duration))
    edges = times[0] + np.arange(n_frames + 1) / FRAME_HZ
    centers = edges[:-1] + 0.5 / FRAME_HZ
    if 1.0 / np.median(np.diff(times)) > FRAME_HZ:
        bins = np.searchsorted(edges, times, side="right") - 1
        inside = (bins >= 0) & (bins < n_frames)
        occupancy = np.bincount(bins[inside], minlength=n_frames)
        sums = np.bincount(bins[inside], weights=dff[inside], minlength=n_frames)
        filled = occupancy > 0
        dff = np.interp(centers, centers[filled], sums[filled] / occupancy[filled])
    else:
        dff = np.interp(centers, times, dff)

    return edges, dff.astype(np.float32)


def benchmark_noise(dff):
    return float(np.nanmedian(np.abs(np.diff(dff))) / np.sqrt(FRAME_HZ) * 100)


def resample(trial):
    times, dff, spikes_s = read_trial(trial)
    edges, dff = benchmark_grid(times, dff)
    spike_counts, _ = np.histogram(spikes_s, bins=edges)
    rate = gaussian_filter1d(spike_counts.astype(np.float64) * FRAME_HZ,
                             sigma=SMOOTHING_S * FRAME_HZ, mode="constant")
    rate = rate.astype(np.float32)
    noise = benchmark_noise(dff)
    if not np.isfinite(dff).all() or not np.isfinite(rate).all() or not np.isfinite(noise):
        raise ValueError("non-finite values after resampling to float32")
    return dff, rate, noise


def native_rate(times, spikes_s):
    """Evaluate the smoothed electrophysiological spike rate at each native sample time."""
    first = times[0] - (times[1] - times[0]) / 2
    last = times[-1] + (times[-1] - times[-2]) / 2
    spikes = spikes_s[(spikes_s >= first) & (spikes_s <= last)]

    # Evaluate in seconds, including on irregular grids. The kernel has unit integral
    # before its negligible tails are cut at four standard deviations.
    radius = 4 * SMOOTHING_S
    left = np.searchsorted(times, spikes - radius)
    right = np.searchsorted(times, spikes + radius, side="right")
    density = np.zeros_like(times, dtype=np.float64)
    for spike, start, stop in zip(spikes, left, right):
        lag = (times[start:stop] - spike) / SMOOTHING_S
        density[start:stop] += np.exp(-0.5 * lag * lag)
    density /= SMOOTHING_S * np.sqrt(2 * np.pi)
    return density.astype(np.float32)


def read_recordings(raw, paths, sampling_mode):
    recordings, excluded = [], []
    for path in paths:
        relative = path.relative_to(raw)
        source = relative.as_posix()
        if len(relative.parts) < 2:
            excluded.append({"file": source, "reason": "missing dataset subdirectory"})
            continue
        try:
            data = loadmat(path, variable_names=["CAttached"], squeeze_me=True, struct_as_record=False)
        except (MatReadError, OSError, NotImplementedError, ValueError) as error:
            excluded.append({"file": source, "reason": str(error)})
            continue
        if "CAttached" not in data:
            excluded.append({"file": source, "reason": "no CAttached variable"})
            continue
        trials = np.asarray(data["CAttached"], dtype=object).ravel(order="F")
        if not trials.size:
            excluded.append({"file": source, "reason": "empty CAttached variable"})

        for index, trial in enumerate(trials):
            try:
                times = None
                if sampling_mode == "native":
                    times, dff, spikes_s = read_trial(trial)
                    noise = float(100 * np.median(np.abs(np.diff(dff))) *
                                  np.sqrt(np.median(np.diff(times))))
                    if not np.isfinite(noise):
                        raise ValueError("non-finite fluorescence noise statistic")
                    rate = native_rate(times, spikes_s)
                else:
                    dff, rate, noise = resample(trial)
            except (AttributeError, TypeError, ValueError, OverflowError) as error:
                excluded.append({"file": source, "trial_index": index, "reason": str(error)})
                continue
            recordings.append(Recording(relative.with_suffix("").as_posix(), relative.parts[0], index,
                                        dff, rate, noise, times))
    return recordings, excluded


def source_neuron_id(neuron):
    """Use the original Allen ID across raw and neuropil-corrected dataset folders."""
    stem = neuron.rsplit("/", 1)[-1].casefold()
    if stem.startswith("cattached_allen_"):
        return f"allen/{stem.replace(ALLEN_CORRECTION, '')}"
    return neuron


def select_source_versions(records):
    """Retain one file per source neuron, preferring valid neuropil-corrected data."""
    versions = defaultdict(set)
    for record in records:
        versions[source_neuron_id(record.neuron)].add(record.neuron)
    counts = Counter(record.neuron for record in records)
    kept, excluded = set(), []
    for source_id, files in versions.items():
        preferred = min(files, key=lambda name: (ALLEN_CORRECTION not in name.rsplit("/", 1)[-1].casefold(),
                                                 name))
        kept.add(preferred)
        excluded.extend({"file": f"{name}.mat", "source_neuron_id": source_id,
                         "retained_file": f"{preferred}.mat", "recordings": counts[name],
                         "reason": "duplicate source neuron; retained one representation"}
                        for name in sorted(files - {preferred}))
    return [record for record in records if record.neuron in kept], excluded


def split_neurons(noise_groups, mode):
    """Assign every neuron once, including all of its recordings."""
    rng = np.random.default_rng(SPLIT_SEED)
    neurons = sorted(noise_groups)
    if mode == "reference":
        pools = [neurons]
    else:
        pools = [[neuron for neuron in neurons if noise_groups[neuron] == group] for group in NOISE_GROUPS]

    assignments = {}
    for pool in pools:
        rng.shuffle(pool)
        n_train, n_val = round(0.70 * len(pool)), round(0.15 * len(pool))
        if mode != "reference" and len(pool) >= 3:
            n_val = max(n_val, 1)
            n_train = len(pool) - 2 * n_val
        bounds = (0, n_train, n_train + n_val, len(pool))
        for name, start, end in zip(SPLITS, bounds[:-1], bounds[1:]):
            assignments.update(dict.fromkeys(pool[start:end], name))
    if set(assignments.values()) != set(SPLITS):
        raise ValueError("could not create three nonempty splits with the valid neurons; "
                         "use the full Ground_truth tree for the stratified benchmark")
    return assignments


def reference_split(path, records, ids, mode):
    """Read only reference cohort IDs and stratification metadata, never fluorescence."""
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["split_strategy"].item()) != mode:
            raise ValueError("reference uses a different split strategy")
        if "sampling_mode" in archive.files and str(archive["sampling_mode"].item()) != "30hz":
            raise ValueError("reference must be a 30 Hz benchmark archive")
        if float(archive["frame_hz"].item()) != FRAME_HZ:
            raise ValueError("unexpected sampling rate in split reference")
        if int(archive["split_seed"].item()) != SPLIT_SEED:
            raise ValueError("reference uses a different split seed")
        names = archive["neuron_id"].tolist()
        trials = archive["trial_index"].tolist()
        sources = archive["source_neuron_id"].tolist() if mode == "real-grouped" else names
        cohorts = list(zip(names, trials, sources, strict=True))
        expected = {(r.neuron, r.trial_index, ids[r.neuron]) for r in records}
        if len(cohorts) != len(expected) or set(cohorts) != expected:
            raise ValueError("reference recording IDs do not match the native cohort")
        mapping = {}
        for source, split, group in zip(sources, archive["split"], archive["noise_bin"], strict=True):
            pair = (str(split), str(group))
            if split not in SPLITS or group not in NOISE_GROUPS or mapping.setdefault(source, pair) != pair:
                raise ValueError("invalid or inconsistent per-neuron assignments in split reference")
        if {pair[0] for pair in mapping.values()} != set(SPLITS):
            raise ValueError("split reference must contain three nonempty splits")
        cutoffs = archive["noise_cutoffs"]
        if cutoffs.shape != (2,) or not np.isfinite(cutoffs).all() or cutoffs[0] > cutoffs[1]:
            raise ValueError("invalid noise cutoffs in split reference")
    digest = hashlib.sha256(json.dumps(mapping, sort_keys=True).encode("utf-8")).hexdigest()
    provenance = {"method": "copied_reference_assignments", "reference": path.name,
                  "neuron_assignments_sha256": digest, "noise_bins_based_on": "reference_30hz_noise"}
    return ({n: pair[0] for n, pair in mapping.items()}, {n: pair[1] for n, pair in mapping.items()},
            cutoffs, provenance)


def check_output_mode(output, mode):
    if not output.exists():
        return
    with np.load(output, allow_pickle=False) as existing:
        if "sampling_mode" in existing.files:
            previous = str(existing["sampling_mode"].item())
        elif "frame_hz" in existing.files and float(existing["frame_hz"].item()) == FRAME_HZ:
            previous = "30hz"
        else:
            previous = "unknown"
    if previous != mode:
        raise ValueError(f"{output} contains {previous} data; choose a separate output for {mode}")


def prepare(raw, output, split_mode="real-grouped", sampling_mode="native", split_from=None):
    if output.suffix.lower() != ".npz":
        raise ValueError("--out must be an .npz path")
    if sampling_mode not in ("native", "30hz"):
        raise ValueError(f"unsupported sampling mode: {sampling_mode}")
    if sampling_mode != "native" and split_from is not None:
        raise ValueError("--split-from applies only to native sampling")
    check_output_mode(output, sampling_mode)
    paths = sorted(path for path in raw.rglob("*") if path.is_file() and path.suffix.lower() == ".mat")
    if not paths:
        raise ValueError(f"no MATLAB files found under {raw}; pass the Ground_truth directory")
    real_grouped = split_mode == "real-grouped"
    simulated = [path for path in paths
                 if path.relative_to(raw).parts[0].casefold() == SIMULATED_DATASET.casefold()] if real_grouped else []
    simulated_set = set(simulated)
    records, excluded = read_recordings(raw, [path for path in paths if path not in simulated_set], sampling_mode)
    if not records:
        raise ValueError(f"no valid recordings under {raw}. First exclusions: {excluded[:5]}")
    if real_grouped:
        records, duplicates = select_source_versions(records)

    ids = {record.neuron: source_neuron_id(record.neuron) if real_grouped else record.neuron for record in records}
    partition = None
    provenance = {"method": "computed_from_native_samples", "noise_bins_based_on": "native_noise"}
    candidate = split_from
    if candidate is None and sampling_mode == "native" and real_grouped:
        adjacent = output.parent / "cascade_real_grouped.npz"
        if adjacent.is_file():
            candidate = adjacent
    if candidate is not None:
        try:
            partition, noise_groups, cutoffs, provenance = reference_split(candidate, records, ids, split_mode)
        except (ValueError, KeyError) as error:
            if split_from is not None:
                raise ValueError(f"cannot use split reference {candidate}: {error}") from error
            provenance["skipped_reference"] = {"name": candidate.name, "reason": str(error)}
    if partition is None:
        noises = defaultdict(list)
        for record in records:
            noises[ids[record.neuron]].append(record.noise)
        neuron_noise = {neuron: np.median(noises[neuron]) for neuron in sorted(noises)}
        cutoffs = np.quantile(list(neuron_noise.values()), [1 / 3, 2 / 3])
        noise_groups = {neuron: NOISE_GROUPS[np.searchsorted(cutoffs, level, side="right")]
                        for neuron, level in neuron_noise.items()}
        partition = split_neurons(noise_groups, split_mode)

    scale = 1.0
    if sampling_mode == "30hz":
        scale = float(np.std(np.concatenate([r.dff for r in records if partition[ids[r.neuron]] == "train"])))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("expected a positive fluorescence standard deviation on the training split")

    source_path = raw / SOURCE_MANIFEST
    source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.is_file() else {}
    if not isinstance(source, dict):
        raise ValueError(f"expected a JSON object in {source_path}")
    summary = {}
    for split in SPLITS:
        subset = [r for r in records if partition[ids[r.neuron]] == split]
        counts = Counter(noise_groups[neuron] for neuron, label in partition.items() if label == split)
        summary[split] = {"neurons": sum(counts.values()), "recordings": len(subset),
                          "frames": sum(len(r.dff) for r in subset),
                          "neurons_by_noise": {group: counts[group] for group in NOISE_GROUPS}}
    manifest = {
        "source": source,
        "mat_files": len(paths),
        "datasets_used": sorted({record.dataset for record in records}),
        "splits": summary,
        "excluded": excluded,
        "trial_index_base": 0,
    }
    source_fields = {}
    if sampling_mode == "native":
        manifest["sampling_mode"] = "native"
        manifest["split_provenance"] = provenance
        manifest["noise_level_basis"] = "native adjacent fluorescence differences and median sampling interval"
        manifest["target"] = "Gaussian density of electrophysiology events at original fluorescence timestamps"
        source_fields.update(
            sampling_mode="native",
            time_s=np.concatenate([r.time_s for r in records]),
            native_frame_hz=np.array([1.0 / np.median(np.diff(r.time_s)) for r in records]),
        )
    else:
        source_fields["frame_hz"] = FRAME_HZ
    if real_grouped:
        manifest["source_filter"] = {
            "simulated_files": [path.relative_to(raw).as_posix() for path in simulated],
            "duplicate_files": duplicates,
        }
        source_fields["source_neuron_id"] = np.array([ids[r.neuron] for r in records])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temp:
        archive = Path(temp) / "dataset.npz"
        np.savez_compressed(
            archive,
            dff=np.concatenate([r.dff for r in records]),
            rate=np.concatenate([r.rate for r in records]),
            offsets=np.concatenate([[0], np.cumsum([len(r.dff) for r in records])]),
            neuron_id=np.array([r.neuron for r in records]),
            dataset=np.array([r.dataset for r in records]),
            trial_index=np.array([r.trial_index for r in records]),
            noise_level=np.array([r.noise for r in records], dtype=np.float32),
            noise_bin=np.array([noise_groups[ids[r.neuron]] for r in records]),
            split=np.array([partition[ids[r.neuron]] for r in records]),
            input_scale=scale,
            noise_cutoffs=cutoffs,
            smoothing_s=SMOOTHING_S,
            split_seed=SPLIT_SEED,
            split_strategy=split_mode,
            source_commit=str(source.get("commit", "")),
            source_archive_sha256=str(source.get("archive_sha256", "")),
            manifest_json=json.dumps(manifest, ensure_ascii=False, allow_nan=False),
            **source_fields,
        )
        check_output_mode(output, sampling_mode)
        archive.replace(output)
    print(json.dumps(summary, indent=2))
    print(f"{len(records)} recordings from {len(manifest['datasets_used'])} datasets -> {output}")
    if real_grouped:
        print(f"Excluded {len(simulated)} simulated files and {len(duplicates)} duplicate source files.")
    if excluded:
        print(f"Excluded {len(excluded)} entries. The archive's manifest_json contains the full list.")
        for issue in excluded[:5]:
            print(json.dumps(issue, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory = Path(__file__).resolve().parent
    parser.add_argument("--raw", type=Path, default=directory / "raw" / "Cascade-pinned" / "Ground_truth",
                        help="CASCADE Ground_truth directory")
    parser.add_argument("--out", type=Path, help="override the mode-specific output NPZ path")
    parser.add_argument("--sampling", choices=("native", "30hz"), default="native",
                        help="preserve original fluorescence samples (default) or reproduce the 30 Hz benchmark")
    parser.add_argument("--split-from", type=Path,
                        help="copy matching 30 Hz neuron assignments; native real-grouped auto-checks the adjacent benchmark")
    parser.add_argument("--split-mode", choices=SPLIT_MODES, default="real-grouped",
                        help="real-grouped excludes simulations and groups alternate source representations")
    args = parser.parse_args()
    if args.out is None:
        if args.sampling == "native":
            filename = f"cascade_native_{args.split_mode.replace('-', '_')}.npz"
        else:
            filename = "cascade_real_grouped.npz" if args.split_mode == "real-grouped" else "cascade_30hz.npz"
        args.out = directory / "processed" / filename
    try:
        prepare(args.raw, args.out, args.split_mode, args.sampling, args.split_from)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
