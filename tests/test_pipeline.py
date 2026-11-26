"""data/pipeline.py on synthetic files with the quirks found in the real CASCADE ground truth."""

import json

import numpy as np
import pytest
from scipy.io import savemat

from data.pipeline import build, load_cascade_file, load_processed


def recording(n=600, fs=30.0, seed=0, **override):
    """One CAttached entry: fluo_time (s), fluo_mean (dF/F), events_AP (10 kHz samples)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    spikes = np.sort(rng.uniform(0, t[-1], size=10))
    rec = {"fluo_time": t, "fluo_mean": 0.1 * rng.standard_normal(n), "events_AP": spikes * 1e4}
    rec.update(override)
    return rec


def write_neuron(path, *recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    cell = np.empty((1, len(recs)), dtype=object)
    for i, r in enumerate(recs):
        cell[0, i] = r
    savemat(path, {"CAttached": cell})


def test_skips_recordings_without_fluorescence(tmp_path):
    # DS03 has recordings holding only ephys fields.
    path = tmp_path / "DS03/cell5_mini.mat"
    write_neuron(path, recording(), {"ephys_raw": np.zeros(10), "ephys_time": np.arange(10.0)})
    assert len(load_cascade_file(path)) == 1


def test_truncates_dff_to_fluo_time(tmp_path):
    # DS04 / DS05 have one recording each with more fluo_mean samples than fluo_time stamps.
    rec = recording(n=300)
    rec["fluo_mean"] = np.concatenate([rec["fluo_mean"], np.ones(200)])
    path = tmp_path / "DS04/cellA_mini.mat"
    write_neuron(path, rec)
    (out,) = load_cascade_file(path)
    assert len(out["fluo_time"]) == len(out["dff"]) == 300


def test_drops_repeated_time_stamps(tmp_path):
    # DS24-DS27 repeat the last time stamp.
    rec = recording(n=300)
    rec["fluo_time"] = np.concatenate([rec["fluo_time"], rec["fluo_time"][-1:]])
    rec["fluo_mean"] = np.concatenate([rec["fluo_mean"], [0.0]])
    path = tmp_path / "DS24/cell_mini.mat"
    write_neuron(path, rec)
    (out,) = load_cascade_file(path)
    assert np.all(np.diff(out["fluo_time"]) > 0)
    assert len(out["dff"]) == 300


def test_build_ignores_x_datasets(tmp_path):
    # X- folders are outside CASCADE's 35 datasets: duplicates of DS09-DS13 and simulated NAOMi traces.
    raw = tmp_path / "raw"
    for i in range(9):
        write_neuron(raw / f"DS{i % 3 + 1:02d}" / f"n{i}_mini.mat", recording(seed=i))
    write_neuron(raw / "X-DS10" / "dup_mini.mat", recording(seed=99))
    meta = build(raw, tmp_path / "out")
    assert sum(meta["n_neurons"].values()) == 9
    assert meta["datasets"] == ["DS01", "DS02", "DS03"]
    assert meta["skipped_datasets"] == ["X-DS10"]
    assert "X-DS10" not in (tmp_path / "out/manifest.csv").read_text()
    assert json.loads((tmp_path / "out/meta.json").read_text())["datasets"] == meta["datasets"]


def test_load_processed_reads_each_array_once(tmp_path):
    # Indexing an NpzFile decompresses the whole array again; one copy per recording
    # needs ~100 GB on the real data (8M frames x 1,746 recordings).
    raw = tmp_path / "raw"
    for i in range(6):
        write_neuron(raw / f"DS{i % 2 + 1:02d}" / f"n{i}_mini.mat", recording(seed=i), recording(seed=10 + i))
    build(raw, tmp_path / "out")
    recs, _ = load_processed(tmp_path / "out/cascade_30hz.npz")
    assert len(recs) == 12
    assert all(r["dff"].base is recs[0]["dff"].base for r in recs)
    assert all(r["rate"].base is recs[0]["rate"].base for r in recs)


def test_build_keeps_only_requested_datasets(tmp_path):
    # --datasets picks folders by their DSxx id, so the long folder names need not be typed.
    raw = tmp_path / "raw"
    for i in range(12):
        write_neuron(raw / f"DS{i % 4 + 1:02d}-indicator-m-V1" / f"n{i}_mini.mat", recording(seed=i))
    meta = build(raw, tmp_path / "out", datasets=("DS02", "DS04"))
    assert meta["datasets"] == ["DS02-indicator-m-V1", "DS04-indicator-m-V1"]
    assert sum(meta["n_neurons"].values()) == 6


def test_holdout_datasets_are_the_whole_test_set(tmp_path):
    # Test = the held-out datasets only (decided Nov 23); the rest splits into train and val.
    raw = tmp_path / "raw"
    for i in range(20):
        write_neuron(raw / f"DS{i % 4 + 1:02d}-indicator-m-V1" / f"n{i}_mini.mat", recording(seed=i))
    build(raw, tmp_path / "out", holdout_datasets=("DS02",))
    recs, meta = load_processed(tmp_path / "out/cascade_30hz.npz")
    by_split = {s: {r["dataset"] for r in recs if r["split"] == s} for s in ("train", "val", "test")}
    assert by_split["test"] == {"DS02-indicator-m-V1"}
    assert "DS02-indicator-m-V1" not in by_split["train"] | by_split["val"]
    assert meta["n_neurons"] == {"train": 12, "val": 3, "test": 5}
    assert meta["holdout_datasets"] == ["DS02"]


def test_holdout_must_be_a_kept_dataset(tmp_path):
    raw = tmp_path / "raw"
    for i in range(4):
        write_neuron(raw / f"DS{i % 2 + 1:02d}-indicator" / f"n{i}_mini.mat", recording(seed=i))
    with pytest.raises(SystemExit, match="DS02"):
        build(raw, tmp_path / "out", datasets=("DS01",), holdout_datasets=("DS02",))


def test_build_drops_excluded_neurons(tmp_path):
    # DS32 jGCaMP8s_472182_7 reaches dF/F ~ 460 and alone triples the input scale (dropped Nov 23).
    raw = tmp_path / "raw"
    for i in range(6):
        write_neuron(raw / "DS32-GCaMP8s-m-V1" / f"n{i}_mini.mat", recording(seed=i))
    write_neuron(raw / "DS32-GCaMP8s-m-V1" / "CAttached_jGCaMP8s_472182_7_mini.mat", recording(seed=9))
    meta = build(raw, tmp_path / "out", holdout_datasets=())
    assert sum(meta["n_neurons"].values()) == 6
    assert meta["excluded_neurons"] == ["DS32-GCaMP8s-m-V1/CAttached_jGCaMP8s_472182_7_mini"]
    assert "472182_7" not in (tmp_path / "out/manifest.csv").read_text()


def test_build_refuses_unknown_dataset_ids(tmp_path):
    raw = tmp_path / "raw"
    write_neuron(raw / "DS01-indicator" / "n0_mini.mat", recording())
    with pytest.raises(SystemExit, match="DS99"):
        build(raw, tmp_path / "out", datasets=("DS01", "DS99"))
