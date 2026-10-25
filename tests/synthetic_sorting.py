"""Synthetic recordings and fake Kilosort output folders for the sorting tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def grid_probe(n_columns: int = 8, n_rows: int = 8, pitch: float = 17.5):
    from probeinterface import generate_multi_columns_probe

    probe = generate_multi_columns_probe(
        num_columns=n_columns, num_contact_per_column=n_rows, xpitch=pitch, ypitch=pitch,
        contact_shapes="circle", contact_shape_params={"radius": 5},
    )
    probe.set_device_channel_indices(np.arange(n_columns * n_rows))
    return probe


def ground_truth(cache: Path, duration: float = 90.0, fs: float = 20000.0, num_units: int = 10, seed: int = 0):
    """int16 recording (gain 1 uV per bit, saved to ``cache`` so that it is serializable) and
    ground-truth sorting on a 64-channel grid."""
    import spikeinterface.preprocessing as spre
    from spikeinterface.core import generate_ground_truth_recording

    recording, sorting = generate_ground_truth_recording(
        durations=[duration], sampling_frequency=fs, num_channels=64, num_units=num_units,
        probe=grid_probe(), seed=seed,
    )
    recording = spre.astype(recording, "int16")
    recording.set_channel_gains(1.0)
    recording.set_channel_offsets(0.0)
    recording = recording.save(folder=cache, format="binary", progress_bar=False)
    return recording, sorting.rename_units(np.arange(sorting.get_num_units()))


def small_recording(duration: float = 5.0, fs: float = 10000.0, num_units: int = 4, seed: int = 0):
    """Small int16 recording and sorting for CPU tests."""
    import spikeinterface.preprocessing as spre
    from spikeinterface.core import generate_ground_truth_recording

    recording, sorting = generate_ground_truth_recording(
        durations=[duration], sampling_frequency=fs, num_channels=16, num_units=num_units,
        probe=grid_probe(4, 4), seed=seed,
    )
    recording = spre.astype(recording, "int16")
    recording.set_channel_gains(1.0)
    recording.set_channel_offsets(0.0)
    return recording, sorting.rename_units(np.arange(sorting.get_num_units()))


def write_fake_kilosort(folder: Path, sorting, n_channels: int, nt: int = 61, ks_labels=None) -> Path:
    """Write a minimal Phy-format Kilosort output folder for ``sorting`` (one template per unit)."""
    folder.mkdir(parents=True, exist_ok=True)
    times, labels = [], []
    for seg in range(sorting.get_num_segments()):
        for uid in sorting.unit_ids:
            t = sorting.get_unit_spike_train(uid, segment_index=seg)
            times.append(t)
            labels.append(np.full(t.size, int(uid)))
    times, labels = np.concatenate(times), np.concatenate(labels)
    order = np.argsort(times, kind="stable")
    times, labels = times[order], labels[order]
    n_units = int(sorting.unit_ids.max()) + 1
    rng = np.random.default_rng(0)
    np.save(folder / "spike_times.npy", times.astype(np.int64))
    np.save(folder / "spike_templates.npy", labels.astype(np.int32))
    np.save(folder / "spike_clusters.npy", labels.astype(np.int32))
    np.save(folder / "amplitudes.npy", rng.uniform(10, 20, times.size))
    np.save(folder / "templates.npy", rng.normal(size=(n_units, nt, n_channels)).astype(np.float32))
    np.save(folder / "whitening_mat_inv.npy", np.eye(n_channels))
    np.save(folder / "channel_map.npy", np.arange(n_channels, dtype=np.int32))
    np.save(folder / "channel_positions.npy", np.stack([np.arange(n_channels) * 17.5, np.zeros(n_channels)], 1))
    (folder / "params.py").write_text("dat_path = 'recording.dat'\nsample_rate = 10000.0\n")
    if ks_labels is None:
        ks_labels = {int(u): "good" for u in sorting.unit_ids}
    with open(folder / "cluster_KSLabel.tsv", "w") as f:
        f.write("cluster_id\tKSLabel\n")
        for u, lab in ks_labels.items():
            f.write(f"{u}\t{lab}\n")
    return folder


def listing(folder: Path) -> dict[str, tuple[int, int]]:
    """Relative path -> (size, mtime_ns) of every file below ``folder``."""
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*")) if p.is_file()
    }
