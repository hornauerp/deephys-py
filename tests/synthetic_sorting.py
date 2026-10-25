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


# ---- existing sortings (Kilosort 2.5 / 4 output of concatenated recordings) -----------------
class ExistingSorting:
    """A synthetic sorter folder with ``segment_N`` subfolders, and what is in it."""

    def __init__(self, folder, fs, offsets, lengths, axon_len, times, templates, clusters, amps,
                 template_array, winv, gain, n_templates, bc_labels, ks_labels):
        self.folder, self.fs = folder, fs
        self.offsets, self.lengths, self.axon_len = offsets, lengths, axon_len
        self.times, self.templates, self.clusters, self.amps = times, templates, clusters, amps
        self.template_array, self.winv, self.gain = template_array, winv, gain
        self.n_templates, self.bc_labels, self.ks_labels = n_templates, bc_labels, ks_labels

    @property
    def root(self):
        return self.folder.parent

    def segment_mask(self, i):
        return (self.times >= self.offsets[i]) & (self.times < self.offsets[i] + self.lengths[i])

    def segment_counts(self, i):
        return int(self.segment_mask(i).sum())


def write_existing_sorting(
    folder: Path, *, lengths=(20000, 30000, 25000), axon_len: int = 5000, fs: float = 10000.0,
    n_templates: int = 5, n_channels: int = 6, nt: int = 20, spikes_per_segment: int = 300,
    seed: int = 0, ks4: bool = False, gain=(0.5, 0.5, 0.52, 0.0, -1.0, np.nan), n_samples_in_params=False,
    segment_folders: bool = True, recording_json: bool = True, empty_segments=(),
    merge_clusters: bool = False, bc_labels=None, ks_labels=None, phy_ids=None,
    json_in_parent_only: bool = True, periodic_unit: bool = False, segment_units=None,
) -> ExistingSorting:
    """Write a sorter folder as Kilosort writes it for several recordings concatenated.

    The parent timeline is an "axon scan" part of ``axon_len`` frames (no segment folder, its
    length absent from the JSON) followed by ``lengths`` network recordings. ``segment_N``
    folders hold each network recording's spikes relative to its start, as when a sorting was
    cut from the parent by subtracting the start frame. ``merge_clusters`` makes
    ``spike_clusters`` differ from ``spike_templates`` (template 1 merged into cluster 0).
    """
    import json

    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    offsets = [axon_len + int(sum(lengths[:i])) for i in range(len(lengths))]
    times, templates = [], []

    def add(lo, hi, n):
        if periodic_unit:
            # unit 0 fires every 100 frames (many candidate offsets), the others at random
            t0 = np.arange(lo + 7, hi, 100)
            times.append(t0)
            templates.append(np.zeros(t0.size, dtype=np.int64))
            n = max(n - t0.size, 0) or 10
        times.append(rng.integers(lo, hi, n))
        templates.append(rng.integers(0 if not periodic_unit else 1, n_templates, n))

    add(0, axon_len, 60)
    for i, (off, ln) in enumerate(zip(offsets, lengths)):
        if i not in empty_segments:
            add(off, off + ln - 1, spikes_per_segment)
    times, templates = np.concatenate(times), np.concatenate(templates)
    order = np.argsort(times, kind="stable")
    times, templates = times[order], templates[order]
    clusters = templates.copy()
    if merge_clusters:
        clusters[clusters == 1] = 0
    amps = rng.uniform(5, 15, times.size)
    template_array = rng.normal(size=(n_templates, nt, n_channels)).astype(np.float32)
    winv = (np.eye(n_channels) + 0.1 * rng.normal(size=(n_channels, n_channels))).astype(np.float64)

    def write(dest: Path, t, tmpl, clu, a):
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "spike_times.npy", t.astype(np.uint64).reshape(-1, 1))
        np.save(dest / "spike_templates.npy", tmpl.astype(np.uint32).reshape(-1, 1))
        np.save(dest / "spike_clusters.npy", clu.astype(np.int32))
        np.save(dest / "amplitudes.npy", a.reshape(-1, 1))
        np.save(dest / "templates.npy", template_array)
        extra = f"n_samples = {n_samples_in_params}\n" if n_samples_in_params and dest == folder else ""
        (dest / "params.py").write_text(
            f"dat_path = r'recording.dat'\nn_channels_dat = {n_channels}\ndtype = 'int16'\n"
            f"offset = 0\nsample_rate = {fs}\nhp_filtered = False\n" + extra)

    write(folder, times, templates, clusters, amps)
    np.save(folder / "whitening_mat_inv.npy", winv)
    np.save(folder / "channel_map.npy", np.arange(n_channels, dtype=np.int32))
    np.save(folder / "channel_positions.npy",
            np.stack([np.arange(n_channels) * 17.5, np.zeros(n_channels)], 1))
    if ks4:
        np.save(folder / "ops.npy", np.zeros(1))
    if phy_ids is not None:
        np.save(folder / "phy_ids.npy", np.asarray(phy_ids))

    ids = np.asarray(phy_ids) if phy_ids is not None else np.arange(n_templates)
    if bc_labels is None:
        bc_labels = ["GOOD", "MUA", "NOISE", "NON-SOMA", "GOOD", "MUA", "NOISE", "GOOD"][:n_templates]
    if ks_labels is None:
        ks_labels = ["good", "mua", "mua", "good", "mua", "good", "mua", "good"][:n_templates]
    bc_labels, ks_labels = list(bc_labels), list(ks_labels)
    pd_rows = lambda col, labs: f"cluster_id\t{col}\n" + "".join(  # noqa: E731
        f"{c}\t{lab}\n" for c, lab in zip(ids, labs) if lab is not None)
    (folder / "cluster_bc_unitType.tsv").write_text(pd_rows("bc_unitType", bc_labels))
    (folder / "cluster_KSLabel.tsv").write_text(pd_rows("KSLabel", ks_labels))

    if segment_folders:
        for i, (off, ln) in enumerate(zip(offsets, lengths)):
            m = (times >= off) & (times < off + ln)
            if segment_units is not None:  # a subset of units, relabelled compactly 0..n-1
                m &= np.isin(templates, segment_units)
                lab = np.searchsorted(np.sort(segment_units), templates[m])
                write(folder / f"segment_{i}", times[m] - off, lab, lab, amps[m])
                continue
            write(folder / f"segment_{i}", times[m] - off, templates[m], clusters[m], amps[m])

    if recording_json:
        plain = lambda n: {"class": "spikeinterface.core.binaryrecordingextractor.BinaryRecordingExtractor",  # noqa: E731
                           "kwargs": {"file_paths": [f"scan_{n}.raw"], "num_channels": n_channels}}
        start = 1000
        sliced = []
        for ln in lengths:
            sliced.append({"class": "spikeinterface.core.frameslicerecording.FrameSliceRecording",
                           "kwargs": {"parent_recording": plain("net"), "start_frame": start,
                                      "end_frame": start + ln}})
            start += ln + 500
        doc = {"class": "spikeinterface.core.segmentutils.ConcatenateSegmentRecording",
               "kwargs": {"recording_list": [
                   {"class": "spikeinterface.core.segmentutils.ConcatenateSegmentRecording",
                    "kwargs": {"recording_list": [plain(0), plain(1)]}},
                   {"class": "spikeinterface.core.segmentutils.ConcatenateSegmentRecording",
                    "kwargs": {"recording_list": sliced}}]},
               "properties": {"gain_to_uV": list(gain), "offset_to_uV": [0.0] * len(gain)}}
        target = folder.parent if json_in_parent_only else folder
        (target / "spikeinterface_recording.json").write_text(json.dumps(doc, indent=1).replace(
            "NaN", "NaN"))
    return ExistingSorting(folder, fs, offsets, list(lengths), axon_len, times, templates, clusters,
                           amps, template_array, winv, 0.5, n_templates, bc_labels, ks_labels)
