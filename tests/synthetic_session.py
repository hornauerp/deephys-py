"""A session of MaxWell files that contain ground-truth spikes.

One ground-truth recording on an 8 x 8 electrode block (17.5 um pitch, as on MaxWell chips)
is cut into consecutive files of one well, so the ground-truth sorting is the sorting of
their concatenation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import synthetic_maxwell as syn
from synthetic_sorting import grid_probe

COL0, ROW0 = 40, 20


def write_ground_truth_session(folder: Path, n_files: int = 2, file_duration: float = 5.0,
                               fs: float = syn.FS, num_units: int = 6, seed: int = 0,
                               chip_id: str = "4321", stream_id: str = "well000"):
    """Write ``n_files`` network files of one well; return (paths, ground-truth sorting)."""
    from spikeinterface.core import generate_ground_truth_recording

    recording, sorting = generate_ground_truth_recording(
        durations=[n_files * file_duration], sampling_frequency=fs, num_channels=64,
        num_units=num_units, probe=grid_probe(), seed=seed)
    pos = recording.get_channel_locations()
    electrodes = np.array([syn.electrode_id(int(round(x / 17.5)) + COL0,
                                            int(round(y / 17.5)) + ROW0) for x, y in pos])
    lsb_uv = syn.LSB * 1e6
    folder.mkdir(parents=True, exist_ok=True)
    n = int(file_duration * fs)
    paths = []
    for i in range(n_files):
        uv = recording.get_traces(start_frame=i * n, end_frame=(i + 1) * n, return_in_uV=True)
        adc = np.clip(np.rint(uv / lsb_uv) + 512, 1, syn.MAX_BIT - 1).T.astype("uint16")
        path = folder / f"rec_{i:02d}.raw.h5"
        syn.write_maxwell_file(
            path, {stream_id: [electrodes]}, traces={(stream_id, 0): adc},
            start_times={(stream_id, 0): f"2025-10-20 1{i}:00:00"}, chip_id=chip_id, fs=fs,
            seed=seed + i)
        paths.append(path)
    return paths, sorting
