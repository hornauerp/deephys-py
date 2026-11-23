"""Small synthetic MaxWell raw files (current MaxTwo/MaxOne layout and legacy MaxOne layout).

Data are written uncompressed, so SpikeInterface reads them without the MaxWell HDF5
compression plugin.
"""

from __future__ import annotations

import h5py
import numpy as np

FS = 20000.0
LSB = 6.2e-6  # V per bit
MAX_BIT = 1023
LEGACY_VERSION = b"20160704"
CURRENT_VERSION = b"20190530"


def electrode_id(col: int, row: int) -> int:
    return row * 220 + col


def electrode_xy(electrodes):
    electrodes = np.asarray(electrodes)
    return (electrodes % 220) * 17.5, (electrodes // 220) * 17.5


def block(cols, rows) -> np.ndarray:
    """Electrode IDs of a rectangular block of columns x rows."""
    return np.array([electrode_id(c, r) for r in rows for c in cols])


def _signal(n_channels, n_samples, rng, noise_bits, saturate):
    data = 512 + noise_bits * rng.standard_normal((n_channels, n_samples))
    data = np.clip(np.rint(data), 1, MAX_BIT - 1)
    for channel in (saturate or {}).get("low", []):
        data[channel, n_samples // 2 :] = 0
    for channel in (saturate or {}).get("high", []):
        data[channel, n_samples // 2 :] = MAX_BIT
    return data.astype("uint16")


def _mapping(electrodes):
    mapping = np.zeros(
        len(electrodes),
        dtype=[("channel", "<i4"), ("electrode", "<i4"), ("x", "<f8"), ("y", "<f8")],
    )
    mapping["channel"] = np.arange(len(electrodes))
    mapping["electrode"] = electrodes
    mapping["x"], mapping["y"] = electrode_xy(electrodes)
    return mapping


def write_maxwell_file(
    path,
    wells,
    n_samples=2000,
    layout="current",
    fs=FS,
    lsb=LSB,
    start_times=None,
    chip_id=None,
    wellplate_id=None,
    saturate=None,
    noise_bits=2.0,
    seed=0,
    compression=None,
    traces=None,
    trigger=None,
):
    """Write a synthetic MaxWell file.

    Parameters
    ----------
    wells
        ``{well_name: [electrodes of rec0000, electrodes of rec0001, ...]}``. A well with
        one recording is a network recording, several make an axon scan. The legacy layout
        takes exactly one well with one recording.
    start_times
        ``{(well_name, rec_index): "YYYY-MM-DD hh:mm:ss"}``; omitted entries are not written.
    chip_id, wellplate_id
        Written at the file root when given.
    saturate
        ``{(well_name, rec_index): {"low": [channel indices], "high": [...]}}``: channels
        stuck at 0 / at the maximum from the middle of the recording.
    compression
        Optional h5py compression for the raw dataset (e.g. ``"gzip"``).
    traces
        ``{(well_name, rec_index): uint16 array (channels x samples)}`` replacing the noise
        of those recordings (current layout only).
    trigger
        ``(trigger_pre, trigger_post)`` samples written to every recording of wells with
        several recordings, which makes them axon scans (activity scans have none).
    """
    traces = traces or {}
    rng = np.random.default_rng(seed)
    start_times = start_times or {}
    saturate = saturate or {}
    with h5py.File(path, "w") as h5:
        if chip_id is not None:
            h5["chip_id"] = str(chip_id)
        if wellplate_id is not None:
            h5["wellplate_id"] = str(wellplate_id)

        if layout == "legacy":
            ((well, rec_electrodes),) = wells.items()
            if len(rec_electrodes) != 1:
                raise ValueError("The legacy layout holds a single recording")
            electrodes = np.asarray(rec_electrodes[0])
            h5["version"] = np.array([LEGACY_VERSION])
            h5["settings/lsb"] = np.array([lsb])
            h5["mapping"] = _mapping(electrodes)
            data = _signal(len(electrodes), n_samples, rng, noise_bits, saturate.get((well, 0)))
            h5.create_dataset("sig", data=data, compression=compression)
            if (well, 0) in start_times:
                h5["time"] = f"start: {start_times[(well, 0)]}"
            return
        if layout != "current":
            raise ValueError("layout must be 'current' or 'legacy'")

        h5["version"] = np.array([CURRENT_VERSION])
        for well, rec_electrodes in wells.items():
            for rec_index, electrodes in enumerate(rec_electrodes):
                electrodes = np.asarray(electrodes)
                group = h5.create_group(f"wells/{well}/rec{rec_index:04d}")
                group["settings/sampling"] = np.array([float(fs)])
                group["settings/lsb"] = np.array([lsb])
                group["settings/mapping"] = _mapping(electrodes)
                if (well, rec_index) in start_times:
                    group["start_time"] = start_times[(well, rec_index)]
                if (well, rec_index) in traces:
                    data = np.asarray(traces[(well, rec_index)], dtype="uint16")
                    n_samples = data.shape[1]
                else:
                    data = _signal(
                        len(electrodes), n_samples, rng, noise_bits, saturate.get((well, rec_index))
                    )
                group.create_dataset("groups/routed/raw", data=data, compression=compression)
                group["groups/routed/frame_nos"] = np.arange(n_samples, dtype=np.int64)
                if trigger is not None and len(rec_electrodes) > 1:  # axon scan snippets
                    group["groups/routed/trigger_pre"] = np.array([trigger[0]])
                    group["groups/routed/trigger_post"] = np.array([trigger[1]])
