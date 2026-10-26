"""Loading, cleaning and concatenating MaxWell recordings for spike sorting."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import spikeinterface.extractors as se
import spikeinterface.preprocessing as spre
from spikeinterface.core import (
    BaseRecording,
    append_recordings,
    concatenate_recordings,
)

from deephys.acquisition.maxwell import Experiment, detect_layout

logger = logging.getLogger(__name__)

N_ELECTRODES = 26400  # MaxOne / MaxTwo grid: 220 x 120

Window = tuple[float | None, float | None]


# --------------------------------------------------------------------------- loading


def install_maxwell_plugin() -> None:
    """Make the MaxWell HDF5 compression plugin available (downloads it if missing).

    Delegates to ``neo``: ``HDF5_PLUGIN_PATH`` is honoured and set to a folder in the home
    directory if undefined. HDF5 reads that variable once, when h5py is imported, so the
    folder is also added to the running library's plugin search path.
    """
    from neo.rawio.maxwellrawio import auto_install_maxwell_hdf5_compression_plugin

    auto_install_maxwell_hdf5_compression_plugin(force_download=False)
    register_plugin_folders()


def register_plugin_folders() -> None:
    """Add the folders of ``HDF5_PLUGIN_PATH`` to the running HDF5 library (once each)."""
    for folder in filter(None, os.environ.get("HDF5_PLUGIN_PATH", "").split(os.pathsep)):
        if folder not in _plugin_search_path():
            h5py.h5pl.append(folder.encode())


def _plugin_search_path() -> list[str]:
    return [h5py.h5pl.get(i).decode() for i in range(h5py.h5pl.size())]


def _raw_dataset_path(path: Path, stream_id: str, rec_name: str | None) -> str:
    if detect_layout(path) == "legacy":
        return "sig"
    return f"wells/{stream_id}/{rec_name}/groups/routed/raw"


def needs_plugin(path: str | Path, stream_id: str, rec_name: str | None) -> bool:
    """True if the raw dataset uses an HDF5 filter that is not available to h5py."""
    with h5py.File(path, "r") as h5:
        plist = h5[_raw_dataset_path(Path(path), stream_id, rec_name)].id.get_create_plist()
        return any(
            not h5py.h5z.filter_avail(plist.get_filter(i)[0]) for i in range(plist.get_nfilters())
        )


def _read(path: Path, stream_id: str, rec_name: str | None) -> BaseRecording:
    return se.read_maxwell(
        str(path), stream_id=stream_id, rec_name=rec_name, install_maxwell_plugin=False
    )


def load_well(path: str | Path, stream_id: str, rec_name: str | None) -> BaseRecording:
    """Load one recording of one well as unsigned samples.

    The compression plugin is installed only if the data need a filter that is not
    available, or if opening fails with an ``OSError`` before the plugin was installed.
    The source file, stream and recording name are stored as recording annotations
    (``source_file``, ``stream_id``, ``rec_name``).

    Parameters
    ----------
    path, stream_id, rec_name
        File, well and recording. ``rec_name`` is ignored for the legacy layout.
    """
    path = Path(path)
    if detect_layout(path) == "legacy":
        rec_name = None
    elif rec_name is None:
        raise ValueError("rec_name is required for the current MaxWell layout")

    if needs_plugin(path, stream_id, rec_name):
        logger.info("Installing the MaxWell HDF5 compression plugin")
        install_maxwell_plugin()
        recording = _read(path, stream_id, rec_name)
    else:
        try:
            recording = _read(path, stream_id, rec_name)
        except OSError:
            logger.info("Reading failed, retrying with the MaxWell compression plugin")
            install_maxwell_plugin()
            recording = _read(path, stream_id, rec_name)
    recording.annotate(source_file=str(path), stream_id=stream_id, rec_name=rec_name)
    return recording


def get_electrode_ids(recording: BaseRecording) -> np.ndarray:
    """MaxWell electrode ID of each channel of a recording, in channel order."""
    if "electrode" in recording.get_property_keys():
        return np.asarray(recording.get_property("electrode"))
    return np.concatenate(
        [
            np.asarray(probe.contact_annotations["electrode"])
            for probe in recording.get_probegroup().probes
        ]
    )


# ------------------------------------------------------------------ signal conditioning


def find_saturated_channels(
    recording: BaseRecording,
    bit_depth: int = 10,
    threshold: float = 0.0,
    chunk_size: int = 10000,
    chunks_per_minute: int = 1,
) -> np.ndarray:
    """Channels stuck at the lowest or highest ADC value.

    This must be evaluated on the unsigned ADC samples, before ``to_signed``: after the
    sign conversion the extreme values are ``-2**(bit_depth-1)`` and
    ``2**(bit_depth-1) - 1``, so a test for 0 and ``2**bit_depth - 1`` would flag nothing
    or the wrong samples. Evenly spaced chunks are inspected (deterministic).

    Parameters
    ----------
    recording
        Recording with an unsigned dtype.
    bit_depth
        ADC resolution; the extreme values are 0 and ``2**bit_depth - 1``.
    threshold
        Fraction of samples at an extreme above which a channel counts as saturated
        (0: a single sample at an extreme flags the channel).
    chunk_size, chunks_per_minute
        Samples per inspected chunk and number of chunks per minute of recording (at
        least one chunk per segment).

    Returns
    -------
    numpy.ndarray
        Channel IDs of the saturated channels.

    Raises
    ------
    ValueError
        If the recording is not unsigned (i.e. was already converted).
    """
    dtype = np.dtype(recording.get_dtype())
    if dtype.kind != "u":
        raise ValueError(
            f"find_saturated_channels needs unsigned samples, got {dtype}; "
            "call it before to_signed()"
        )
    if bit_depth > dtype.itemsize * 8:
        raise ValueError(f"bit_depth {bit_depth} exceeds the {dtype} sample type")
    top = 2**bit_depth - 1

    n_channels = recording.get_num_channels()
    hits = np.zeros(n_channels)
    total = 0
    for seg in range(recording.get_num_segments()):
        n = recording.get_num_samples(seg)
        chunk = min(chunk_size, n)
        n_chunks = max(int(n / recording.get_sampling_frequency() / 60 * chunks_per_minute), 1)
        starts = np.unique(np.linspace(0, n - chunk, n_chunks).astype(int))
        for start in starts:
            traces = recording.get_traces(
                segment_index=seg, start_frame=int(start), end_frame=int(start) + chunk,
                return_in_uV=False,
            )
            hits += np.sum((traces == 0) | (traces == top), axis=0)
            total += traces.shape[0]
    fraction = hits / max(total, 1)
    return recording.get_channel_ids()[fraction > threshold]


def to_signed(recording: BaseRecording, bit_depth: int = 10) -> BaseRecording:
    """Convert unsigned ADC samples to signed samples centred on zero (int16 for uint16)."""
    return spre.unsigned_to_signed(recording, bit_depth=bit_depth)


def apply_windows(
    recording: BaseRecording, windows_s: Window | None | Sequence[Window | None]
) -> BaseRecording:
    """Cut a time window out of each segment of a recording.

    Parameters
    ----------
    recording
        Recording to cut.
    windows_s
        ``(start, end)`` in seconds from the segment start, ``None`` for the whole
        segment; either bound may be ``None`` (segment start / end). For a multi-segment
        recording a sequence with one entry per segment. A single-segment recording also
        accepts a one-element sequence.

    Returns
    -------
    BaseRecording
        The cut recording; the window is stored in the ``window_s`` annotation.

    Raises
    ------
    ValueError
        If a window is empty, negative or longer than the segment.
    """
    n_seg = recording.get_num_segments()
    if windows_s is None or (
        len(windows_s) == 2 and all(w is None or np.isscalar(w) for w in windows_s)
    ):
        per_segment = [windows_s] * n_seg if n_seg == 1 or windows_s is None else None
        if per_segment is None:
            raise ValueError("Pass one window per segment for a multi-segment recording")
    else:
        per_segment = list(windows_s)
    if len(per_segment) != n_seg:
        raise ValueError(f"{len(per_segment)} windows for {n_seg} segment(s)")

    fs = recording.get_sampling_frequency()
    pieces = []
    for seg, window in enumerate(per_segment):
        piece = recording if n_seg == 1 else recording.select_segments([seg])
        if window is not None:
            n = recording.get_num_samples(seg)
            duration = n / fs
            start = 0.0 if window[0] is None else float(window[0])
            end = duration if window[1] is None else float(window[1])
            if start < 0 or end <= start:
                raise ValueError(f"Invalid window ({start}, {end}) s")
            if end > duration + 1.0 / fs:
                raise ValueError(f"Window end {end} s exceeds the duration {duration:.3f} s")
            start_frame = int(round(start * fs))
            end_frame = min(int(round(end * fs)), n)
            piece = piece.frame_slice(start_frame, end_frame)
            piece.annotate(window_s=[start, end])
        pieces.append(piece)
    return pieces[0] if n_seg == 1 else append_recordings(pieces)


# ------------------------------------------------------------------ electrodes


def find_common_electrodes(
    rec_path: str | Path, stream_id: str
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Electrodes shared by all configurations (rec_names) of one well of an axon scan.

    Only needed for combined axon-scan sorting, where the configurations of a scan are
    concatenated on their common electrodes. Network recordings use
    ``intersect_common_electrodes`` across files instead.

    Returns
    -------
    rec_names, common_electrodes, positions
        ``positions`` has keys ``x`` and ``y`` (length ``N_ELECTRODES``, NaN for
        electrodes never recorded).
    """
    with h5py.File(rec_path, "r") as h5:
        rec_names = list(h5["wells"][stream_id].keys())

    x, y = np.full(N_ELECTRODES, np.nan), np.full(N_ELECTRODES, np.nan)
    common = None
    for rec_name in rec_names:
        rec = load_well(rec_path, stream_id, rec_name)
        electrodes = get_electrode_ids(rec)
        locations = rec.get_channel_locations()
        x[electrodes], y[electrodes] = locations[:, 0], locations[:, 1]
        common = electrodes if common is None else np.intersect1d(common, electrodes)
    return rec_names, common, {"x": x, "y": y}


def select_electrodes(recording: BaseRecording, electrodes: np.ndarray) -> BaseRecording:
    """Select channels by electrode ID (in the given order) and rename them 0..n-1."""
    available = get_electrode_ids(recording)
    index = []
    for electrode in electrodes:
        found = np.flatnonzero(available == electrode)
        if found.size == 0:
            raise ValueError(f"Electrode {electrode} is not in the recording")
        index.append(found[0])
    channel_ids = recording.get_channel_ids()[index]
    sliced = recording.select_channels(channel_ids)
    return sliced.rename_channels(new_channel_ids=list(range(len(index))))


def remove_electrodes(recording: BaseRecording, electrodes: np.ndarray) -> BaseRecording:
    """Remove channels by electrode ID (IDs not in the recording are ignored)."""
    drop = np.isin(get_electrode_ids(recording), np.asarray(electrodes))
    if not drop.any():
        return recording
    return recording.remove_channels(recording.get_channel_ids()[drop])


def intersect_common_electrodes(recordings: Sequence[BaseRecording]) -> list[BaseRecording]:
    """Restrict recordings to the electrodes present in all of them.

    The returned recordings have identical channels: channel ``i`` is the ``i``-th common
    electrode (sorted by ID) in every recording, and channel IDs are renamed to integers.
    Samples and dtype are unchanged.

    Raises
    ------
    ValueError
        If no recordings are given or they share no electrode.
    """
    if len(recordings) == 0:
        raise ValueError("No recordings given")
    common = get_electrode_ids(recordings[0])
    for rec in recordings[1:]:
        common = np.intersect1d(common, get_electrode_ids(rec))
    common = np.unique(common)
    if common.size == 0:
        raise ValueError("The recordings share no electrode")
    return [select_electrodes(rec, common) for rec in recordings]


def check_compatible(recordings: Sequence[BaseRecording]) -> None:
    """Raise ``ValueError`` if sampling rate, gain, offset or dtype differ between recordings."""
    if len(recordings) < 2:
        return
    ref = recordings[0]
    for i, rec in enumerate(recordings[1:], start=1):
        if not np.isclose(rec.get_sampling_frequency(), ref.get_sampling_frequency(), rtol=1e-9):
            raise ValueError(
                f"Sampling rate differs: {ref.get_sampling_frequency()} vs "
                f"{rec.get_sampling_frequency()} Hz (recording {i})"
            )
        for name in ("get_channel_gains", "get_channel_offsets"):
            a, b = getattr(ref, name)(), getattr(rec, name)()
            if not np.allclose(np.unique(a), np.unique(b), rtol=1e-6) or (
                np.unique(a).size != np.unique(b).size
            ):
                label = "gain" if "gains" in name else "offset"
                raise ValueError(f"Channel {label} differs between recordings (recording {i})")
        if np.dtype(rec.get_dtype()) != np.dtype(ref.get_dtype()):
            raise ValueError(f"dtype differs: {ref.get_dtype()} vs {rec.get_dtype()}")


# ------------------------------------------------------------------ concatenation


@dataclass(frozen=True)
class SegmentRecord:
    """One source recording inside a concatenated recording."""

    index: int
    source_file: str | None
    stream_id: str | None
    rec_name: str | None
    window_s: tuple[float, float] | None
    start_frame: int
    end_frame: int
    sampling_frequency: float

    @property
    def n_samples(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class SegmentTable:
    """Where each source recording lies in a concatenated recording (JSON-serialisable)."""

    segments: tuple[SegmentRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"segments": [asdict(s) for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SegmentTable":
        segments = []
        for s in d["segments"]:
            s = dict(s)
            if s.get("window_s") is not None:
                s["window_s"] = tuple(s["window_s"])
            segments.append(SegmentRecord(**s))
        return cls(tuple(segments))

    def __len__(self) -> int:
        return len(self.segments)


def concatenate(recordings: Sequence[BaseRecording]) -> tuple[BaseRecording, SegmentTable]:
    """Concatenate recordings in time into one segment and record the boundaries.

    The source file, stream, recording name and cut window are read from the recording
    annotations set by ``load_well`` and ``apply_windows`` (``None`` if absent).

    Returns
    -------
    recording, SegmentTable
        The table gives each source's frame range in the concatenated recording.

    Raises
    ------
    ValueError
        If the recordings are incompatible (see ``check_compatible``).
    """
    if len(recordings) == 0:
        raise ValueError("No recordings given")
    check_compatible(recordings)
    records, start = [], 0
    for i, rec in enumerate(recordings):
        n = rec.get_num_samples()
        window = rec.get_annotation("window_s")
        records.append(
            SegmentRecord(
                index=i,
                source_file=rec.get_annotation("source_file"),
                stream_id=rec.get_annotation("stream_id"),
                rec_name=rec.get_annotation("rec_name"),
                window_s=None if window is None else (float(window[0]), float(window[1])),
                start_frame=start,
                end_frame=start + n,
                sampling_frequency=float(rec.get_sampling_frequency()),
            )
        )
        start += n
    return concatenate_recordings(list(recordings)), SegmentTable(tuple(records))


def prepare_experiment(
    experiment: Experiment,
    windows: Sequence[Window | None] | None = None,
    bit_depth: int = 10,
    return_pieces: bool = False,
) -> (
    tuple[BaseRecording, SegmentTable, np.ndarray]
    | tuple[BaseRecording, SegmentTable, np.ndarray, list[BaseRecording]]
):
    """Load, clean and concatenate the network recordings of an experiment.

    Steps: load each file's well; find saturated channels on the unsigned samples;
    convert to signed; cut the windows; remove saturated electrodes (the union over all
    files, identified by electrode ID since channel layouts can differ between files);
    keep the common electrodes; check compatibility; concatenate.

    Parameters
    ----------
    experiment
        From ``group_sessions``; each file must hold one recording for the well.
    windows
        One ``(start_s, end_s)`` or ``None`` per file.
    bit_depth
        ADC resolution.
    return_pieces
        Also return the prepared per-file recordings that were concatenated, so that
        filtering can be applied per file.

    Returns
    -------
    recording, SegmentTable, saturated_electrodes[, pieces]
        ``saturated_electrodes`` are the electrode IDs removed as saturated; ``pieces`` (only
        if ``return_pieces``) are the per-file recordings after sign conversion, windowing
        and electrode selection.
    """
    files = experiment.files
    if windows is not None and len(windows) != len(files):
        raise ValueError(f"{len(windows)} windows for {len(files)} files")

    loaded = []
    for raw in files:
        well = raw.well(experiment.stream_id)
        if len(well.rec_names) != 1:
            raise ValueError(f"{raw.path} {well.stream_id} is not a network recording")
        loaded.append(load_well(raw.path, well.stream_id, well.rec_names[0]))

    saturated = [
        get_electrode_ids(rec)[
            np.isin(rec.get_channel_ids(), find_saturated_channels(rec, bit_depth))
        ]
        for rec in loaded
    ]
    saturated_electrodes = np.unique(np.concatenate(saturated)) if saturated else np.empty(0, int)

    prepared = []
    for i, rec in enumerate(loaded):
        rec = to_signed(rec, bit_depth)
        if windows is not None and windows[i] is not None:
            rec = apply_windows(rec, windows[i])
        prepared.append(remove_electrodes(rec, saturated_electrodes))

    prepared = intersect_common_electrodes(prepared)
    recording, table = concatenate(prepared)
    if return_pieces:
        return recording, table, saturated_electrodes, prepared
    return recording, table, saturated_electrodes
