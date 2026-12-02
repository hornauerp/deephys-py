"""Waveform analysis: per-segment filtering, SortingAnalyzer and Kilosort templates in uV."""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import spikeinterface.preprocessing as spre
from spikeinterface.core import (
    BaseRecording,
    BaseSorting,
    concatenate_recordings,
    create_sorting_analyzer,
)

logger = logging.getLogger(__name__)

DEFAULT_SCALEPROC = 200.0  # Kilosort 1-3 default for ops.scaleproc
EXTENSIONS = (
    "random_spikes",
    "waveforms",
    "templates",
    "noise_levels",
    "unit_locations",
    "template_metrics",
    "correlograms",
)
WAVEFORM_SOURCES = ("auto", "analyzer", "kilosort")


# ------------------------------------------------------------------ filtering


def filtered_concatenation(
    pieces: Sequence[BaseRecording], highpass_hz: float = 150.0,
    margin_ms: float | str = "auto",
) -> BaseRecording:
    """Highpass-filter each piece separately, then concatenate.

    Filtering before concatenation keeps the filter from running across a file junction.
    Output is float32 (filtered traces would otherwise be rounded to the integer input
    type); the frame layout equals that of the unfiltered concatenation.

    Parameters
    ----------
    pieces
        Prepared per-file recordings (e.g. from ``prepare_experiment(return_pieces=True)``).
    highpass_hz
        Highpass corner frequency.
    margin_ms
        Margin read around each processed chunk. ``"auto"`` lets SpikeInterface size it to
        the filter's transient; a much shorter margin leaves chunk-edge artefacts.

    Raises
    ------
    ValueError
        If no pieces are given, or a piece is still unsigned (convert it with
        ``to_signed`` and the ADC bit depth first).
    """
    if len(pieces) == 0:
        raise ValueError("No recording pieces given")
    filtered = []
    for piece in pieces:
        if np.dtype(piece.get_dtype()).kind == "u":
            raise ValueError("Recording pieces must be signed; call to_signed() first")
        filtered.append(
            spre.highpass_filter(piece, freq_min=highpass_hz, margin_ms=margin_ms, dtype="float32")
        )
    return concatenate_recordings(filtered)


# ------------------------------------------------------------------ Kilosort templates


@dataclass(frozen=True)
class KilosortTemplates:
    """Templates in uV of a set of units.

    ``templates_uv`` is ``[units, samples, channels]``; ``peak_channel`` is the 0-based
    column of the most negative sample and ``channel_ids[peak_channel]`` its channel.
    ``amplitude_uv`` is the trough depth (positive).
    """

    unit_ids: np.ndarray
    templates_uv: np.ndarray
    amplitude_uv: np.ndarray
    peak_channel: np.ndarray
    channel_ids: np.ndarray

    def to_npz(self, path: str | Path) -> None:
        np.savez(
            path,
            unit_ids=self.unit_ids,
            templates_uv=self.templates_uv,
            amplitude_uv=self.amplitude_uv,
            peak_channel=self.peak_channel,
            channel_ids=self.channel_ids,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> "KilosortTemplates":
        with np.load(path, allow_pickle=False) as z:
            return cls(**{k: z[k] for k in z.files})


def _find_json(folder: Path, name: str) -> Path | None:
    for candidate in (folder / name, folder.parent / name):
        if candidate.is_file():
            return candidate
    return None


def _json_text_value(path: Path, key: str) -> str | None:
    # regex instead of json: Kilosort 4 parameters contain Infinity
    m = re.search(rf'"{key}"\s*:\s*("([^"]+)"|[-+0-9.eE]+)', path.read_text())
    if m is None:
        return None
    return m.group(2) if m.group(2) is not None else m.group(1)


def detect_kilosort_version(sorter_folder: str | Path) -> int:
    """Major Kilosort version (4, or 3 for "older") of a sorter output folder.

    Uses ``sorter_name`` in a SpikeInterface ``spikeinterface_params.json`` (in the folder
    or its parent) if present; otherwise the files only Kilosort 4 writes (``ops.npy``,
    ``kept_spikes.npy``, ``kilosort4.log``). Anything else is treated as Kilosort 1-3.
    """
    folder = Path(sorter_folder)
    params = _find_json(folder, "spikeinterface_params.json")
    if params is not None:
        name = _json_text_value(params, "sorter_name")
        if name is not None:
            return 4 if name.lower() == "kilosort4" else 3
    if any((folder / f).exists() for f in ("ops.npy", "kept_spikes.npy", "kilosort4.log")):
        return 4
    return 3


def _read_scaleproc(folder: Path) -> float:
    params = _find_json(folder, "spikeinterface_params.json")
    if params is not None:
        value = _json_text_value(params, "scaleproc")
        if value is not None:
            try:
                v = float(value)
                if np.isfinite(v) and v > 0:
                    return v
            except ValueError:
                pass
    rez = folder / "rez.mat"
    if rez.is_file():
        try:
            from scipy.io import loadmat

            ops = loadmat(rez, squeeze_me=True, struct_as_record=False)["rez"].ops
            v = float(ops.scaleproc)
            if np.isfinite(v) and v > 0:
                return v
        except Exception as exc:  # unreadable (e.g. v7.3) or field missing
            logger.debug("Could not read scaleproc from rez.mat: %s", exc)
    return DEFAULT_SCALEPROC


def kilosort_templates_uv(
    sorter_folder: str | Path,
    gain_to_uv: float,
    kilosort_version: int | None = None,
    unit_ids: Sequence[int] | None = None,
    unit_key: str = "clusters",
) -> KilosortTemplates:
    """Unwhitened Kilosort templates in uV.

    Kilosort 4: ``template x whitening_mat_inv x gain``. Kilosort 1-3 additionally scale by
    ``median(amplitudes.npy of the unit's spikes) / scaleproc``. A unit whose spikes come
    from several templates (phy merge, ``spike_clusters`` differing from
    ``spike_templates``) uses the spike-count-weighted average of those templates.

    Parameters
    ----------
    sorter_folder
        Kilosort / phy output folder (read only).
    gain_to_uv
        uV per recording unit.
    kilosort_version
        4 or an older version; detected from the folder if None.
    unit_ids
        Unit IDs to return; default: all units with spikes.
    unit_key
        ``"clusters"``: units are ``spike_clusters`` (after any phy curation);
        ``"templates"``: units are ``spike_templates``, as MATLAB DeePhys reads sortings.

    Raises
    ------
    FileNotFoundError, ValueError
        If required files are missing or inconsistent.
    """
    folder = Path(sorter_folder)
    if not (gain_to_uv > 0 and np.isfinite(gain_to_uv)):
        raise ValueError(f"Invalid gain_to_uv: {gain_to_uv}")
    version = detect_kilosort_version(folder) if kilosort_version is None else kilosort_version
    ks4 = version >= 4

    def load(name: str) -> np.ndarray:
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is required for Kilosort templates")
        return np.load(path)

    templates = load("templates.npy").astype(np.float64)
    winv = load("whitening_mat_inv.npy").astype(np.float64)
    if unit_key not in ("clusters", "templates"):
        raise ValueError(f"unit_key must be 'clusters' or 'templates', got {unit_key!r}")
    spike_templates = load("spike_templates.npy").ravel().astype(np.int64)
    if unit_key == "clusters" and (folder / "spike_clusters.npy").is_file():
        spike_clusters = load("spike_clusters.npy").ravel().astype(np.int64)
    else:
        spike_clusters = spike_templates
    if spike_clusters.shape != spike_templates.shape:
        raise ValueError("spike_clusters and spike_templates differ in length")
    n_templates, _, n_channels = templates.shape
    if winv.shape != (n_channels, n_channels):
        raise ValueError(f"whitening_mat_inv {winv.shape} does not match {n_channels} channels")
    if spike_templates.size and spike_templates.max() >= n_templates:
        raise ValueError("spike_templates refers to a template beyond templates.npy")

    spike_scale = None
    scaleproc = 1.0
    if not ks4:
        spike_scale = load("amplitudes.npy").ravel().astype(np.float64)
        if spike_scale.shape != spike_clusters.shape:
            raise ValueError("amplitudes.npy and spike_clusters differ in length")
        scaleproc = _read_scaleproc(folder)

    clusters = np.unique(spike_clusters)
    wanted = clusters if unit_ids is None else np.asarray(unit_ids, dtype=np.int64)
    missing = np.setdiff1d(wanted, clusters)
    if missing.size:
        raise ValueError(f"Units without spikes in the sorter output: {missing.tolist()}")

    out = np.empty((wanted.size, templates.shape[1], n_channels), dtype=np.float32)
    amp = np.empty(wanted.size)
    peak = np.empty(wanted.size, dtype=np.int64)
    for i, unit in enumerate(wanted):
        mask = spike_clusters == unit
        counts = np.bincount(spike_templates[mask], minlength=n_templates).astype(np.float64)
        used = counts > 0
        tmpl = np.tensordot(counts[used] / counts.sum(), templates[used], axes=1)
        factor = float(gain_to_uv)
        if spike_scale is not None:
            factor *= float(np.median(spike_scale[mask])) / scaleproc
        unwhitened = (tmpl @ winv) * factor
        out[i] = unwhitened
        amp[i] = -unwhitened.min()
        peak[i] = int(np.unravel_index(np.argmin(unwhitened), unwhitened.shape)[1])

    channel_map = folder / "channel_map.npy"
    channel_ids = np.load(channel_map).ravel() if channel_map.is_file() else np.arange(n_channels)
    if channel_ids.size != n_channels:
        channel_ids = np.arange(n_channels)
    return KilosortTemplates(wanted, out, amp, peak, channel_ids)


# ------------------------------------------------------------------ analyzer


def _rel(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def _analyzer_templates(analyzer: Any) -> KilosortTemplates:
    from spikeinterface.core.template_tools import get_dense_templates_array

    dense = np.asarray(get_dense_templates_array(analyzer, return_in_uV=True), dtype=np.float32)
    flat = dense.reshape(dense.shape[0], -1)
    argmin = np.argmin(flat, axis=1)
    peak = argmin % dense.shape[2]
    amp = -flat[np.arange(flat.shape[0]), argmin].astype(np.float64)
    ids = np.asarray(analyzer.unit_ids)
    try:  # integer ids, as from the Kilosort templates
        ids = np.array([int(u) for u in ids], dtype=np.int64)
    except (TypeError, ValueError):
        pass
    return KilosortTemplates(
        unit_ids=ids,
        templates_uv=dense,
        amplitude_uv=amp,
        peak_channel=peak.astype(np.int64),
        channel_ids=np.asarray(analyzer.channel_ids),
    )


HALF_MS_BEFORE = 2.0
HALF_MS_AFTER = 2.0


def half_templates(
    recording: BaseRecording,
    sorting: BaseSorting,
    path: str | Path,
    max_spikes_per_unit: int = 500,
    seed: int = 0,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Dense templates of each unit from the first and the second half of the recording.

    UnitMatch compares units across sessions by how well a unit's two half-recording
    averages agree with each other versus with the other session's units. The recording is
    split at its midpoint; each half's template is the mean of up to ``max_spikes_per_unit``
    random spikes of that half, in uV, on all channels.

    Writes ``path`` (compressed npz) with ``templates`` (units, samples, channels, 2) float32
    (NaN for a half without spikes), ``n_spikes`` (units, 2), ``unit_ids``, ``nbefore``,
    ``fs``, ``electrode_ids``, ``xy_um`` (channels, 2) and ``duration_s``.

    Returns
    -------
    dict
        ``n_units``, ``n_channels`` and ``min_spikes_per_half`` (over units).
    """
    from spikeinterface.core import NumpySorting

    from .recording import get_electrode_ids

    fs = recording.get_sampling_frequency()
    n_samples = recording.get_num_samples()
    unit_ids = np.asarray(sorting.unit_ids)
    sv = sorting.to_spike_vector()
    half = (sv["sample_index"] >= n_samples // 2).astype(np.int64)
    labels = sv["unit_index"].astype(np.int64) * 2 + half
    counts = np.bincount(labels, minlength=2 * unit_ids.size).reshape(-1, 2)
    try:
        electrodes = np.asarray(get_electrode_ids(recording)).astype(np.int64)
    except Exception:  # noqa: BLE001 - recordings without MaxWell electrode annotations
        electrodes = np.arange(recording.get_num_channels(), dtype=np.int64)
    n_before = int(round(HALF_MS_BEFORE * fs / 1000.0))
    n_t = n_before + int(round(HALF_MS_AFTER * fs / 1000.0))
    templates = np.full((unit_ids.size * 2, n_t, recording.get_num_channels()), np.nan,
                        dtype=np.float32)
    if sv.size:
        split = NumpySorting.from_samples_and_labels([sv["sample_index"]], [labels], fs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            an = create_sorting_analyzer(split, recording, sparse=False, format="memory",
                                         return_in_uV=True)
            an.compute("random_spikes", method="uniform", max_spikes_per_unit=max_spikes_per_unit,
                       seed=seed)
            an.compute("templates", ms_before=HALF_MS_BEFORE, ms_after=HALF_MS_AFTER,
                       operators=["average"], n_jobs=n_jobs, progress_bar=False)
        ext = an.get_extension("templates")
        dense = np.asarray(ext.get_templates(operator="average"), dtype=np.float32)
        if ext.nbefore != n_before or dense.shape[1] != n_t:
            raise RuntimeError("unexpected template window")
        templates[np.asarray(split.unit_ids, dtype=np.int64)] = dense
    templates = templates.reshape(unit_ids.size, 2, n_t, -1).transpose(0, 2, 3, 1)
    np.savez_compressed(
        path, templates=templates, n_spikes=counts, unit_ids=unit_ids, nbefore=n_before, fs=fs,
        electrode_ids=electrodes, xy_um=np.asarray(recording.get_channel_locations())[:, :2],
        duration_s=n_samples / fs)
    return {"n_units": int(unit_ids.size), "n_channels": int(recording.get_num_channels()),
            "min_spikes_per_half": int(counts.min()) if counts.size else 0}


def run_analyze(
    recording_pieces: Sequence[BaseRecording],
    sorting: BaseSorting,
    folder: str | Path,
    waveform_source: str = "auto",
    sorter_folder: str | Path | None = None,
    gain_to_uv: float | None = None,
    highpass_hz: float = 150.0,
    max_spikes_per_unit: int = 500,
    sparsity_radius_um: float = 100.0,
    seed: int = 0,
    unit_ids: Sequence[Any] | None = None,
    n_jobs: int = 1,
    split_half_templates: bool = False,
) -> dict[str, Any]:
    """Build the SortingAnalyzer of a well and the templates of the active waveform source.

    The recording is highpass-filtered per piece, so the filter never crosses a file
    junction. Paths in the result are relative to ``folder.parent``.

    Parameters
    ----------
    recording_pieces
        Prepared per-file recordings, concatenated in the same order as the sorting.
    sorting
        Sorting on the concatenated recording.
    folder
        Output folder (``analyzer`` and the templates file are created inside).
    waveform_source
        ``"auto"`` (default): the analyzer's templates, the mean of up to
        ``max_spikes_per_unit`` filtered spikes in uV (``templates_analyzer.npz``), or the
        Kilosort templates of ``sorter_folder`` if those cannot be extracted. ``"analyzer"``
        or ``"kilosort"`` (``templates_kilosort.npz``) force one source. The analyzer is
        computed in every case; ``waveform_source`` in the result is the source used.
    sorter_folder
        Required for ``"kilosort"``; read only.
    gain_to_uv
        uV per recording unit for the Kilosort templates; default: the recording's gain.
    unit_ids
        Restrict to these units (e.g. accepted units after curation).
    split_half_templates
        Also write the dense templates of the first and second half of the recording
        (``templates_halves.npz``, see :func:`half_templates`), the input of unit tracking
        across sessions.

    Returns
    -------
    dict
        ``analyzer_folder``, ``waveform_source``, ``templates_file``, ``n_units``,
        ``extensions``; with ``split_half_templates`` also ``halves_file`` and ``halves``.
    """
    if waveform_source not in WAVEFORM_SOURCES:
        raise ValueError(f"waveform_source must be one of {WAVEFORM_SOURCES}")
    if waveform_source == "kilosort" and sorter_folder is None:
        raise ValueError("sorter_folder is required for waveform_source='kilosort'")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    recording = filtered_concatenation(recording_pieces, highpass_hz)
    if unit_ids is not None:
        sorting = sorting.select_units(list(unit_ids))
    if sorting.get_num_units() == 0:
        raise ValueError("No units to analyze")
    last = int(sorting.to_spike_vector()["sample_index"].max(initial=0))
    if last >= recording.get_num_samples():
        raise ValueError("Sorting extends beyond the concatenated recording")

    analyzer_folder = folder / "analyzer"
    logger.info("Creating analyzer for %d units", sorting.get_num_units())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        analyzer = create_sorting_analyzer(
            sorting,
            recording,
            sparse=True,
            format="binary_folder",
            folder=analyzer_folder,
            overwrite=True,
            return_in_uV=True,
            sparsity_kwargs={"method": "radius", "radius_um": float(sparsity_radius_um)},
        )
        analyzer.compute("random_spikes", max_spikes_per_unit=max_spikes_per_unit, seed=seed)
        job_kwargs = {"n_jobs": n_jobs, "progress_bar": False}
        for name in EXTENSIONS[1:]:
            analyzer.compute(name, **(job_kwargs if name in ("waveforms", "noise_levels") else {}))

    templates = None
    if waveform_source == "analyzer":
        templates = _analyzer_templates(analyzer)
    elif waveform_source == "auto":
        try:
            templates = _analyzer_templates(analyzer)
            if not np.isfinite(templates.templates_uv).any():
                raise ValueError("no finite analyzer template")
            waveform_source = "analyzer"
        except Exception as err:  # noqa: BLE001 - any extraction problem falls back
            if sorter_folder is None:
                raise
            logger.warning("Analyzer templates unavailable (%s); using the Kilosort templates", err)
            templates, waveform_source = None, "kilosort"
    if waveform_source == "kilosort":
        if gain_to_uv is None:
            gain_to_uv = float(np.median(recording.get_channel_gains()))
        ids = [int(u) for u in sorting.unit_ids]
        templates = kilosort_templates_uv(sorter_folder, gain_to_uv, unit_ids=ids)
        templates_file = folder / "templates_kilosort.npz"
    else:
        templates_file = folder / "templates_analyzer.npz"
    templates.to_npz(templates_file)

    base = folder.parent
    out = {
        "analyzer_folder": _rel(analyzer_folder, base),
        "waveform_source": waveform_source,
        "templates_file": _rel(templates_file, base),
        "n_units": int(sorting.get_num_units()),
        "extensions": list(analyzer.get_loaded_extension_names()),
    }
    if split_half_templates:
        halves_file = folder / "templates_halves.npz"
        logger.info("Half-recording templates of %d units", sorting.get_num_units())
        out["halves"] = half_templates(recording, sorting, halves_file, max_spikes_per_unit,
                                       seed=seed, n_jobs=n_jobs)
        out["halves_file"] = _rel(halves_file, base)
    return out


def load_templates(well_folder: str | Path, outputs: dict[str, Any]) -> KilosortTemplates:
    """Load the active templates written by ``run_analyze`` from its outputs dict."""
    return KilosortTemplates.from_npz(Path(well_folder) / outputs["templates_file"])
