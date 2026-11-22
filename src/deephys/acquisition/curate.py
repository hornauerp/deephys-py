"""Unit curation with Bombcell.

Bombcell (Python) is run on a copy of the few small Kilosort files it needs, placed under the
output folder: it writes its per-unit tables next to the Kilosort output, and the sorter folder
is read-only. Raw-waveform metrics need an int16 binary; it is either the sorter's binary, a
given file, or the recording written to a temporary file that is deleted afterwards.

Bombcell is run with its default parameters unless ``params_file`` is given (a JSON object of
Bombcell parameter names and values). ``minNumSpikes`` may be given as ``{"per_second": r}``:
r times the duration of the sorting. ``MEA_PARAMS`` holds the thresholds of Table S1 of the
2026 cell-type paper (MaxWell cultures, Kilosort 2.5 at 10 kHz) without the parameters that
depend on the template length or come from the data (sampling rate, gain, sync channels);
the pipeline uses them by default (``curation.bombcell_params: mea``).

Two Bombcell metrics assume a linear probe sampled at 30 kHz and are adapted to planar arrays:

- Spatial decay: Bombcell fits the template amplitude over the 10 channels of a ±33 µm column
  nearest to the peak in y. On a block-wise electrode selection the column runs out of nearby
  channels and the fit includes channels hundreds of µm away; it then stops at its start value
  and the unit is classified as noise. With ``spatial_decay_radius_um`` (default) the decay is
  fitted over the channels within that distance of the peak channel in 2D instead, and the
  units are classified again with Bombcell's own rules.
- Non-somatic widths: Bombcell's Kilosort 4 thresholds are 4 and 5 samples at 30 kHz; they are
  converted to the same times at the sorting's sampling rate.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import re
import shutil
import warnings
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# DeePhys unit-type codes: 0 noise, 1 good, 2 MUA, 3 non-somatic (good), 4 non-somatic MUA.
UNIT_TYPE_CODES: dict[str, int] = {
    "NOISE": 0,
    "GOOD": 1,
    "MUA": 2,
    "NON-SOMA": 3,
    "NON-SOMA GOOD": 3,
    "NON-SOMA MUA": 4,
}
UNIT_TYPE_LABELS: dict[int, str] = {0: "NOISE", 1: "GOOD", 2: "MUA", 3: "NON-SOMA", 4: "NON-SOMA MUA"}

_REQUIRED = (
    "spike_times.npy",
    "spike_templates.npy",
    "spike_clusters.npy",
    "amplitudes.npy",
    "templates.npy",
    "whitening_mat_inv.npy",
    "channel_positions.npy",
)
_OPTIONAL = ("spike_times_corrected.npy", "channel_map.npy", "params.py", "cluster_KSLabel.tsv")
_PC_FILES = ("pc_features.npy", "pc_feature_ind.npy")
_WORK = "bombcell"
_INPUT = "ks_input"
_RAW = "raw"
BINARY_NAME = "recording.dat"
_TYPE_FILE = "cluster_bc_unitType.tsv"
MEA_PARAMS = Path(__file__).with_name("bombcell_mea.json")


def bombcell_type_code(types: Any) -> np.ndarray:
    """Bombcell unit types as DeePhys codes (0 noise, 1 good, 2 MUA, 3 non-somatic, 4 MUA).

    Numeric input is passed through; names are matched case-insensitively after trimming
    ("NON-SOMA" and "NON-SOMA GOOD" are both 3). Unknown names give NaN.
    """
    arr = np.atleast_1d(np.asarray(types))
    if arr.dtype.kind in "iuf":
        return arr.astype(float)
    names = [str(t).strip().upper() for t in arr]
    return np.array([UNIT_TYPE_CODES.get(n, np.nan) for n in names], dtype=float)


def _import_bombcell():
    """Import bombcell with its console output captured.

    Bombcell prints emoji on import, which raises on a console with a legacy code page.
    """
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        import bombcell
    logger.debug("bombcell import output: %s", buffer.getvalue().strip())
    return bombcell


def _bombcell_version() -> str | None:
    try:
        return metadata.version("bombcell")
    except metadata.PackageNotFoundError:
        return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _read_params_py(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(\w+)\s*=\s*(.+?)\s*$", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


_KS4_FS = 30000.0  # sampling rate Bombcell's Kilosort 4 sample-count defaults are made for
SPATIAL_DECAY_RADIUS_UM = 50.0
_SPATIAL_DECAY_MIN_CHANNELS = 5


def _template_windows(sorter_folder: Path, kilosort_version: int,
                      fs: float | None = None) -> dict[str, float]:
    """Bombcell's template windows for the sorter's template length and trough position.

    Bombcell's Kilosort 4 defaults assume 61-sample templates with the trough at sample 20:
    raw waveforms of 61 samples and a baseline window over the first 10 samples, which ends
    halfway to the trough. Templates of another length (e.g. at a lower sampling rate) put
    the trough inside that window and every unit fails the baseline-flatness criterion, so
    the same proportions are taken from ``ops.npy``. The non-somatic width thresholds are
    sample counts at 30 kHz as well (4 and 5 samples); they are converted to the same times at
    the sorting's sampling rate (``ops["fs"]``, else ``fs``), as fractional samples (Bombcell
    measures the widths with interpolation). Empty if the geometry is unknown.
    """
    ops_file = sorter_folder / "ops.npy"
    if kilosort_version < 4 or not ops_file.is_file():
        return {}
    ops = np.load(ops_file, allow_pickle=True).item()
    nt, nt0min = ops.get("nt"), ops.get("nt0min")
    if nt is None or nt0min is None:
        return {}
    half = max(1, int(nt0min) // 2)
    out: dict[str, float] = {"spike_width": int(nt), "waveform_baseline_window_start": 0,
                             "waveform_baseline_window_stop": half, "waveformBaselineNoiseWindow": half}
    rate = ops.get("fs", fs)
    if rate is not None:
        scale = float(rate) / _KS4_FS
        out.update(minWidthFirstPeak_nonSomatic=4 * scale, minWidthMainTrough_nonSomatic=5 * scale)
    return out


def spatial_decay_2d(templates: np.ndarray, positions: np.ndarray,
                     radius_um: float = SPATIAL_DECAY_RADIUS_UM, linear: bool = False,
                     min_channels: int = _SPATIAL_DECAY_MIN_CHANNELS) -> np.ndarray:
    """Spatial decay of each template over the channels within ``radius_um`` of its peak.

    ``templates``: (units, samples, channels); ``positions``: (channels, 2) in µm. The peak
    amplitude (largest absolute value) of every channel, normalised to the peak channel's, is
    fitted against the distance to the peak channel, as Bombcell does over its channel column:
    ``c exp(-k d)`` (returns k, 1/µm) or, with ``linear``, ``m d + c`` (returns -m). NaN with
    fewer than ``min_channels`` channels in reach or when the fit fails.
    """
    from scipy.optimize import curve_fit

    amp = np.abs(np.asarray(templates, float)).max(axis=1)
    positions = np.asarray(positions, float)
    out = np.full(len(amp), np.nan)
    for i, a in enumerate(amp):
        if not np.all(np.isfinite(a)):
            continue
        peak = int(np.argmax(a))
        if a[peak] <= 0:
            continue
        d = np.hypot(*(positions - positions[peak]).T)
        use = d <= radius_um
        if use.sum() < min_channels:
            continue
        x, y = d[use], a[use] / a[peak]
        if linear:
            out[i] = -float(np.polyfit(x, y, 1)[0])
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                (k, _), _ = curve_fit(lambda x, k, c: c * np.exp(-k * x), x, y, p0=[0.05, 1.0],
                                      maxfev=5000)
            out[i] = float(k)
        except (RuntimeError, ValueError):
            pass
    return out


def _unwhitened_templates(ks_input: Path) -> np.ndarray:
    """Kilosort templates without whitening, as Bombcell loads them."""
    t = np.load(ks_input / "templates.npy")
    return t @ np.load(ks_input / "whitening_mat_inv.npy")


def _reclassify_spatial_decay(bc, result, ks_input: Path, work: Path, radius_um: float) -> dict[str, Any]:
    """Replace Bombcell's spatial decay by the 2D fit and classify the units again.

    ``result``: what ``run_bombcell`` returned (quality metrics, effective parameters, ...).
    Bombcell's type table, spatial-decay table and metric table are rewritten; its own
    spatial decay is kept as ``spatialDecaySlope_bombcell``. Nothing changes when Bombcell
    switched the spatial decay off (electrode rows farther apart than 30 µm).
    """
    if not isinstance(result, tuple) or len(result) < 2:
        return {}
    quality_metrics, param = result[0], result[1]
    if not param.get("computeSpatialDecay"):
        return {"spatial_decay": "off"}
    ids = np.asarray(quality_metrics["phy_clusterID"]).astype(int)
    old = np.asarray(quality_metrics["spatialDecaySlope"], float).copy()
    slopes = spatial_decay_2d(_unwhitened_templates(ks_input), np.load(ks_input / "channel_positions.npy"),
                              radius_um, linear=bool(param.get("spDecayLinFit")))
    inside = (ids >= 0) & (ids < len(slopes))
    new = old.copy()
    new[inside] = slopes[ids[inside]]
    quality_metrics["spatialDecaySlope"] = new
    old_types = pd.read_csv(ks_input / _TYPE_FILE, sep="\t")
    _, labels = bc.get_quality_unit_type(param, quality_metrics)
    labels = np.asarray(labels).astype(str)
    pd.DataFrame({"cluster_id": ids, "bc_unitType": labels}).to_csv(ks_input / _TYPE_FILE, sep="\t", index=False)
    pd.DataFrame({"cluster_id": ids, "spatialDecaySlope": new}).to_csv(
        ks_input / "cluster_spatialDecaySlope.tsv", sep="\t", index=False)
    pd.DataFrame({"cluster_id": ids, "spatialDecaySlope": old}).to_csv(
        ks_input / "cluster_spatialDecaySlope_bombcell.tsv", sep="\t", index=False)
    lookup = dict(zip(ids.tolist(), new.tolist()))
    for table in work.glob("templates._bc_qMetrics.*"):
        q = pd.read_parquet(table) if table.suffix == ".parquet" else pd.read_csv(table)
        if "phy_clusterID" not in q or "spatialDecaySlope" not in q:
            continue
        q["spatialDecaySlope_bombcell"] = q["spatialDecaySlope"]
        q["spatialDecaySlope"] = q["phy_clusterID"].astype(int).map(lookup).fillna(q["spatialDecaySlope"])
        if table.suffix == ".parquet":
            q.to_parquet(table, index=False)
        else:
            q.to_csv(table, index=False)
    before = dict(zip(old_types["cluster_id"].astype(int), bombcell_type_code(old_types["bc_unitType"].to_numpy())))
    after = bombcell_type_code(labels)
    changed = int(sum(not (before.get(int(i), np.nan) == c or (np.isnan(c) and np.isnan(before.get(int(i), np.nan))))
                      for i, c in zip(ids, after)))
    return {"spatial_decay": f"2d_{radius_um:g}um", "spatial_decay_type_changes": changed}


def _ks_labels(sorter_folder: Path) -> dict[int, str]:
    path = sorter_folder / "cluster_KSLabel.tsv"
    if not path.is_file():
        return {}
    table = pd.read_csv(path, sep="\t")
    return dict(zip(table["cluster_id"].astype(int), table["KSLabel"].astype(str)))


def _copy_inputs(sorter_folder: Path, target: Path, with_pcs: bool) -> None:
    missing = [f for f in _REQUIRED if not (sorter_folder / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{sorter_folder} lacks Kilosort files needed by Bombcell: {missing}")
    target.mkdir(parents=True, exist_ok=True)
    names = list(_REQUIRED) + list(_OPTIONAL) + (list(_PC_FILES) if with_pcs else [])
    for name in names:
        src = sorter_folder / name
        if src.is_file():
            shutil.copy2(src, target / name)
    if with_pcs and not all((target / n).is_file() for n in _PC_FILES):
        raise FileNotFoundError("computeDistanceMetrics and removeDuplicateSpikes need pc_features.npy "
                                "and pc_feature_ind.npy")


def _load_overrides(params_file: Path | None) -> dict[str, Any]:
    if params_file is None:
        return {}
    overrides = json.loads(Path(params_file).read_text())
    if not isinstance(overrides, dict):
        raise ValueError("The Bombcell parameter file must contain a JSON object")
    min_spikes = overrides.get("minNumSpikes")
    if isinstance(min_spikes, dict) and set(min_spikes) != {"per_second"}:
        raise ValueError('minNumSpikes must be a number or {"per_second": rate}')
    return {
        k: (np.asarray(v) if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v) else v)
        for k, v in overrides.items()
    }


def _sorting_duration(sorter_folder: Path, recording, fs: float | None) -> float:
    """Duration of the sorting in seconds: the recording's, else up to the last spike."""
    if recording is not None:
        return float(recording.get_total_duration())
    if fs is None:
        raise ValueError("minNumSpikes per second needs the sampling rate")
    spike_times = np.load(sorter_folder / "spike_times.npy", mmap_mode="r")
    return (float(spike_times.max()) + 1) / fs if spike_times.size else 0.0


def _uniform_gain(recording) -> float:
    gains = np.asarray(recording.get_channel_gains(), dtype=float) if recording.has_scaleable_traces() else None
    if gains is None:
        raise ValueError("The recording has no gain to uV; pass gain_to_uv")
    if not np.allclose(gains, gains[0]):
        raise ValueError("Channel gains differ; Bombcell needs one gain for all channels")
    return float(gains[0])


def _write_recording_binary(recording, path: Path) -> None:
    from spikeinterface.core import concatenate_recordings, write_binary_recording
    from spikeinterface.preprocessing import astype

    if recording.get_num_segments() > 1:
        recording = concatenate_recordings([recording])
    if np.dtype(recording.get_dtype()) != np.int16:
        recording = astype(recording, "int16")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_binary_recording(recording, file_paths=[path], dtype="int16", n_jobs=1, progress_bar=False)


def run_curation(
    sorter_folder: Path,
    folder: Path,
    recording=None,
    params_file: Path | None = None,
    raw_metrics: str = "recording",
    accepted_types: Iterable[int | str] = (1, 2),
    require_ks_good: bool = False,
    binary_path: Path | None = None,
    gain_to_uv: float | None = None,
    kilosort_version: int | None = None,
    spatial_decay_radius_um: float | None = SPATIAL_DECAY_RADIUS_UM,
) -> dict[str, Any]:
    """Classify the units of a Kilosort output with Bombcell.

    Parameters
    ----------
    sorter_folder
        Kilosort 2.5 or 4 output in Phy format (read-only).
    folder
        Output folder. Receives ``unit_types.tsv`` and a ``bombcell`` subfolder (Bombcell
        metric tables, parameters and, for raw metrics, the extracted waveforms).
    recording
        Needed for ``raw_metrics="recording"``; also provides the sampling rate and gain.
    params_file
        JSON file with Bombcell parameters that replace the defaults; ``None`` keeps the
        Bombcell defaults.
    raw_metrics
        ``"recording"``: write the recording to a temporary int16 binary and extract raw
        waveforms from it. ``"binary"``: use ``binary_path`` or ``sorter_folder/recording.dat``.
        ``"none"``: template-based metrics only (amplitude and SNR criteria are skipped).
    accepted_types
        Unit types counted as accepted: codes or names (0 noise, 1 good, 2 MUA, 3 and 4
        non-somatic).
    require_ks_good
        Also require the Kilosort label ``good``.
    binary_path, gain_to_uv, kilosort_version
        Raw binary (``"binary"`` mode), its gain in uV per bit (default: from the
        recording), and the Kilosort major version (default: 4 if ``ops.npy`` exists).
    spatial_decay_radius_um
        Fit the spatial decay over the channels within this distance (2D) of the peak channel
        and classify the units again (see the module notes); ``None`` keeps Bombcell's fit.

    Returns
    -------
    dict
        ``unit_types_file`` (relative to ``folder.parent``), ``n_units``, ``n_accepted``,
        ``bombcell_version``, ``params`` (effective Bombcell parameters), ``raw_metrics`` and,
        with the 2D spatial decay, ``spatial_decay`` and ``spatial_decay_type_changes``.
    """
    if raw_metrics not in ("recording", "binary", "none"):
        raise ValueError(f"raw_metrics must be 'recording', 'binary' or 'none', got {raw_metrics!r}")
    if raw_metrics == "recording" and recording is None:
        raise ValueError("raw_metrics='recording' needs a recording")
    bc = _import_bombcell()

    sorter_folder, folder = Path(sorter_folder), Path(folder)
    if sorter_folder.resolve() in folder.resolve().parents or folder.resolve() == sorter_folder.resolve():
        raise ValueError("The output folder must not be inside the sorter folder")
    accepted = bombcell_type_code(list(accepted_types))
    if np.isnan(accepted).any():
        raise ValueError(f"Unknown unit type in accepted_types={tuple(accepted_types)!r}")

    overrides = _load_overrides(params_file)
    work = folder / _WORK
    ks_input = work / _INPUT
    if work.exists():
        shutil.rmtree(work)
    folder.mkdir(parents=True, exist_ok=True)
    _copy_inputs(sorter_folder, ks_input,
                 bool(overrides.get("computeDistanceMetrics") or overrides.get("removeDuplicateSpikes")))

    ks_params = _read_params_py(sorter_folder / "params.py")
    if kilosort_version is None:
        kilosort_version = 4 if (sorter_folder / "ops.npy").is_file() else 2
    channel_map = sorter_folder / "channel_map.npy"
    n_channels = int(np.load(channel_map).size) if channel_map.is_file() else None

    raw_file: Path | None = None
    temp_raw: Path | None = None
    if raw_metrics == "binary":
        raw_file = Path(binary_path) if binary_path else sorter_folder / BINARY_NAME
        if not raw_file.is_file():
            raise FileNotFoundError(
                f"Raw binary {raw_file} not found; sort with keep_binary=True, pass binary_path "
                "or use raw_metrics='recording'"
            )
    elif raw_metrics == "recording":
        temp_raw = work / _RAW / BINARY_NAME
        _write_recording_binary(recording, temp_raw)
        raw_file = temp_raw
    if raw_file is not None:
        if recording is not None:
            n_channels = recording.get_num_channels()
        if n_channels is None:
            raise ValueError("The number of channels of the binary is unknown (no channel_map.npy)")
        if gain_to_uv is None:
            gain_to_uv = _uniform_gain(recording) if recording is not None else None
        if gain_to_uv is None:
            raise ValueError("gain_to_uv is needed to convert the raw binary to uV")

    param = bc.get_default_parameters(
        str(ks_input), raw_file=str(raw_file) if raw_file else None,
        kilosort_version=kilosort_version, gain_to_uV=gain_to_uv,
    )
    fs = recording.get_sampling_frequency() if recording is not None else None
    if fs is None and "sample_rate" in ks_params:
        fs = float(ks_params["sample_rate"].strip("'\""))
    if fs is not None:
        param["ephys_sample_rate"] = fs
    if raw_file is not None:
        param["nChannels"], param["nSyncChannels"] = n_channels, 0
    param.update(_template_windows(sorter_folder, kilosort_version, fs))
    param["extractRaw"] = raw_file is not None
    param.update(plotGlobal=False, plotDetails=False, savePlots=False, verbose=False, saveAsTSV=True,
                 unit_type_for_phy=True)
    unknown = sorted(set(overrides) - set(param))
    if unknown:
        raise ValueError(f"Unknown Bombcell parameters in the parameter file: {unknown}")
    if isinstance(overrides.get("minNumSpikes"), dict):
        rate = float(overrides["minNumSpikes"]["per_second"])
        overrides = {**overrides,
                     "minNumSpikes": rate * _sorting_duration(sorter_folder, recording, fs)}
    param.update(overrides)
    # Bombcell adds its intermediate results to param (e.g. the raw waveforms of every unit), so
    # the parameters are recorded before it runs
    effective = _json_safe(param)

    buffer = io.StringIO()
    spatial: dict[str, Any] = {}
    try:
        with contextlib.redirect_stdout(buffer):
            result = bc.run_bombcell(str(ks_input), str(work), param, save_figures=False)
            if spatial_decay_radius_um is not None:
                spatial = _reclassify_spatial_decay(bc, result, ks_input, work, float(spatial_decay_radius_um))
    finally:
        logger.debug("bombcell output: %s", buffer.getvalue().strip())
        if temp_raw is not None:
            shutil.rmtree(temp_raw.parent, ignore_errors=True)

    types = pd.read_csv(ks_input / _TYPE_FILE, sep="\t")
    codes = bombcell_type_code(types["bc_unitType"].to_numpy())
    valid = ~np.isnan(codes)
    if not valid.all():
        logger.warning("%d units without a Bombcell type (no spikes) are dropped", int((~valid).sum()))
    ks = _ks_labels(sorter_folder)
    split = bool(param.get("splitGoodAndMua_NonSomatic"))
    ids = types["cluster_id"].to_numpy()[valid].astype(int)
    codes = codes[valid].astype(int)
    labels = [UNIT_TYPE_LABELS[c] if not (c == 3 and split) else "NON-SOMA GOOD" for c in codes]
    ks_label = [ks.get(int(i), "") for i in ids]
    ok = np.isin(codes, accepted.astype(int))
    if require_ks_good:
        ok &= np.array([k == "good" for k in ks_label], dtype=bool)
    table = pd.DataFrame({
        "unit_id": ids, "bc_unit_type": codes, "bc_label": labels, "ks_label": ks_label,
        "accepted": ok,
    })
    out = folder / "unit_types.tsv"
    table.to_csv(out, sep="\t", index=False)

    for tsv in ks_input.glob("cluster_*.tsv"):
        if tsv.name != "cluster_KSLabel.tsv":
            shutil.move(str(tsv), str(work / tsv.name))
    shutil.rmtree(ks_input, ignore_errors=True)
    (work / "params.json").write_text(json.dumps(effective, indent=2))

    return {
        "unit_types_file": out.relative_to(folder.parent).as_posix(),
        "n_units": int(len(table)),
        "n_accepted": int(ok.sum()),
        "bombcell_version": _bombcell_version(),
        "params": effective,
        "raw_metrics": raw_metrics,
        **spatial,
    }


def load_unit_types(well_folder: Path, outputs: dict[str, Any]) -> pd.DataFrame:
    """Unit-type table written by :func:`run_curation` ."""
    table = pd.read_csv(Path(well_folder) / outputs["unit_types_file"], sep="\t", keep_default_na=False)
    table["accepted"] = table["accepted"].astype(bool)
    return table
