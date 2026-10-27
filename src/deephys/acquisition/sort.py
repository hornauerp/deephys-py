"""Spike sorting with Kilosort 4 through SpikeInterface.

Sorting runs in-process. All outputs go under the ``folder`` argument; the working folder of
the sorter (which holds the int16 binary) can be placed on a scratch disk. Paths in the
returned dictionaries are relative to the parent of ``folder`` (the well folder), so a result
stays valid when the well folder is moved. Kilosort is imported lazily by SpikeInterface.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from spikeinterface.core import BaseRecording, BaseSorting

from deephys.acquisition.presets import KilosortPreset, electrode_pitch, get_preset

logger = logging.getLogger(__name__)

SORTER = "kilosort4"
BINARY_NAME = "recording.dat"
_WORK_NAME = "sorter_work"


def _rel(path: Path, folder: Path) -> str:
    """Path relative to the parent of ``folder`` (posix separators)."""
    return path.relative_to(folder.parent).as_posix()


def _sorter_cls():
    from spikeinterface.sorters import Kilosort4Sorter

    return Kilosort4Sorter


def _accepted_params() -> set[str] | None:
    """Parameter names of the wrapper, or ``None`` if Kilosort is not installed.

    Without Kilosort the wrapper lists only its own (SpikeInterface) parameters, so the
    names cannot be checked.
    """
    import importlib.util

    if importlib.util.find_spec("kilosort") is None:
        return None
    return set(_sorter_cls().default_params())


def _sorter_version() -> str:
    return str(_sorter_cls().get_sorter_version())


def resolve_params(
    fs: float,
    preset: str | KilosortPreset = "hdmea",
    overrides: dict[str, Any] | None = None,
    use_binary_file: bool = True,
    keep_binary: bool = False,
    channel_locations=None,
) -> dict[str, Any]:
    """Sorter parameters for a recording with sampling rate ``fs`` (Hz).

    ``channel_locations`` (µm) let the preset adapt the template spacing to a sparse
    electrode selection (``KilosortPreset.adapt_to_pitch``).

    The preset's export options (``use_binary_file``, ``delete_recording_dat``, ``n_jobs``,
    ``pool_engine``, ``chunk_duration``) are parameters of the SpikeInterface Kilosort 4
    wrapper and are kept. ``use_binary_file`` and ``keep_binary`` take precedence over the
    preset; ``overrides`` take precedence over everything.

    Raises
    ------
    ValueError
        If a parameter is not accepted by the SpikeInterface Kilosort 4 wrapper (checked
        only when Kilosort is installed; otherwise the sorter itself rejects it).
    """
    if isinstance(preset, str):
        preset = get_preset(preset)
    pitch = electrode_pitch(channel_locations) if channel_locations is not None else None
    params = preset.to_kilosort_params(fs, pitch)
    if pitch is not None and preset.dmin is not None and params.get("dmin") != preset.dmin:
        logger.info("Electrode pitch %.1f um: template spacing dmin = dminx = %.1f um", pitch,
                    params["dmin"])
    params["use_binary_file"] = use_binary_file
    params["delete_recording_dat"] = not keep_binary
    params.update(overrides or {})

    accepted = _accepted_params()
    unknown = sorted(set(params) - accepted) if accepted is not None else []
    if unknown:
        raise ValueError(
            f"Parameters not accepted by the SpikeInterface Kilosort 4 wrapper: {unknown}"
        )
    return params


def _clear(path: Path) -> None:
    if path.is_dir():
        logger.warning("Replacing existing output %s", path)
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _save_sorting(sorting: BaseSorting, recording: BaseRecording | None, target: Path) -> BaseSorting:
    """Drop spikes beyond the recording end and save the sorting as a SpikeInterface folder."""
    if recording is not None:
        from spikeinterface.curation import remove_excess_spikes

        sorting = remove_excess_spikes(sorting, recording)
    _clear(target)
    sorting.save(folder=target)
    return sorting


def _move_outputs(work: Path, folder: Path, keep_binary: bool) -> Path | None:
    """Move the sorter outputs from the working folder into ``folder``.

    The binary is deleted unless ``keep_binary``: then it moves next to the other outputs if
    the working folder is inside ``folder``, else it stays in the working folder. Returns the
    kept binary's path or ``None``.
    """
    binary = work / "sorter_output" / BINARY_NAME
    for item in sorted(work.iterdir()):
        target = folder / item.name
        _clear(target)
        if item.name == "sorter_output":
            target.mkdir(parents=True)
            for sub in sorted(item.iterdir()):
                if sub != binary:
                    shutil.move(str(sub), str(target / sub.name))
        else:
            shutil.move(str(item), str(target))
    if not (keep_binary and binary.is_file()):
        shutil.rmtree(work, ignore_errors=True)
        return None
    if folder in work.parents:
        dest = folder / "sorter_output" / BINARY_NAME
        shutil.move(str(binary), str(dest))
        shutil.rmtree(work, ignore_errors=True)
        return dest
    return binary


def run_sort(
    recording: BaseRecording,
    folder: Path,
    preset: str | KilosortPreset = "hdmea",
    overrides: dict[str, Any] | None = None,
    scratch: Path | None = None,
    use_binary_file: bool = True,
    keep_binary: bool = False,
) -> dict[str, Any]:
    """Sort a recording with Kilosort 4 and save the result under ``folder``.

    Parameters
    ----------
    recording
        Signed, preprocessed recording.
    folder
        Output folder (created). Receives ``sorter_output`` (Kilosort/Phy files and, if
        ``keep_binary`` and no ``scratch``, the binary), the SpikeInterface log files and
        ``sorting`` (SpikeInterface folder with excess spikes removed).
    preset, overrides
        Parameter preset and overrides, see :func:`resolve_params`.
    scratch
        Folder for the sorter's working directory. The int16 binary is written there; all
        other outputs are moved to ``folder`` afterwards.
    use_binary_file
        Passed to the sorter.
    keep_binary
        Keep the binary after sorting. With ``scratch`` it stays in the scratch folder
        and is reported as an absolute path.

    Returns
    -------
    dict
        ``sorter``, ``sorter_version``, ``params``, ``sorter_folder``, ``sorting_folder``,
        ``n_units`` and ``binary`` (relative path, absolute with ``binary_external`` if it
        is on scratch, or ``None``). Paths are relative to ``folder.parent``.
    """
    from spikeinterface.sorters import run_sorter

    folder = Path(folder)
    params = resolve_params(
        recording.get_sampling_frequency(), preset, overrides, use_binary_file, keep_binary,
        channel_locations=recording.get_channel_locations(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    work_root = Path(scratch) / folder.parent.name / folder.name if scratch else folder
    work = work_root / _WORK_NAME
    work.parent.mkdir(parents=True, exist_ok=True)
    if work.exists():
        shutil.rmtree(work)

    logger.info("Running %s (%d channels, %d params)", SORTER, recording.get_num_channels(), len(params))
    sorting = run_sorter(
        SORTER, recording, folder=str(work), remove_existing_folder=True, raise_error=True,
        verbose=False, **params,
    )
    sorting = _save_sorting(sorting, recording, folder / "sorting")
    kept = _move_outputs(work, folder, keep_binary)
    if scratch and kept is None:
        shutil.rmtree(work_root, ignore_errors=True)

    result: dict[str, Any] = {
        "sorter": SORTER,
        "sorter_version": _sorter_version(),
        "params": params,
        "sorter_folder": _rel(folder / "sorter_output", folder),
        "sorting_folder": _rel(folder / "sorting", folder),
        "n_units": int(sorting.get_num_units()),
        "binary": None,
    }
    if kept is not None:
        if kept.is_relative_to(folder.parent):
            result["binary"] = _rel(kept, folder)
        else:
            result["binary"] = str(kept)
            result["binary_external"] = True
    return result


def load_sorting(well_folder: Path, outputs: dict[str, Any]) -> BaseSorting:
    """Load the saved sorting described by the ``outputs`` of :func:`run_sort`."""
    from spikeinterface.core import load

    return load(Path(well_folder) / outputs["sorting_folder"])


def import_sorter_output(
    sorter_folder: Path, folder: Path, recording: BaseRecording | None = None
) -> dict[str, Any]:
    """Import an existing Kilosort (2.5 or 4) output folder without modifying it.

    The sorting is read with SpikeInterface and saved under ``folder / "sorting"``. The
    sorter folder stays where it is and is reported as an absolute path.

    Parameters
    ----------
    sorter_folder
        Phy-format Kilosort output (read-only).
    folder
        Output folder (created).
    recording
        If given, spikes beyond the recording end are removed.
    """
    from spikeinterface.extractors import read_kilosort

    sorter_folder = Path(sorter_folder)
    folder = Path(folder)
    if not (sorter_folder / "spike_times.npy").is_file():
        raise FileNotFoundError(f"{sorter_folder} is not a Kilosort output folder")
    if folder.resolve() == sorter_folder.resolve() or sorter_folder.resolve() in folder.resolve().parents:
        raise ValueError("The output folder must not be inside the sorter folder")
    folder.mkdir(parents=True, exist_ok=True)
    sorting = read_kilosort(sorter_folder)
    sorting = _save_sorting(sorting, recording, folder / "sorting")
    return {
        "sorter": "external",
        "sorter_version": None,
        "params": {},
        "sorter_folder": str(sorter_folder),
        "sorter_folder_external": True,
        "sorting_folder": _rel(folder / "sorting", folder),
        "n_units": int(sorting.get_num_units()),
        "binary": None,
    }
