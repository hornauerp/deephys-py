"""Discovery, metadata and session grouping of MaxWell raw files (MaxOne / MaxTwo)."""

from __future__ import annotations

import glob as _glob
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

import h5py
import numpy as np

logger = logging.getLogger(__name__)

Layout = Literal["current", "legacy"]
Kind = Literal["network", "scan"]

LEGACY_NOMINAL_REC_NAME = "rec0000"
LEGACY_STREAM_ID = "well000"

_GLOB_CHARS = set("*?[")
_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-_.]?(?:0[1-9]|1[0-2])[-_.]?(?:0[1-9]|[12]\d|3[01])"
    r"|\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)"
)
_DATETIME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T _](\d{2}):(\d{2}):(\d{2})(\.\d+)?")
_MAX_DATE_FOLDER_LEVELS = 4  # <date>/<chip or plate>/<assay>/<run>/data.raw.h5

_CHIP_NAMES = ("chip_id", "chipid", "chipID", "chip_number", "chip")
_PLATE_NAMES = ("wellplate_id", "wellplateid", "plate_id", "wellplate", "plate")
_START_NAMES = ("start_time", "starttime", "time")


@dataclass(frozen=True)
class WellRecording:
    """Recordings stored for one well (stream) of a raw file."""

    stream_id: str
    rec_names: tuple[str, ...]
    kind: Kind


@dataclass(frozen=True)
class RawFile:
    """A MaxWell raw file with its layout and the wells it contains."""

    path: Path
    layout: Layout
    wells: tuple[WellRecording, ...]

    def well(self, stream_id: str) -> WellRecording:
        for well in self.wells:
            if well.stream_id == stream_id:
                return well
        raise KeyError(f"{stream_id} not found in {self.path}")


@dataclass(frozen=True)
class Experiment:
    """Network recordings of one well of one chip within a session, in time order."""

    session: str
    chip_id: str | None
    stream_id: str
    files: tuple[RawFile, ...]


def detect_layout(path: str | Path) -> Layout:
    """Detect the layout of a MaxWell raw file.

    The current MaxTwo/MaxOne layout stores ``wells/<stream_id>/<rec_name>``. The legacy
    MaxOne layout (file version 20160704, which SpikeInterface reads as a single well)
    stores ``settings``, ``mapping`` and ``sig`` at the root.

    Raises
    ------
    ValueError
        If the file matches neither layout.
    """
    with h5py.File(path, "r") as h5:
        if "wells" in h5:
            return "current"
        if "sig" in h5 and "mapping" in h5:
            return "legacy"
    raise ValueError(f"{path} is not a recognised MaxWell raw file")


def _inspect(path: Path) -> RawFile:
    layout = detect_layout(path)
    with h5py.File(path, "r") as h5:
        if layout == "legacy":
            wells = (WellRecording(LEGACY_STREAM_ID, (LEGACY_NOMINAL_REC_NAME,), "network"),)
        else:
            wells = tuple(
                WellRecording(
                    stream_id,
                    tuple(h5["wells"][stream_id].keys()),
                    "network" if len(h5["wells"][stream_id].keys()) == 1 else "scan",
                )
                for stream_id in h5["wells"].keys()
            )
    return RawFile(path=path, layout=layout, wells=wells)


def discover(path: str | Path, on_error: Literal["raise", "skip"] = "raise") -> list[RawFile]:
    """Find MaxWell raw files and describe their wells.

    Parameters
    ----------
    path
        A file, a folder (searched recursively for ``*.raw.h5``) or a glob pattern.
    on_error
        ``"raise"`` stops at a file that is not a readable MaxWell file; ``"skip"`` logs a
        warning and continues.

    Returns
    -------
    list of RawFile
        Sorted by path. A well holding one recording is a ``"network"`` well; a well
        holding several recordings (axon or activity scan configurations) is a ``"scan"``.
    """
    if on_error not in ("raise", "skip"):
        raise ValueError("on_error must be 'raise' or 'skip'")
    p = Path(path)
    if p.is_file():
        candidates = [p]
    elif p.is_dir():
        candidates = sorted(p.rglob("*.raw.h5"))
    elif _GLOB_CHARS & set(str(path)):
        candidates = sorted(Path(m) for m in _glob.glob(str(path), recursive=True))
        candidates = [c for c in candidates if c.is_file()]
    else:
        raise FileNotFoundError(f"{path} does not exist")
    if not candidates:
        raise FileNotFoundError(f"No MaxWell raw files found for {path}")

    files = []
    for candidate in candidates:
        try:
            files.append(_inspect(candidate))
        except (OSError, ValueError, KeyError) as err:
            if on_error == "raise":
                raise ValueError(f"Cannot read {candidate}: {err}") from err
            logger.warning("Skipping %s: %s", candidate, err)
    return files


def _decode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _find_value(groups: Iterable[Any], names: tuple[str, ...]) -> Any:
    """First dataset or attribute called one of ``names`` in ``groups`` (None if absent)."""
    for group in groups:
        if group is None:
            continue
        for name in names:
            if name in group and isinstance(group[name], h5py.Dataset):
                value = _decode(group[name][()])
                if value is not None:
                    return value
            if name in group.attrs:
                value = _decode(group.attrs[name])
                if value is not None:
                    return value
    return None


def _parse_start_time(value: Any) -> str | None:
    """ISO start time from a date string or (MaxLab) milliseconds since the epoch, in UTC."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        if not np.isfinite(value) or value <= 0:
            return None
        return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc).replace(
            tzinfo=None).isoformat(timespec="milliseconds")
    match = _DATETIME_RE.search(str(value))
    if match is None:
        return None
    y, mo, d, h, mi, s, frac = match.groups()
    iso = f"{y}-{mo}-{d}T{h}:{mi}:{s}{frac or ''}"
    try:
        datetime.fromisoformat(iso)
    except ValueError:
        return None
    return iso


def _as_str(value: Any) -> str | None:
    return None if value is None else str(value)


def read_h5_metadata(
    path: str | Path, stream_id: str, rec_name: str | None = None
) -> dict[str, Any]:
    """Read acquisition metadata of one well from a MaxWell raw file.

    Fields that are not stored in the file are ``None``; nothing is guessed. Chip, plate
    and start time are looked up under several names used by different MaxLab versions.

    Parameters
    ----------
    path, stream_id
        File and well. The well name is ignored in the legacy layout (single well).
    rec_name
        Recording within the well; defaults to the first one.

    Returns
    -------
    dict
        ``sampling_rate_hz``, ``lsb_uv`` (µV per bit), ``gain`` (amplifier gain setting),
        ``bit_depth``, ``start_time`` (ISO string), ``chip_id``, ``wellplate_id``,
        ``n_channels``, ``duration_s``, ``layout``, ``rec_name``.
    """
    layout = detect_layout(path)
    with h5py.File(path, "r") as h5:
        if layout == "legacy":
            rec_name = LEGACY_NOMINAL_REC_NAME
            well_group = rec_group = None
            settings = h5["settings"] if "settings" in h5 else None
            raw = h5["sig"]
            mapping = h5["mapping"]
        else:
            if stream_id not in h5["wells"]:
                raise KeyError(f"{stream_id} not found in {path}")
            well_group = h5["wells"][stream_id]
            if rec_name is None:
                rec_name = next(iter(well_group.keys()))
            rec_group = well_group[rec_name]
            settings = rec_group["settings"] if "settings" in rec_group else None
            raw = rec_group["groups/routed/raw"] if "groups/routed/raw" in rec_group else None
            mapping = settings["mapping"] if settings is not None and "mapping" in settings else None
        search = [settings, rec_group, well_group, h5]
        # MaxTwo files keep the plate ID as the dataset "id" of the root group "wellplate"
        plate_group = h5["wellplate"] if isinstance(h5.get("wellplate"), h5py.Group) else None

        fs = _find_value([settings], ("sampling",))
        lsb = _find_value([settings], ("lsb",))
        gain = _find_value([settings], ("gain",))
        n_channels = None
        if mapping is not None:
            n_channels = int(np.count_nonzero(np.asarray(mapping["channel"]) >= 0))
        duration = None
        if raw is not None and fs:
            duration = float(raw.shape[1]) / float(fs)

        return {
            "layout": layout,
            "rec_name": rec_name,
            "sampling_rate_hz": None if fs is None else float(fs),
            "lsb_uv": None if lsb is None else float(lsb) * 1e6,
            "gain": None if gain is None else float(gain),
            "bit_depth": _find_value([settings], ("bit_depth", "bits", "adc_bits")),
            "start_time": _parse_start_time(_find_value(search, _START_NAMES)),
            "chip_id": _as_str(_find_value(search, _CHIP_NAMES)),
            "wellplate_id": _as_str(_find_value(search, _PLATE_NAMES)
                                    or _find_value([plate_group], ("id",))),
            "n_channels": n_channels,
            "duration_s": duration,
        }


def session_of(path: str | Path, session_level: str = "date_folder") -> str:
    """Session folder of a file.

    ``"date_folder"``: the nearest of the parent folders (up to four levels) whose name
    contains a date (YYYYMMDD or YYMMDD, optionally with ``-``, ``_`` or ``.`` separators),
    otherwise the immediate parent. ``"parent"``: always the immediate parent.
    """
    if session_level not in ("date_folder", "parent"):
        raise ValueError("session_level must be 'date_folder' or 'parent'")
    parent = Path(path).resolve().parent
    if session_level == "date_folder":
        for level, folder in enumerate([parent, *parent.parents]):
            if level >= _MAX_DATE_FOLDER_LEVELS:
                break
            if _DATE_RE.search(folder.name):
                return str(folder)
    return str(parent)


def is_axon_scan(path: str | Path, stream_id: str) -> bool:
    """Whether a scan well is an axon scan: its configurations store spike-triggered snippets
    (positive ``trigger_pre`` / ``trigger_post`` in ``groups/routed``). Activity scans and
    network recordings record continuously."""
    with h5py.File(path, "r") as h5:
        if "wells" not in h5 or stream_id not in h5["wells"]:
            return False
        well = h5["wells"][stream_id]
        if len(well.keys()) < 2:
            return False
        for rec_name in well.keys():
            routed = well[rec_name].get("groups/routed")
            if routed is None or "trigger_pre" not in routed or "trigger_post" not in routed:
                continue
            if int(routed["trigger_pre"][0]) > 0 and int(routed["trigger_post"][0]) > 0:
                return True
    return False


def electrode_ids_of(path: str | Path, stream_id: str, rec_name: str | None = None) -> np.ndarray | None:
    """Electrode IDs recorded in one recording of a well (``None`` for the legacy layout)."""
    if detect_layout(path) == "legacy":
        return None
    with h5py.File(path, "r") as h5:
        well = h5["wells"][stream_id]
        rec = well[rec_name or next(iter(well.keys()))]
        mapping = rec["settings"]["mapping"][()]
    return np.unique(np.asarray(mapping["electrode"])[np.asarray(mapping["channel"]) >= 0])


@dataclass(frozen=True)
class AxonScan:
    """One well of an axon scan file."""

    path: Path
    stream_id: str
    n_configurations: int
    start_time: str | None
    chip_id: str | None
    session: str


def find_axon_scans(
    files: Iterable[RawFile], session_level: str = "date_folder"
) -> dict[tuple[str | None, str], list[AxonScan]]:
    """Axon scan wells by (chip, stream id); the chip identity is the chip ID, else the
    wellplate ID, as for network wells. Files listed twice are counted once."""
    found: dict[tuple[str | None, str], list[AxonScan]] = {}
    seen: set[tuple[str, str]] = set()
    for raw in files:
        for well in raw.wells:
            ident = (str(Path(raw.path).resolve()), well.stream_id)
            if well.kind != "scan" or ident in seen or not is_axon_scan(raw.path, well.stream_id):
                continue
            seen.add(ident)
            meta = read_h5_metadata(raw.path, well.stream_id, well.rec_names[0])
            chip = meta["chip_id"] or meta["wellplate_id"]
            found.setdefault((chip, well.stream_id), []).append(
                AxonScan(raw.path, well.stream_id, len(well.rec_names), meta["start_time"], chip,
                         session_of(raw.path, session_level)))
    return found


def choose_axon_scan(candidates: list[AxonScan], network_start: str | None,
                     pairing: str = "closest", max_gap_h: float | None = None) -> AxonScan | None:
    """The axon scan to pair with a network recording that started at ``network_start``.

    ``"closest"``: smallest time difference; ``"after"``: the first scan after the network
    recording, else the closest. Scans more than ``max_gap_h`` hours away are not paired.
    Without start times, the only candidate (or ``None`` if there are several)."""
    if not candidates:
        return None
    if pairing not in ("closest", "after"):
        raise ValueError("pairing must be 'closest' or 'after'")
    if network_start is None or any(c.start_time is None for c in candidates):
        if len(candidates) == 1:
            return candidates[0]
        logger.warning("%d axon scans and no start times to choose from: none paired", len(candidates))
        return None
    t0 = datetime.fromisoformat(network_start)
    deltas = [(datetime.fromisoformat(c.start_time) - t0).total_seconds() for c in candidates]
    if max_gap_h is not None:
        keep = [i for i, d in enumerate(deltas) if abs(d) <= max_gap_h * 3600]
        candidates, deltas = [candidates[i] for i in keep], [deltas[i] for i in keep]
        if not candidates:
            return None
    if pairing == "after" and any(d >= 0 for d in deltas):
        return min((c for c, d in zip(candidates, deltas) if d >= 0),
                   key=lambda c: datetime.fromisoformat(c.start_time))
    return candidates[int(np.argmin(np.abs(deltas)))]


def group_sessions(files: Iterable[RawFile], session_level: str = "date_folder") -> list[Experiment]:
    """Group network wells of the same chip and well within a session into experiments.

    Scan wells are ignored. Files of different sessions are never grouped. The chip
    identity is the chip ID, else the wellplate ID; files without either are only grouped
    with other such files of the same session. Files are ordered by recording start time,
    falling back to the file name when any start time is missing.

    Returns
    -------
    list of Experiment
        Sorted by session, chip and stream id.
    """
    groups: dict[tuple[str, str | None, str], list[tuple[str | None, RawFile]]] = {}
    for raw in files:
        session = session_of(raw.path, session_level)
        for well in raw.wells:
            if well.kind != "network":
                continue
            meta = read_h5_metadata(raw.path, well.stream_id, well.rec_names[0])
            chip = meta["chip_id"] or meta["wellplate_id"]
            groups.setdefault((session, chip, well.stream_id), []).append(
                (meta["start_time"], raw)
            )

    experiments = []
    for (session, chip, stream_id), members in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2])
    ):
        if all(t is not None for t, _ in members):
            members = sorted(members, key=lambda m: (datetime.fromisoformat(m[0]), m[1].path.name))
        else:
            if any(t is not None for t, _ in members):
                logger.warning(
                    "Start time missing for some files of %s %s: ordering by file name",
                    session,
                    stream_id,
                )
            members = sorted(members, key=lambda m: m[1].path.name)
        experiments.append(Experiment(session, chip, stream_id, tuple(raw for _, raw in members)))
    return experiments
