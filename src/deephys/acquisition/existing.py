"""Import existing Kilosort sortings without raw data.

For sortings whose raw recordings are not available (archived, or made elsewhere): units,
segments, unit types and templates all come from the sorter folder, which is only read.

Units follow ``spike_templates.npy`` by default, as MATLAB DeePhys reads sortings: template
``k`` is cluster ``k`` (or ``phy_ids[k]`` when a matching ``phy_ids.npy`` exists), which is
also how Bombcell's ``cluster_*.tsv`` tables are keyed.

Segments (the recordings concatenated before sorting) are taken, in this order, from
explicit windows, from ``split_window.txt`` markers of split folders, from ``segment_N``
folders aligned to the parent sorting, or the whole sorting as one segment.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from .recording import SegmentRecord, SegmentTable

log = logging.getLogger(__name__)

UnitKey = Literal["templates", "clusters"]
_SPLIT_NAME = re.compile(r"^(segment_\d+|split.*)$")
_SEGMENT_NAME = re.compile(r"^segment_(\d+)$")


# ---- finding and describing sorter folders -----------------------------------------------
def is_sorter_folder(path: Path) -> bool:
    return (path / "spike_times.npy").is_file() and (path / "templates.npy").is_file()


def find_sorter_folders(path: str | Path) -> list[Path]:
    """Sorter output folders at or below ``path`` (a folder or a glob).

    Folders inside a sorter folder (segment and split windows, QC subsets) are not sortings
    of their own and are not returned.
    """
    text = str(path)
    if any(ch in text for ch in "*?["):
        p = Path(text)
        anchor = Path(p.anchor) if p.is_absolute() else Path(".")
        roots = sorted(anchor.glob(str(p.relative_to(anchor)) if p.is_absolute() else text))
    else:
        roots = [Path(text)]
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        if is_sorter_folder(root):
            found.append(root.absolute())
            continue
        for dirpath, dirnames, _ in os.walk(root):
            d = Path(dirpath)
            if is_sorter_folder(d):
                found.append(d.absolute())
                dirnames[:] = []
            else:
                dirnames.sort()
    return sorted(set(found))


def read_params_py(folder: Path) -> dict[str, Any]:
    """``key = value`` lines of a phy ``params.py`` (numbers, strings, booleans)."""
    out: dict[str, Any] = {}
    path = folder / "params.py"
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"^\s*(\w+)\s*=\s*(.+?)\s*$", line)
        if not m:
            continue
        key, raw = m.groups()
        if raw[:1] in "'\"":
            out[key] = raw.strip("'\"")
        elif raw in ("True", "False"):
            out[key] = raw == "True"
        else:
            try:
                out[key] = float(raw) if any(c in raw for c in ".eE") else int(raw)
            except ValueError:
                out[key] = raw
    return out


def read_gain_to_uv(folder: Path) -> tuple[float | None, str | None]:
    """uV per recording unit from ``spikeinterface_recording.json`` (folder or parent).

    As MATLAB DeePhys: the first ``gain_to_uV`` entry in the file, median of its finite
    positive values. Returns ``(gain, source file)`` or ``(None, None)``.
    """
    for f in (folder / "spikeinterface_recording.json", folder.parent / "spikeinterface_recording.json"):
        if not f.is_file():
            continue
        m = re.search(r'"gain_to_uV"\s*:\s*(\[[^\]]*\]|[-+0-9.eE]+)', f.read_text())
        if m:
            vals = np.array([float(v) for v in m.group(1).strip("[]").split(",") if v.strip()])
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size:
                return float(np.median(vals)), str(f)
    return None, None


@dataclass
class SorterFolderInfo:
    path: Path
    sampling_frequency: float
    n_samples: int | None
    n_channels: int
    kilosort_version: int
    gain_to_uv: float | None
    gain_source: str | None
    bombcell_table: Path | None
    ks_label_table: Path | None
    split_folders: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("path", "bombcell_table", "ks_label_table"):
            d[k] = None if d[k] is None else str(d[k])
        d["split_folders"] = [str(p) for p in self.split_folders]
        return d


def inspect_sorter_folder(folder: str | Path) -> SorterFolderInfo:
    from .analyze import detect_kilosort_version

    folder = Path(folder)
    if not is_sorter_folder(folder):
        raise FileNotFoundError(f"{folder} has no spike_times.npy and templates.npy")
    params = read_params_py(folder)
    fs = params.get("sample_rate")
    if fs is None:
        raise ValueError(f"{folder / 'params.py'} has no sample_rate")
    n_samples = params.get("n_samples")
    n_channels = int(np.load(folder / "templates.npy", mmap_mode="r").shape[2])
    gain, source = read_gain_to_uv(folder)
    bc = folder / "cluster_bc_unitType.tsv"
    ks = folder / "cluster_KSLabel.tsv"
    splits = sorted((p for p in folder.iterdir() if p.is_dir() and _SPLIT_NAME.match(p.name)
                     and (p / "spike_times.npy").is_file()), key=_split_sort_key)
    return SorterFolderInfo(folder, float(fs), None if n_samples is None else int(n_samples),
                            n_channels, detect_kilosort_version(folder), gain, source,
                            bc if bc.is_file() else None, ks if ks.is_file() else None, splits)


def _split_sort_key(p: Path):
    m = _SEGMENT_NAME.match(p.name)
    return (0, int(m.group(1)), "") if m else (1, 0, p.name)


# ---- spikes and segments -----------------------------------------------------------------
def load_spikes(folder: Path, unit_key: UnitKey = "templates") -> tuple[np.ndarray, np.ndarray]:
    """Spike frames and unit labels, sorted by time (stable)."""
    times = np.load(folder / "spike_times.npy").ravel().astype(np.int64)
    name = "spike_templates.npy" if unit_key == "templates" else "spike_clusters.npy"
    if not (folder / name).is_file():
        name = "spike_clusters.npy" if name == "spike_templates.npy" else "spike_templates.npy"
    labels = np.load(folder / name).ravel().astype(np.int64)
    if labels.shape != times.shape:
        raise ValueError(f"{folder}: {name} and spike_times.npy differ in length")
    order = np.argsort(times, kind="stable")
    return times[order], labels[order]


def _read_marker(folder: Path) -> tuple[float, float] | None:
    marker = folder / "split_window.txt"
    if not marker.is_file():
        return None
    txt = marker.read_text()
    t0 = re.search(r"(?m)^start_min\s*=\s*(\S+)", txt)
    t1 = re.search(r"(?m)^end_min\s*=\s*(\S+)", txt)
    if not (t0 and t1):
        return None
    return float(t0.group(1)) * 60.0, float(t1.group(1)) * 60.0


def align_to_parent(parent: tuple[np.ndarray, np.ndarray],
                    child: tuple[np.ndarray, np.ndarray]) -> int | None:
    """Frame offset at which every spike time of a split is a spike time of the parent.

    Only spike times are matched: split folders written by older tools may hold a subset
    of the units with renumbered labels, so labels are not comparable. Returns None for a
    split without spikes; raises if no offset, or more than one, fits all spikes.
    """
    pt, _ = parent
    ct, _ = child
    if ct.size == 0:
        return None
    candidates = np.unique(pt - ct[0])
    candidates = candidates[(candidates >= 0) & (candidates + ct[-1] <= pt[-1])]

    def present(times: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(pt, times)
        pos[pos == pt.size] = 0
        return pt[pos] == times

    # Cheap filter with a few spikes, then the full check on the survivors.
    for j in np.unique(np.linspace(0, ct.size - 1, min(ct.size, 16)).astype(int)):
        candidates = candidates[present(ct[j] + candidates)]
    hits = [int(o) for o in candidates if present(ct + o).all()]
    if len(hits) != 1:
        raise ValueError(f"Split spike times match the parent at {len(hits)} offsets "
                         "(need exactly one)")
    return hits[0]


def _frame_slice_lengths(folder: Path) -> list[list[int]]:
    """Lengths of the frame-sliced recordings in each concatenation of the recording JSON."""
    out: list[list[int]] = []
    for f in (folder / "spikeinterface_recording.json", folder.parent / "spikeinterface_recording.json"):
        if not f.is_file():
            continue

        def walk(o):
            if isinstance(o, dict):
                kw = o.get("kwargs", {})
                if str(o.get("class", "")).endswith("ConcatenateSegmentRecording"):
                    lengths = []
                    for child in kw.get("recording_list", []):
                        ckw = child.get("kwargs", {}) if isinstance(child, dict) else {}
                        if str(child.get("class", "")).endswith("FrameSliceRecording") and \
                                ckw.get("end_frame") is not None:
                            lengths.append(int(ckw["end_frame"]) - int(ckw.get("start_frame") or 0))
                        else:
                            lengths = None
                            break
                    if lengths:
                        out.append(lengths)
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        with open(f, encoding="utf-8") as fh:
            walk(json.load(fh))
        break
    return out


def find_segments(info: SorterFolderInfo, unit_key: UnitKey = "templates",
                  windows_s: Sequence[tuple[float, float]] | None = None) -> tuple[SegmentTable, str]:
    """Segments of a sorting and how they were found (see the module docstring)."""
    fs = info.sampling_frequency

    def record(i, start, end, source=None, window=None):
        return SegmentRecord(index=i, source_file=source, stream_id=None, rec_name=None,
                             window_s=window, start_frame=int(start), end_frame=int(end),
                             sampling_frequency=fs)

    if windows_s:
        segs = [record(i, round(a * fs), round(b * fs), window=(float(a), float(b)))
                for i, (a, b) in enumerate(windows_s)]
        return SegmentTable(tuple(segs)), "explicit"

    splits = info.split_folders
    markers = [_read_marker(p) for p in splits]
    if splits and all(m is not None for m in markers):
        segs = [record(i, round(a * fs), round(b * fs), str(p), (a, b))
                for i, (p, (a, b)) in enumerate(zip(splits, markers))]
        return SegmentTable(tuple(segs)), "split_window.txt"

    seg_folders = [p for p in splits if _SEGMENT_NAME.match(p.name)]
    if seg_folders:
        parent = load_spikes(info.path, unit_key)
        lengths = next((ls for ls in _frame_slice_lengths(info.path) if len(ls) == len(seg_folders)), None)
        n_samples = [read_params_py(p).get("n_samples") for p in seg_folders]
        children = [load_spikes(p, unit_key) for p in seg_folders]
        source = "aligned segment folders"
        if lengths is None and any(n is None for n in n_samples):
            # A plain concatenation of whole recordings (no frame slices, no n_samples):
            # each segment ends where the next begins; the last one ends at the whole second
            # after its last spike, as MATLAB DeePhys sets the duration of such a folder.
            offsets = [align_to_parent(parent, c) for c in children]
            if any(o is None for o in offsets):
                raise ValueError(f"{info.path}: a segment folder without spikes and no segment "
                                 "lengths stored; pass explicit segments")
            last = children[-1][0]
            n_last = int(np.ceil((last[-1] + 1) / fs) * fs) if last.size else 0
            lengths = [offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1)] + [n_last]
            source = "aligned segment folders (lengths from consecutive offsets; last from its last spike)"
        segs, prev_end = [], None
        for i, (p, child) in enumerate(zip(seg_folders, children)):
            offset = align_to_parent(parent, child)
            if offset is None:
                if prev_end is None:
                    raise ValueError(f"{p}: no spikes, so its position in the sorting is unknown")
                offset = prev_end
            n = lengths[i] if lengths is not None else int(n_samples[i])
            if child[0].size and child[0][-1] >= n:
                raise ValueError(f"{p}: spikes beyond the segment length {n}")
            if prev_end is not None and offset < prev_end:
                raise ValueError(f"{p}: overlaps the previous segment")
            segs.append(record(i, offset, offset + n, str(p)))
            prev_end = offset + n
        return SegmentTable(tuple(segs)), source

    n = info.n_samples
    if n is None:
        times, _ = load_spikes(info.path, unit_key)
        n = int(times[-1]) + 1 if times.size else 0
        source = "whole sorting (length from the last spike)"
    else:
        source = "whole sorting"
    return SegmentTable((record(0, 0, n),)), source


# ---- sorting, unit types, templates ------------------------------------------------------
def cluster_ids(info: SorterFolderInfo, n_templates: int) -> np.ndarray:
    """Sorter cluster ID of each template: ``phy_ids.npy`` if it matches, else the index."""
    for f in (info.path / "phy_ids.npy", info.path / "qc_output" / "phy_ids.npy"):
        if f.is_file():
            ids = np.load(f).ravel().astype(np.int64)
            if ids.size == n_templates:
                return ids
            log.warning("%s has %d entries for %d templates; template k = cluster k", f, ids.size,
                        n_templates)
    return np.arange(n_templates)


def import_sorting(info: SorterFolderInfo, folder: Path, unit_key: UnitKey = "templates") -> dict[str, Any]:
    """Save the sorting (one segment, sorter frames) as a SpikeInterface folder."""
    from spikeinterface.core import NumpySorting

    times, labels = load_spikes(info.path, unit_key)
    sorting = NumpySorting.from_samples_and_labels([times], [labels], info.sampling_frequency)
    target = folder / "sorting"
    if target.exists():
        import shutil

        shutil.rmtree(target)
    sorting.save(folder=target)
    return {"sorter": f"kilosort{info.kilosort_version}" if info.kilosort_version >= 4 else "kilosort<4",
            "sorter_folder": str(info.path), "sorter_folder_external": True,
            "sorting_folder": target.relative_to(folder.parent).as_posix(),
            "n_units": int(sorting.get_num_units()), "n_spikes": int(times.size),
            "unit_key": unit_key, "binary": None}


def existing_unit_types(info: SorterFolderInfo, unit_ids: np.ndarray, folder: Path,
                        accepted_types=(1, 2), require_ks_good: bool = False,
                        unit_key: UnitKey = "templates") -> dict[str, Any]:
    """Unit-type table from the sorter folder's Bombcell and Kilosort label tables.

    With ``unit_key="templates"`` the tables are looked up by each template's cluster ID
    (:func:`cluster_ids`), as MATLAB DeePhys does; with ``"clusters"`` units are cluster IDs.
    """
    from .curate import bombcell_type_code

    if info.bombcell_table is None:
        raise FileNotFoundError(f"{info.path} has no cluster_bc_unitType.tsv; run Bombcell first or "
                                "process the raw data with deephys run")
    unit_ids = np.asarray(unit_ids, dtype=np.int64)
    if unit_key == "templates":
        n_templates = int(np.load(info.path / "templates.npy", mmap_mode="r").shape[0])
        cid = cluster_ids(info, n_templates)[unit_ids]
    else:
        cid = unit_ids
    bc = pd.read_csv(info.bombcell_table, sep="\t")
    bc_map = dict(zip(bc["cluster_id"].astype(np.int64), bc["bc_unitType"]))
    labels = [bc_map.get(int(c)) for c in cid]
    codes = np.array([np.nan if lab is None else bombcell_type_code([lab])[0] for lab in labels])
    ks_map: dict[int, str] = {}
    if info.ks_label_table is not None:
        ks = pd.read_csv(info.ks_label_table, sep="\t")
        ks_map = dict(zip(ks["cluster_id"].astype(np.int64), ks["KSLabel"].astype(str)))
    ks_labels = [ks_map.get(int(c), "") for c in cid]
    accepted_codes = set(int(x) for x in bombcell_type_code(list(accepted_types)))
    accepted = np.array([(not np.isnan(c)) and int(c) in accepted_codes for c in codes])
    if require_ks_good:
        accepted &= np.array([k == "good" for k in ks_labels])
    table = pd.DataFrame({"unit_id": unit_ids, "cluster_id": cid,
                          "bc_unit_type": pd.array(np.where(np.isnan(codes), pd.NA, codes), dtype="Int64"),
                          "bc_label": [("" if lab is None else str(lab)) for lab in labels],
                          "ks_label": ks_labels, "accepted": accepted})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "unit_types.tsv"
    table.to_csv(path, sep="\t", index=False)
    return {"unit_types_file": path.relative_to(folder.parent).as_posix(),
            "source": str(info.bombcell_table), "n_units": int(len(table)),
            "n_accepted": int(accepted.sum()), "n_missing_type": int(np.isnan(codes).sum()),
            "accepted_types": list(accepted_codes), "require_ks_good": require_ks_good}


def existing_templates(info: SorterFolderInfo, unit_ids: np.ndarray, folder: Path,
                       unit_key: UnitKey = "templates",
                       gain_to_uv: float | None = None) -> dict[str, Any]:
    """Kilosort templates in uV (no raw data needed), in the analyze stage's npz layout."""
    from .analyze import kilosort_templates_uv

    gain = gain_to_uv if gain_to_uv is not None else info.gain_to_uv
    if gain is None:
        raise ValueError(f"{info.path}: no gain_to_uV in spikeinterface_recording.json; "
                         "set existing.gain_to_uv in the configuration")
    t = kilosort_templates_uv(info.path, gain, info.kilosort_version, unit_ids=unit_ids,
                              unit_key=unit_key)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "templates_kilosort.npz"
    t.to_npz(path)
    return {"analyzer_folder": None, "waveform_source": "kilosort",
            "templates_file": path.relative_to(folder.parent).as_posix(),
            "n_units": int(len(t.unit_ids)), "gain_to_uv": gain,
            "gain_source": info.gain_source if gain_to_uv is None else "configuration"}
