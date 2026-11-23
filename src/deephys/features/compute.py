"""Feature stage: build one :class:`FeatureContext` per split piece and run the families.

Outputs per well, under ``features/``:

- ``units.parquet``: one row per (piece, unit) with ``segment_index``, ``window_index``,
  ``unit_id`` and the scalar unit features of all families.
- ``network.parquet``: one row per piece with the network features.
- ``arrays_<segment>_<window>.npz``: vector features (``<name>``, ``<name>__coords``,
  ``unit_ids``) per piece.
- ``qc.parquet``: the QC table of every candidate unit (pass/fail per criterion).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .registry import FeatureContext, compute_families, versions

log = logging.getLogger(__name__)


def _trains(sorting, unit_ids, fs: float) -> dict[int, np.ndarray]:
    return {int(u): np.asarray(sorting.get_unit_spike_train(u), dtype=np.int64) / fs
            for u in unit_ids if u in set(sorting.unit_ids)}


def _raw_templates(sorter_folder: Path | None, unit_ids: np.ndarray, unit_key: str) -> np.ndarray | None:
    """Sorter templates (``templates.npy``) per unit, as MATLAB DeePhys reads them.

    With ``unit_key="templates"`` unit k is row k. With clusters, each unit takes the
    spike-count-weighted average of the templates its spikes used (phy merges).
    """
    if sorter_folder is None or not (sorter_folder / "templates.npy").is_file():
        return None
    T = np.load(sorter_folder / "templates.npy", mmap_mode="r")
    if unit_key == "templates" or not (sorter_folder / "spike_clusters.npy").is_file():
        return np.asarray(T[np.asarray(unit_ids, dtype=int)], dtype=np.float32)
    st = np.load(sorter_folder / "spike_templates.npy").ravel()
    sc = np.load(sorter_folder / "spike_clusters.npy").ravel()
    out = np.empty((len(unit_ids),) + T.shape[1:], dtype=np.float32)
    for i, u in enumerate(unit_ids):
        counts = np.bincount(st[sc == u], minlength=T.shape[0]).astype(float)
        used = np.flatnonzero(counts)
        out[i] = np.tensordot(counts[used] / counts.sum(), np.asarray(T[used]), axes=1)
    return out


def _channel_locations(sorter_folder: Path | None) -> np.ndarray | None:
    if sorter_folder is not None and (sorter_folder / "channel_positions.npy").is_file():
        return np.load(sorter_folder / "channel_positions.npy").astype(float)
    return None


def build_contexts(well_folder: Path, outputs: Mapping[str, Mapping[str, Any]],
                   unit_key: str = "clusters", seed: int = 0) -> list[tuple[dict[str, Any], FeatureContext]]:
    """One context per split piece, for the accepted units of the curation stage."""
    from ..acquisition.analyze import load_templates
    from ..acquisition.curate import load_unit_types
    from ..acquisition.merge import load_curated_sorting
    from ..acquisition.split import load_pieces
    from ..pipeline.rng import int_seed

    sort_out = outputs["sort"]
    sorting = load_curated_sorting(well_folder, outputs)  # with the curate stage's merges
    fs = float(sorting.get_sampling_frequency())
    types = load_unit_types(well_folder, outputs["curate"])
    accepted = types.loc[types["accepted"].astype(bool), "unit_id"].to_numpy(dtype=np.int64)
    templ = load_templates(well_folder, outputs["analyze"])
    tmap = {int(u): i for i, u in enumerate(templ.unit_ids)}
    unit_ids = np.array([u for u in accepted if int(u) in tmap], dtype=np.int64)
    if unit_ids.size < accepted.size:
        log.warning("%d accepted units have no template and are skipped", accepted.size - unit_ids.size)
    rows = np.array([tmap[int(u)] for u in unit_ids], dtype=int)

    sf = sort_out.get("sorter_folder")
    sorter_folder = None
    if sf:
        sorter_folder = Path(sf) if Path(sf).is_absolute() else well_folder / sf
    if outputs["analyze"].get("waveform_source") == "analyzer":
        raw = templ.templates_uv[rows]
    else:
        raw = _raw_templates(sorter_folder, unit_ids, unit_key)
    segs = {s["index"]: s for s in outputs["prepare"]["segments"]["segments"]}
    parent_trains = _trains(sorting, unit_ids, fs)
    parent_duration = max((s["end_frame"] for s in segs.values()), default=0) / fs

    contexts = []
    for piece in load_pieces(well_folder, outputs["split"]):
        info = {"segment_index": piece.segment_index, "window_index": piece.window_index,
                "window_s": list(piece.window_s), "start_frame": piece.start_frame,
                "end_frame": piece.end_frame}
        ctx = FeatureContext(
            unit_ids=unit_ids, spike_times=_trains(piece.sorting, unit_ids, fs),
            duration=(piece.end_frame - piece.start_frame) / fs, sampling_frequency=fs,
            parent_spike_times=parent_trains, parent_duration=parent_duration,
            templates_raw=raw, templates_uv=templ.templates_uv[rows],
            amplitude_uv=np.asarray(templ.amplitude_uv)[rows],
            channel_locations=_channel_locations(sorter_folder), channel_ids=templ.channel_ids,
            seed=int_seed(seed, piece.segment_index, piece.window_index, "features"))
        contexts.append((info, ctx))
    return contexts


def _positions(ctx) -> tuple[pd.Series, pd.Series] | None:
    """x / y (um) of each unit's reference channel, or None without templates and channels."""
    from .spatial import _unit_positions

    xy = _unit_positions(ctx)
    if xy is None:
        return None
    idx = pd.Index(np.asarray(ctx.unit_ids))
    return pd.Series(xy[:, 0], index=idx), pd.Series(xy[:, 1], index=idx)


def run_features(well_folder: Path, outputs: Mapping[str, Mapping[str, Any]], families: list[str],
                 params: Mapping[str, Mapping[str, Any]], unit_key: str = "clusters",
                 seed: int = 0) -> dict[str, Any]:
    if not families:
        return {"units_file": None, "network_file": None, "qc_file": None, "array_files": [],
                "families": {}, "columns": {}}
    folder = well_folder / "features"
    folder.mkdir(parents=True, exist_ok=True)
    unit_tables, net_rows, qc_tables, array_files = [], [], [], []
    # family -> its unit and network columns (feature groups for selecting features later)
    columns: dict[str, dict[str, list[str]]] = {}
    for info, ctx in build_contexts(well_folder, outputs, unit_key, seed):
        results = compute_families(ctx, families, params)
        positions = _positions(ctx)
        for name, r in results.items():
            cols = columns.setdefault(name, {"unit": [], "network": []})
            if r.unit is not None and r.mask is None:
                cols["unit"] += [c for c in r.unit.columns if c not in cols["unit"]]
            cols["network"] += [c for c in r.network if c not in cols["network"]]
        key = {"segment_index": info["segment_index"], "window_index": info["window_index"]}
        unit_parts = [r.unit for name, r in results.items() if r.unit is not None and r.mask is None]
        if unit_parts:
            u = pd.concat(unit_parts, axis=1)
            u.index.name = "unit_id"
            if positions is not None:  # electrode position of each unit's reference channel
                u["x_um"] = positions[0].reindex(u.index).to_numpy()
                u["y_um"] = positions[1].reindex(u.index).to_numpy()
            unit_tables.append(u.reset_index().assign(**key))
        for name, r in results.items():
            if r.mask is not None and r.unit is not None:
                q = r.unit.copy()
                q.index.name = "unit_id"
                qc_tables.append(q.reset_index().assign(**key, family=name))
        net = {**key, "duration_s": ctx.duration}
        for r in results.values():
            net.update(r.network)
        net_rows.append(net)
        arrays = {}
        for name, r in results.items():
            for a_name, a in r.arrays.items():
                arrays[a_name] = a.values
                arrays[f"{a_name}__coords"] = a.coords
        if arrays:
            final_units = next((r.unit.index.to_numpy() for r in results.values()
                                if r.unit is not None and r.mask is None), np.empty(0))
            path = folder / f"arrays_{info['segment_index']:02d}_{info['window_index']:02d}.npz"
            np.savez(path, unit_ids=np.asarray(final_units), **arrays)
            array_files.append(path.relative_to(well_folder).as_posix())

    def write(frames, name):
        if not frames:
            return None
        df = pd.concat(frames, ignore_index=True)
        first = ["segment_index", "window_index"] + (["unit_id"] if "unit_id" in df else [])
        df = df[first + [c for c in df.columns if c not in first]]
        path = folder / name
        df.to_parquet(path, index=False)
        return path.relative_to(well_folder).as_posix()

    return {"units_file": write(unit_tables, "units.parquet"),
            "network_file": write([pd.DataFrame([r]) for r in net_rows], "network.parquet"),
            "qc_file": write(qc_tables, "qc.parquet"), "array_files": array_files,
            "families": versions(families), "columns": columns}
