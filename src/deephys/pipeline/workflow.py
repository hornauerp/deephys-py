"""The acquisition workflow: planning wells and the stages from raw files to split sortings.

``plan_wells`` turns a raw path (plus optional metadata) into one :class:`WellPlan` per
sorting unit of work. ``acquisition_stages`` returns the stages

    prepare -> sort -> curate -> analyze -> split

Each stage rebuilds what it needs from the manifest (input files, upstream outputs), so
it can run in a separate process or environment. Recordings are lazy, so rebuilding the
concatenated recording reads only the chunks used for saturation detection.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config.schema import RunConfig
from .hashing import stable_hash
from .manifest import file_identity
from .rng import int_seed
from .stages import Stage, StageContext

log = logging.getLogger(__name__)

STAGE_ORDER = ("prepare", "sort", "curate", "analyze", "split", "features")
SCAN_STAGE_ORDER = ("scan_sort", "scan_units", "match", "axon_features")  # with scans.enabled, after STAGE_ORDER


@dataclass
class WellPlan:
    """One sorting unit of work: the network recordings of one well, in order."""

    well_id: str
    session: str
    chip_id: str | None
    stream_id: str
    inputs: list[dict[str, Any]]  # per file: path, stream_id, rec_name, identity, sort_window
    analysis_windows: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    metadata: list[dict[str, Any]] = field(default_factory=list)  # per segment
    workflow: str = "raw"  # "raw": from raw files; "existing": from a sorter folder
    segments_s: list[tuple[float, float]] | None = None  # explicit segments ("existing")
    # axon scan of the same well (scans.enabled): path, stream_id, n_configurations,
    # start_time, identity; None if not paired
    scan: dict[str, Any] | None = None

    def info(self) -> dict[str, Any]:
        return {"well_id": self.well_id, "session": self.session, "chip_id": self.chip_id,
                "stream_id": self.stream_id, "workflow": self.workflow,
                "segments_s": None if self.segments_s is None else [list(w) for w in self.segments_s],
                "analysis_windows": {str(k): [list(w) for w in v]
                                     for k, v in self.analysis_windows.items()},
                "metadata": self.metadata, "scan": self.scan}


def _safe(s: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "-", s or "none").strip("-") or "none"


def make_well_id(session: str, chip_id: str | None, stream_id: str) -> str:
    return f"{_safe(Path(session).name)}_{_safe(chip_id)}_{_safe(stream_id)}"


def plan_wells(raw_path: str | Path, config: RunConfig,
               metadata_path: str | Path | None = None) -> list[WellPlan]:
    """Discover raw files and group their network wells into wells to sort.

    Files of one chip and well within a session are concatenated in recording-time order.
    A metadata ``experiment`` column overrides the grouping and ``order`` the order. With
    ``scans.enabled``, each well is paired with the axon scan of the same session, chip and
    well (``WellPlan.scan``).
    """
    from ..acquisition.maxwell import discover, group_sessions, read_h5_metadata

    files = discover(raw_path)
    table = None
    if metadata_path:
        from ..acquisition.metadata import MetadataTable, div

        table = MetadataTable.read(metadata_path)
    groups: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    seen: list[tuple[str, str, str | None]] = []
    for pos, exp in enumerate(group_sessions(files, config.acquisition.session_level)):
        for i, raw in enumerate(exp.files):
            well = raw.well(exp.stream_id)
            rec_name = well.rec_names[0]
            h5 = read_h5_metadata(raw.path, exp.stream_id, rec_name)
            meta = table.lookup(raw.path, exp.stream_id, h5.get("chip_id")) if table else None
            seen.append((str(raw.path), exp.stream_id, h5.get("chip_id")))
            if meta is not None and meta.experiment:
                key = ("override", meta.experiment, exp.stream_id)
                session, chip = meta.experiment, exp.chip_id
            else:
                key = ("auto", exp.session, exp.chip_id, exp.stream_id)
                session, chip = exp.session, exp.chip_id
            order = (meta.order if meta is not None and meta.order is not None else 10**9, pos, i)
            groups.setdefault(key, []).append((order, session, chip, raw, rec_name, h5, meta))

    if table:
        table.warn_unmatched(seen)
    axon_scans = {}
    if config.scans.enabled:
        from ..acquisition.maxwell import find_axon_scans

        scan_files = list(files)
        if config.scans.search_path:
            scan_files += discover(config.scans.search_path, on_error="skip")
        axon_scans = find_axon_scans(scan_files, config.acquisition.session_level)
    plans = []
    for key, members in groups.items():
        members.sort(key=lambda m: m[0])
        _, session, chip, *_ = members[0]
        stream_id = key[-1]
        inputs, windows, seg_meta = [], {}, []
        for seg, (_, _, _, raw, rec_name, h5, meta) in enumerate(members):
            inputs.append({
                "path": str(Path(raw.path).absolute()),
                "stream_id": stream_id,
                "rec_name": rec_name,
                "identity": file_identity(raw.path, extra={k: h5.get(k) for k in (
                    "sampling_rate_hz", "lsb_uv", "n_channels", "duration_s", "start_time")}),
                "sort_window": list(meta.sort_window) if meta is not None and meta.sort_window
                else None,
            })
            if meta is not None and meta.analysis_windows:
                windows[seg] = [tuple(w) for w in meta.analysis_windows]
            entry = {"file": Path(raw.path).name, "start_time": h5.get("start_time")}
            if meta is not None:
                entry.update(json.loads(meta.model_dump_json(exclude_none=True)))
                entry["div"] = div(meta, h5.get("start_time"))
            seg_meta.append(entry)
        well_id = make_well_id(session, chip, stream_id)
        _warn_layout_mismatch(well_id, [(m[3].path, m[4]) for m in members], stream_id)
        scan = _pair_scan(axon_scans, members, stream_id, config) if config.scans.enabled else None
        plans.append(WellPlan(well_id, session, chip, stream_id, inputs, windows, seg_meta,
                              scan=scan))
    ids = [p.well_id for p in plans]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Well IDs are not unique: {sorted(i for i in ids if ids.count(i) > 1)}")
    return sorted(plans, key=lambda p: p.well_id)


MIN_LAYOUT_OVERLAP = 0.5


def _warn_layout_mismatch(well_id: str, files: list[tuple[Any, str]], stream_id: str) -> None:
    """Warn when files concatenated into one well share few electrodes: only the common ones
    are kept, so different electrode layouts (e.g. a sparse and a dense configuration) lose
    most channels. Keep them apart with the metadata ``experiment`` column."""
    if len(files) < 2:
        return
    from ..acquisition.maxwell import electrode_ids_of

    sets = [electrode_ids_of(path, stream_id, rec_name) for path, rec_name in files]
    if any(s is None for s in sets):
        return
    common = sets[0]
    for s in sets[1:]:
        common = np.intersect1d(common, s)
    share = len(common) / max(min(len(s) for s in sets), 1)
    if share < MIN_LAYOUT_OVERLAP:
        log.warning("%s: the %d files share only %d electrodes (%.0f %% of the smallest layout); "
                    "concatenation keeps only those. Use the metadata 'experiment' column to "
                    "process different electrode layouts as separate wells.",
                    well_id, len(files), len(common), 100 * share)


def _pair_scan(axon_scans, members, stream_id: str, config: RunConfig) -> dict[str, Any] | None:
    """The axon scan (from ``find_axon_scans``) of the chip and well of the network files in
    ``members`` (see ``ScanConfig`` for the rules)."""
    from ..acquisition.maxwell import choose_axon_scan, read_h5_metadata, session_of

    first = members[0]
    raw, chip, h5_last = first[3], first[2], members[-1][5]
    scans = axon_scans.get((chip, stream_id), [])
    if chip is None:  # no chip identity: only scans of the same session folder
        session = session_of(raw.path, config.acquisition.session_level)
        scans = [s for s in scans if s.session == session]
    chosen = choose_axon_scan(scans, h5_last.get("start_time"), config.scans.pairing,
                              config.scans.max_gap_h)
    if chosen is None:
        return None
    if len(scans) > 1:
        log.info("%s %s: %d axon scans, paired with %s", chip, stream_id, len(scans), chosen.path)
    meta = read_h5_metadata(chosen.path, chosen.stream_id)
    return {"path": str(Path(chosen.path).absolute()), "stream_id": chosen.stream_id,
            "n_configurations": chosen.n_configurations, "start_time": chosen.start_time,
            "identity": file_identity(chosen.path, extra={k: meta.get(k) for k in (
                "sampling_rate_hz", "lsb_uv", "start_time")})}


# ---- rebuilding inputs inside a stage ----------------------------------------------------
def _experiment(inputs: list[dict[str, Any]]):
    from ..acquisition.maxwell import Experiment, discover

    files = []
    for inp in inputs:
        found = discover(inp["path"])
        if len(found) != 1:
            raise FileNotFoundError(f"Input {inp['path']} not found or ambiguous")
        files.append(found[0])
    return Experiment(session="", chip_id=None, stream_id=inputs[0]["stream_id"],
                      files=tuple(files))


def _windows(inputs: list[dict[str, Any]]):
    w = [tuple(i["sort_window"]) if i.get("sort_window") else None for i in inputs]
    return None if all(x is None for x in w) else w


def rebuild_recording(ctx: StageContext, return_pieces: bool = False):
    from ..acquisition.recording import prepare_experiment

    run: RunConfig = ctx.config["run"]
    return prepare_experiment(_experiment(ctx.manifest.inputs), windows=_windows(ctx.manifest.inputs),
                              bit_depth=run.acquisition.bit_depth, return_pieces=return_pieces)


def resolve_output_path(ctx: StageContext, outputs: dict[str, Any], key: str) -> Path:
    p = Path(outputs[key])
    return p if p.is_absolute() else ctx.folder / p


# ---- stage functions ---------------------------------------------------------------------
def stage_prepare(ctx: StageContext) -> dict[str, Any]:
    recording, segments, saturated = rebuild_recording(ctx)
    return {"segments": segments.to_dict(), "saturated_electrodes": np.asarray(saturated).tolist(),
            "n_channels": int(recording.get_num_channels()),
            "n_samples": int(recording.get_total_samples()),
            "sampling_frequency": float(recording.get_sampling_frequency())}


def stage_sort(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.sort import import_sorter_output, run_sort

    run: RunConfig = ctx.config["run"]
    recording, _, _ = rebuild_recording(ctx)
    external = ctx.config["well"].get("sorter_folder")
    if external:
        return import_sorter_output(Path(external), ctx.stage_folder("sort"), recording=recording)
    s = run.sorting
    keep = s.keep_binary or run.curation.raw_metrics == "binary"  # curation reads it
    return run_sort(recording, ctx.stage_folder("sort"), preset=s.preset, overrides=dict(s.overrides),
                    scratch=s.scratch, use_binary_file=s.use_binary_file, keep_binary=keep)


def stage_curate(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.curate import run_curation

    run: RunConfig = ctx.config["run"]
    c = run.curation
    sort_out = ctx.upstream_outputs["sort"]
    sorter_folder = resolve_output_path(ctx, sort_out, "sorter_folder")
    recording, _, _, pieces = rebuild_recording(ctx, return_pieces=True)
    gain = float(np.asarray(recording.get_channel_gains())[0])
    mode, binary = c.raw_metrics, None
    if mode == "binary":
        binary = resolve_output_path(ctx, sort_out, "binary") if sort_out.get("binary") else None
        if binary is None or not binary.is_file():
            log.warning("%s: sorter binary not available, writing a temporary copy for Bombcell",
                        ctx.well_id)
            mode, binary = "recording", None
    out = run_curation(sorter_folder, ctx.stage_folder("curate"),
                       recording=recording if mode == "recording" else None,
                       params_file=c.bombcell_params_file, raw_metrics=mode,
                       accepted_types=c.accepted_types, require_ks_good=c.require_ks_good,
                       binary_path=binary, gain_to_uv=gain,
                       spatial_decay_radius_um=c.spatial_decay_radius_um)
    out["raw_metrics_source"] = mode
    if binary is not None and not run.sorting.keep_binary:
        binary.unlink()
        out["binary_deleted"] = str(binary)
    if c.merge.enabled:
        out.update(_merge_accepted(ctx, pieces, out))
    elif c.duplicate_censor_ms:
        out["merges"] = {"groups": [], "removed": [], "duplicate_censor_ms": c.duplicate_censor_ms}
    return out


def _merge_accepted(ctx: StageContext, pieces, curate_out: dict[str, Any]) -> dict[str, Any]:
    """Merge the accepted units (deephys.acquisition.merge) and record the result in the unit
    table: ``merged_into`` (the unit a unit was merged into), ``redundant``, and ``accepted`` for
    the units that remain."""
    import pandas as pd

    from ..acquisition.analyze import filtered_concatenation
    from ..acquisition.curate import load_unit_types
    from ..acquisition.merge import find_merges, merge_columns
    from ..acquisition.sort import load_sorting

    run: RunConfig = ctx.config["run"]
    m = run.curation.merge
    types = load_unit_types(ctx.folder, curate_out)
    accepted = types.loc[types["accepted"].astype(bool), "unit_id"].astype(int).tolist()
    sorting = load_sorting(ctx.folder, ctx.upstream_outputs["sort"])
    merges = find_merges(sorting, filtered_concatenation(pieces, m.highpass_hz), accepted,
                         preset=m.preset, remove_redundant=m.remove_redundant,
                         duplicate_threshold=m.duplicate_threshold,
                         agreement_threshold=m.agreement_threshold, censor_ms=m.censor_ms,
                         duplicate_censor_ms=run.curation.duplicate_censor_ms,
                         max_spikes_per_unit=m.max_spikes_per_unit,
                         seed=int_seed(run.seed, ctx.well_id, "merge"))
    into, redundant = merge_columns(types["unit_id"], merges)
    types["merged_into"] = pd.array(into, dtype="Int64")
    types["redundant"] = redundant
    keep = types["merged_into"].isna().to_numpy() & ~types["redundant"].to_numpy()
    types["accepted"] = types["accepted"].astype(bool).to_numpy() & keep
    types.to_csv(ctx.folder / curate_out["unit_types_file"], sep="\t", index=False)
    return {"merges": merges, "n_accepted_before_merge": len(accepted),
            "n_accepted": int(types["accepted"].sum())}


def stage_analyze(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.analyze import run_analyze
    from ..acquisition.curate import load_unit_types
    from ..acquisition.merge import load_curated_sorting

    a = ctx.config["run"].analyze
    _, _, _, pieces = rebuild_recording(ctx, return_pieces=True)
    sort_out = ctx.upstream_outputs["sort"]
    sorting = load_curated_sorting(ctx.folder, ctx.upstream_outputs)
    types = load_unit_types(ctx.folder, ctx.upstream_outputs["curate"])
    unit_ids = types.loc[types["accepted"].astype(bool), "unit_id"].tolist()
    if not unit_ids:
        raise ValueError("No accepted units after curation")
    return run_analyze(pieces, sorting, ctx.stage_folder("analyze"), waveform_source=a.waveform_source,
                       sorter_folder=resolve_output_path(ctx, sort_out, "sorter_folder"),
                       highpass_hz=a.highpass_hz, max_spikes_per_unit=a.max_spikes_per_unit,
                       sparsity_radius_um=a.sparsity_radius_um,
                       seed=int_seed(ctx.config["run"].seed, ctx.well_id, "analyze"),
                       unit_ids=unit_ids, split_half_templates=split_halves(ctx.config["run"]))


def split_halves(run: RunConfig) -> bool:
    """Whether analyze writes half-recording templates (on whenever tracking is enabled)."""
    return bool(run.analyze.split_half_templates or run.tracking.enabled)


def _analyze_params(c) -> dict[str, Any]:
    run: RunConfig = c["run"]
    return {**run.analyze.model_dump(mode="json"), "split_half_templates": split_halves(run),
            "seed": run.seed}


def stage_split(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.merge import load_curated_sorting
    from ..acquisition.recording import SegmentTable
    from ..acquisition.split import run_split

    sorting = load_curated_sorting(ctx.folder, ctx.upstream_outputs)
    segments = SegmentTable.from_dict(ctx.upstream_outputs["prepare"]["segments"])
    windows = {int(k): [tuple(w) for w in v] for k, v in (ctx.params or {}).items()} or None
    return run_split(sorting, segments, ctx.stage_folder("split"), analysis_windows=windows)


def _params_file_identity(path: Path | None):
    """Identity of a Bombcell parameter file for the curate key: its parsed content only.

    Name, location, modification time and line endings do not count, so a fresh installation
    (the bundled ``mea`` file is rewritten on every install) or a copied project does not
    curate again.
    """
    if path is None:
        return None
    text = Path(path).read_text(encoding="utf-8")
    try:
        return {"content": stable_hash(json.loads(text), length=32)}
    except ValueError:
        return {"content": stable_hash(text.replace("\r\n", "\n"), length=32)}


def acquisition_stages() -> list[Stage]:
    """Stage definitions. ``config`` given to the executor is ``{"run": RunConfig, "well": info}``."""
    return [
        Stage("prepare", "2", stage_prepare,
              params=lambda c: {"bit_depth": c["run"].acquisition.bit_depth}),
        Stage("sort", "3", stage_sort, ("prepare",), resources="gpu", env="sorting",
              params=lambda c: {"external": c["well"].get("sorter_folder"),
                                "sorter": c["run"].sorting.sorter,
                                "preset": c["run"].sorting.preset,
                                "overrides": dict(c["run"].sorting.overrides),
                                "use_binary_file": c["run"].sorting.use_binary_file}),
        Stage("curate", "4", stage_curate, ("sort",), env="sorting", params=_curate_params),
        Stage("analyze", "1", stage_analyze, ("prepare", "sort", "curate"),
              params=_analyze_params),
        Stage("split", "2", stage_split, ("prepare", "sort", "curate"),
              params=lambda c: c["well"].get("analysis_windows") or {}),
    ]


def _curate_params(c) -> dict[str, Any]:
    cur = c["run"].curation
    out = {**cur.model_dump(mode="json", exclude={"bombcell_params"}),
           "bombcell_params": _params_file_identity(cur.bombcell_params_file)}
    if cur.merge.enabled:  # the merge samples spikes with the run seed
        out["merge_seed"] = c["run"].seed
    return out


# ---- existing sortings without raw data ---------------------------------------------------
_KEY_FILES = ("spike_times.npy", "spike_templates.npy", "spike_clusters.npy", "templates.npy",
              "whitening_mat_inv.npy", "amplitudes.npy", "params.py", "cluster_bc_unitType.tsv",
              "cluster_KSLabel.tsv")


def existing_well_id(folder: Path) -> str:
    """Last three path components above a trailing ``sorter_output``, prefixed by the nearest
    date folder above them (e.g. ``<date>/<plate>/Network/wellNNN``), so that the same well
    recorded on different days gets different IDs."""
    from ..acquisition.maxwell import _DATE_RE

    parts = list(folder.parts)
    if parts and parts[-1].lower() == "sorter_output":
        parts = parts[:-1]
    tail = parts[-3:]
    if not any(_DATE_RE.search(p) for p in tail):
        for p in reversed(parts[-6:-3]):
            if _DATE_RE.search(p):
                tail = [p, *tail]
                break
    return "_".join(_safe(p) for p in tail)


def _stream_from_path(folder: Path) -> str:
    """The ``wellNNN`` of the nearest path component that is or ends in one, else well000."""
    for part in reversed(folder.parts):
        m = re.search(r"(?:^|[_\-. ])(well\d+)$", part, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return "well000"


def plan_existing(path: str | Path, config: RunConfig,
                  metadata_path: str | Path | None = None) -> list[WellPlan]:
    """One plan per sorter folder at or below ``path``.

    Metadata rows match a sorting by its folder path (``file`` column, a glob) and its
    ``wellNNN`` folder; rows matching a split folder (``segment_N``, ``split_*``) apply to that
    segment. A ``segments`` column on the sorting's row ("0-600;1200-1800", seconds on the
    sorting's timeline) defines the segments explicitly.
    """
    from ..acquisition.existing import _SPLIT_NAME, _split_sort_key, find_sorter_folders
    from ..acquisition.metadata import _parse_analysis_windows

    table = None
    if metadata_path:
        from ..acquisition.metadata import MetadataTable

        table = MetadataTable.read(metadata_path)
    plans = []
    seen: list[tuple[str, str, None]] = []
    for folder in find_sorter_folders(path):
        stream = _stream_from_path(folder)
        meta = table.lookup(folder, stream) if table else None
        seen.append((str(folder), stream, None))
        segments_s = None
        if meta is not None and meta.extra.get("segments"):
            segments_s = [tuple(w) for w in _parse_analysis_windows(meta.extra["segments"])]
        identity = {f: file_identity(folder / f) for f in _KEY_FILES if (folder / f).is_file()}
        base = json.loads(meta.model_dump_json(exclude_none=True)) if meta is not None else {}
        windows: dict[int, list[tuple[float, float]]] = {}
        seg_meta: list[dict[str, Any]] = []
        splits = sorted((p for p in folder.iterdir() if p.is_dir() and _SPLIT_NAME.match(p.name)
                         and (p / "spike_times.npy").is_file()), key=_split_sort_key)
        if segments_s is None and splits:
            for i, sp in enumerate(splits):
                m = table.lookup(sp, stream) if table else None
                seen.append((str(sp), stream, None))
                entry = {**base, "folder": sp.name}
                if m is not None:
                    seg = json.loads(m.model_dump_json(exclude_none=True))
                    # The segment's extra columns add to the sorting's; an empty dict must not
                    # replace them.
                    extra = {**(base.get("extra") or {}), **(seg.pop("extra", None) or {})}
                    entry.update(seg)
                    if extra:
                        entry["extra"] = extra
                    if m.analysis_windows:
                        windows[i] = [tuple(w) for w in m.analysis_windows]
                seg_meta.append(entry)
        if meta is not None and meta.analysis_windows:
            n = len(segments_s) if segments_s is not None else max(len(splits), 1)
            for i in range(n):
                windows.setdefault(i, [tuple(w) for w in meta.analysis_windows])
        if not seg_meta:
            seg_meta = [base]
        plans.append(WellPlan(existing_well_id(folder), session=str(folder.parent), chip_id=None,
                              stream_id=stream,
                              inputs=[{"sorter_folder": str(folder), "identity": identity}],
                              analysis_windows=windows, metadata=seg_meta, workflow="existing",
                              segments_s=segments_s))
    if table:
        table.warn_unmatched(seen)
    ids = [p.well_id for p in plans]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Well IDs are not unique: {sorted(i for i in ids if ids.count(i) > 1)}")
    return plans


def _existing_info(ctx: StageContext):
    from ..acquisition.existing import inspect_sorter_folder

    return inspect_sorter_folder(Path(ctx.manifest.inputs[0]["sorter_folder"]))


def ex_stage_prepare(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.existing import find_segments

    info = _existing_info(ctx)
    windows = ctx.config["well"].get("segments_s")
    segments, source = find_segments(info, ctx.config["run"].existing.unit_key,
                                     [tuple(w) for w in windows] if windows else None)
    log.info("%s: %d segment(s) from %s", ctx.well_id, len(segments), source)
    return {"segments": segments.to_dict(), "segment_source": source,
            "sorter_folder_info": info.to_dict(), "n_channels": info.n_channels,
            "sampling_frequency": info.sampling_frequency}


def ex_stage_sort(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.existing import import_sorting

    return import_sorting(_existing_info(ctx), ctx.stage_folder("sort"),
                          ctx.config["run"].existing.unit_key)


def _unit_ids(ctx: StageContext) -> np.ndarray:
    from ..acquisition.sort import load_sorting

    return np.asarray(load_sorting(ctx.folder, ctx.upstream_outputs["sort"]).unit_ids, dtype=np.int64)


def ex_stage_curate(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.existing import existing_unit_types

    c = ctx.config["run"].curation
    return existing_unit_types(_existing_info(ctx), _unit_ids(ctx), ctx.stage_folder("curate"),
                               accepted_types=c.accepted_types, require_ks_good=c.require_ks_good,
                               unit_key=ctx.config["run"].existing.unit_key)


def ex_stage_analyze(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.curate import load_unit_types
    from ..acquisition.existing import existing_templates

    types = load_unit_types(ctx.folder, ctx.upstream_outputs["curate"])
    unit_ids = types.loc[types["accepted"].astype(bool), "unit_id"].to_numpy(dtype=np.int64)
    if unit_ids.size == 0:
        raise ValueError("No accepted units after curation")
    e = ctx.config["run"].existing
    return existing_templates(_existing_info(ctx), unit_ids, ctx.stage_folder("analyze"),
                              unit_key=e.unit_key, gain_to_uv=e.gain_to_uv)


def existing_stages() -> list[Stage]:
    """Stages for an existing sorting: the same names and outputs as for raw data."""
    curation = lambda c: c["run"].curation.model_dump(  # noqa: E731
        mode="json", include={"accepted_types", "require_ks_good"})
    return [
        Stage("prepare", "2", ex_stage_prepare,
              params=lambda c: {"unit_key": c["run"].existing.unit_key,
                                "segments_s": c["well"].get("segments_s")}),
        Stage("sort", "1", ex_stage_sort, ("prepare",),
              params=lambda c: {"unit_key": c["run"].existing.unit_key}),
        Stage("curate", "1", ex_stage_curate, ("sort",),
              params=lambda c: {**curation(c), "unit_key": c["run"].existing.unit_key}),
        Stage("analyze", "1", ex_stage_analyze, ("prepare", "sort", "curate"),
              params=lambda c: c["run"].existing.model_dump(mode="json")),
        Stage("split", "1", stage_split, ("prepare", "sort"),
              params=lambda c: c["well"].get("analysis_windows") or {}),
    ]


def stage_features(ctx: StageContext) -> dict[str, Any]:
    from ..features.compute import run_features

    run: RunConfig = ctx.config["run"]
    unit_key = run.existing.unit_key if ctx.config["well"].get("workflow") == "existing" else "clusters"
    return run_features(ctx.folder, ctx.upstream_outputs, list(run.features.families),
                        {k: dict(v) for k, v in run.features.params.items()}, unit_key=unit_key,
                        seed=int_seed(run.seed, ctx.well_id))


def _features_params(c) -> dict[str, Any]:
    from ..features.registry import family_params, versions

    f = c["run"].features
    names = list(f.families)
    return {"versions": versions(names),
            "params": {n: family_params(n, f.params.get(n)).model_dump(mode="json")
                       for n in names},
            "unit_key": c["run"].existing.unit_key, "seed": c["run"].seed}


def features_stage() -> Stage:
    return Stage("features", "2", stage_features, ("prepare", "sort", "curate", "analyze", "split"),
                 params=_features_params)


# ---- axon scans of the same wells (scans.enabled) ------------------------------------------
def stage_scan_sort(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.scans import run_scan_sort

    run: RunConfig = ctx.config["run"]
    return run_scan_sort(ctx.config["well"]["scan"], ctx.folder / "scan_sort", ctx.folder,
                         dict(run.scans.sorter_overrides))


def stage_scan_units(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.analyze import load_templates
    from ..acquisition.recording import get_electrode_ids
    from ..acquisition.scans import network_templates, run_scan_units

    run: RunConfig = ctx.config["run"]
    network = None
    if run.scans.network_regressors:
        recording, _, _ = rebuild_recording(ctx)
        network = network_templates(load_templates(ctx.folder, ctx.upstream_outputs["analyze"]),
                                    get_electrode_ids(recording), recording.get_sampling_frequency())
    sorter_output = resolve_output_path(ctx, ctx.upstream_outputs["scan_sort"], "sorter_output")
    return run_scan_units(sorter_output, ctx.folder / "scan_units", ctx.folder, run.scans, network)


def stage_match(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.analyze import load_templates
    from ..acquisition.recording import get_electrode_ids
    from ..acquisition.scans import load_scan_units, network_templates
    from ..axon.match import MatchParams, match_units

    run: RunConfig = ctx.config["run"]
    recording, _, _ = rebuild_recording(ctx)
    fs = recording.get_sampling_frequency()
    net = network_templates(load_templates(ctx.folder, ctx.upstream_outputs["analyze"]),
                            get_electrode_ids(recording), fs, max_trough_offset=10**6)
    units = load_scan_units(ctx.folder, ctx.upstream_outputs["scan_units"])
    network, scan, info = match_units(net.templates, net.electrodes, net.unit_ids, net.nbefore, units,
                                      fs, MatchParams(**run.scans.match))
    folder = ctx.stage_folder("match")
    network.to_parquet(folder / "network_matches.parquet", index=False)
    scan.to_parquet(folder / "scan_matches.parquet", index=False)
    with open(folder / "match_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, default=str)
    return {"network_matches": "match/network_matches.parquet",
            "scan_matches": "match/scan_matches.parquet", "threshold": info["threshold"],
            "counts": {str(k): int(v) for k, v in info["counts"].items()}}


def stage_axon_features(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.scans import load_scan_units
    import pandas as pd

    from ..axon.footprint import FOOTPRINT_VERSION, FootprintParams, footprint_features

    run: RunConfig = ctx.config["run"]
    params = FootprintParams(**run.scans.footprint)
    units = load_scan_units(ctx.folder, ctx.upstream_outputs["scan_units"])
    scan = footprint_features(units, params)
    null = footprint_features(units, params, null=True) if units.null_values is not None else None
    matches = pd.read_parquet(ctx.folder / ctx.upstream_outputs["match"]["network_matches"])
    matches = matches[["network_unit", "match_class", "scan_unit", "score"]].copy()
    matches["scan_unit"] = matches["scan_unit"].astype("Int64")
    network = matches.merge(scan.reset_index().astype({"scan_unit": "Int64"}), on="scan_unit", how="left")
    folder = ctx.stage_folder("axon_features")
    scan.reset_index().to_parquet(folder / "scan_features.parquet", index=False)
    network.to_parquet(folder / "unit_features.parquet", index=False)
    out = {"scan_features": "axon_features/scan_features.parquet",
           "unit_features": "axon_features/unit_features.parquet", "version": FOOTPRINT_VERSION,
           "n_scan_units": int(len(scan)),
           "n_with_signal": int((scan["AxonSignalElectrodes"] > 0).sum()),
           "n_with_velocity": int(scan["AxonConductionVelocity"].notna().sum())}
    if null is not None:
        null.reset_index().to_parquet(folder / "scan_features_null.parquet", index=False)
        out["scan_features_null"] = "axon_features/scan_features_null.parquet"
        out["null_signal_electrodes_median"] = float(null["AxonSignalElectrodes"].median())
    return out


def _scan_params(c, *exclude: str) -> dict[str, Any]:
    from ..acquisition.scans import axon_tracking_identity

    scan = c["well"].get("scan") or {}
    return {"scan": {k: scan.get(k) for k in ("path", "stream_id", "identity")},
            "settings": c["run"].scans.model_dump(mode="json", exclude={"enabled", "pairing", *exclude}),
            "axon_tracking": axon_tracking_identity()}


def _axon_features_params(c) -> dict[str, Any]:
    from ..axon.footprint import FOOTPRINT_VERSION, FootprintParams
    from ..axon.tree import tree_params_identity

    params = FootprintParams(**c["run"].scans.footprint)
    out = {"version": FOOTPRINT_VERSION, "footprint": {k: v for k, v in params.__dict__.items() if k != "tree"}}
    if params.velocity == "tree":
        out["tree"] = tree_params_identity(params.tree)
    return out


def scan_stages() -> list[Stage]:
    """Sorting and unit footprints of the well's axon scan (``WellPlan.scan``)."""
    extraction = ("qc", "templates", "network_regressors", "network_exclusion_um", "sparse_z",
                  "sparse_null_share", "ring_um", "keep_grids")
    return [
        Stage("scan_sort", "1", stage_scan_sort, (), resources="gpu", env="sorting",
              params=lambda c: _scan_params(c, *extraction, "match", "footprint"), branch="scan"),
        Stage("scan_units", "1", stage_scan_units, ("scan_sort", "prepare", "analyze"),
              params=lambda c: _scan_params(c, "sorter_overrides", "match", "footprint"),
              branch="scan"),
        Stage("match", "1", stage_match, ("prepare", "analyze", "scan_units"),
              params=lambda c: {"match": dict(c["run"].scans.match)}, branch="scan"),
        Stage("axon_features", "1", stage_axon_features, ("scan_units", "match"),
              params=_axon_features_params, branch="scan"),
    ]


def get_stages(workflow: str = "raw", scans: bool = False) -> list[Stage]:
    """Stages of a workflow; ``scans`` adds the axon scan stages (raw workflow only)."""
    if workflow == "raw":
        return acquisition_stages() + [features_stage()] + (scan_stages() if scans else [])
    if workflow == "existing":
        return existing_stages() + [features_stage()]
    raise ValueError(f"Unknown workflow {workflow!r}")


def stages_for(well_info: dict[str, Any]) -> list[Stage]:
    """Stages of one well from its manifest ``well`` info (``WellPlan.info()``)."""
    return get_stages(well_info.get("workflow", "raw"), scans=bool(well_info.get("scan")))
