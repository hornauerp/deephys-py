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
from .manifest import file_identity
from .rng import int_seed
from .stages import Stage, StageContext

log = logging.getLogger(__name__)

STAGE_ORDER = ("prepare", "sort", "curate", "analyze", "split")
SORTING_ENV_STAGES = frozenset({"sort", "curate"})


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

    def info(self) -> dict[str, Any]:
        return {"well_id": self.well_id, "session": self.session, "chip_id": self.chip_id,
                "stream_id": self.stream_id,
                "analysis_windows": {str(k): [list(w) for w in v]
                                     for k, v in self.analysis_windows.items()},
                "metadata": self.metadata}


def _safe(s: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "-", s or "none").strip("-") or "none"


def make_well_id(session: str, chip_id: str | None, stream_id: str) -> str:
    return f"{_safe(Path(session).name)}_{_safe(chip_id)}_{_safe(stream_id)}"


def plan_wells(raw_path: str | Path, config: RunConfig,
               metadata_path: str | Path | None = None) -> list[WellPlan]:
    """Discover raw files and group their network wells into wells to sort.

    Files of one chip and well within a session are concatenated in recording-time order.
    A metadata ``experiment`` column overrides the grouping and ``order`` the order.
    """
    from ..acquisition.maxwell import discover, group_sessions, read_h5_metadata

    files = discover(raw_path)
    table = None
    if metadata_path:
        from ..acquisition.metadata import MetadataTable, div

        table = MetadataTable.read(metadata_path)
    groups: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for pos, exp in enumerate(group_sessions(files, config.acquisition.session_level)):
        for i, raw in enumerate(exp.files):
            well = raw.well(exp.stream_id)
            rec_name = well.rec_names[0]
            h5 = read_h5_metadata(raw.path, exp.stream_id, rec_name)
            meta = table.lookup(raw.path, exp.stream_id, h5.get("chip_id")) if table else None
            if meta is not None and meta.experiment:
                key = ("override", meta.experiment, exp.stream_id)
                session, chip = meta.experiment, exp.chip_id
            else:
                key = ("auto", exp.session, exp.chip_id, exp.stream_id)
                session, chip = exp.session, exp.chip_id
            order = (meta.order if meta is not None and meta.order is not None else 10**9, pos, i)
            groups.setdefault(key, []).append((order, session, chip, raw, rec_name, h5, meta))

    plans = []
    for key, members in groups.items():
        members.sort(key=lambda m: m[0])
        _, session, chip, *_ = members[0]
        stream_id = key[-1]
        inputs, windows, seg_meta = [], {}, []
        for seg, (_, _, _, raw, rec_name, h5, meta) in enumerate(members):
            inputs.append({
                "path": str(Path(raw.path).resolve()),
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
        plans.append(WellPlan(make_well_id(session, chip, stream_id), session, chip, stream_id,
                              inputs, windows, seg_meta))
    ids = [p.well_id for p in plans]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Well IDs are not unique: {sorted(i for i in ids if ids.count(i) > 1)}")
    return sorted(plans, key=lambda p: p.well_id)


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
    recording, _, _ = rebuild_recording(ctx)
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
                       params_file=c.bombcell_params, raw_metrics=mode,
                       accepted_types=c.accepted_types, require_ks_good=c.require_ks_good,
                       binary_path=binary, gain_to_uv=gain)
    out["raw_metrics_source"] = mode
    if binary is not None and not run.sorting.keep_binary:
        binary.unlink()
        out["binary_deleted"] = str(binary)
    return out


def stage_analyze(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.analyze import run_analyze
    from ..acquisition.curate import load_unit_types
    from ..acquisition.sort import load_sorting

    a = ctx.config["run"].analyze
    _, _, _, pieces = rebuild_recording(ctx, return_pieces=True)
    sort_out = ctx.upstream_outputs["sort"]
    sorting = load_sorting(ctx.folder, sort_out)
    types = load_unit_types(ctx.folder, ctx.upstream_outputs["curate"])
    unit_ids = types.loc[types["accepted"].astype(bool), "unit_id"].tolist()
    if not unit_ids:
        raise ValueError("No accepted units after curation")
    return run_analyze(pieces, sorting, ctx.stage_folder("analyze"), waveform_source=a.waveform_source,
                       sorter_folder=resolve_output_path(ctx, sort_out, "sorter_folder"),
                       highpass_hz=a.highpass_hz, max_spikes_per_unit=a.max_spikes_per_unit,
                       sparsity_radius_um=a.sparsity_radius_um,
                       seed=int_seed(ctx.config["run"].seed, ctx.well_id, "analyze"),
                       unit_ids=unit_ids)


def stage_split(ctx: StageContext) -> dict[str, Any]:
    from ..acquisition.recording import SegmentTable
    from ..acquisition.sort import load_sorting
    from ..acquisition.split import run_split

    sorting = load_sorting(ctx.folder, ctx.upstream_outputs["sort"])
    segments = SegmentTable.from_dict(ctx.upstream_outputs["prepare"]["segments"])
    windows = {int(k): [tuple(w) for w in v] for k, v in (ctx.params or {}).items()} or None
    return run_split(sorting, segments, ctx.stage_folder("split"), analysis_windows=windows)


STAGE_FUNCTIONS = {"prepare": stage_prepare, "sort": stage_sort, "curate": stage_curate,
                   "analyze": stage_analyze, "split": stage_split}


def _params_file_identity(path: Path | None):
    return None if path is None else file_identity(path, content_hash=True)


def acquisition_stages() -> list[Stage]:
    """Stage definitions. ``config`` given to the executor is ``{"run": RunConfig, "well": info}``."""
    return [
        Stage("prepare", "1", stage_prepare,
              params=lambda c: {"bit_depth": c["run"].acquisition.bit_depth}),
        Stage("sort", "1", stage_sort, ("prepare",), resources="gpu",
              params=lambda c: {"external": c["well"].get("sorter_folder"),
                                "sorter": c["run"].sorting.sorter,
                                "preset": c["run"].sorting.preset,
                                "overrides": dict(c["run"].sorting.overrides),
                                "use_binary_file": c["run"].sorting.use_binary_file}),
        Stage("curate", "1", stage_curate, ("sort",),
              params=lambda c: {**c["run"].curation.model_dump(mode="json", exclude={"bombcell_params"}),
                                "bombcell_params": _params_file_identity(c["run"].curation.bombcell_params)}),
        Stage("analyze", "1", stage_analyze, ("prepare", "sort", "curate"),
              params=lambda c: {**c["run"].analyze.model_dump(mode="json"), "seed": c["run"].seed}),
        Stage("split", "1", stage_split, ("prepare", "sort"),
              params=lambda c: c["well"].get("analysis_windows") or {}),
    ]
