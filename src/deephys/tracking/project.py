"""Project-level unit tracking: the ``track`` step over the wells of a project (experimental).

Wells form a track group by chip (chip ID, else wellplate ID) and stream, or by the metadata
column ``track_group``; within a group the sessions are ordered by recording start. Every
selected pair of sessions is compared on the electrodes the two share by template matching
(:mod:`deephys.tracking.template`), and the accepted pairs are joined into tracks. Outputs per
group go to ``<project>/tracks/<group_id>/``:

- ``tracks.parquet``: one row per unit and session with ``track_id`` (``<group>:<n>``) and the
  number of sessions its track spans;
- ``matches.parquet``: candidate unit pairs of every compared session pair with their template
  score and whether they were matched;
- ``summary.json``: per session pair the units compared, matches, threshold, electrode overlap
  and density;
- ``track.json``: the step's own manifest (status, cache key, members, versions).

A group reruns when a member's analyze stage or the tracking parameters change.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..pipeline.hashing import stable_hash
from .halves import load_halves
from .template import TEMPLATE_VERSION, assign_ids, match_pair, template_params

if TYPE_CHECKING:  # the configuration schema validates tracking settings with this package
    from ..config.schema import RunConfig

log = logging.getLogger(__name__)

TRACK_MANIFEST = "track.json"
OUTPUT_VERSION = "1"
GRID_COLUMNS, PITCH_UM = 220, 17.5  # MaxOne / MaxTwo electrode grid


# ---- sessions and groups -----------------------------------------------------------------
@dataclass
class TrackSession:
    """One well (one jointly sorted session of one chip and well) as a tracking member."""

    well_id: str
    group_id: str
    folder: Path | None = None
    start_time: str | None = None
    div: int | None = None
    sort_start_s: float = 0.0
    analyze_key: str | None = None
    halves_file: Path | None = None
    electrode_ids: np.ndarray | None = None
    problem: str | None = None  # why it cannot be tracked now (None: ready)

    @property
    def order_key(self) -> tuple:
        return (self.start_time or "", self.sort_start_s, self.well_id)


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "-", s).strip("-") or "none"


def group_of(info: dict[str, Any]) -> str | None:
    """Track group of a well from its ``WellPlan.info()``: the metadata ``track_group`` (all
    segments must agree), else chip and stream; None without a chip identity."""
    values = {m.get("track_group") for m in (info.get("metadata") or []) if m.get("track_group")}
    if len(values) > 1:
        raise ValueError(f"{info.get('well_id')}: segments give different track groups {sorted(values)}")
    if values:
        return _safe(values.pop())
    if not info.get("chip_id"):
        return None
    return f"{_safe(str(info['chip_id']))}_{_safe(str(info.get('stream_id')))}"


def _first_meta(info: dict[str, Any]) -> dict[str, Any]:
    meta = info.get("metadata") or [{}]
    return meta[0] or {}


def session_from_plan(plan) -> TrackSession | None:
    """A planned well (``WellPlan``) as a tracking member, with its electrode layout."""
    info = plan.info()
    group = group_of(info)
    if group is None or info.get("workflow") != "raw":
        return None
    meta = _first_meta(info)
    window = plan.inputs[0].get("sort_window") or [None]
    electrodes = None
    try:
        from ..acquisition.maxwell import electrode_ids_of

        sets = [electrode_ids_of(i["path"], i["stream_id"], i.get("rec_name")) for i in plan.inputs]
        if all(s is not None for s in sets):
            electrodes = sets[0]
            for s in sets[1:]:
                electrodes = np.intersect1d(electrodes, s)
    except (OSError, KeyError) as err:
        log.debug("%s: no layout (%s)", plan.well_id, err)
    return TrackSession(plan.well_id, group, start_time=meta.get("start_time"), div=meta.get("div"),
                        sort_start_s=float(window[0] or 0.0), electrode_ids=electrodes)


def collect_sessions(root: str | Path) -> tuple[list[TrackSession], list[str]]:
    """Tracking members from the well manifests under ``root/wells``.

    Returns the members (with ``problem`` set when a member is not ready, e.g. its analyze
    stage is not done or has no half-recording templates) and the wells left out entirely
    (imported sortings, which have no raw data for half-recording templates, and wells
    without a chip identity).
    """
    root = Path(root)
    sessions, left_out = [], []
    for path in sorted((root / "wells").glob("*/manifest.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        info = m.get("config", {}).get("well", {}) or {}
        well_id = m["well_id"]
        if info.get("workflow", "raw") != "raw":
            left_out.append(f"{well_id} (imported sorting: no half-recording templates)")
            continue
        group = group_of({**info, "well_id": well_id})
        if group is None:
            left_out.append(f"{well_id} (no chip ID)")
            continue
        meta = _first_meta(info)
        inputs = m.get("inputs") or [{}]
        window = inputs[0].get("sort_window") or [None]
        s = TrackSession(well_id, group, folder=path.parent, start_time=meta.get("start_time"),
                         div=meta.get("div"), sort_start_s=float(window[0] or 0.0))
        analyze = m.get("stages", {}).get("analyze")
        if analyze is None or analyze.get("status") != "done":
            s.problem = "analyze not done"
        elif not analyze.get("outputs", {}).get("halves_file"):
            s.problem = "no half-recording templates (rerun analyze with tracking.enabled)"
        elif any(m["stages"].get(d, {}).get("status") != "done" for d in ("prepare", "sort", "curate")):
            s.problem = "an upstream stage of analyze is not done"
        else:
            s.analyze_key = analyze.get("key")
            s.halves_file = path.parent / analyze["outputs"]["halves_file"]
            if not s.halves_file.is_file():
                s.problem = f"{s.halves_file} missing"
            else:
                with np.load(s.halves_file, allow_pickle=False) as z:
                    s.electrode_ids = np.asarray(z["electrode_ids"])
        sessions.append(s)
    return sessions, left_out


def groups_of(sessions: list[TrackSession]) -> dict[str, list[TrackSession]]:
    """Sessions per group, in recording order."""
    out: dict[str, list[TrackSession]] = {}
    for s in sessions:
        out.setdefault(s.group_id, []).append(s)
    return {g: sorted(v, key=lambda s: s.order_key) for g, v in sorted(out.items())}


def _time(s: TrackSession) -> _dt.datetime | None:
    try:
        return _dt.datetime.fromisoformat(s.start_time) if s.start_time else None
    except ValueError:
        return None


def gap_days(a: TrackSession, b: TrackSession) -> float | None:
    ta, tb = _time(a), _time(b)
    return None if ta is None or tb is None else abs((tb - ta).total_seconds()) / 86400.0


def select_pairs(members: list[TrackSession], config: RunConfig) -> list[tuple[int, int]]:
    """Index pairs (i < j, in recording order) to compare."""
    t = config.tracking
    n = len(members)
    pairs = [(i, i + 1) for i in range(n - 1)] if t.pairs == "adjacent" else \
        [(i, j) for i in range(n) for j in range(i + 1, n)]
    if t.max_gap_days is not None:
        pairs = [(i, j) for i, j in pairs
                 if (g := gap_days(members[i], members[j])) is None or g <= t.max_gap_days]
    return pairs


def electrode_xy(electrode_ids: np.ndarray) -> np.ndarray:
    """Positions (µm) of MaxWell electrode IDs."""
    e = np.asarray(electrode_ids, dtype=np.int64)
    return np.column_stack([(e % GRID_COLUMNS) * PITCH_UM, (e // GRID_COLUMNS) * PITCH_UM])


def layout_overlap(a: np.ndarray | None, b: np.ndarray | None, radius_um: float) -> dict[str, Any]:
    """Shared electrodes of two layouts, their share of the smaller layout, and the median
    number of shared electrodes within ``radius_um`` of a shared electrode (an estimate of the
    density guard before units are known)."""
    if a is None or b is None:
        return {"common": None, "overlap": None, "density": None}
    common = np.intersect1d(a, b)
    out: dict[str, Any] = {"common": int(common.size),
                           "overlap": float(common.size / max(min(a.size, b.size), 1)),
                           "density": None}
    if common.size:
        xy = electrode_xy(common)
        d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
        out["density"] = float(np.median((d <= radius_um + 1e-6).sum(axis=1)))
    return out


def describe_groups(sessions: list[TrackSession], config: RunConfig) -> list[str]:
    """Lines describing the track groups: session order, gaps and pairwise electrode overlap."""
    t = config.tracking
    lines = []
    for gid, members in groups_of(sessions).items():
        lines.append(f"track group {gid}: {len(members)} session(s)")
        for k, s in enumerate(members):
            extra = f"\tDIV {s.div}" if s.div is not None else ""
            problem = f"\t[{s.problem}]" if s.problem else ""
            lines.append(f"  {k}\t{s.well_id}\t{s.start_time or 'no start time'}{extra}{problem}")
        for i, j in select_pairs(members, config):
            a, b = members[i], members[j]
            ov = layout_overlap(a.electrode_ids, b.electrode_ids, t.channel_radius_um)
            gap = gap_days(a, b)
            text = f"  pair {i}-{j}"
            if gap is not None:
                text += f"\tgap {gap:.2f} d"
            if ov["common"] is None:
                text += "\telectrode layout unknown"
            else:
                text += f"\t{ov['common']} shared electrodes ({100 * ov['overlap']:.0f} %)"
                if ov["density"] is not None:
                    text += f", median {ov['density']:g} within {t.channel_radius_um:g} um"
                    if ov["density"] < t.min_shared_electrodes:
                        text += f" < {t.min_shared_electrodes:g}: too sparse, " + \
                                ("refused" if t.density_action == "refuse" else "flagged")
                if ov["overlap"] < t.min_electrode_overlap:
                    text += "\tlow overlap"
            lines.append(text)
    return lines


# ---- keys and the step's manifest -------------------------------------------------------
def group_key(members: list[TrackSession], config: RunConfig) -> str:
    return stable_hash({"members": [[s.well_id, s.analyze_key] for s in members],
                        "tracking": config.tracking.model_dump(mode="json", exclude={"enabled"}),
                        "template": TEMPLATE_VERSION, "output": OUTPUT_VERSION}, length=32)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def load_track_manifest(folder: Path) -> dict[str, Any] | None:
    p = folder / TRACK_MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


@dataclass
class GroupResult:
    group_id: str
    status: str  # "done", "current", "incomplete", "single", "failed"
    detail: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)


# ---- running -----------------------------------------------------------------------------
def run_tracking(root: str | Path, config: RunConfig, groups: list[str] | None = None,
                 force: bool = False) -> dict[str, GroupResult]:
    """Run the track step for every group of the project (or only ``groups``)."""
    root = Path(root)
    sessions, left_out = collect_sessions(root)
    for w in left_out:
        log.info("not tracked: %s", w)
    by_group = groups_of(sessions)
    if groups is not None:
        unknown = set(groups) - set(by_group)
        if unknown:
            raise ValueError(f"Unknown track groups {sorted(unknown)}; known: {sorted(by_group)}")
        by_group = {g: by_group[g] for g in groups}
    if by_group:
        log.warning("Unit tracking is experimental: validated on sessions cut from one "
                    "recording, not yet across days")
    results = {}
    for gid, members in by_group.items():
        folder = root / "tracks" / gid
        if len(members) < 2:
            results[gid] = GroupResult(gid, "single", "one session, nothing to track")
            continue
        waiting = [f"{s.well_id} ({s.problem})" for s in members if s.problem]
        if waiting:
            results[gid] = GroupResult(gid, "incomplete", "; ".join(waiting))
            log.warning("track group %s waits for: %s", gid, "; ".join(waiting))
            continue
        key = group_key(members, config)
        old = load_track_manifest(folder)
        if not force and old is not None and old.get("key") == key and old.get("status") == "done" \
                and all((folder / f).is_file() for f in old.get("outputs", {}).values()):
            results[gid] = GroupResult(gid, "current", outputs=old["outputs"])
            log.info("track group %s is current, skipped", gid)
            continue
        results[gid] = run_group(folder, gid, members, config, key)
    return results


def run_group(folder: Path, gid: str, members: list[TrackSession], config: RunConfig,
              key: str) -> GroupResult:
    """The pairwise template matches of one group, then its outputs."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"group_id": gid, "key": key, "status": "running", "started": _now(),
                "finished": None, "error": None, "outputs": {},
                "members": [{"well_id": s.well_id, "analyze_key": s.analyze_key,
                             "start_time": s.start_time, "div": s.div} for s in members],
                "versions": {"template": TEMPLATE_VERSION, "output": OUTPUT_VERSION}}
    _write_json(folder / TRACK_MANIFEST, manifest)
    pairs = select_pairs(members, config)
    try:
        results = run_template_pairs(members, pairs, config)
        outputs = write_outputs(folder, gid, members, pairs, results, config)
    except Exception as err:  # recorded in the group's manifest; other groups go on
        manifest.update(status="failed", finished=_now(), error=f"{type(err).__name__}: {err}")
        _write_json(folder / TRACK_MANIFEST, manifest)
        log.error("track group %s failed: %s", gid, err)
        return GroupResult(gid, "failed", manifest["error"])
    manifest.update(status="done", finished=_now(), outputs=outputs)
    _write_json(folder / TRACK_MANIFEST, manifest)
    log.info("track group %s done", gid)
    return GroupResult(gid, "done", outputs=outputs)


def run_template_pairs(members: list[TrackSession], pairs: list[tuple[int, int]],
                       config: RunConfig) -> list[dict[str, Any]]:
    """Template matches (:mod:`deephys.tracking.template`) of every selected session pair."""
    t = config.tracking
    params = template_params(t.template)
    uses = Counter(k for pair in pairs for k in pair)
    cache: dict[int, dict] = {}

    def load(k):
        if k not in cache:
            cache[k] = load_halves(members[k].halves_file, members[k].well_id)
        s = cache[k]
        uses[k] -= 1
        if uses[k] <= 0:
            cache.pop(k)
        return s

    out = []
    for i, j in pairs:
        res = match_pair(load(i), load(j), params, t.min_spikes_per_half, t.channel_radius_um,
                         t.min_shared_electrodes, t.density_action)
        log.info("template %s__%s: %s%s", members[i].well_id, members[j].well_id, res["status"],
                 f" ({res['reason']})" if res["reason"] else
                 f", {res['info']['matches']} matches (threshold {res['info']['threshold']:.3f})")
        out.append(res)
    return out


# ---- outputs -----------------------------------------------------------------------------
def _halves_info(s: TrackSession) -> pd.DataFrame:
    with np.load(s.halves_file, allow_pickle=False) as z:
        ids = np.asarray(z["unit_ids"]).astype(np.int64)
        n_spikes = np.asarray(z["n_spikes"])
    return pd.DataFrame({"well_id": s.well_id, "unit_id": ids,
                         "spikes_half_min": n_spikes.min(axis=1) if ids.size else []})


def write_outputs(folder: Path, gid: str, members: list[TrackSession], pairs: list[tuple[int, int]],
                  results: list[dict[str, Any]], config: RunConfig) -> dict[str, str]:
    t = config.tracking
    order = {s.well_id: k for k, s in enumerate(members)}

    # tracks: every accepted unit of every member
    units = pd.concat([_halves_info(s) for s in members], ignore_index=True)
    units["session"] = units["well_id"].map(order).astype(int)
    compared = set()
    for (i, j), res in zip(pairs, results):
        for k, ids in zip((i, j), res["compared"]):
            compared |= {(members[k].well_id, int(u)) for u in ids}
    units["on_common_set"] = [(w, int(u)) in compared for w, u in zip(units.well_id, units.unit_id)]
    units["halves_ok"] = units["spikes_half_min"] >= t.min_spikes_per_half
    units["track_group"] = gid
    frames = []
    for (i, j), res in zip(pairs, results):
        c = res["candidates"].copy()
        c.insert(0, "well_id_1", members[i].well_id)
        c.insert(2, "well_id_2", members[j].well_id)
        frames.append(c.astype({"unit_id_1": np.int64, "unit_id_2": np.int64,
                                "template_match": bool}))
    accepted = [(r.well_id_1, r.unit_id_1, r.well_id_2, r.unit_id_2, r.template_score)
                for f in frames for r in f[f.template_match].itertuples()]
    ids = assign_ids(list(zip(units.well_id, units.unit_id.astype(int))), accepted)
    units["track_id"] = [f"{gid}:{ids[(w, int(u))]}" for w, u in zip(units.well_id, units.unit_id)]
    units["n_sessions"] = units.groupby("track_id")["session"].transform("nunique").astype(int)
    units["start_time"] = units["well_id"].map({s.well_id: s.start_time for s in members})
    units["div"] = pd.array(units["well_id"].map({s.well_id: s.div for s in members}), dtype="Int64")
    cols = ["track_group", "track_id", "well_id", "unit_id", "session", "start_time", "div",
            "n_sessions", "on_common_set", "halves_ok"]
    tracks = units[cols].sort_values(["session", "unit_id"]).reset_index(drop=True)
    tracks.to_parquet(folder / "tracks.parquet", index=False)

    # matches and the per-pair summary
    keys = ["well_id_1", "unit_id_1", "well_id_2", "unit_id_2"]
    matches = pd.concat(frames, ignore_index=True) if frames else \
        pd.DataFrame(columns=keys + ["template_score", "template_match"])
    matches["template_match"] = matches["template_match"].astype(bool)
    matches.insert(0, "track_group", gid)
    track_of = dict(zip(zip(tracks.well_id, tracks.unit_id), tracks.track_id))
    matches["same_track"] = [track_of.get((a, int(b))) == track_of.get((c, int(d)))
                             for a, b, c, d in zip(*(matches[k] for k in keys))]
    matches.to_parquet(folder / "matches.parquet", index=False)

    pair_summary = []
    for (i, j), res in zip(pairs, results):
        info = res["info"]
        entry = {"session_a": members[i].well_id, "session_b": members[j].well_id,
                 "gap_days": gap_days(members[i], members[j]), "status": res["status"],
                 "reason": res["reason"], **info}
        if info.get("n_common_electrodes") is not None and info.get("n_electrodes"):
            entry["electrode_overlap"] = info["n_common_electrodes"] / max(min(info["n_electrodes"]), 1)
            if entry["electrode_overlap"] < t.min_electrode_overlap:
                log.warning("track group %s: %s and %s share only %.0f %% of the smaller layout",
                            gid, entry["session_a"], entry["session_b"],
                            100 * entry["electrode_overlap"])
        pair_summary.append(entry)

    n = tracks.groupby("track_id")["session"].nunique()
    summary = {
        "group_id": gid,
        "sessions": [{"well_id": s.well_id, "start_time": s.start_time, "div": s.div,
                      "units": int((tracks.well_id == s.well_id).sum()),
                      "units_compared": int(((tracks.well_id == s.well_id) & tracks.on_common_set).sum()),
                      "units_tracked": int(((tracks.well_id == s.well_id) & (tracks.n_sessions > 1)).sum())}
                     for s in members],
        "pairs": pair_summary,
        "tracks": {"n": int(n.size), "by_n_sessions": {str(int(k)): int(v)
                                                       for k, v in n.value_counts().sort_index().items()}},
        "template_params": template_params(t.template).__dict__,
    }
    _write_json(folder / "summary.json", summary)
    return {"tracks": "tracks.parquet", "matches": "matches.parquet", "summary": "summary.json"}


# ---- reading -----------------------------------------------------------------------------
def load_tracks(root: str | Path) -> pd.DataFrame:
    """``tracks.parquet`` of every finished group of the project, concatenated."""
    frames = []
    for path in sorted(Path(root).glob(f"tracks/*/{TRACK_MANIFEST}")):
        m = json.loads(path.read_text(encoding="utf-8"))
        out = m.get("outputs", {})
        if m.get("status") == "done" and out.get("tracks"):
            frames.append(pd.read_parquet(path.parent / out["tracks"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
