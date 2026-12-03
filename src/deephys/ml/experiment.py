"""Experiment tables: the features of all wells of a project with their metadata.

``Experiment.from_project(root)`` collects every well whose features stage is done. A
*recording* is one split piece (well, segment, analysis window); a *culture* is the set of
recordings that share identity keys (default ``chip_id`` and ``plating_date``), because
recordings of one culture share their neurons and must stay in one cross-validation fold.

Tables:
- ``units``: one row per (recording, unit) with unit features and metadata.
- ``recordings``: one row per recording with network features and metadata, optionally with
  per-recording summaries (median, mean) of unit features.
- culture level (:meth:`Experiment.matrix` with ``level="culture"``): one row per culture, the
  recording features at each value of a grouping variable (e.g. DIV) side by side (MATLAB
  ``FeatureStore.cultureMatrix``).

``features`` arguments take column names or feature-family names (e.g. ``"bursts"``), as
recorded by the features stage.

With ``tracks=True`` (after ``deephys track``), the unit table gets ``track_id`` (the same
neuron across sessions of a track group) and ``track_n_sessions`` (sessions the track spans);
units without a track result keep missing values.

Wells with an axon scan (``scans.enabled``) add the footprint features of their matched scan
units to the unit table (family ``axon_footprint``, plus the match columns ``axon_*`` and the
scan QC columns ``Scan*``, which are not features). ``axon=`` (:meth:`Experiment.select_axon`)
keeps only units with axon features in every table derived from the experiment; network
features stay those of all units.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..axon.footprint import FOOTPRINT_COLUMNS, QC_COLUMNS, SCAN_SOMA_COLUMNS

log = logging.getLogger(__name__)

KEY_COLUMNS = ("recording_id", "well_id", "segment_index", "window_index")
# unit columns that describe a unit but are not features (kept out of feature matrices)
TRACK_COLUMNS = ("track_id", "track_n_sessions")
NON_FEATURE_COLUMNS = ("x_um", "y_um", *TRACK_COLUMNS)
AXON_MATCH_COLUMNS = {"network_unit": "unit_id", "match_class": "axon_match_class",
                      "scan_unit": "axon_scan_unit", "score": "axon_match_score"}
AXON_SUFFIX = "@axon"  # unit summaries of an axon selection
_META_EXCLUDE = {"analysis_windows", "sort_window", "segments", "extra"}


def _flatten_meta(entry: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in entry.items():
        if k in _META_EXCLUDE:
            continue
        if k == "extra" or isinstance(v, dict):
            out.update({kk: vv for kk, vv in (v or {}).items() if not isinstance(vv, (dict, list))})
        elif not isinstance(v, list):
            out[k] = v
    for k, v in (entry.get("extra") or {}).items():
        if not isinstance(v, (dict, list)) and k not in out and k not in _META_EXCLUDE:
            out[k] = v
    return out


@dataclass
class Experiment:
    units: pd.DataFrame
    recordings: pd.DataFrame
    metadata_columns: list[str] = field(default_factory=list)
    # family -> {"unit": [...], "network": [...]}: the columns each feature family wrote
    feature_groups: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    root: Path | None = None  # project folder (set by ``from_project``)
    # "all" or the axon selection the units were restricted to (select_axon)
    axon_selection: str | tuple[str, ...] = "all"
    # per recording: units before / after the axon selection
    axon_counts: pd.DataFrame | None = None

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def from_project(cls, root: str | Path, wells: Iterable[str] | None = None,
                     axon: str | Sequence[str] = "all", tracks: bool = False,
                     **axon_kwargs) -> Experiment:
        """Collect the features of the wells under ``root/wells`` (all, or ``wells``).

        ``axon``: unit selection by axon features (:meth:`select_axon`, with ``axon_kwargs``).
        ``tracks``: add ``track_id`` and ``track_n_sessions`` from ``deephys track``.
        """
        root = Path(root)
        wanted = set(wells) if wells is not None else None
        unit_frames, rec_frames, meta_cols = [], [], set()
        groups: dict[str, dict[str, list[str]]] = {}
        skipped, stale = [], []
        for manifest_path in sorted((root / "wells").glob("*/manifest.json")):
            folder = manifest_path.parent
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            well_id = m["well_id"]
            if wanted is not None and well_id not in wanted:
                continue
            stages = m.get("stages", {})
            feat = stages.get("features", {})
            if feat.get("status") != "done" or not feat.get("outputs", {}).get("network_file"):
                skipped.append(well_id)
                continue
            if any(s.get("status") != "done" for name, s in stages.items() if name != "features"):
                stale.append(well_id)  # an earlier stage failed after these features were made
            out = feat["outputs"]
            for fam, cols in (out.get("columns") or {}).items():
                g = groups.setdefault(fam, {"unit": [], "network": []})
                for lvl in ("unit", "network"):
                    g[lvl] += [c for c in cols.get(lvl, []) if c not in g[lvl]]
            info = m.get("config", {}).get("well", {})
            seg_meta = info.get("metadata") or []
            well_cols = {"well_id": well_id, "session": info.get("session"),
                         "chip_id": info.get("chip_id"), "stream_id": info.get("stream_id")}
            net = pd.read_parquet(folder / out["network_file"])
            units = pd.read_parquet(folder / out["units_file"]) if out.get("units_file") else None
            axon_table = _axon_unit_features(folder, stages.get("axon_features", {}))
            if axon_table is not None and units is not None and not units.empty:
                units = units.merge(axon_table, on="unit_id", how="left")
                g = groups.setdefault("axon_footprint", {"unit": [], "network": []})
                g["unit"] += [c for c in FOOTPRINT_COLUMNS if c in axon_table.columns and c not in g["unit"]]
            meta_rows = []
            for seg in sorted(net["segment_index"].unique()):
                entry = seg_meta[seg] if seg < len(seg_meta) else (seg_meta[0] if len(seg_meta) == 1 else {})
                flat = _flatten_meta(entry or {})
                meta_rows.append({"segment_index": seg, **flat})
            meta = pd.DataFrame(meta_rows)
            meta_cols |= set(meta.columns) - {"segment_index"}
            for frame, target in ((net, rec_frames), (units, unit_frames)):
                if frame is None or frame.empty:
                    continue
                f = frame.merge(meta, on="segment_index", how="left")
                for k, v in well_cols.items():
                    f[k] = v
                f["recording_id"] = (f["well_id"] + "/s" + f["segment_index"].astype(int).astype(str).str.zfill(2)
                                     + "w" + f["window_index"].astype(int).astype(str).str.zfill(2))
                target.append(f)
        if skipped:
            log.warning("%d well(s) without features are left out: %s", len(skipped),
                        ", ".join(skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
        if stale:
            log.warning("%d well(s) have features but a failed earlier stage, so the features may "
                        "be stale (rerun them): %s", len(stale),
                        ", ".join(stale[:5]) + (" ..." if len(stale) > 5 else ""))
        units = pd.concat(unit_frames, ignore_index=True) if unit_frames else pd.DataFrame()
        recs = pd.concat(rec_frames, ignore_index=True) if rec_frames else pd.DataFrame()
        if tracks and not units.empty:
            units = _add_tracks(units, root)
        meta_cols = sorted(meta_cols | {"session", "chip_id", "stream_id"})
        units, recs = _numeric_metadata(units, meta_cols), _numeric_metadata(recs, meta_cols)
        exp = cls(_order(units, meta_cols, unit=True), _order(recs, meta_cols, unit=False), meta_cols,
                  groups, root)
        return exp if axon == "all" and not axon_kwargs else exp.select_axon(axon, **axon_kwargs)

    # ---- unit selection by axon features --------------------------------------------------
    def _axon_feature_columns(self) -> list[str]:
        return list(self.feature_groups.get("axon_footprint", {}).get("unit", []))

    def select_axon(self, axon: str | Sequence[str] = "with_axon", min_units: int = 10,
                    min_soma_snr: float = 5.0, max_below_budget: float = 0.5) -> Experiment:
        """Experiment whose unit table keeps only units with axon features.

        ``axon``: ``"all"`` (no selection), ``"with_axon"`` (match class ``template`` and a
        footprint that passes the QC: scan soma SNR at least ``min_soma_snr`` and at most
        ``max_below_budget`` of its electrodes below the spike budget), ``"confirmed"``
        (spike-level confirmed matches; not available yet) or a list of match classes (no QC).
        Recordings with fewer than ``min_units`` selected units are dropped with a warning, from
        the unit and the recording table, so that every output uses the same units. Network
        features are those of all units of a recording. Returns a **new** Experiment, whose
        recording-level unit summaries are named ``<feature>_<stat>@axon``; ``axon_counts``
        lists the units per recording before and after the selection.
        """
        if isinstance(axon, str) and axon == "all":
            return Experiment(self.units.copy(), self.recordings.copy(), list(self.metadata_columns),
                              dict(self.feature_groups), self.root, self.axon_selection,
                              self.axon_counts)
        if self.axon_selection != "all":
            raise ValueError(f"Units are already selected by axon={self.axon_selection!r}")
        if isinstance(axon, str) and axon == "confirmed":
            raise ValueError("axon='confirmed' needs spike-level confirmation of the matches, which is "
                             "not implemented yet; use 'with_axon' or a list of match classes")
        if "axon_match_class" not in self.units.columns:
            raise ValueError("No axon features in this experiment (run the scan stages first)")
        cls = self.units["axon_match_class"]
        if isinstance(axon, str):
            if axon != "with_axon":
                raise ValueError(f"Unknown axon selection {axon!r}")
            u = self.units
            keep = (cls == "template") & u["AxonSignalElectrodes"].notna()
            keep &= u["ScanSomaSNR"].fillna(-np.inf) >= min_soma_snr
            if "ScanBelowBudgetShare" in u.columns:
                keep &= ~(u["ScanBelowBudgetShare"] > max_below_budget)
            label: str | tuple[str, ...] = axon
        else:
            label = tuple(axon)
            keep = cls.isin(label)
        keep = keep.fillna(False).astype(bool)
        n_all = self.units.groupby("recording_id").size()
        n_sel = self.units[keep].groupby("recording_id").size().reindex(n_all.index, fill_value=0)
        counts = pd.DataFrame({"n_units": n_all, "n_selected": n_sel}).rename_axis("recording_id")
        counts = (counts.reindex(self.recordings["recording_id"]).fillna(0).astype(int)
                  .reset_index())
        few = counts.loc[counts["n_selected"] < min_units, "recording_id"]
        if len(few):
            log.warning("%d of %d recordings have fewer than %d units with axon features and are "
                        "dropped: %s", len(few), len(counts), min_units,
                        ", ".join(map(str, few[:5])) + (" ..." if len(few) > 5 else ""))
        units = self.units[keep & ~self.units["recording_id"].isin(few)]
        recs = self.recordings[~self.recordings["recording_id"].isin(few)]
        return Experiment(units.reset_index(drop=True), recs.reset_index(drop=True),
                          list(self.metadata_columns), dict(self.feature_groups), self.root,
                          axon_selection=label, axon_counts=counts)

    def add_celltype_features(self, celltype, root: str | Path | None = None, **kwargs) -> Experiment:
        """Experiment with the E / I stratified features added (MATLAB ``computeCellTypeFeatures``).

        ``celltype``: a ``CellTypeResult`` or its ``units`` table; ``kwargs`` go to
        :func:`deephys.celltype.stratified.celltype_recording_features` (``label_column``,
        ``recordings``, ``groups``, ``seed`` ...). ``root``: the project folder (default: the one
        this experiment was loaded from). Returns a **new** Experiment; this one is unchanged.
        Cell-type columns of an earlier call are removed first (MATLAB ``removeCellTypeCols``), so
        a new labelling replaces the old one; recordings outside ``recordings`` get NaN. The
        feature groups ``celltype_graph``, ``celltype_balance``, ``celltype_activity``,
        ``celltype_burst``, ``celltype_correlation`` and ``celltype_spatial`` are registered, so that e.g.
        ``matrix(features=["celltype_balance"])`` works.
        """
        from ..celltype.stratified import (CELLTYPE_GROUPS, celltype_column_names,
                                           celltype_recording_features, is_celltype_column)

        root = Path(root) if root is not None else self.root
        if root is None:
            raise ValueError("The project folder is unknown; pass root=")
        net, unit = celltype_recording_features(root, celltype, experiment=self, **kwargs)
        groups = {k: {"unit": list(v["unit"]), "network": list(v["network"])}
                  for k, v in self.feature_groups.items() if not k.startswith("celltype_")}
        old = {c for k, v in self.feature_groups.items() if k.startswith("celltype_")
               for lvl in v.values() for c in lvl}

        def strip(df):
            return df.drop(columns=[c for c in df.columns if c in old or is_celltype_column(c)])

        recs = strip(self.recordings).merge(net, on="recording_id", how="left")
        units = (strip(self.units).merge(unit, on=["recording_id", "unit_id"], how="left")
                 if not self.units.empty else self.units.copy())
        algs = [a for a in ("CCG", "STTC", "DDC") if any(c.endswith(f"_{a}_EE") for c in net.columns)]
        for g in kwargs.get("groups", CELLTYPE_GROUPS):
            nw, un = celltype_column_names(g, algs or ["CCG", "STTC"])
            groups[f"celltype_{g}"] = {"unit": [c for c in un if c in units.columns],
                                       "network": [c for c in nw if c in recs.columns]}
        return Experiment(_order(units, self.metadata_columns, unit=True),
                          _order(recs, self.metadata_columns, unit=False),
                          list(self.metadata_columns), groups, self.root)

    # ---- views --------------------------------------------------------------------------
    def _skipped_axon_columns(self) -> set[str]:
        """Axon columns that are not features: match and scan QC columns, and the footprint
        features themselves without an axon selection (most units have none)."""
        skip = (set(AXON_MATCH_COLUMNS.values()) - {"unit_id"}) | set(QC_COLUMNS) | set(SCAN_SOMA_COLUMNS)
        if self.axon_selection == "all":
            skip |= set(self._axon_feature_columns())
        return skip

    def feature_columns(self, level: str = "recording") -> list[str]:
        table = self.recordings if level == "recording" else self.units
        skip = (set(KEY_COLUMNS) | set(self.metadata_columns) | set(NON_FEATURE_COLUMNS)
                | {"unit_id", "duration_s"} | self._skipped_axon_columns())
        return [c for c in table.columns if c not in skip and pd.api.types.is_numeric_dtype(table[c])]

    def recording_table(self, unit_summary: Sequence[str] = (),
                        unit_features: Sequence[str] | None = None) -> pd.DataFrame:
        """Recordings with network features, plus ``<feature>_<stat>`` unit summaries."""
        recs = self.recordings.copy()
        if not unit_summary or self.units.empty:
            return recs
        cols = list(unit_features) if unit_features is not None else self.feature_columns("unit")
        g = self.units.groupby("recording_id")[cols]
        suffix = "" if self.axon_selection == "all" else AXON_SUFFIX
        for stat in unit_summary:
            if stat not in ("median", "mean", "std"):
                raise ValueError(f"Unknown unit summary {stat!r}")
            s = getattr(g, stat)()
            s.columns = [f"{c}_{stat}{suffix}" for c in s.columns]
            recs = recs.merge(s, left_on="recording_id", right_index=True, how="left")
        n = self.units.groupby("recording_id").size().rename("n_units")
        return recs.merge(n, left_on="recording_id", right_index=True, how="left")

    def _recording_level_table(self, unit_summary: Sequence[str] = (),
                               clustered_units: pd.Series | None = None,
                               unit_features: Sequence[str] | None = None) -> pd.DataFrame:
        """Recording table, optionally with the clustered unit features of ``clustered_units``."""
        recs = self.recording_table(unit_summary, unit_features)
        if clustered_units is None:
            return recs
        from .cluster import clustered_unit_features

        labels = np.asarray(clustered_units)
        if len(labels) != len(self.units):
            raise ValueError("clustered_units needs one label per row of the unit table")
        cols = list(unit_features) if unit_features is not None else self.feature_columns("unit")
        cf = clustered_unit_features(self.units, labels, cols, "recording_id",
                                     group_ids=recs["recording_id"].tolist())
        return recs.merge(cf, left_on="recording_id", right_index=True, how="left")

    def culture_ids(self, table: pd.DataFrame, identity_keys: Sequence[str] = ("chip_id", "plating_date")) -> pd.Series:
        """Culture label per row; rows missing a key fall back to their well."""
        keys = [k for k in identity_keys if k in table.columns]
        if len(keys) != len(identity_keys):
            log.warning("Identity keys %s not all present; cultures are wells", list(identity_keys))
            return table["well_id"].astype(str)
        # astype(str) keeps missing values missing with pandas string dtypes: fill first
        parts = table[keys].astype(object).where(table[keys].notna(), "").astype(str)
        ids = parts.agg("|".join, axis=1)
        missing = table[keys].isna().any(axis=1)
        return ids.where(~missing, table["well_id"].astype(str))

    def matrix(self, level: str = "recording", label: str | None = None,
               features: Sequence[str] | None = None, identity_keys: Sequence[str] = ("chip_id", "plating_date"),
               cv_level: str = "culture", query: str | None = None,
               unit_summary: Sequence[str] = (), clustered_units: pd.Series | None = None,
               unit_features: Sequence[str] | None = None,
               grouping: tuple[str, Sequence[Any]] | None = None,
               culture_normalization: str | None = None, grouping_tolerance: float = 1.0,
               ) -> tuple[pd.DataFrame, pd.Series | None, pd.Series]:
        """Feature matrix X, labels y and CV groups for ``level`` ("recording", "unit", "culture").

        ``cv_level``: "culture" keeps all rows of one culture in a fold (default, as MATLAB
        DeePhys); "recording" keeps rows of one recording together. ``query`` filters rows
        (pandas query on the table, e.g. ``"segment_index == 0"``).

        ``clustered_units`` (unit cluster labels aligned with ``self.units``, e.g. from
        :meth:`cluster_units`) adds the per-cluster unit features ``<feature>_C<k>`` to the
        recording table (MATLAB ``useClustered``); ``unit_features`` limits the unit features used
        for the summaries and the clustered columns (default all).

        ``level="culture"`` needs ``grouping=(variable, values)``: each culture's recording
        features at every value (numeric values match within ``grouping_tolerance``, the nearest
        recording wins) become columns ``<feature>_<value>``; cultures missing a value are
        dropped. ``culture_normalization``: ``"baseline"`` divides by the first value's features
        (near-zero baselines give NaN), ``"scaled"`` min-max scales each feature over the values
        (MATLAB ``cultureMatrix``). Labels are taken from the culture's first recording.
        """
        if level == "culture":
            return self._culture_matrix(label, features, identity_keys, query, unit_summary,
                                        clustered_units, unit_features, grouping,
                                        culture_normalization, grouping_tolerance)
        if level == "recording":
            table = self._recording_level_table(unit_summary, clustered_units, unit_features)
        elif level == "unit":
            if clustered_units is not None:
                raise ValueError("clustered_units applies to level='recording'")
            table = self.units
        else:
            raise ValueError("level must be 'recording' or 'unit'")
        if query:
            table = table.query(query)
        if table.empty:
            raise ValueError(f"No {level} rows left" + (f" after query {query!r}" if query else ""))
        cols = (self.resolve_features(features, level, table) if features is not None
                else self._default_columns(table, label))
        X = table[cols].astype(float)
        y = None
        if label is not None:
            if label not in table.columns:
                raise KeyError(f"Label {label!r} not in the table; columns: {list(table.columns)}")
            y = table[label]
            keep = y.notna()
            X, y, table = X[keep], y[keep], table[keep]
            if table.empty:
                raise ValueError(f"No {level} rows with a value of {label!r}")
        if cv_level == "culture":
            groups = self.culture_ids(table, identity_keys)
        elif cv_level == "recording":
            groups = table["recording_id"].astype(str)
        else:
            raise ValueError("cv_level must be 'culture' or 'recording'")
        return X, y, groups


    def _default_columns(self, table: pd.DataFrame, label: str | None) -> list[str]:
        skip = set(KEY_COLUMNS) | set(self.metadata_columns) | set(NON_FEATURE_COLUMNS) | {
            "unit_id", "duration_s", "n_units", "NumUnitClusters"} | self._skipped_axon_columns()
        return [c for c in table.columns
                if c not in skip and pd.api.types.is_numeric_dtype(table[c]) and c != label]

    def resolve_features(self, features: Sequence[str] | str, level: str,
                         table: pd.DataFrame | None = None) -> list[str]:
        """Columns of ``features``: column names, or family names expanded to their columns.

        At recording and culture level a family gives its network columns and, where the table
        holds them, the unit summaries ``<unit column>_<stat>`` and clustered columns
        ``<unit column>_C<k>``.
        """
        if isinstance(features, str):
            features = [features]
        cols: list[str] = []
        available = set(table.columns) if table is not None else None
        for f in features:
            if f in self.feature_groups and (available is None or f not in available):
                g = self.feature_groups[f]
                if level == "unit":
                    found = list(g["unit"])
                else:
                    found = list(g["network"])
                    if available is not None:
                        found += [c for c in table.columns if any(
                            c.startswith(u + "_") and (c[len(u) + 1:].removesuffix(AXON_SUFFIX)
                                                       in ("median", "mean", "std")
                                                       or re.fullmatch(r"C\d+", c[len(u) + 1:]))
                            for u in g["unit"])]
                if available is not None:
                    found = [c for c in found if c in available]
                if not found:
                    log.warning("Feature group %r has no %s columns", f, level)
                cols += [c for c in found if c not in cols]
            elif available is not None and f not in available:
                raise KeyError(f"{f!r} is neither a column nor a feature family "
                               f"(families: {sorted(self.feature_groups)})")
            elif f not in cols:
                cols.append(f)
        return cols

    def _culture_matrix(self, label, features, identity_keys, query, unit_summary, clustered_units,
                        unit_features, grouping, normalization, tolerance):
        if grouping is None:
            raise ValueError("level='culture' needs grouping=(variable, values), e.g. ('div', [7, 14])")
        var, values = grouping[0], list(grouping[1])
        if normalization not in (None, "", "baseline", "scaled"):
            raise ValueError("culture_normalization must be None, 'baseline' or 'scaled'")
        table = self._recording_level_table(unit_summary, clustered_units, unit_features)
        if query:
            table = table.query(query)
        if var not in table.columns:
            raise KeyError(f"Grouping variable {var!r} not in the table")
        cols = (self.resolve_features(features, "culture", table) if features is not None
                else self._default_columns(table, label))
        cols = [c for c in cols if c != var]
        cid = self.culture_ids(table, identity_keys)
        rows, ys, ids = [], [], []
        n_dropped = 0
        for c, sub_t in table.groupby(cid, sort=False):
            parts, first = [], None
            gv = sub_t[var]
            for v in values:
                if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                    d = (pd.to_numeric(gv, errors="coerce") - v).abs()
                    d = d[d <= tolerance]
                    hit = d.idxmin() if not d.empty else None
                else:
                    m = gv.astype(str) == str(v)
                    hit = m[m].index[0] if m.any() else None
                if hit is None:
                    parts = None
                    break
                first = hit if first is None else first
                parts.append(sub_t.loc[hit, cols].astype(float).to_numpy())
            if parts is None:
                n_dropped += 1
                continue
            P = np.vstack(parts)
            with np.errstate(divide="ignore", invalid="ignore"):
                if normalization == "baseline":
                    base = np.where(np.abs(P[0]) < 1e-6, np.nan, P[0])
                    P = P / base
                elif normalization == "scaled":
                    lo, hi = np.nanmin(P, axis=0), np.nanmax(P, axis=0)
                    span = np.where(np.abs(hi - lo) < 1e-6, np.nan, hi - lo)
                    P = (P - lo) / span
            rows.append(P.ravel())
            ys.append(sub_t.loc[first, label] if label is not None else None)
            ids.append(c)
        if n_dropped:
            log.warning("%d of %d cultures dropped: missing at least one %s value of %s",
                        n_dropped, n_dropped + len(rows), var, values)
        if not rows:
            raise ValueError(f"No culture has a recording at every {var} value {values}")
        names = [f"{c}_{v}" for v in values for c in cols]
        X = pd.DataFrame(np.vstack(rows), index=pd.Index(ids, name="culture"), columns=names)
        groups = pd.Series(ids, index=X.index)
        if label is None:
            return X, None, groups
        y = pd.Series(ys, index=X.index, name=label)
        keep = y.notna()
        if not keep.any():
            raise ValueError(f"No culture with a value of {label!r}")
        return X[keep], y[keep], groups[keep]

    # ---- dimensionality reduction and unit clustering --------------------------------------
    def _reduction_table(self, level: str, features: Sequence[str] | None,
                         norm_groups: str | Sequence[Any] | None, query: str | None,
                         identity_keys: Sequence[str]):
        """Feature table (rows indexed by their id) and normalisation groups of ``level``."""
        if level == "unit":
            table = self.units
        elif level in ("recording", "culture"):
            table = self.recordings
        else:
            raise ValueError("level must be 'unit', 'recording' or 'culture'")
        if query:
            table = table.query(query)
        cols = list(features) if features is not None else self.feature_columns(
            "unit" if level == "unit" else "recording")
        groups = None
        if isinstance(norm_groups, str):
            groups = table[norm_groups]
        elif norm_groups is not None:
            full = self.units if level == "unit" else self.recordings
            groups = pd.Series(np.asarray(norm_groups), index=full.index).reindex(table.index)
        X = table[cols].astype(float)
        if level == "culture":  # MATLAB culture level: mean over the recordings of a culture
            cid = self.culture_ids(table, identity_keys).to_numpy()
            X = X.groupby(cid, sort=False).mean()
            if groups is not None:
                groups = groups.groupby(cid, sort=False).first()
        elif level == "recording":
            X.index = table["recording_id"].to_numpy()
        return X, (None if groups is None else groups.astype(str).to_numpy())

    def reduce(self, level: str = "unit", method: str = "UMAP", features: Sequence[str] | None = None,
               norm_groups: str | Sequence[Any] | None = None, query: str | None = None,
               identity_keys: Sequence[str] = ("chip_id", "plating_date"), **params):
        """Embed units, recordings or cultures (``DimReducer.reduce``; see :func:`ml.reduce.reduce`).

        ``features`` default to all feature columns of the level; ``norm_groups`` is a metadata
        column (e.g. a plate or batch column) or one label per row for the per-group z-score.
        At ``"culture"`` level the recordings of a culture are averaged. ``params`` are passed
        on (``n_dims``, ``n_neighbors``, ``perplexity``, ``min_dist``, ``spread``, ``seed`` ...).
        The result's ``row_ids`` are the unit-table index, the recording ids or the culture ids.
        """
        from .reduce import reduce as _reduce

        X, groups = self._reduction_table(level, features, norm_groups, query, identity_keys)
        return _reduce(X, method=method, norm_groups=groups, **params)

    def cluster_units(self, method: str = "kmeans", input: str = "umap",  # noqa: A002
                      n_clusters: int | None = None, features: Sequence[str] | None = None,
                      norm_groups: str | Sequence[Any] | None = None, resolution: float | None = None,
                      seed: int = 0, reduction=None, return_result: bool = False,
                      query: str | None = None, **reduce_params):
        """Cluster the units (``RecordingGroup.clusterByFeatures`` at unit level).

        ``input`` is the clustering space: ``"umap"`` / ``"pca"`` (embedding from :meth:`reduce`
        with ``reduce_params``, or the given ``reduction``) or ``"raw"`` (normalised features).
        ``louvain`` / ``leiden`` use the UMAP graph. ``n_clusters=None`` selects k by the
        silhouette over 1..10. ``query`` (or a ``reduction`` of a subset) clusters only those
        units. Returns the labels (0-based) as a Series aligned with ``self.units``, NaN for units
        not clustered; with ``return_result`` also the :class:`~deephys.ml.cluster.ClusterResult`.
        Pass the labels as ``clustered_units`` to :meth:`matrix`, :meth:`classify` or
        :meth:`regress` for per-cluster recording features.
        """
        from .cluster import cluster
        from .reduce import normalize_features

        input = input.lower()
        if input not in ("umap", "pca", "raw"):
            raise ValueError("input must be 'umap', 'pca' or 'raw'")
        if input == "raw":
            X, groups = self._reduction_table("unit", features, norm_groups, query, ())
            data, _ = normalize_features(X.to_numpy(), groups, list(X.columns))
            res = cluster(data, method, n_clusters, resolution, seed=seed)
            rows = X.index
        else:
            if reduction is None:
                reduction = self.reduce("unit", input, features, norm_groups, query=query, seed=seed,
                                        **reduce_params)
            rows = (pd.Index(reduction.row_ids) if reduction.row_ids is not None
                    else self.units.index[:len(reduction.embedding)])
            if len(rows) != len(reduction.embedding) or not rows.isin(self.units.index).all():
                raise ValueError("reduction rows must be units of this experiment (row_ids)")
            res = cluster(reduction, method, n_clusters, resolution, seed=seed)
        labels = pd.Series(np.nan, index=self.units.index, name="unit_cluster")
        labels.loc[rows] = res.labels
        return (labels, res) if return_result else labels

    # ---- machine learning ---------------------------------------------------------------
    def _cross_validate(self, task: str, label: str, level: str, algorithm: str,
                        normalization: str | Sequence[Any] | None, norm_var: str | None,
                        cv: int, n_repeats: int, n_permutations: int, seed: int,
                        identity_keys: Sequence[str], cv_level: str, query: str | None,
                        features: Sequence[str] | None, unit_summary: Sequence[str],
                        clustered_units: pd.Series | None, unit_features: Sequence[str] | None,
                        grouping=None, culture_normalization=None, grouping_tolerance=1.0,
                        **model_kwargs):
        from .cv import cross_validate_model
        from .models import make_classifier, make_regressor
        from .normalize import make_normalization

        X, y, groups = self.matrix(level, label, features, identity_keys, cv_level, query, unit_summary,
                                  clustered_units, unit_features, grouping, culture_normalization,
                                  grouping_tolerance)
        if algorithm == "rf":
            from .models import RFParams, _split_size

            rf = model_kwargs.get("rf") or RFParams()
            n_train = int(len(X) * (cv - 1) / cv) if isinstance(cv, int) and cv > 1 else len(X)
            if n_train < 2 * _split_size(rf):
                log.warning("Only about %d training rows per fold: a forest with min_parent_size %d "
                            "and min_leaf_size %d can hardly split and predicts close to the class "
                            "prior; pass rf=RFParams(min_leaf_size=1, min_parent_size=2) for small "
                            "data", n_train, _split_size(rf), rf.min_leaf_size)
        if task == "regression":
            y = y.astype(float)
            est = make_regressor(algorithm, random_state=seed, **model_kwargs)
        else:
            est = make_classifier(algorithm, random_state=seed, **model_kwargs)
        norm = make_normalization(normalization) if normalization else None
        if norm_var is None:
            norm_groups = "groups"
        elif level == "culture":
            raise ValueError("norm_var is not available at culture level")
        else:
            table = (self._recording_level_table(unit_summary, clustered_units, unit_features)
                     if level == "recording" else self.units)
            norm_groups = table.loc[X.index, norm_var].astype(str).to_numpy()
        return cross_validate_model(X.to_numpy(), y.to_numpy(), groups.to_numpy(), est,
                                    normalizer=norm, cv=cv, seed=seed, task=task,
                                    norm_groups=norm_groups, n_repeats=n_repeats,
                                    n_permutations=n_permutations, feature_names=list(X.columns))

    def classify(self, label: str, level: str = "recording", algorithm: str = "rf",
                 normalization: str | Sequence[Any] | None = None, norm_var: str | None = None,
                 cv: int = 5, n_repeats: int = 1, n_permutations: int = 0, seed: int = 0,
                 identity_keys: Sequence[str] = ("chip_id", "plating_date"), cv_level: str = "culture",
                 query: str | None = None, features: Sequence[str] | None = None,
                 unit_summary: Sequence[str] = (), clustered_units: pd.Series | None = None,
                 unit_features: Sequence[str] | None = None,
                 grouping: tuple[str, Sequence[Any]] | None = None,
                 culture_normalization: str | None = None, grouping_tolerance: float = 1.0,
                 **model_kwargs):
        """Grouped cross-validated classification of ``label`` (see ``ml.cv.cross_validate_model``).

        Normalisation (e.g. ``"group_then_global"``, ``"combat_then_global"``) is fitted inside
        each training fold; its groups are the CV groups unless ``norm_var`` names a metadata
        column (e.g. a plate or batch column). ``clustered_units`` (labels from
        :meth:`cluster_units`) adds the per-cluster unit features at recording level, as the legacy
        ``useClustered`` option. ``level="culture"`` with ``grouping`` (and optionally
        ``culture_normalization``) classifies cultures from their features over time or dose
        (see :meth:`matrix`).
        """
        return self._cross_validate("classification", label, level, algorithm, normalization,
                                    norm_var, cv, n_repeats, n_permutations, seed, identity_keys,
                                    cv_level, query, features, unit_summary, clustered_units,
                                    unit_features, grouping, culture_normalization,
                                    grouping_tolerance, **model_kwargs)

    def regress(self, label: str, level: str = "recording", algorithm: str = "rf",
                normalization: str | Sequence[Any] | None = None, norm_var: str | None = None,
                cv: int = 5, n_repeats: int = 1, n_permutations: int = 0, seed: int = 0,
                identity_keys: Sequence[str] = ("chip_id", "plating_date"), cv_level: str = "culture",
                query: str | None = None, features: Sequence[str] | None = None,
                unit_summary: Sequence[str] = (), clustered_units: pd.Series | None = None,
                unit_features: Sequence[str] | None = None,
                grouping: tuple[str, Sequence[Any]] | None = None,
                culture_normalization: str | None = None, grouping_tolerance: float = 1.0,
                **model_kwargs):
        """Grouped cross-validated regression of ``label``; arguments as :meth:`classify`."""
        return self._cross_validate("regression", label, level, algorithm, normalization,
                                    norm_var, cv, n_repeats, n_permutations, seed, identity_keys,
                                    cv_level, query, features, unit_summary, clustered_units,
                                    unit_features, grouping, culture_normalization,
                                    grouping_tolerance, **model_kwargs)


def _axon_unit_features(folder: Path, stage: dict[str, Any]) -> pd.DataFrame | None:
    """Footprint features of the matched scan units, one row per network unit (``unit_id``)."""
    out = stage.get("outputs") or {}
    if stage.get("status") != "done" or not out.get("unit_features"):
        return None
    table = pd.read_parquet(folder / out["unit_features"]).rename(columns=AXON_MATCH_COLUMNS)
    return table.drop_duplicates("unit_id")


def _numeric_metadata(df: pd.DataFrame, meta_cols: list[str]) -> pd.DataFrame:
    """Metadata columns whose values are all numbers become numeric.

    A value with a leading zero (e.g. ``"000053"``) keeps its column as text, so identifiers
    are not changed.
    """
    if df.empty:
        return df
    df = df.copy()
    for c in meta_cols:
        if c not in df.columns or pd.api.types.is_numeric_dtype(df[c]):
            continue
        vals = df[c].dropna().astype(str).str.strip()
        if vals.empty or vals.str.match(r"^[+-]?0\d").any():
            continue
        if pd.to_numeric(vals, errors="coerce").notna().all():
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _add_tracks(units: pd.DataFrame, root: Path) -> pd.DataFrame:
    from ..tracking.project import load_tracks

    t = load_tracks(root)
    if t.empty:
        log.warning("No track results under %s (run deephys track)", root / "tracks")
        units = units.copy()
        units["track_id"] = pd.Series(pd.NA, index=units.index, dtype="string")
        units["track_n_sessions"] = pd.Series(pd.NA, index=units.index, dtype="Int64")
        return units
    t = t[["well_id", "unit_id", "track_id", "n_sessions"]].rename(
        columns={"n_sessions": "track_n_sessions"})
    t["unit_id"] = t["unit_id"].astype(units["unit_id"].dtype)
    out = units.merge(t, on=["well_id", "unit_id"], how="left", validate="many_to_one")
    out["track_id"] = out["track_id"].astype("string")
    out["track_n_sessions"] = out["track_n_sessions"].astype("Int64")
    return out


def _order(df: pd.DataFrame, meta_cols: list[str], unit: bool) -> pd.DataFrame:
    if df.empty:
        return df
    first = list(KEY_COLUMNS) + (["unit_id"] if unit else [])
    meta = [c for c in meta_cols if c in df.columns]
    rest = [c for c in df.columns if c not in first and c not in meta]
    return df[first + meta + rest].reset_index(drop=True)
