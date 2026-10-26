"""Experiment tables: the features of all wells of a project with their metadata.

``Experiment.from_project(root)`` collects every well whose features stage is done. A
*recording* is one split piece (well, segment, analysis window); a *culture* is the set of
recordings that share identity keys (default ``chip_id`` and ``plating_date``), because
recordings of one culture share their neurons and must stay in one cross-validation fold.

Tables:
- ``units``: one row per (recording, unit) with unit features and metadata.
- ``recordings``: one row per recording with network features and metadata, optionally with
  per-recording summaries (median, mean) of unit features.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

KEY_COLUMNS = ("recording_id", "well_id", "segment_index", "window_index")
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
        if not isinstance(v, (dict, list)) and k not in out:
            out[k] = v
    return out


@dataclass
class Experiment:
    units: pd.DataFrame
    recordings: pd.DataFrame
    metadata_columns: list[str] = field(default_factory=list)

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def from_project(cls, root: str | Path, wells: Iterable[str] | None = None) -> Experiment:
        """Collect the features of the wells under ``root/wells`` (all, or ``wells``)."""
        root = Path(root)
        wanted = set(wells) if wells is not None else None
        unit_frames, rec_frames, meta_cols = [], [], set()
        for manifest_path in sorted((root / "wells").glob("*/manifest.json")):
            folder = manifest_path.parent
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            well_id = m["well_id"]
            if wanted is not None and well_id not in wanted:
                continue
            feat = m.get("stages", {}).get("features", {})
            if feat.get("status") != "done" or not feat.get("outputs", {}).get("network_file"):
                log.info("%s: no features, skipped", well_id)
                continue
            out = feat["outputs"]
            info = m.get("config", {}).get("well", {})
            seg_meta = info.get("metadata") or []
            well_cols = {"well_id": well_id, "session": info.get("session"),
                         "chip_id": info.get("chip_id"), "stream_id": info.get("stream_id")}
            net = pd.read_parquet(folder / out["network_file"])
            units = pd.read_parquet(folder / out["units_file"]) if out.get("units_file") else None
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
        units = pd.concat(unit_frames, ignore_index=True) if unit_frames else pd.DataFrame()
        recs = pd.concat(rec_frames, ignore_index=True) if rec_frames else pd.DataFrame()
        meta_cols = sorted(meta_cols | {"session", "chip_id", "stream_id"})
        return cls(_order(units, meta_cols, unit=True), _order(recs, meta_cols, unit=False), meta_cols)

    # ---- views --------------------------------------------------------------------------
    def feature_columns(self, level: str = "recording") -> list[str]:
        table = self.recordings if level == "recording" else self.units
        skip = set(KEY_COLUMNS) | set(self.metadata_columns) | {"unit_id", "duration_s"}
        return [c for c in table.columns if c not in skip and pd.api.types.is_numeric_dtype(table[c])]

    def recording_table(self, unit_summary: Sequence[str] = (),
                        unit_features: Sequence[str] | None = None) -> pd.DataFrame:
        """Recordings with network features, plus ``<feature>_<stat>`` unit summaries."""
        recs = self.recordings.copy()
        if not unit_summary or self.units.empty:
            return recs
        cols = list(unit_features) if unit_features is not None else self.feature_columns("unit")
        g = self.units.groupby("recording_id")[cols]
        for stat in unit_summary:
            if stat not in ("median", "mean", "std"):
                raise ValueError(f"Unknown unit summary {stat!r}")
            s = getattr(g, stat)()
            s.columns = [f"{c}_{stat}" for c in s.columns]
            recs = recs.merge(s, left_on="recording_id", right_index=True, how="left")
        n = self.units.groupby("recording_id").size().rename("n_units")
        return recs.merge(n, left_on="recording_id", right_index=True, how="left")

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
               unit_summary: Sequence[str] = ()) -> tuple[pd.DataFrame, pd.Series | None, pd.Series]:
        """Feature matrix X, labels y and CV groups for ``level`` ("recording" or "unit").

        ``cv_level``: "culture" keeps all rows of one culture in a fold (default, as MATLAB
        DeePhys); "recording" keeps rows of one recording together. ``query`` filters rows
        (pandas query on the table, e.g. ``"segment_index == 0"``).
        """
        if level == "recording":
            table = self.recording_table(unit_summary)
        elif level == "unit":
            table = self.units
        else:
            raise ValueError("level must be 'recording' or 'unit'")
        if query:
            table = table.query(query)
        cols = list(features) if features is not None else [
            c for c in table.columns
            if c not in set(KEY_COLUMNS) | set(self.metadata_columns) | {"unit_id", "duration_s", "n_units"}
            and pd.api.types.is_numeric_dtype(table[c]) and c != label]
        X = table[cols].astype(float)
        y = None
        if label is not None:
            if label not in table.columns:
                raise KeyError(f"Label {label!r} not in the table; columns: {list(table.columns)}")
            y = table[label]
            keep = y.notna()
            X, y, table = X[keep], y[keep], table[keep]
        if cv_level == "culture":
            groups = self.culture_ids(table, identity_keys)
        elif cv_level == "recording":
            groups = table["recording_id"].astype(str)
        else:
            raise ValueError("cv_level must be 'culture' or 'recording'")
        return X, y, groups


    # ---- machine learning ---------------------------------------------------------------
    def _cross_validate(self, task: str, label: str, level: str, algorithm: str,
                        normalization: str | Sequence[Any] | None, norm_var: str | None,
                        cv: int, n_repeats: int, n_permutations: int, seed: int,
                        identity_keys: Sequence[str], cv_level: str, query: str | None,
                        features: Sequence[str] | None, unit_summary: Sequence[str],
                        **model_kwargs):
        from .cv import cross_validate_model
        from .models import make_classifier, make_regressor
        from .normalize import make_normalization

        X, y, groups = self.matrix(level, label, features, identity_keys, cv_level, query, unit_summary)
        if task == "regression":
            y = y.astype(float)
            est = make_regressor(algorithm, random_state=seed, **model_kwargs)
        else:
            est = make_classifier(algorithm, random_state=seed, **model_kwargs)
        norm = make_normalization(normalization) if normalization else None
        if norm_var is None:
            norm_groups = "groups"
        else:
            table = self.recording_table(unit_summary) if level == "recording" else self.units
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
                 unit_summary: Sequence[str] = (), **model_kwargs):
        """Grouped cross-validated classification of ``label`` (see ``ml.cv.cross_validate_model``).

        Normalisation (e.g. ``"group_then_global"``, ``"combat_then_global"``) is fitted inside
        each training fold; its groups are the CV groups unless ``norm_var`` names a metadata
        column (e.g. a plate or batch column).
        """
        return self._cross_validate("classification", label, level, algorithm, normalization,
                                    norm_var, cv, n_repeats, n_permutations, seed, identity_keys,
                                    cv_level, query, features, unit_summary, **model_kwargs)

    def regress(self, label: str, level: str = "recording", algorithm: str = "rf",
                normalization: str | Sequence[Any] | None = None, norm_var: str | None = None,
                cv: int = 5, n_repeats: int = 1, n_permutations: int = 0, seed: int = 0,
                identity_keys: Sequence[str] = ("chip_id", "plating_date"), cv_level: str = "culture",
                query: str | None = None, features: Sequence[str] | None = None,
                unit_summary: Sequence[str] = (), **model_kwargs):
        """Grouped cross-validated regression of ``label``; arguments as :meth:`classify`."""
        return self._cross_validate("regression", label, level, algorithm, normalization,
                                    norm_var, cv, n_repeats, n_permutations, seed, identity_keys,
                                    cv_level, query, features, unit_summary, **model_kwargs)


def _order(df: pd.DataFrame, meta_cols: list[str], unit: bool) -> pd.DataFrame:
    if df.empty:
        return df
    first = list(KEY_COLUMNS) + (["unit_id"] if unit else [])
    meta = [c for c in meta_cols if c in df.columns]
    rest = [c for c in df.columns if c not in first and c not in meta]
    return df[first + meta + rest].reset_index(drop=True)
