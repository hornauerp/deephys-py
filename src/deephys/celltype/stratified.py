"""E / I stratified network and unit features (MATLAB ``RecordingProcessor.computeCellTypeFeatures``).

Once units carry cell-type labels (1 = excitatory, 2 = inhibitory, NaN = unclassified), a
recording gets extra network and unit columns in five groups:

- ``graph`` (``computeCellTypeGraphFeatures``): graph measures of the E-E and I-I sub-networks of
  every stored connectivity (``Density_CCG_EE``, ``Modularity_STTC_II`` ...), cross-type link
  densities (``CrossTypeDensity_CCG_EI``) and per-unit within / cross-type link counts.
- ``balance``: excitatory fraction and mean firing rate of each type.
- ``activity``: type means of the ISI statistics (``MeanCV2_E`` ...).
- ``burst`` (``computeCellTypeBurstEI``, ported as :func:`deephys.ei.metrics.compute_cell_type_burst_ei`):
  E / I activity around network bursts against a rate-matched null.
- ``correlation`` (``computeCellTypeCorrelationFeatures``): mean STTC within and across types.

The pure functions work on arrays; :func:`celltype_recording_features` applies them to the
recordings of a processed project. Groups whose inputs a recording lacks (connectivity that was
not computed) give NaN columns and a single warning.

Graph measures of a sub-network are computed with the functions of the ``graph`` feature family,
so the stratified and the plain features are defined identically. Louvain modularity and
small-worldness are stochastic; they agree with MATLAB in distribution, not draw by draw (their
streams derive from ``make_rng(seed, "celltype", recording_id, ...)``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..features._bursts_detect import DetectOptions, detect_network_bursts
from ..features.graph import BINARY_NETWORK, binary_graph_features
from ..pipeline.rng import int_seed, make_rng

log = logging.getLogger(__name__)

__all__ = ["ACTIVITY_SOURCES", "CELLTYPE_GROUPS", "celltype_activity", "celltype_balance",
           "celltype_column_names", "celltype_correlation", "celltype_graph_features",
           "celltype_recording_features", "is_celltype_column"]

CELLTYPE_GROUPS = ("graph", "balance", "activity", "burst", "correlation", "spatial")

# display name -> unit column summarised per type (MATLAB feature_map)
ACTIVITY_SOURCES = {"CV2": "CV2InterSpikeInterval", "FanoFactor": "FanoFactor",
                    "LvR": "RevisedLocalVariation", "ISIBimodality": "ISIBimodality"}

# connectivity name -> (array stored by the features stage, directed)
_CONNECTIVITY = {"CCG": ("ccg_bd", True), "STTC": ("sttc_bu", False), "DDC": ("ddc_bd", True)}
_DEFAULT_ALGORITHMS = ("CCG", "STTC")

BALANCE_COLUMNS = ("ExcitatoryFraction", "MeanFiringRate_E", "MeanFiringRate_I", "FiringRateRatio_EI")
ACTIVITY_COLUMNS = tuple(f"Mean{k}_{t}" for k in ACTIVITY_SOURCES for t in ("E", "I"))
CORRELATION_COLUMNS = ("MeanSTTC_EE", "MeanSTTC_II", "MeanSTTC_EI", "STTCSynchronyIndex")
CORRELATION_UNIT_COLUMNS = ("MeanSTTC_WithinType", "MeanSTTC_CrossType")

# MATLAB removeCellTypeCols
_SUFFIXES = ("_EE", "_II", "_EI", "_IE")
_PREFIXES = (
    "CrossTypeDensity", "WithinTypeConnections", "CrossTypeConnections", "ExcitatoryFraction",
    "MeanFiringRate_E", "MeanFiringRate_I", "FiringRateRatio_EI", "MeanCV2_E", "MeanCV2_I",
    "MeanFanoFactor_E", "MeanFanoFactor_I", "MeanLvR_E", "MeanLvR_I", "MeanISIBimodality_E",
    "MeanISIBimodality_I", "BurstLeadTime_E", "BurstLeadTime_I", "BurstLeadFraction",
    "MeanBurstFraction_E", "MeanBurstFraction_I", "IntraBurstRate_E", "IntraBurstRate_I",
    "BurstParticipation_E", "BurstParticipation_I", "BurstParticipationRate", "BurstEI_",
    "BurstUnit", "MeanSTTC_EE", "MeanSTTC_II", "MeanSTTC_EI", "STTCSynchronyIndex",
    "MeanSTTC_WithinType", "MeanSTTC_CrossType",
    # spatial, with labels
    "ConvexHullArea_E", "ConvexHullArea_I", "CentroidSpread_E", "CentroidSpread_I",
    "SpatialMixingIndex", "MeanFractionExcNN_", "CenterPeripheryFR_ratio_E",
    "CenterPeripheryFR_ratio_I", "SpatialEIVariability", "SpatialEIMoransI", "FractionExcNN",
    "FractionInhNN")


def is_celltype_column(name: str) -> bool:
    """Whether a column was written by the stratified features (MATLAB ``removeCellTypeCols``)."""
    return str(name).endswith(_SUFFIXES) or str(name).startswith(_PREFIXES)


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def _labels(labels) -> np.ndarray:
    lab = np.asarray(labels, dtype=float).ravel()
    return np.where(np.isin(lab, (1.0, 2.0)), lab, np.nan)


# --------------------------------------------------------------------------------------------
# graph (computeCellTypeGraphFeatures)
# --------------------------------------------------------------------------------------------

def _graph_names(algorithm: str, directed: bool) -> tuple[list[str], list[str]]:
    net = [f"{f}_{algorithm}_{t}" for t in ("EE", "II") for f in BINARY_NETWORK]
    net += ([f"CrossTypeDensity_{algorithm}_EI", f"CrossTypeDensity_{algorithm}_IE"] if directed
            else [f"CrossTypeDensity_{algorithm}"])
    return net, [f"WithinTypeConnections_{algorithm}", f"CrossTypeConnections_{algorithm}"]


def celltype_graph_features(connectivity: Mapping[str, Mapping[str, np.ndarray]], labels,
                            small_worldness_iterations: int = 100, seed: int = 0
                            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Graph features of the E-E / I-I sub-networks and cross-type links (MATLAB
    ``computeCellTypeGraphFeatures``).

    ``connectivity``: algorithm name -> ``{"bd": directed binary matrix}`` or
    ``{"bu": undirected binary matrix}`` (rows and columns are the units of ``labels``). For
    each algorithm and each of E and I with at least 3 units, the binary graph measures of the
    ``graph`` family (``Density``, ``Assortativity``, ``RichClub1..5``, ``GlobalEfficiency``,
    ``Modularity``, ``SmallWorldness``) are computed on the sub-matrix and named
    ``<measure>_<algorithm>_EE`` / ``_II`` (NaN with fewer units). The cross-type link density
    is ``CrossTypeDensity_<algorithm>_EI`` and ``_IE`` for directed graphs and
    ``CrossTypeDensity_<algorithm>`` for undirected ones (NaN without units of both types).
    Per unit, ``WithinTypeConnections_<algorithm>`` and ``CrossTypeConnections_<algorithm>`` count
    the links (in and out for directed graphs) to units of the same and of the other type
    (NaN for unclassified units). Returns a one-row network table and a unit table.
    """
    lab = _labels(labels)
    n = lab.size
    exc, inh = np.flatnonzero(lab == 1), np.flatnonzero(lab == 2)
    net: dict[str, float] = {}
    unit: dict[str, np.ndarray] = {}
    for alg, c in connectivity.items():
        if c.get("bd") is not None:
            con, directed = np.asarray(c["bd"], dtype=float), True
        elif c.get("bu") is not None:
            con, directed = np.asarray(c["bu"], dtype=float), False
        else:
            continue
        if con.shape != (n, n):
            raise ValueError(f"{alg} connectivity {con.shape} does not match {n} labels")
        net_names, unit_names = _graph_names(alg, directed)
        for t, idx in (("EE", exc), ("II", inh)):
            if idx.size >= 3:
                sub = {"bd" if directed else "bu": con[np.ix_(idx, idx)]}
                try:
                    vals = binary_graph_features(sub, small_worldness_iterations,
                                                 make_rng(seed, alg, t))[0]
                except Exception as e:  # noqa: BLE001 - a failed sub-network gives missing values
                    log.warning("%s %s graph features failed: %s", alg, t, e)
                    vals = {}
            else:
                vals = {}
            net.update({f"{f}_{alg}_{t}": float(vals.get(f, np.nan)) for f in BINARY_NETWORK})
        if exc.size and inh.size:
            if directed:
                ei, ie = con[np.ix_(exc, inh)], con[np.ix_(inh, exc)]
                net[net_names[-2]] = np.count_nonzero(ei) / ei.size
                net[net_names[-1]] = np.count_nonzero(ie) / ie.size
            else:
                x = con[np.ix_(exc, inh)]
                net[net_names[-1]] = np.count_nonzero(x) / x.size
        else:
            net.update(dict.fromkeys(net_names[-2:] if directed else net_names[-1:], np.nan))
        within, cross = np.full(n, np.nan), np.full(n, np.nan)
        for u in range(n):
            if np.isnan(lab[u]):
                continue
            same, other = (exc, inh) if lab[u] == 1 else (inh, exc)
            if directed:
                out_row, in_col = con[u, :], con[:, u]
                within[u] = np.abs(out_row[same]).sum() + np.abs(in_col[same]).sum()
                cross[u] = np.abs(out_row[other]).sum() + np.abs(in_col[other]).sum()
            else:
                within[u], cross[u] = np.abs(con[u, same]).sum(), np.abs(con[u, other]).sum()
        unit[unit_names[0]], unit[unit_names[1]] = within, cross
    return pd.DataFrame([net]), pd.DataFrame(unit, index=np.arange(n))


# --------------------------------------------------------------------------------------------
# balance and activity
# --------------------------------------------------------------------------------------------

def celltype_balance(firing_rate, labels) -> dict[str, float]:
    """Excitatory fraction and per-type mean firing rate (MATLAB ``computeCellTypeFeatures``).

    ``ExcitatoryFraction`` = E / (E + I) over the classified units. ``FiringRateRatio_EI`` is
    mean E rate over ``max(mean I rate, eps)``. ``firing_rate`` None gives NaN rates. Deviation
    from MATLAB: without any I unit the mean I rate is missing, MATLAB's ``max(NaN, eps)`` then
    divides by ``eps``; here the ratio is NaN.
    """
    lab = _labels(labels)
    is_e, is_i = lab == 1, lab == 2
    out = {"ExcitatoryFraction": float(is_e.sum() / max(is_e.sum() + is_i.sum(), 1))}
    if firing_rate is None:
        out.update(MeanFiringRate_E=np.nan, MeanFiringRate_I=np.nan, FiringRateRatio_EI=np.nan)
        return out
    fr = np.asarray(firing_rate, dtype=float).ravel()
    m_e, m_i = _nanmean(fr[is_e]), _nanmean(fr[is_i])
    out.update(MeanFiringRate_E=m_e, MeanFiringRate_I=m_i,
               FiringRateRatio_EI=m_e / max(m_i, np.finfo(float).eps) if np.isfinite(m_i) else np.nan)
    return out


def celltype_activity(unit_table: pd.DataFrame, labels) -> dict[str, float]:
    """Type means of the ISI statistics: ``Mean<CV2|FanoFactor|LvR|ISIBimodality>_<E|I>``.

    Sources are the unit columns ``CV2InterSpikeInterval``, ``FanoFactor``,
    ``RevisedLocalVariation`` and ``ISIBimodality`` (NaN if a column is missing); the mean
    skips missing values.
    """
    lab = _labels(labels)
    out = {}
    for name, col in ACTIVITY_SOURCES.items():
        vals = unit_table[col].to_numpy(float) if col in unit_table else np.full(lab.size, np.nan)
        out[f"Mean{name}_E"] = _nanmean(vals[lab == 1])
        out[f"Mean{name}_I"] = _nanmean(vals[lab == 2])
    return out


# --------------------------------------------------------------------------------------------
# correlation (computeCellTypeCorrelationFeatures)
# --------------------------------------------------------------------------------------------

def _pair_mean(w: np.ndarray, rows: np.ndarray, cols: np.ndarray, upper_only: bool) -> float:
    if rows.size == 0 or cols.size == 0:
        return float("nan")
    sub = w[np.ix_(rows, cols)]
    vals = sub[np.triu(np.ones(sub.shape, bool), 1)] if upper_only else sub.ravel()
    return _nanmean(vals)


def celltype_correlation(sttc, labels) -> tuple[dict[str, float], pd.DataFrame]:
    """Mean STTC within and across cell types (MATLAB ``computeCellTypeCorrelationFeatures``).

    ``sttc``: symmetric weighted STTC matrix. Network: ``MeanSTTC_EE`` / ``_II`` (pairs above the
    diagonal), ``MeanSTTC_EI`` (all E-I pairs) and ``STTCSynchronyIndex`` =
    (EE - EI) / (|EE| + |EI| + eps). Units: ``MeanSTTC_WithinType`` (mean with the other units of
    the same type) and ``MeanSTTC_CrossType`` (mean with the other type), NaN for unclassified
    units.
    """
    lab = _labels(labels)
    n = lab.size
    w = np.asarray(sttc, dtype=float)
    if w.shape != (n, n):
        raise ValueError(f"STTC matrix {w.shape} does not match {n} labels")
    exc, inh = np.flatnonzero(lab == 1), np.flatnonzero(lab == 2)
    ee, ii = _pair_mean(w, exc, exc, True), _pair_mean(w, inh, inh, True)
    ei = _pair_mean(w, exc, inh, False)
    with np.errstate(invalid="ignore"):
        index = (ee - ei) / (abs(ee) + abs(ei) + np.finfo(float).eps)
    within, cross = np.full(n, np.nan), np.full(n, np.nan)
    for u in range(n):
        if np.isnan(lab[u]):
            continue
        same, other = (exc[exc != u], inh) if lab[u] == 1 else (inh[inh != u], exc)
        if same.size:
            within[u] = _nanmean(w[u, same])
        if other.size:
            cross[u] = _nanmean(w[u, other])
    net = dict(zip(CORRELATION_COLUMNS, (ee, ii, ei, float(index))))
    return net, pd.DataFrame({CORRELATION_UNIT_COLUMNS[0]: within,
                              CORRELATION_UNIT_COLUMNS[1]: cross})


# --------------------------------------------------------------------------------------------
# column names
# --------------------------------------------------------------------------------------------

def celltype_column_names(group: str, algorithms: Sequence[str] = _DEFAULT_ALGORITHMS
                          ) -> tuple[list[str], list[str]]:
    """``(network, unit)`` column names of a group (graph: for the given algorithms)."""
    if group == "graph":
        net, unit = [], []
        for a in algorithms:
            n_, u_ = _graph_names(a, _CONNECTIVITY[a][1])
            net += n_
            unit += u_
        return net, unit
    if group == "balance":
        return list(BALANCE_COLUMNS), []
    if group == "activity":
        return list(ACTIVITY_COLUMNS), []
    if group == "burst":
        from ..ei.metrics import cell_type_burst_feature_names

        net, unit, _ = cell_type_burst_feature_names()
        return net, unit
    if group == "correlation":
        return list(CORRELATION_COLUMNS), list(CORRELATION_UNIT_COLUMNS)
    if group == "spatial":
        return _spatial_names()
    raise ValueError(f"unknown cell-type group {group!r}; use {CELLTYPE_GROUPS}")


def celltype_spatial(xy, labels, firing_rate=None) -> tuple[dict[str, float], pd.DataFrame]:
    """Label-dependent spatial features (MATLAB ``computeSpatialFeatures`` with labels and
    ``computeSpatialEIBalance``): E / I spread and firing-rate gradients, nearest-neighbour
    composition, spatial mixing, and the spatial variability and autocorrelation of the E/I
    balance. ``xy``: unit positions [unit, 2] (um). Returns network values and a unit frame.
    """
    from ..features.spatial import is_label_column, spatial_ei_balance, spatial_features

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    lab = _labels(labels)
    net, unit = spatial_features(xy, xy, lab, firing_rate)
    out = {k: v for k, v in net.items() if is_label_column(k)}
    out.update(spatial_ei_balance(xy, lab)[0])
    unit_cols = [c for c in unit.columns if is_label_column(c)]
    return out, unit[unit_cols].reset_index(drop=True)


def _spatial_names() -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1000, (12, 2))
    net, unit = celltype_spatial(xy, np.r_[np.ones(8), 2 * np.ones(4)], rng.uniform(0.1, 5, 12))
    return list(net), list(unit.columns)


# --------------------------------------------------------------------------------------------
# a processed project
# --------------------------------------------------------------------------------------------

def _spike_trains(root: Path, exp, recs: pd.DataFrame):
    """Yield ``(recording row, {unit_id: spike times (s)})`` for the recordings of ``recs``."""
    from ..acquisition.sort import load_sorting
    from ..acquisition.split import load_pieces

    for well_id, wr in recs.groupby("well_id", sort=False):
        folder = root / "wells" / str(well_id)
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["stages"]
        pieces = {(p.segment_index, p.window_index): p
                  for p in load_pieces(folder, m["split"]["outputs"])}
        fs = float(load_sorting(folder, m["sort"]["outputs"]).get_sampling_frequency())
        for _, rr in wr.iterrows():
            piece = pieces[(int(rr["segment_index"]), int(rr["window_index"]))]
            uids = exp.units.loc[exp.units["recording_id"] == rr["recording_id"],
                                 "unit_id"].astype(int).to_numpy()
            yield rr, {int(u): np.asarray(piece.sorting.get_unit_spike_train(int(u)),
                                          dtype=np.int64) / fs for u in uids}


def _arrays(root: Path, rr, unit_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Connectivity arrays of a recording, rows / columns in the order of ``unit_ids``."""
    path = root / "wells" / str(rr["well_id"]) / "features" / (
        f"arrays_{int(rr['segment_index']):02d}_{int(rr['window_index']):02d}.npz")
    if not path.is_file():
        return {}
    out = {}
    with np.load(path) as z:
        stored = z["unit_ids"] if "unit_ids" in z else np.empty(0, dtype=int)
        pos = {int(u): i for i, u in enumerate(stored)}
        if not all(int(u) in pos for u in unit_ids):
            return {}
        order = np.array([pos[int(u)] for u in unit_ids], dtype=int)
        for name in ("ccg_bd", "sttc_bu", "sttc_wu", "ddc_bd"):
            if name in z:
                a = np.asarray(z[name], dtype=float)
                out[name] = a[np.ix_(order, order)]
    return out


def _pooled(trains: Mapping[int, np.ndarray], unit_ids: np.ndarray):
    parts = [np.asarray(trains[int(u)], dtype=float) for u in unit_ids]
    if not parts:
        return np.empty(0), np.empty(0, dtype=np.int64)
    st = np.concatenate(parts)
    su = np.repeat(np.arange(len(parts)), [p.size for p in parts])
    order = np.argsort(st, kind="stable")
    return st[order], su[order]


def _well_detect_options(root: Path, well_id: str, unit_table: pd.DataFrame,
                         cache: dict[str, Any]) -> DetectOptions:
    """Burst detector options of a well, from the ``bursts`` parameters of its features stage."""
    import json

    from ..features.bursts import detect_options
    from ..features.registry import family_params

    if well_id not in cache:
        m = json.loads((root / "wells" / well_id / "manifest.json").read_text(encoding="utf-8"))
        values = (((m.get("config") or {}).get("run") or {}).get("features") or {}).get("params") or {}
        cache[well_id] = family_params("bursts", values.get("bursts"))
    p = cache[well_id]
    fr = unit_table["FiringRate"].to_numpy(float) if "FiringRate" in unit_table else None
    cv = (unit_table["CVInterSpikeInterval"].to_numpy(float)
          if "CVInterSpikeInterval" in unit_table else None)
    return detect_options(p, fr, cv)


def celltype_recording_features(root: str | Path, celltype, label_column: str = "label",
                                recordings: Iterable[str] | None = None,
                                groups: Sequence[str] = CELLTYPE_GROUPS, seed: int = 0, *,
                                experiment=None, small_worldness_iterations: int = 100,
                                burst_options: Mapping[str, Any] | None = None,
                                burst_ei=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified features of the recordings of a processed project (MATLAB
    ``computeCellTypeFeatures``).

    ``celltype``: a ``CellTypeResult`` or its ``units`` table (index ``unit_key`` =
    ``"<well_id>:<unit_id>"``, one label per unit, 1 = E, 2 = I; other values and units not in
    the table are unclassified). ``label_column`` selects the labels. ``recordings``: recording
    ids (default all); ``groups``: subset of :data:`CELLTYPE_GROUPS`; ``experiment``: an
    already loaded ``Experiment`` of the project. ``seed`` is the base seed of the stochastic
    steps (burst detection, rate-matched nulls, modularity, small-worldness), derived per
    recording and stage.

    The graph and correlation groups read the connectivity arrays of the features stage
    (``ccg_bd``, ``sttc_bu`` / ``sttc_wu``, ``ddc_bd``); recordings without them get NaN
    columns and one warning. Bursts are detected on all units of a recording (whatever their
    label) with the ``bursts`` family parameters the well's features stage used (so they are the
    bursts of the burst features), or with ``burst_options`` (``DetectOptions`` fields) if
    given; ``burst_ei``: ``BurstEIParams``.

    Returns ``(network_table, unit_table)``: ``recording_id`` plus columns, and
    ``recording_id`` / ``unit_id`` plus the unit columns (graph link counts, burst timing,
    STTC means), one row per unit of the recording.
    """
    from ..ei.metrics import BurstEIParams, compute_cell_type_burst_ei
    from ..ml.experiment import Experiment

    bad = set(groups) - set(CELLTYPE_GROUPS)
    if bad:
        raise ValueError(f"unknown cell-type groups {sorted(bad)}; use {CELLTYPE_GROUPS}")
    root = Path(root)
    exp = experiment if experiment is not None else Experiment.from_project(root)
    table = celltype.units if hasattr(celltype, "units") else celltype
    labels = pd.to_numeric(table[label_column], errors="coerce")
    labels = labels.where(labels.isin([1.0, 2.0]))
    recs = exp.recordings
    if recordings is not None:
        recs = recs[recs["recording_id"].isin(list(recordings))]
    fixed_opts = DetectOptions(**dict(burst_options)) if burst_options is not None else None
    well_opts: dict[str, Any] = {}
    bp = burst_ei or BurstEIParams()
    need_trains = "burst" in groups
    algorithms: set[str] = set()
    missing_conn = 0
    missing_pos = 0
    net_rows: list[dict[str, Any]] = []
    unit_parts: list[pd.DataFrame] = []

    if need_trains:
        source = _spike_trains(root, exp, recs)
    else:
        source = ((rr, None) for _, rr in recs.iterrows())
    for rr, trains in source:
        rid = str(rr["recording_id"])
        ut = exp.units[exp.units["recording_id"] == rid]
        if ut.empty:
            continue
        unit_ids = ut["unit_id"].astype(int).to_numpy()
        keys = [f"{rr['well_id']}:{u}" for u in unit_ids]
        lab = labels.reindex(keys).to_numpy(float)
        net: dict[str, Any] = {"recording_id": rid}
        unit = pd.DataFrame({"recording_id": rid, "unit_id": unit_ids})
        arr = _arrays(root, rr, unit_ids) if ({"graph", "correlation"} & set(groups)) else {}

        if "graph" in groups:
            conn = {}
            for alg, (name, directed) in _CONNECTIVITY.items():
                if name in arr:
                    conn[alg] = {"bd" if directed else "bu": arr[name]}
            algorithms |= set(conn)
            if not conn:
                missing_conn += 1
            else:
                nw, un = celltype_graph_features(conn, lab, small_worldness_iterations,
                                                 int_seed(seed, "celltype", rid, "graph"))
                net.update(nw.iloc[0].to_dict())
                for c in un:
                    unit[c] = un[c].to_numpy()
        if "balance" in groups:
            fr = ut["FiringRate"].to_numpy(float) if "FiringRate" in ut else None
            net.update(celltype_balance(fr, lab))
        if "activity" in groups:
            net.update(celltype_activity(ut, lab))
        if "burst" in groups:
            st, su = _pooled(trains, unit_ids)
            duration = float(rr["duration_s"])
            if not np.isfinite(duration) or duration <= 0:
                duration = float(st.max() + np.finfo(float).eps) if st.size else 1.0
            if unit_ids.size and st.size:
                opts = fixed_opts or _well_detect_options(root, str(rr["well_id"]), ut, well_opts)
                bursts, _ = detect_network_bursts(
                    st, su, duration, opts, rng=make_rng(seed, "celltype", rid, "bursts"))
                nb, ub = compute_cell_type_burst_ei(
                    st, su, lab, bursts, duration, bp,
                    seed=make_rng(seed, "celltype", rid, "burst_ei"))
                net.update(nb.iloc[0].to_dict())
                for c in ub:
                    unit[c] = ub[c].to_numpy()
        if "spatial" in groups:
            if {"x_um", "y_um"} <= set(ut.columns) and ut[["x_um", "y_um"]].notna().any().all():
                fr = ut["FiringRate"].to_numpy(float) if "FiringRate" in ut else None
                nw, un = celltype_spatial(ut[["x_um", "y_um"]].to_numpy(float), lab, fr)
                net.update(nw)
                for c in un:
                    unit[c] = un[c].to_numpy()
            else:
                missing_pos += 1
        if "correlation" in groups:
            if "sttc_wu" in arr:
                nw, un = celltype_correlation(arr["sttc_wu"], lab)
                net.update(nw)
                for c in un:
                    unit[c] = un[c].to_numpy()
            else:
                missing_conn += 1
        net_rows.append(net)
        unit_parts.append(unit)

    if missing_pos:
        log.warning("%d recordings have no unit positions (x_um / y_um; recompute the features "
                    "stage); their spatial columns are NaN", missing_pos)
    if missing_conn:
        log.warning("%d recording-groups have no connectivity arrays (run the ccg / sttc feature "
                    "families); their graph / correlation columns are NaN", missing_conn)
    network = pd.DataFrame(net_rows, columns=None) if net_rows else pd.DataFrame(
        columns=["recording_id"])
    units = pd.concat(unit_parts, ignore_index=True) if unit_parts else pd.DataFrame(
        columns=["recording_id", "unit_id"])
    # fixed column set: groups that gave nothing for any recording still exist, as NaN
    algs = [a for a in _CONNECTIVITY if a in algorithms] or list(_DEFAULT_ALGORITHMS)
    for g in groups:
        nn, uu = celltype_column_names(g, algs)
        for cols, frame in ((nn, network), (uu, units)):
            for c in cols:
                if c not in frame:
                    frame[c] = np.nan
    return network, units
