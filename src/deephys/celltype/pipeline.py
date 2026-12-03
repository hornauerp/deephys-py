"""Cell-type pipeline orchestration: project outputs in, unit labels out.

``assemble_inputs`` gathers, from a project processed by ``deephys run`` / ``deephys import``,
what the stages need: firing rates per unit and recording with the dose, and the baseline
recording's waveforms, ACGs and spike trains per neuron. ``run_celltype`` then runs the
default MATLAB DeePhys path:

    responders -> features -> kNN graph -> enrichment seeds -> label propagation
    (-> per-culture composition)

Labels can also come from the metadata instead of a drug: a column naming the cell type of a
culture (e.g. pure excitatory and pure inhibitory cultures) or a per-unit label table. The
labelled units then train the propagation and the composition directly, without responders
and seeds, and a leave-one-culture-out check reports how well each labelled culture's type is
recovered from the others. Both sources can be combined.

Every stage's output is kept on the returned :class:`CellTypeResult`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ..ml.experiment import Experiment
from .features import FeatureParams
from .responders import ResponderParams

log = logging.getLogger(__name__)


class CellTypeParams(BaseModel):
    """Default path settings (MATLAB ``CellTypeClassifier.returnDefaultParams``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    responders: ResponderParams = ResponderParams()
    features: FeatureParams = FeatureParams()
    n_neighbors: int = Field(default=50, gt=0)
    resolution: float = Field(default=1.0, gt=0)
    restarts: int = Field(default=30, gt=0)
    seed_fdr: float = Field(default=0.05, gt=0, lt=1)
    stratify_enrichment: bool = True
    max_iter: int = 100
    tol: float = 1e-4
    composition: bool = True
    seed: int = 42
    # Metadata labels: each class needs this many labelled units from this many cultures, so
    # that the classifier learns the cell type rather than one culture.
    min_label_units: int = Field(default=20, gt=0)
    min_label_cultures: int = Field(default=2, gt=0)


@dataclass
class CellTypeInputs:
    """Inputs of the pipeline; arrays are row-aligned with ``units``."""

    units: pd.DataFrame  # index unit_key; culture, norm_group, well_id, unit_id, n_spikes, ...
    rates: pd.DataFrame  # long: unit_key, culture, recording_id, dose, firing_rate, duration_s, ...
    waveforms: np.ndarray  # [n, samples] baseline waveforms
    waveform_sr: np.ndarray  # [n] sampling rate of each waveform (Hz)
    acgs: np.ndarray  # [n, bins]
    acg_bin_size: float
    acg_lag: float
    spike_trains: list[np.ndarray]  # baseline spike times (s)
    counts: Callable[[str, str, float], np.ndarray] | None = None
    # Known cell types from the metadata, index unit_key: 1 excitatory, 2 inhibitory, NaN unknown
    labels: pd.Series | None = None
    notes: list[str] = field(default_factory=list)  # warnings found while assembling


@dataclass
class CellTypeResult:
    units: pd.DataFrame  # per neuron: label, p_inhibitory, confidence, responsive, seed role, ...
    responders: pd.DataFrame
    features: Any
    graph: Any
    seeds: Any  # enrichment seeds; None without a drug response
    classification: Any
    composition: Any = None
    params: CellTypeParams = field(default_factory=CellTypeParams)
    source: str = "response"  # where the training labels came from: "response", "metadata", "both"
    label_check: pd.DataFrame | None = None  # leave-one-culture-out check of the metadata labels


# ---- metadata labels ------------------------------------------------------------------------
_LABEL_NAMES = {"e": 1, "exc": 1, "excitatory": 1, "1": 1, "1.0": 1,
                "i": 2, "inh": 2, "inhibitory": 2, "2": 2, "2.0": 2}


def _label_code(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    return float(_LABEL_NAMES.get(str(value).strip().lower(), np.nan))


def map_labels(values, label_values: dict | None = None) -> pd.Series:
    """Metadata values as cell-type labels: 1 excitatory, 2 inhibitory, NaN to be labelled.

    Values that name a type are read as such ("E", "I", "excitatory", "inhibitory", 1, 2; case
    and spaces ignored). ``label_values`` maps further metadata values to a type, e.g.
    ``{"pure E": "E", "pure I": "I"}``. Everything else (e.g. "mixed", empty cells) is left to
    be labelled.
    """
    s = pd.Series(values)
    table = {}
    for key, v in (label_values or {}).items():
        code = _label_code(v)
        if np.isnan(code):
            raise ValueError(f"label_values must map to E or I (or 1 / 2); {key!r} maps to {v!r}")
        table[str(key).strip()] = code

    def one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        return table.get(str(v).strip(), _label_code(v))

    return s.map(one).astype(float)


def _unit_label_series(unit_labels, label_values: dict | None) -> pd.Series:
    """Per-unit labels as a Series indexed by unit key ("<well_id>:<unit_id>")."""
    if isinstance(unit_labels, pd.Series):
        return map_labels(unit_labels, label_values).set_axis(unit_labels.index.astype(str))
    t = pd.DataFrame(unit_labels)
    missing = {"well_id", "unit_id", "label"} - set(t.columns)
    if missing:
        raise KeyError(f"unit_labels needs the columns well_id, unit_id and label; missing {sorted(missing)}")
    keys = t["well_id"].astype(str) + ":" + t["unit_id"].astype(int).astype(str)
    return map_labels(t["label"].to_numpy(), label_values).set_axis(keys.to_numpy())


def label_confounds(cultures: pd.DataFrame, labelled: pd.Series,
                    label_value: pd.Series | None = None) -> list[str]:
    """Metadata columns that a classifier could learn instead of, or together with, the cell type.

    ``cultures``: one row per culture (index), metadata columns. ``labelled``: per culture
    either a bool (labelled or not) or its class (``"excitatory"``, ``"inhibitory"``,
    ``"mixed"``; missing: not labelled). ``label_value``: the raw label column per culture;
    columns that only restate it (one value per label value and back, e.g. a fraction of E
    neurons next to "pure E") are skipped, as are columns with a different value for every
    culture (identifiers, which no other culture can share).

    Two checks, per column:

    - the excitatory- and the inhibitory-labelled cultures never share a value (both classes
      from at least two cultures): the classifier can separate the labels by that column
      (plate, batch, age) instead of by the cell type;
    - the labelled cultures never share a value with the others: the labels of the other
      cultures extrapolate across that difference.
    """
    notes = []
    lab = labelled.reindex(cultures.index)
    if lab.dropna().map(lambda v: isinstance(v, (bool, np.bool_))).all():
        has = lab.fillna(False).astype(bool)
        cls = pd.Series(np.nan, index=cultures.index, dtype=object)
    else:
        has, cls = lab.notna(), lab
    restates = set()
    if label_value is not None:
        lv = label_value.reindex(cultures.index).astype(str)
        for col in cultures.columns:
            v = cultures[col]
            ok = v.notna()
            if ok.any() and (v[ok].astype(str).groupby(lv[ok]).nunique() == 1).all() and                     (lv[ok].groupby(v[ok].astype(str)).nunique() == 1).all():
                restates.add(col)

    def values(mask, col):
        return {str(v) for v in cultures.loc[mask, col].dropna()}

    e, i = cls == "excitatory", cls == "inhibitory"
    for col in cultures.columns:
        present = cultures[col].dropna()
        if col in restates or (len(present) > 2 and present.astype(str).nunique() == len(present)):
            continue
        ve, vi = values(e, col), values(i, col)
        if e.sum() >= 2 and i.sum() >= 2 and ve and vi and ve.isdisjoint(vi):
            notes.append(f"the excitatory- and inhibitory-labelled cultures differ in {col!r} "
                         f"({', '.join(sorted(ve)[:3])} vs {', '.join(sorted(vi)[:3])}); the classifier "
                         "may separate the labels by that difference instead of by the cell type")
            continue
        if has.all() or not has.any():
            continue
        a, b = values(has, col), values(~has, col)
        if a and b and a.isdisjoint(b):
            notes.append(f"the labelled cultures differ from the others in {col!r} "
                         f"({', '.join(sorted(a)[:3])} vs {', '.join(sorted(b)[:3])}); the classifier may "
                         "learn that difference together with the cell type")
    return notes


def _culture_class(labels: pd.Series):
    """Class of a culture's labelled units: "excitatory", "inhibitory", "mixed" or NaN."""
    kinds = set(labels.dropna())
    if not kinds:
        return np.nan
    return "excitatory" if kinds == {1.0} else "inhibitory" if kinds == {2.0} else "mixed"


# ---- inputs from a project -----------------------------------------------------------------
def assemble_inputs(root: str | Path, dose_column: str | None = None, *,
                    baseline_dose: float | None = None, baseline_query: str | None = None,
                    label_column: str | None = None, label_values: dict | None = None,
                    unit_labels=None,
                    identity_keys: Sequence[str] = ("chip_id", "plating_date"),
                    norm_column: str | None = "chip_id", query: str | None = None,
                    accepted_types: Sequence[int] | None = (1,),
                    require_ks_good: bool = True) -> CellTypeInputs:
    """Collect pipeline inputs from a processed project.

    ``dose_column``: metadata column with the perturbation level of each recording (the
    MATLAB GroupingVar, e.g. a concentration). The baseline recording of a well is the one with
    ``baseline_dose`` (default: its lowest dose); its waveforms, ACGs and spike trains define
    the neurons' features, so the features stay free of the perturbation. ``query`` filters
    unit rows (pandas query) before anything else. ``norm_column`` is a metadata column, or
    ``"culture"`` for one normalisation group per culture.

    Without a drug, give ``label_column`` and/or ``unit_labels`` instead of ``dose_column``.
    ``label_column`` is a metadata column naming the cell type of a culture, mapped by
    ``label_values`` (see :func:`map_labels`; values it does not list are to be labelled).
    ``unit_labels`` is a per-unit table (columns ``well_id``, ``unit_id``, ``label``, or a
    Series indexed by ``"<well_id>:<unit_id>"``) and takes precedence over the column. Without
    a dose column the baseline recording is the first piece of each well, or the first one
    matching ``baseline_query`` (pandas query on the recording's metadata, e.g.
    ``"segment_label == 'baseline'"``). The labels go to :attr:`CellTypeInputs.labels`;
    metadata columns in which the labelled cultures differ from all others are reported in
    :attr:`CellTypeInputs.notes`.

    With labels from pure cultures, do not z-score per culture (``norm_column="culture"``) or per
    chip when a chip holds only one type: that removes the difference between the types;
    :func:`run_celltype` refuses it.

    Unit selection for the cell-type step is stricter than for features: by default only units
    that Bombcell calls good (``accepted_types=(1,)``) and Kilosort labels good
    (``require_ks_good``), as in the published method. Units with few spikes or multi-unit
    activity carry little cell-type information; after propagation from balanced seeds they
    sit near P = 0.5 and about half of them would be called inhibitory. Wells without
    Kilosort labels skip that criterion (with a warning). ``accepted_types=None`` keeps every
    unit the curation stage accepted.
    """
    from ..acquisition.sort import load_sorting
    from ..acquisition.split import load_pieces
    from ..features.acg import compute_acg

    root = Path(root)
    exp = Experiment.from_project(root)
    units = exp.units
    if units.empty:
        raise ValueError(f"No unit features under {root}")
    if dose_column is None and label_column is None and unit_labels is None:
        raise ValueError("Give a dose column (drug response), a label column or unit labels (metadata labels)")
    for kind, col in (("Dose", dose_column), ("Label", label_column)):
        if col is not None and col not in units.columns:
            raise KeyError(f"{kind} column {col!r} not in the metadata: {exp.metadata_columns}")
    if query:
        units = units.query(query)
    if dose_column is not None:
        # Recordings without a dose (e.g. a washout without metadata) take no part; dropping
        # them first also keeps each neuron in one culture.
        dose_known = pd.to_numeric(units[dose_column], errors="coerce").notna()
        if not dose_known.all():
            log.info("%d unit rows without a dose are left out", int((~dose_known).sum()))
            units = units[dose_known]
    units = units.assign(culture=exp.culture_ids(units, identity_keys).to_numpy(),
                         unit_key=units["well_id"].astype(str) + ":" + units["unit_id"].astype(int).astype(str))
    dur = exp.recordings.set_index("recording_id")["duration_s"]
    meta_cols = [c for c in exp.metadata_columns if c in units.columns and c != dose_column]
    base_cols = ["unit_key", "culture", "recording_id", "well_id", "segment_index", "window_index", "FiringRate"]
    rates = units[base_cols + ([dose_column] if dose_column else []) + meta_cols].rename(
        columns={"FiringRate": "firing_rate", **({dose_column: "dose"} if dose_column else {})}).copy()
    rates["dose"] = pd.to_numeric(rates["dose"], errors="coerce") if dose_column else np.nan
    rates["duration_s"] = rates["recording_id"].map(dur).to_numpy()

    rows, wfs, srs, acgs, trains = [], [], [], [], []
    acg_bin = acg_lag = None
    piece_trains: dict[tuple[str, int, int], Any] = {}
    for well_id, wr in rates.groupby("well_id"):
        folder = root / "wells" / str(well_id)
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["stages"]
        out = m["features"]["outputs"]
        pieces = {(p.segment_index, p.window_index): p for p in load_pieces(folder, m["split"]["outputs"])}
        fs = float(load_sorting(folder, m["sort"]["outputs"]).get_sampling_frequency())
        for key, piece in pieces.items():
            piece_trains[(str(well_id), *key)] = (piece.sorting, fs)
        recs = wr.drop_duplicates("recording_id").set_index("recording_id")
        if dose_column is not None:
            recs = recs[recs["dose"].notna()]
        if recs.empty:
            continue
        if baseline_query:
            hit = recs.query(baseline_query)
            if hit.empty:
                log.warning("%s: no recording matches the baseline query %r", well_id, baseline_query)
                continue
            base = hit.sort_values(["segment_index", "window_index"]).iloc[0]
        elif dose_column is not None and baseline_dose is not None:
            hit = recs[np.isclose(recs["dose"], baseline_dose)]
            if hit.empty:
                log.warning("%s: no recording at baseline dose %s", well_id, baseline_dose)
                continue
            base = hit.sort_values(["segment_index", "window_index"]).iloc[0]
        elif dose_column is not None:
            base = recs.sort_values(["dose", "segment_index", "window_index"]).iloc[0]
        else:
            base = recs.sort_values(["segment_index", "window_index"]).iloc[0]
        seg, win = int(base["segment_index"]), int(base["window_index"])
        arr_file = folder / "features" / f"arrays_{seg:02d}_{win:02d}.npz"
        if arr_file.name not in {Path(f).name for f in out.get("array_files", [])}:
            log.warning("%s: no feature arrays for the baseline piece", well_id)
            continue
        with np.load(arr_file) as z:
            ids = z["unit_ids"].astype(int)
            wf, wf_t = z["waveform_aligned"], z["waveform_aligned__coords"]
            acg, acg_t = z["acg"], z["acg__coords"]
        b = float(np.median(np.diff(acg_t)))
        lag = float(np.max(np.abs(acg_t)))
        if acg_bin is None:
            acg_bin, acg_lag = b, lag
        elif not (np.isclose(b, acg_bin) and np.isclose(lag, acg_lag)):
            raise ValueError(f"{well_id}: ACG grid differs from the other wells")
        sorting, fs_w = piece_trains[(str(well_id), seg, win)]
        sr = 1.0 / float(np.median(np.diff(wf_t)))
        base_units = wr[wr["recording_id"] == base.name].drop_duplicates("unit_key")
        types = _unit_types(folder, m, str(well_id), accepted_types, require_ks_good)
        for i, uid in enumerate(ids):
            ukey = f"{well_id}:{uid}"
            r = base_units[base_units["unit_key"] == ukey]
            if r.empty or (types is not None and not types.get(int(uid), (False,))[0]):
                continue
            t = np.asarray(sorting.get_unit_spike_train(int(uid)), dtype=np.int64) / fs_w
            # Raw pair counts, as MATLAB's computeACG gives them: the automatic smoothing scales
            # its width by the ratio of half-split to full pair counts, so peak-normalised ACGs
            # (as stored by the acg feature family) would distort it.
            acg_counts = compute_acg(t, b, lag, fs_w)
            row = r.iloc[0]
            if norm_column == "culture":
                norm_group = str(row["culture"])
            elif norm_column and norm_column in units.columns:
                norm_group = str(units.loc[r.index[0], norm_column])
            else:
                norm_group = None
            bc, ks = (types or {}).get(int(uid), (True, None, None))[1:] if types else (None, None)
            rows.append({"unit_key": ukey, "well_id": str(well_id), "unit_id": int(uid),
                         "culture": row["culture"], "baseline_recording": base.name,
                         "norm_group": norm_group, "n_spikes": int(t.size),
                         "bc_unit_type": bc, "ks_label": ks,
                         **({"label_value": row[label_column]} if label_column else {})})
            wfs.append(wf[i]), srs.append(sr), acgs.append(acg_counts), trains.append(t)
    if not rows:
        raise ValueError("No baseline units found")
    # Rates from spike counts, as identifyResponsiveUnits computes them: the FiringRate feature
    # is NaN for units with two spikes or fewer, which hides units that are silent at baseline
    # and only fire under the drug.
    counts_by_piece = {key: sorting.count_num_spikes_per_unit(outputs="dict")
                       for key, (sorting, _) in piece_trains.items()}
    n_spk = [counts_by_piece.get((str(w), int(sg), int(wi)), {}).get(int(u), 0)
             for w, sg, wi, u in zip(rates["well_id"], rates["segment_index"], rates["window_index"],
                                    rates["unit_key"].str.rsplit(":", n=1).str[1].astype(int))]
    rates["firing_rate"] = np.asarray(n_spk, dtype=float) / rates["duration_s"].to_numpy()
    unit_table = pd.DataFrame(rows).set_index("unit_key")
    rates = rates[rates["unit_key"].isin(unit_table.index)].reset_index(drop=True)

    def counts(unit_key: str, recording_id: str, bin_size_s: float) -> np.ndarray:
        well, uid = unit_key.rsplit(":", 1)
        rec = rates.loc[rates["recording_id"] == recording_id].iloc[0]
        sorting, fs_c = piece_trains[(well, int(rec["segment_index"]), int(rec["window_index"]))]
        t = np.asarray(sorting.get_unit_spike_train(int(uid)), dtype=np.int64) / fs_c
        n_bins = int(np.floor(float(rec["duration_s"]) / bin_size_s + 1e-9))
        edges = np.arange(n_bins + 1) * bin_size_s
        return np.histogram(t, edges)[0].astype(float)

    labels, notes = None, []
    if label_column is not None:
        labels = map_labels(unit_table["label_value"].to_numpy(), label_values).set_axis(unit_table.index)
    if unit_labels is not None:
        ul = _unit_label_series(unit_labels, label_values).reindex(unit_table.index)
        labels = ul if labels is None else ul.where(ul.notna(), labels)
    if labels is not None:
        log.info("metadata labels: %d excitatory, %d inhibitory, %d to be labelled",
                 int((labels == 1).sum()), int((labels == 2).sum()), int(labels.isna().sum()))
        base_rows = rates[rates["recording_id"].isin(set(unit_table["baseline_recording"]))]
        skip = {label_column, "culture"} | set(identity_keys)
        cult_meta = base_rows.drop_duplicates("culture").set_index("culture")[
            [c for c in meta_cols if c not in skip]]
        classes = labels.groupby(unit_table["culture"]).agg(_culture_class)
        value = unit_table["label_value"].groupby(unit_table["culture"]).first()             if label_column is not None else None
        notes = label_confounds(cult_meta.dropna(axis=1, how="all"), classes, value)
        for n in notes:
            log.warning("metadata labels: %s", n)

    return CellTypeInputs(units=unit_table, rates=rates, waveforms=np.asarray(wfs, dtype=float),
                          waveform_sr=np.asarray(srs), acgs=np.asarray(acgs, dtype=float),
                          acg_bin_size=float(acg_bin), acg_lag=float(acg_lag), spike_trains=trains,
                          counts=counts, labels=labels, notes=notes)


def _unit_types(folder: Path, stages: dict, well_id: str, accepted_types, require_ks_good: bool):
    """{unit_id: (selected, bombcell code, kilosort label)} from the curation table, or None."""
    if accepted_types is None and not require_ks_good:
        return None
    t = pd.read_csv(folder / stages["curate"]["outputs"]["unit_types_file"], sep="\t",
                    keep_default_na=False)
    code = pd.to_numeric(t["bc_unit_type"], errors="coerce")
    ks = t["ks_label"].astype(str).str.strip().str.lower()
    sel = pd.Series(True, index=t.index)
    if accepted_types is not None:
        sel &= code.isin(list(accepted_types))
    if require_ks_good:
        if (ks == "").all():
            log.warning("%s: no Kilosort labels; the Kilosort criterion is skipped", well_id)
        else:
            sel &= ks == "good"
    return {int(u): (bool(s), None if np.isnan(c) else int(c), k or None)
            for u, s, c, k in zip(t["unit_id"], sel, code, ks)}


# ---- the pipeline ---------------------------------------------------------------------------
def run_celltype(inputs: CellTypeInputs, params: CellTypeParams | None = None, *,
                 candidate_cultures: Sequence[str] | None = None,
                 controls: pd.Series | None = None, labels=None,
                 source: str | None = None) -> CellTypeResult:
    """Run the cell-type path.

    ``candidate_cultures``: cultures whose units may become seeds (MATLAB: the filter passed
    to ``identifyResponsiveUnits``, e.g. the transfected cultures); default all.

    ``labels``: known cell types per unit (1 excitatory, 2 inhibitory, NaN unknown; a Series
    indexed like ``inputs.units`` or an array in its row order); default ``inputs.labels``.
    ``source``: ``"response"`` (responders and enrichment seeds), ``"metadata"`` (the labelled
    units are the training set; no drug needed) or ``"both"`` (labelled units join the seeds;
    a labelled unit keeps its label where a seed disagrees). Default: ``"both"`` when there are
    labels and doses, else whichever exists. With labels, each class needs
    ``params.min_label_units`` units from ``params.min_label_cultures`` cultures, and
    :attr:`CellTypeResult.label_check` reports, per labelled culture, how many of its units the
    other labelled units give its own label (leave one culture out).
    """
    from .features import build_features
    from .graph import knn_graph
    from .propagate import classify_graph
    from .responders import call_responders
    from .seeds import select_enrichment_seeds

    p = params or CellTypeParams()
    units = inputs.units.copy()
    keys = units.index.to_numpy()
    culture = units["culture"].astype(str).to_numpy()

    known = inputs.labels if labels is None else labels
    if known is not None:
        known = (known.reindex(units.index) if isinstance(known, pd.Series)
                 else pd.Series(np.asarray(known, float), index=units.index)).astype(float)
    has_labels = known is not None and bool(known.notna().any())
    rates = inputs.rates
    has_doses = rates is not None and not rates.empty and "dose" in rates and \
        bool(pd.to_numeric(rates["dose"], errors="coerce").notna().any())
    if source is None:
        source = "both" if has_labels and has_doses else "metadata" if has_labels else "response"
    if source not in ("response", "metadata", "both"):
        raise ValueError('source must be "response", "metadata" or "both"')
    use_doses, use_labels = source != "metadata", source != "response"
    if use_doses and not has_doses:
        raise ValueError("No doses in the inputs: give labels (source='metadata') or assemble with a dose column")
    if use_labels and not has_labels:
        raise ValueError("No labelled units: assemble with label_column / unit_labels or pass labels")
    k_all = known.to_numpy() if known is not None else np.full(len(keys), np.nan)
    if use_labels:
        _check_labels(k_all, culture, p)

    if use_doses:
        resp = call_responders(rates, p.responders, counts=inputs.counts, seed=p.seed, controls=controls)
        resp = resp.reindex(keys)
        responsive = resp["responsive"].fillna(False).astype(bool).to_numpy()
        log.info("responders: %d of %d units", responsive.sum(), len(keys))
    else:
        resp = pd.DataFrame({"responsive": False}, index=units.index)
        responsive = np.zeros(len(keys), bool)

    groups = units["norm_group"].to_numpy() if units["norm_group"].notna().all() else None
    if use_labels and groups is not None:
        _check_normalisation(groups, k_all)
    feats = build_features(inputs.waveforms, inputs.waveform_sr, inputs.acgs, inputs.acg_bin_size,
                           inputs.acg_lag, norm_groups=groups, params=p.features,
                           spike_trains=inputs.spike_trains)
    X = feats.X
    finite = np.isfinite(X).all(axis=1)
    if not finite.all():
        log.warning("%d units without finite features are left unclassified", (~finite).sum())
    idx = np.flatnonzero(finite)
    G = knn_graph(X[idx], p.n_neighbors)

    eligible = np.ones(len(keys), bool) if candidate_cultures is None else np.isin(culture, list(candidate_cultures))
    # Only responders of candidate cultures are candidates (MATLAB marks no others): in a
    # culture where the drug silences interneurons, units that increase are disinhibited
    # excitatory neurons and must never seed the inhibitory class.
    candidates = responsive & eligible
    seeds = None
    inh_seed = exc_seed = np.empty(0, np.int64)
    if use_doses:
        seeds = select_enrichment_seeds(
            G, candidates[idx], eligible[idx],
            strata=culture[idx] if p.stratify_enrichment else None,
            resolution=p.resolution, restarts=p.restarts, fdr=p.seed_fdr, seed=p.seed)
        inh_seed = np.asarray(seeds.inhibitory_global, np.int64)
        exc_seed = np.asarray(seeds.excitatory_global, np.int64)
    k_graph = k_all[idx]
    lab_idx = np.flatnonzero(~np.isnan(k_graph)) if use_labels else np.empty(0, np.int64)
    # Labelled units keep their label; response seeds among them are dropped
    inh_seed = inh_seed[~np.isin(inh_seed, lab_idx)]
    exc_seed = exc_seed[~np.isin(exc_seed, lab_idx)]
    seed_idx = np.concatenate([inh_seed, exc_seed, lab_idx]).astype(int)
    seed_y = np.concatenate([np.full(len(inh_seed), 2), np.full(len(exc_seed), 1), k_graph[lab_idx]])
    clf = classify_graph(G, seed_idx, seed_y, max_iter=p.max_iter, tol=p.tol)

    out = pd.DataFrame(index=units.index)
    out["culture"] = culture
    out["responsive"] = responsive
    out["candidate"] = candidates
    out["known_label"] = k_all
    for col in ("label", "p_inhibitory", "confidence", "connectivity"):
        out[col] = np.nan
    out.iloc[idx, out.columns.get_loc("label")] = clf.labels
    out.iloc[idx, out.columns.get_loc("p_inhibitory")] = clf.p_inhibitory
    out.iloc[idx, out.columns.get_loc("confidence")] = clf.confidence
    out.iloc[idx, out.columns.get_loc("connectivity")] = clf.connectivity
    role = np.full(len(keys), "", dtype=object)
    role[idx[inh_seed]] = "inhibitory_seed"
    role[idx[exc_seed]] = "excitatory_seed"
    role[idx[lab_idx[k_graph[lab_idx] == 2]]] = "inhibitory_label"
    role[idx[lab_idx[k_graph[lab_idx] == 1]]] = "excitatory_label"
    out["seed"] = role
    out["community"] = np.nan
    if seeds is not None:
        out.iloc[idx, out.columns.get_loc("community")] = seeds.communities.labels

    label_check = _label_check(G, k_graph, culture[idx], p) if use_labels else None
    composition = None
    if p.composition:
        # Response seeds are a balanced typical subset, counted with their label outside the
        # EM; every labelled unit of pure cultures enters the EM like any unit.
        composition = _composition(out, feats, idx, seed_idx, seed_y, units, p,
                                   seeds_are_known=source != "metadata")
    log.info("cell types from %s: %d excitatory, %d inhibitory, %d unlabelled", source,
             int((out["label"] == 1).sum()), int((out["label"] == 2).sum()), int(out["label"].isna().sum()))
    return CellTypeResult(units=out, responders=resp, features=feats, graph=G, seeds=seeds,
                          classification=clf, composition=composition, params=p, source=source,
                          label_check=label_check)


def _check_labels(k: np.ndarray, culture: np.ndarray, p: CellTypeParams) -> None:
    """Both classes present, each with enough units from enough cultures."""
    lab = ~np.isnan(k)
    other = set(np.unique(k[lab])) - {1.0, 2.0}
    if other:
        raise ValueError(f"Labels must be 1 (excitatory) or 2 (inhibitory), got {sorted(other)}")
    for code, name in ((1.0, "excitatory"), (2.0, "inhibitory")):
        sel = lab & (k == code)
        n, n_cult = int(sel.sum()), len(set(culture[sel]))
        if n < p.min_label_units:
            raise ValueError(f"Only {n} labelled {name} units; at least {p.min_label_units} are needed "
                             "(CellTypeParams.min_label_units)")
        if n_cult < p.min_label_cultures:
            raise ValueError(f"The labelled {name} units come from {n_cult} culture(s); at least "
                             f"{p.min_label_cultures} are needed, so that the classifier learns the cell type "
                             "and not one culture (CellTypeParams.min_label_cultures)")


def _check_normalisation(groups: np.ndarray, k: np.ndarray) -> None:
    """Refuse normalisation groups that hold labelled units of one type only.

    Z-scoring within such a group (a pure culture, or a chip of pure cultures of one type)
    removes exactly the difference between the types that the labels are meant to teach.
    """
    groups = np.asarray(groups).astype(str)
    for g in np.unique(groups):
        kg = k[groups == g]
        if np.all(~np.isnan(kg)) and len(np.unique(kg)) == 1:
            name = "excitatory" if kg[0] == 1 else "inhibitory"
            raise ValueError(
                f"Normalisation group {g!r} holds only labelled {name} units: z-scoring within it removes "
                "the difference between the cell types. Assemble with norm_column=None, or with a column "
                "whose groups mix labelled and other cultures")


def _label_check(G, k_graph: np.ndarray, culture: np.ndarray, p: CellTypeParams) -> pd.DataFrame:
    """Leave one labelled culture out: label it from the other labelled units, compare.

    One row per labelled culture: its label (or "mixed"), units, units reached, and the share
    of reached units given their own label. NaN where the other cultures lack a class.
    """
    from .propagate import classify_graph

    rows = []
    lab = ~np.isnan(k_graph)
    for c in sorted(set(culture[lab])):
        test = np.flatnonzero(lab & (culture == c))
        train = np.flatnonzero(lab & (culture != c))
        y_test = k_graph[test]
        kinds = set(y_test)
        label = ("excitatory" if kinds == {1.0} else "inhibitory") if len(kinds) == 1 else "mixed"
        row = {"culture": c, "label": label, "n_units": int(test.size), "n_reached": 0, "agreement": np.nan}
        if len(set(k_graph[train])) == 2:
            res = classify_graph(G, train, k_graph[train], max_iter=p.max_iter, tol=p.tol)
            pred = res.labels[test]
            reached = ~np.isnan(pred)
            row["n_reached"] = int(reached.sum())
            if reached.any():
                row["agreement"] = float(np.mean(pred[reached] == y_test[reached]))
        rows.append(row)
    return pd.DataFrame(rows, columns=["culture", "label", "n_units", "n_reached", "agreement"])


def _composition(out, feats, idx, seed_idx, seed_y, units, p, seeds_are_known: bool = True):
    """Per-culture composition and calibrated identities (``estimateComposition``).

    Trained on the training units of the graph: response seeds are counted with their label
    outside the EM, as MATLAB does for seeds (``seeds_are_known``); metadata labels of pure
    cultures enter the EM like any unit. Adds ``p_inhibitory_composition`` and
    ``label_composition`` to ``out``.
    """
    from .composition import estimate_composition

    # MATLAB estimateComposition uses the normalised features without the group weights; with
    # them every column shrinks ~20-fold and the ridge penalty dominates the classifier.
    comp = estimate_composition(feats.X_normalized[idx], out["culture"].to_numpy()[idx], seed_idx, seed_y,
                                seed=p.seed, seeds_are_known=seeds_are_known,
                                n_spikes=units["n_spikes"].to_numpy()[idx])
    out["p_inhibitory_composition"] = np.nan
    out["label_composition"] = np.nan
    out.iloc[idx, out.columns.get_loc("p_inhibitory_composition")] = comp.probability
    out.iloc[idx, out.columns.get_loc("label_composition")] = comp.labels
    return comp
