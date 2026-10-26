"""Cell-type pipeline orchestration: project outputs in, unit labels out.

``assemble_inputs`` gathers, from a project processed by ``deephys run`` / ``deephys import``,
what the stages need: firing rates per unit and recording with the dose, and the baseline
recording's waveforms, ACGs and spike trains per neuron. ``run_celltype`` then runs the
default MATLAB DeePhys path:

    responders -> features -> kNN graph -> enrichment seeds -> label propagation
    (-> per-culture composition)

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


@dataclass
class CellTypeResult:
    units: pd.DataFrame  # per neuron: label, p_inhibitory, confidence, responsive, seed role, ...
    responders: pd.DataFrame
    features: Any
    graph: Any
    seeds: Any
    classification: Any
    composition: Any = None
    params: CellTypeParams = field(default_factory=CellTypeParams)


# ---- inputs from a project -----------------------------------------------------------------
def assemble_inputs(root: str | Path, dose_column: str, *, baseline_dose: float | None = None,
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
    if dose_column not in units.columns:
        raise KeyError(f"Dose column {dose_column!r} not in the metadata: {exp.metadata_columns}")
    if query:
        units = units.query(query)
    # Recordings without a dose (e.g. a washout without metadata) take no part; dropping them
    # first also keeps each neuron in one culture.
    dose_known = pd.to_numeric(units[dose_column], errors="coerce").notna()
    if not dose_known.all():
        log.info("%d unit rows without a dose are left out", int((~dose_known).sum()))
        units = units[dose_known]
    units = units.assign(culture=exp.culture_ids(units, identity_keys).to_numpy(),
                         unit_key=units["well_id"].astype(str) + ":" + units["unit_id"].astype(int).astype(str))
    dur = exp.recordings.set_index("recording_id")["duration_s"]
    rates = units[["unit_key", "culture", "recording_id", "well_id", "segment_index", "window_index",
                   dose_column, "FiringRate"] + [c for c in exp.metadata_columns
                                                 if c in units.columns and c != dose_column]].rename(
        columns={dose_column: "dose", "FiringRate": "firing_rate"}).copy()
    rates["dose"] = pd.to_numeric(rates["dose"], errors="coerce")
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
        doses = wr.drop_duplicates("recording_id").set_index("recording_id")
        doses = doses[doses["dose"].notna()]
        if doses.empty:
            continue
        if baseline_dose is None:
            base = doses.sort_values(["dose", "segment_index", "window_index"]).iloc[0]
        else:
            hit = doses[np.isclose(doses["dose"], baseline_dose)]
            if hit.empty:
                log.warning("%s: no recording at baseline dose %s", well_id, baseline_dose)
                continue
            base = hit.sort_values(["segment_index", "window_index"]).iloc[0]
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
                         "bc_unit_type": bc, "ks_label": ks})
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

    return CellTypeInputs(units=unit_table, rates=rates, waveforms=np.asarray(wfs, dtype=float),
                          waveform_sr=np.asarray(srs), acgs=np.asarray(acgs, dtype=float),
                          acg_bin_size=float(acg_bin), acg_lag=float(acg_lag), spike_trains=trains,
                          counts=counts)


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
                 controls: pd.Series | None = None) -> CellTypeResult:
    """Run the default cell-type path.

    ``candidate_cultures``: cultures whose units may become seeds (MATLAB: the filter passed
    to ``identifyResponsiveUnits``, e.g. the transfected cultures); default all.
    """
    from .features import build_features
    from .graph import knn_graph
    from .propagate import classify_graph
    from .responders import call_responders
    from .seeds import select_enrichment_seeds

    p = params or CellTypeParams()
    units = inputs.units.copy()
    keys = units.index.to_numpy()

    resp = call_responders(inputs.rates, p.responders, counts=inputs.counts, seed=p.seed,
                           controls=controls)
    resp = resp.reindex(keys)
    responsive = resp["responsive"].fillna(False).astype(bool).to_numpy()
    log.info("responders: %d of %d units", responsive.sum(), len(keys))

    groups = units["norm_group"].to_numpy() if units["norm_group"].notna().all() else None
    feats = build_features(inputs.waveforms, inputs.waveform_sr, inputs.acgs, inputs.acg_bin_size,
                           inputs.acg_lag, norm_groups=groups, params=p.features,
                           spike_trains=inputs.spike_trains)
    X = feats.X
    finite = np.isfinite(X).all(axis=1)
    if not finite.all():
        log.warning("%d units without finite features are left unclassified", (~finite).sum())
    idx = np.flatnonzero(finite)
    G = knn_graph(X[idx], p.n_neighbors)

    culture = units["culture"].astype(str).to_numpy()
    eligible = np.ones(len(keys), bool) if candidate_cultures is None else np.isin(culture, list(candidate_cultures))
    # Only responders of candidate cultures are candidates (MATLAB marks no others): in a
    # culture where the drug silences interneurons, units that increase are disinhibited
    # excitatory neurons and must never seed the inhibitory class.
    candidates = responsive & eligible
    seeds = select_enrichment_seeds(
        G, candidates[idx], eligible[idx],
        strata=culture[idx] if p.stratify_enrichment else None,
        resolution=p.resolution, restarts=p.restarts, fdr=p.seed_fdr, seed=p.seed)
    seed_idx = np.concatenate([seeds.inhibitory_global, seeds.excitatory_global]).astype(int)
    seed_y = np.concatenate([np.full(len(seeds.inhibitory_global), 2), np.full(len(seeds.excitatory_global), 1)])
    clf = classify_graph(G, seed_idx, seed_y, max_iter=p.max_iter, tol=p.tol)

    out = pd.DataFrame(index=units.index)
    out["culture"] = culture
    out["responsive"] = responsive
    out["candidate"] = candidates
    for col in ("label", "p_inhibitory", "confidence", "connectivity"):
        out[col] = np.nan
    out.iloc[idx, out.columns.get_loc("label")] = clf.labels
    out.iloc[idx, out.columns.get_loc("p_inhibitory")] = clf.p_inhibitory
    out.iloc[idx, out.columns.get_loc("confidence")] = clf.confidence
    out.iloc[idx, out.columns.get_loc("connectivity")] = clf.connectivity
    role = np.full(len(keys), "", dtype=object)
    role[idx[seeds.inhibitory_global]] = "inhibitory_seed"
    role[idx[seeds.excitatory_global]] = "excitatory_seed"
    out["seed"] = role
    out["community"] = np.nan
    out.iloc[idx, out.columns.get_loc("community")] = seeds.communities.labels

    composition = None
    if p.composition:
        composition = _composition(out, feats, idx, seed_idx, seed_y, units, p)
    return CellTypeResult(units=out, responders=resp, features=feats, graph=G, seeds=seeds,
                          classification=clf, composition=composition, params=p)


def _composition(out, feats, idx, seed_idx, seed_y, units, p):
    """Per-culture composition and calibrated identities (``estimateComposition``).

    Trained on the graph seeds (counted with their label outside the EM, as MATLAB does for
    seeds); adds ``p_inhibitory_composition`` and ``label_composition`` to ``out``.
    """
    from .composition import estimate_composition

    # MATLAB estimateComposition uses the normalised features without the group weights; with
    # them every column shrinks ~20-fold and the ridge penalty dominates the classifier.
    comp = estimate_composition(feats.X_normalized[idx], out["culture"].to_numpy()[idx], seed_idx, seed_y,
                                seed=p.seed, seeds_are_known=True,
                                n_spikes=units["n_spikes"].to_numpy()[idx])
    out["p_inhibitory_composition"] = np.nan
    out["label_composition"] = np.nan
    out.iloc[idx, out.columns.get_loc("p_inhibitory_composition")] = comp.probability
    out.iloc[idx, out.columns.get_loc("label_composition")] = comp.labels
    return comp
