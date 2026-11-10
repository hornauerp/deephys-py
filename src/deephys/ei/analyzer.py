"""Excitatory / inhibitory network activity analysis of labelled recordings (MATLAB ``EIAnalyzer``).

Per recording: network bursts (``detect_network_bursts``, run on every unit whatever its label,
so the bursts do not depend on the E / I labels), E / I activity around the bursts against a
rate-matched null (``burst_ei_metrics``), each unit's timing relative to the bursts, burst-locked
and shared fast structure (``burst_rhythm``), E / I / total rate traces and unit-population
correlations, and one summary row per recording.

The legacy burst detection of the MATLAB class, which labels burst bins by their I/E ratio (so
any statement about the I/E ratio during those bursts is circular), its burst cutout extraction
and normalisation, and the plotting methods are not ported.

Unit labels are 1 = excitatory, 2 = inhibitory (``deephys.celltype``); anything else (NaN)
leaves a unit out of both populations while it still takes part in finding the bursts.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import mannwhitneyu

from ..features._bursts_detect import DetectOptions, colon, detect_network_bursts
from ..pipeline.rng import make_rng
from .metrics import (TIMING_COLUMNS, BurstEIParams, BurstEIResult,
                      BurstRhythmResult, RhythmParams, UnitTimingParams, burst_ei_metrics,
                      burst_rhythm, burst_unit_timing, movmean, pearson)

log = logging.getLogger(__name__)

__all__ = ["ActivityParams", "ActivityResult", "CorrelationResult", "EIAnalyzer", "EIParams",
           "NetworkBurstResult", "RecordingData", "unit_population_correlations"]


# --------------------------------------------------------------------------------------------
# parameters and containers
# --------------------------------------------------------------------------------------------

class ActivityParams(BaseModel):
    """Options of ``compute_activity`` (MATLAB ``Parameters.Activity``).

    ``sec_cutout``: analysis window (s), ending at the recording's end if that comes first
    (``inf`` = whole recording). ``rate_type``: per-unit mean or total spikes.
    ``ratio_method``: ``"smoothed"`` = smoothed I over smoothed E (NaN where the window holds
    no E spike); ``"perbin"`` = smoothed per-bin I/E over bins with E > 0 (the published
    method; biased by count noise in sparse bins).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_size: float = Field(default=0.01, gt=0)
    sec_cutout: tuple[float, float] = (0.0, 1200.0)
    smooth_window: int = Field(default=5, ge=1)
    rate_type: Literal["mean", "sum"] = "mean"
    ratio_method: Literal["smoothed", "perbin"] = "smoothed"


class EIParams(BaseModel):
    """Settings of :class:`EIAnalyzer` (MATLAB ``EIAnalyzer.returnDefaultParams``).

    ``network_bursts``: overrides of ``DetectOptions`` fields (MATLAB
    ``Parameters.NetworkBursts.Options``). ``seed``: base seed; every recording and stage draws
    from its own stream (``deephys.pipeline.rng.make_rng``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    activity: ActivityParams = ActivityParams()
    network_bursts: dict[str, Any] = Field(default_factory=dict)
    burst_ei: BurstEIParams = BurstEIParams()
    unit_timing: UnitTimingParams = UnitTimingParams()
    rhythm: RhythmParams = RhythmParams()
    seed: int = 1


@dataclass
class RecordingData:
    """One recording: spike trains (s) per unit key, its duration and where it comes from."""

    recording_id: str
    spike_trains: Mapping[str, np.ndarray]
    duration: float
    culture: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class NetworkBurstResult:
    """Bursts of one recording; ``bursts`` is None for a recording without units."""

    recording_id: str
    culture: str
    unit_keys: list[str]
    duration: float
    bursts: dict | None
    info: dict | None


@dataclass
class ActivityResult:
    """E / I / total traces of one recording (spikes per bin unless ``rate_type`` is sum)."""

    x: np.ndarray  # bin start times (s)
    I: np.ndarray  # noqa: E741  smoothed
    E: np.ndarray
    total: np.ndarray  # labelled units only
    ratio: np.ndarray
    I_raw: np.ndarray
    E_raw: np.ndarray
    binned: np.ndarray  # [unit, bin] spike counts
    unit_keys: list[str]


@dataclass
class CorrelationResult:
    """Correlation of each unit with the E and I population traces (leave-one-out)."""

    pop_corr: dict[str, np.ndarray]  # "I", "E": [unit]
    cell_id: np.ndarray  # 0 = unlabelled, 1 = E, 2 = I
    unit_keys: list[str]


def unit_population_correlations(pop_act: Sequence[np.ndarray], unit_act: np.ndarray,
                                 pop_sizes: Sequence[int], unit_pop_idx: np.ndarray
                                 ) -> list[np.ndarray]:
    """Pearson correlation of each unit with each population trace (MATLAB
    ``calculateActivityCorrelations``).

    A unit that belongs to population ``k`` (``unit_pop_idx`` = k, 0-based; -1 = none) is
    correlated with the mean of that population without itself, which removes the trivial
    self-correlation. ``pop_act``: population mean traces ``[bin]``.
    """
    out = [np.full(unit_act.shape[0], np.nan) for _ in pop_act]
    for u in range(unit_act.shape[0]):
        for k, pop in enumerate(pop_act):
            if unit_pop_idx[u] == k and pop_sizes[k] > 1:
                pop = (pop_sizes[k] * pop - unit_act[u]) / (pop_sizes[k] - 1)
            out[k][u] = pearson(unit_act[u], pop)
    return out


# --------------------------------------------------------------------------------------------
# analyzer
# --------------------------------------------------------------------------------------------

def _valid(lab: pd.Series) -> pd.Series:
    lab = lab.astype(float)
    return lab.where(lab.isin([1.0, 2.0]))


def _split_labels(labels) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Labels by unit key, and labels per recording (recording id -> Series by unit key)."""
    if isinstance(labels, pd.DataFrame):
        missing = {"recording_id", "unit_key", "label"} - set(labels.columns)
        if missing:
            raise ValueError(f"Label table needs columns recording_id, unit_key, label; missing {sorted(missing)}")
        labels = labels.set_index(["recording_id", "unit_key"])["label"]
    if isinstance(labels, pd.Series) and isinstance(labels.index, pd.MultiIndex):
        if labels.index.nlevels != 2:
            raise ValueError("Per-recording labels need a (recording_id, unit_key) index")
        per = {str(r): _valid(g.droplevel(0)) for r, g in labels.groupby(level=0, sort=False)}
        return pd.Series(dtype=float), per
    return _valid(pd.Series(labels, dtype=float)), {}


class EIAnalyzer:
    """E / I analysis of labelled recordings.

    Parameters
    ----------
    labels
        Series or mapping ``unit_key -> label`` (1 = excitatory, 2 = inhibitory, NaN or any
        other value = left out of both populations), or labels per recording: a Series with a
        ``(recording_id, unit_key)`` MultiIndex or a table with columns ``recording_id``,
        ``unit_key`` and ``label`` (a unit can then carry different labels in different
        recordings). Labels given for a recording take precedence over labels by unit only.
        Units of a recording that have no label are unlabelled.
    recordings
        :class:`RecordingData` objects (sequence, or mapping by recording id).
    params
        :class:`EIParams`.

    Notes
    -----
    Run ``compute_network_bursts`` first; ``compute_burst_ei``, ``compute_unit_timing`` and
    ``compute_burst_rhythm`` build on it, ``summarize_burst_ei`` on those. ``compute_activity``
    and ``compute_correlations`` are independent of the bursts. ``run_burst_analysis`` runs
    the burst-event steps.
    """

    def __init__(self, labels: pd.Series | Mapping[str, float],
                 recordings: Iterable[RecordingData] | Mapping[str, RecordingData],
                 params: EIParams | None = None):
        self.labels, self.recording_labels = _split_labels(labels)
        if isinstance(recordings, Mapping):
            recordings = recordings.values()
        self.recordings: dict[str, RecordingData] = {}
        for r in recordings:
            if r.recording_id in self.recordings:
                raise ValueError(f"Duplicate recording id {r.recording_id!r}")
            self.recordings[r.recording_id] = r
        self.params = params or EIParams()
        self.activity: dict[str, ActivityResult] = {}
        self.correlations: dict[str, CorrelationResult] = {}
        self.network_bursts: dict[str, NetworkBurstResult] = {}
        self.burst_ei: dict[str, BurstEIResult] = {}
        self.unit_timing: pd.DataFrame | None = None
        self.burst_rhythm: dict[str, BurstRhythmResult] = {}

    # ---- construction from a project -------------------------------------------------------
    @classmethod
    def from_project(cls, root: str | Path, celltype, *, label_column: str = "label",
                     identity_keys: Sequence[str] = ("chip_id", "plating_date"),
                     query: str | None = None, recordings: Iterable[str] | None = None,
                     units: Literal["all", "classified"] = "all",
                     params: EIParams | None = None) -> EIAnalyzer:
        """Analyzer for the recordings of a processed project, labelled by a cell-type result.

        ``celltype``: a ``CellTypeResult`` or its ``units`` table (index ``unit_key``,
        ``"<well_id>:<unit_id>"``); ``label_column`` selects the labels (``"label"`` of the
        graph, ``"label_composition"`` of the per-culture composition). Spike trains come from
        the sorted pieces of each well; a recording is one segment window, as in
        ``Experiment``. ``units``: ``"all"`` takes every unit with features in the recording
        (the bursts then do not depend on the labels), ``"classified"`` only the units in
        ``celltype``. ``query`` / ``recordings`` restrict the recording table (pandas query on
        the recording features and metadata, recording ids).
        """
        from ..acquisition.sort import load_sorting
        from ..acquisition.split import load_pieces
        from ..ml.experiment import Experiment

        root = Path(root)
        table = celltype.units if hasattr(celltype, "units") else celltype
        if "recording_id" in getattr(table, "columns", ()):  # labels per recording
            keyed = table.reset_index() if "unit_key" not in table.columns else table
            labels = keyed.set_index(["recording_id", "unit_key"])[label_column]
        else:
            labels = table[label_column]
        known = set(labels.index.get_level_values(-1))
        exp = Experiment.from_project(root)
        recs = exp.recordings
        if recs.empty:
            raise ValueError(f"No recordings with features under {root}")
        if query:
            recs = recs.query(query)
        if recordings is not None:
            recs = recs[recs["recording_id"].isin(list(recordings))]
        recs = recs.assign(culture=exp.culture_ids(recs, identity_keys).to_numpy())
        unit_rows = exp.units
        out = []
        for well_id, wr in recs.groupby("well_id"):
            folder = root / "wells" / str(well_id)
            m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["stages"]
            pieces = {(p.segment_index, p.window_index): p
                      for p in load_pieces(folder, m["split"]["outputs"])}
            fs = float(load_sorting(folder, m["sort"]["outputs"]).get_sampling_frequency())
            for _, rr in wr.iterrows():
                piece = pieces[(int(rr["segment_index"]), int(rr["window_index"]))]
                uids = unit_rows.loc[unit_rows["recording_id"] == rr["recording_id"],
                                     "unit_id"].astype(int).unique()
                trains = {}
                for uid in uids:
                    key = f"{well_id}:{uid}"
                    if units == "classified" and key not in known:
                        continue
                    trains[key] = np.asarray(piece.sorting.get_unit_spike_train(int(uid)),
                                             dtype=np.int64) / fs
                meta = {c: rr[c] for c in exp.metadata_columns if c in rr.index}
                out.append(RecordingData(str(rr["recording_id"]), trains,
                                         float(rr["duration_s"]), str(rr["culture"]), meta))
        log.info("EIAnalyzer: %d recordings, %d labelled units", len(out), int(labels.notna().sum()))
        return cls(labels, out, params)

    # ---- helpers ---------------------------------------------------------------------------
    def _spikes(self, rec: RecordingData) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Pooled spike times (sorted) and unit indices (position in ``keys``) of a recording."""
        keys = list(rec.spike_trains)
        trains = [np.asarray(rec.spike_trains[k], dtype=float).ravel() for k in keys]
        if not keys:
            return np.empty(0), np.empty(0, dtype=np.int64), keys
        st = np.concatenate(trains)
        su = np.repeat(np.arange(len(keys)), [t.size for t in trains])
        order = np.argsort(st, kind="stable")
        return st[order], su[order], keys

    def labels_of(self, recording_id: str) -> np.ndarray:
        """Labels (1 / 2 / NaN) of the units of a recording, in the order of its spike trains."""
        keys = list(self.recordings[recording_id].spike_trains)
        lab = self.labels.reindex(keys)
        own = self.recording_labels.get(recording_id)
        if own is not None:
            lab = own.reindex(keys).combine_first(lab)
        return lab.to_numpy(float)

    def _rng(self, recording_id: str, stage: str) -> np.random.Generator:
        return make_rng(self.params.seed, "ei", recording_id, stage)

    # ---- network bursts ----------------------------------------------------------------------
    def compute_network_bursts(self) -> dict[str, NetworkBurstResult]:
        """Network bursts of every recording (``computeNetworkBursts``).

        All units of a recording take part, whatever their label. Duration = the recording's
        duration (else the last spike). Clears the downstream results.
        """
        opts = DetectOptions(**self.params.network_bursts)
        self.network_bursts = {}
        for i, (rid, rec) in enumerate(self.recordings.items(), 1):
            st, su, keys = self._spikes(rec)
            res = NetworkBurstResult(rid, rec.culture, keys, float(rec.duration), None, None)
            if keys:
                if not np.isfinite(res.duration) or res.duration <= 0:
                    res.duration = float(st.max() + np.finfo(float).eps) if st.size else 1.0
                log.info("computeNetworkBursts: recording %d/%d (%s), %d units", i,
                         len(self.recordings), rid, len(keys))
                res.bursts, res.info = detect_network_bursts(
                    st, su, res.duration, opts, rng=self._rng(rid, "bursts"))
            self.network_bursts[rid] = res
        self.burst_ei, self.unit_timing, self.burst_rhythm = {}, None, {}
        return self.network_bursts

    def _require_bursts(self):
        if not self.network_bursts:
            raise RuntimeError("Run compute_network_bursts() first.")

    # ---- E / I around the bursts -----------------------------------------------------------
    def compute_burst_ei(self) -> dict[str, BurstEIResult]:
        """E / I activity around the network bursts of every recording (``computeBurstEI``).

        Unlabelled units are left out of both populations. Recordings with too few bursts or
        units get ``valid=False``.
        """
        self._require_bursts()
        self.burst_ei = {}
        for rid, nb in self.network_bursts.items():
            if nb.bursts is None:
                continue
            st, su, _ = self._spikes(self.recordings[rid])
            self.burst_ei[rid] = burst_ei_metrics(st, su, self.labels_of(rid), nb.bursts,
                                                  nb.duration, self.params.burst_ei,
                                                  rng=self._rng(rid, "burst_ei"))
        return self.burst_ei

    def compute_unit_timing(self) -> pd.DataFrame:
        """Every unit's firing relative to the bursts of its recording (``computeUnitTiming``).

        Labels are attached but not used, so E and I can be compared afterwards, also within
        firing-rate strata. Columns: recording_id, culture, unit_key, label, then Unit,
        NSpikes, Rate, Latency, Participation, PreRatio, InRatio, PostRatio.
        """
        self._require_bursts()
        parts = []
        for rid, nb in self.network_bursts.items():
            if nb.bursts is None:
                continue
            st, su, keys = self._spikes(self.recordings[rid])
            t = burst_unit_timing(st, su, nb.bursts, nb.duration, self.params.unit_timing,
                                  n_units=len(keys))
            t.insert(0, "label", self.labels_of(rid))
            t.insert(0, "unit_key", keys)
            t.insert(0, "culture", nb.culture)
            t.insert(0, "recording_id", rid)
            parts.append(t)
        self.unit_timing = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["recording_id", "culture", "unit_key", "label", *TIMING_COLUMNS])
        return self.unit_timing

    def compute_burst_rhythm(self) -> dict[str, BurstRhythmResult]:
        """Burst-locked sub-peaks and shared fast fluctuations (``computeBurstRhythm``).

        Groups All, E and I; shared pairs: random halves of All and of E, and E vs I.
        """
        self._require_bursts()
        self.burst_rhythm = {}
        for rid, nb in self.network_bursts.items():
            if nb.bursts is None:
                continue
            st, su, keys = self._spikes(self.recordings[rid])
            lab = self.labels_of(rid)
            groups = {"All": np.ones(len(keys), bool), "E": lab == 1, "I": lab == 2}
            self.burst_rhythm[rid] = burst_rhythm(
                st, su, groups, nb.bursts, self.params.rhythm,
                pairs=[("All",), ("E",), ("E", "I")], rng=self._rng(rid, "rhythm"))
        return self.burst_rhythm

    def run_burst_analysis(self) -> pd.DataFrame:
        """Bursts, E / I metrics, unit timing and rhythm, then the summary table."""
        self.compute_network_bursts()
        self.compute_burst_ei()
        self.compute_unit_timing()
        self.compute_burst_rhythm()
        return self.summarize_burst_ei()

    # ---- summary -------------------------------------------------------------------------------
    def summarize_burst_ei(self, group_by: Sequence[str] = ()) -> pd.DataFrame:
        """One row per recording (``summarizeBurstEI``).

        Columns: recording_id, culture, ``group_by`` metadata, valid, n_bursts, n_i, n_e,
        n_inner_bursts, and per metric m (see ``burst_ei_metrics``) m (value), ``m_Null`` (null
        median), ``m_PLower`` / ``m_PUpper`` (share of null draws <= / >= the value; e.g.
        ``IEContrastIn_PLower`` < 0.05 = I/E lower during bursts than for 95 % of random I sets
        of the same firing rates). With unit timing: median Latency / Participation / PreRatio
        of I and E units, the rank-sum p of the latency difference and ``LatencyDiffStrata``
        (median over firing-rate quintiles of the I - E latency difference). With rhythm:
        locked reliability, P and frequency of All / E / I and shared coherency.
        """
        if not self.burst_ei:
            raise RuntimeError("Run compute_burst_ei() first.")
        rows = []
        for rid, res in self.burst_ei.items():
            rec = self.recordings[rid]
            r: dict[str, Any] = {"recording_id": rid, "culture": rec.culture}
            for g in group_by:
                r[g] = rec.metadata.get(g, np.nan)
            r.update(valid=res.valid, n_bursts=res.n_bursts, n_i=res.n_i, n_e=res.n_e,
                     n_inner_bursts=res.n_inner_bursts)
            for m in res.metrics.itertuples():
                r[m.Metric] = m.Value
                r[m.Metric + "_Null"] = m.NullMedian
                r[m.Metric + "_PLower"] = m.PLower
                r[m.Metric + "_PUpper"] = m.PUpper
            if self.unit_timing is not None:
                r.update(_timing_summary(self.unit_timing, rid))
            if self.burst_rhythm:
                r.update(_rhythm_summary(self.burst_rhythm.get(rid)))
            rows.append(r)
        return pd.DataFrame(rows)

    @staticmethod
    def summarize_groups(summary: pd.DataFrame, group_by: Sequence[str]) -> pd.DataFrame:
        """Per group of valid recordings: ``GroupCount``, medians of the main metrics and the
        share of recordings with ``IEContrastIn_PLower`` < 0.05 (second output of MATLAB
        ``summarizeBurstEI``)."""
        keyv = ["IEContrastIn", "IEContrastPre", "IEContrastPost", "IEMaxTime", "IEMinTime",
                "ITerminal", "AntiPhase"]
        if "LatencyI" in summary.columns:
            keyv += ["LatencyI", "LatencyE", "LatencyDiffStrata"]
        v = summary[summary["valid"].astype(bool)].copy()
        v["SigIEContrastIn"] = (v["IEContrastIn_PLower"] < 0.05).astype(float)
        gb = v.groupby(list(group_by), dropna=False)
        out = gb[keyv + ["SigIEContrastIn"]].median().add_prefix("median_")
        out["GroupCount"] = gb.size()
        out["mean_SigIEContrastIn"] = gb["SigIEContrastIn"].mean()
        return out.reset_index()

    # ---- activity traces and correlations --------------------------------------------------------
    def compute_activity(self) -> dict[str, ActivityResult]:
        """E, I and total spike-count traces of every recording (``computeActivity``).

        Units are binned in ``activity.sec_cutout`` (ending at the recording's end if earlier);
        populations average (or sum) their units' counts and are smoothed with a moving mean.
        ``total`` uses the labelled units only, so that it is consistent with I and E. Traces
        are in spikes per bin; divide by ``bin_size`` for Hz. Clears the correlations.
        """
        p = self.params.activity
        self.correlations = {}
        self.activity = {}
        for rid, rec in self.recordings.items():
            keys = list(rec.spike_trains)
            if not keys:
                continue
            win = list(p.sec_cutout)
            if rec.duration and np.isfinite(rec.duration) and rec.duration > 0 \
                    and win[1] > rec.duration:
                if np.isfinite(win[1]):
                    log.warning("Recording %s: sec_cutout ends at %g s but the recording lasts "
                                "%g s; using [%g %g].", rid, win[1], rec.duration, win[0],
                                rec.duration)
                win[1] = float(rec.duration)
            if not np.isfinite(win[1]):
                raise ValueError(f"Recording {rid}: no duration, so sec_cutout must be finite.")
            binned = _binned_matrix([rec.spike_trains[k] for k in keys], win, p.bin_size)
            lab = self.labels_of(rid)
            self.activity[rid] = _population_activity(binned, lab, keys, win[0], p)
        return self.activity

    def compute_correlations(self) -> dict[str, CorrelationResult]:
        """Correlation of each unit with the E and I population traces
        (``computeCorrelations``).

        Pearson correlation of the unit's binned counts with the unsmoothed mean I and E traces;
        a unit of a population is compared with that population without itself. Requires
        ``compute_activity``.
        """
        if not self.activity:
            raise RuntimeError("Run compute_activity() before compute_correlations().")
        self.correlations = {}
        for rid, act in self.activity.items():
            cell_id = np.nan_to_num(self.labels_of(rid), nan=0.0).astype(int)
            n_i, n_e = int((cell_id == 2).sum()), int((cell_id == 1).sum())
            zero = np.zeros(act.binned.shape[1])
            i_mean = act.binned[cell_id == 2].mean(axis=0) if n_i else zero
            e_mean = act.binned[cell_id == 1].mean(axis=0) if n_e else zero
            pop_idx = np.full(cell_id.size, -1)
            pop_idx[cell_id == 2], pop_idx[cell_id == 1] = 0, 1
            ci, ce = unit_population_correlations([i_mean, e_mean], act.binned, [n_i, n_e],
                                                  pop_idx)
            self.correlations[rid] = CorrelationResult({"I": ci, "E": ce}, cell_id, act.unit_keys)
        return self.correlations


# --------------------------------------------------------------------------------------------
# helpers of the analyzer
# --------------------------------------------------------------------------------------------

def _binned_matrix(trains: Sequence[np.ndarray], win: Sequence[float], bin_size: float) -> np.ndarray:
    """[unit, bin] spike counts in ``[win0, win1)`` (``CellTypeClassifier.binnedSpikeMatrix``)."""
    edges = colon(win[0], bin_size, win[1])
    out = np.zeros((len(trains), edges.size - 1))
    for u, t in enumerate(trains):
        t = np.asarray(t, dtype=float).ravel()
        t = t[(t >= win[0]) & (t < win[1])]
        if t.size:
            out[u] = np.histogram(t, edges)[0]
    return out


def _population_activity(binned: np.ndarray, labels: np.ndarray, keys: list[str], start: float,
                         p: ActivityParams) -> ActivityResult:
    n_bins = binned.shape[1]
    x = start + np.arange(n_bins) * p.bin_size
    fn = (lambda m: m.mean(axis=0)) if p.rate_type == "mean" else (lambda m: m.sum(axis=0))
    inh, exc = labels == 2, labels == 1
    cls = inh | exc
    zero = np.zeros(n_bins)
    i_raw = fn(binned[inh]) if inh.any() else zero
    e_raw = fn(binned[exc]) if exc.any() else zero
    t_raw = fn(binned[cls]) if cls.any() else zero
    sw = p.smooth_window
    i_fr, e_fr, t_fr = (movmean(a, sw) for a in (i_raw, e_raw, t_raw))
    with np.errstate(invalid="ignore", divide="ignore"):
        if p.ratio_method == "perbin":
            ratio = i_raw / e_raw
            ratio[e_raw <= 0] = np.nan
            ratio = movmean(ratio, sw, omitnan=True)
        else:
            ratio = i_fr / e_fr
            ratio[e_fr <= 0] = np.nan
    return ActivityResult(x, i_fr, e_fr, t_fr, ratio, i_raw, e_raw, binned, keys)


def _nanmedian(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else np.nan


def _timing_summary(timing: pd.DataFrame, rid: str) -> dict[str, float]:
    """Median timing of I and E units, rank-sum p of the latency and the strata difference."""
    u = timing[timing["recording_id"] == rid]
    ui, ue = u[u["label"] == 2], u[u["label"] == 1]
    r = {"LatencyI": _nanmedian(ui["Latency"]), "LatencyE": _nanmedian(ue["Latency"]),
         "ParticipationI": _nanmedian(ui["Participation"]),
         "ParticipationE": _nanmedian(ue["Participation"]),
         "PreRatioI": _nanmedian(ui["PreRatio"]), "PreRatioE": _nanmedian(ue["PreRatio"]),
         "LatencyP": np.nan, "LatencyDiffStrata": np.nan}
    li, le = ui["Latency"].to_numpy(float), ue["Latency"].to_numpy(float)
    li, le = li[np.isfinite(li)], le[np.isfinite(le)]
    if li.size >= 3 and le.size >= 3:
        # MATLAB ranksum; its exact / approximate switch differs slightly from scipy's "auto"
        r["LatencyP"] = float(mannwhitneyu(li, le, alternative="two-sided", method="auto",
                                           use_continuity=False).pvalue)
        lab = u[u["label"].isin([1, 2])]
        rate = lab["Rate"].to_numpy(float)
        q = np.percentile(rate, [20, 40, 60, 80], method="hazen")
        edges = np.unique(np.concatenate([[-np.inf], q, [np.inf]]))
        s = np.searchsorted(edges, rate, side="right") - 1
        d = np.full(s.max() + 1, np.nan)
        for k in range(d.size):
            a = lab["Latency"].to_numpy(float)[(s == k) & (lab["label"].to_numpy() == 2)]
            b = lab["Latency"].to_numpy(float)[(s == k) & (lab["label"].to_numpy() == 1)]
            if np.isfinite(a).sum() >= 2 and np.isfinite(b).sum() >= 2:
                d[k] = _nanmedian(a) - _nanmedian(b)
        r["LatencyDiffStrata"] = _nanmedian(d)
    return r


RHYTHM_COLUMNS = ("LockedReliabilityAll", "LockedPAll", "LockedFreqAll", "LockedReliabilityE",
                  "LockedPE", "LockedFreqE", "LockedReliabilityI", "LockedPI", "LockedFreqI",
                  "SharedCoh5_15", "SharedCoh15_30", "SharedCoh30_60", "SharedPeakFreq",
                  "SharedPeakP", "SharedLagEI")


def _rhythm_summary(res: BurstRhythmResult | None) -> dict[str, float]:
    r = dict.fromkeys(RHYTHM_COLUMNS, np.nan)
    if res is None:
        return r
    lk = res.locked.set_index("Group")
    for g in ("All", "E", "I"):
        if g in lk.index:
            r[f"LockedReliability{g}"] = lk.at[g, "Reliability"]
            r[f"LockedP{g}"] = lk.at[g, "P"]
            r[f"LockedFreq{g}"] = lk.at[g, "Freq"]
    sh = res.shared.set_index("Pair")
    if "All halves" in sh.index:
        for c, k in (("Coh5_15", "SharedCoh5_15"), ("Coh15_30", "SharedCoh15_30"),
                     ("Coh30_60", "SharedCoh30_60"), ("PeakFreq", "SharedPeakFreq"),
                     ("P", "SharedPeakP")):
            r[k] = sh.at["All halves", c]
    if "E-I" in sh.index:
        r["SharedLagEI"] = sh.at["E-I", "Lag"]
    return r

