"""Footprint features of axon scan units (family ``axon_footprint``).

Input: the sparse footprints of a scan (axon_tracking's ``ScanUnits``): per unit the stored
electrodes with their averaged (deconvolved) waveform in uV, the spikes behind each
electrode and the robust noise SD of a null footprint with the same spikes.

Signal electrodes: trough (largest negative deflection) at least a threshold times the
electrode's noise. The noise SD estimated from the few samples of a footprint is too small
and its tails are heavy (the samples are correlated), so a fixed z gives no defined
false-positive rate. By default (``threshold="null"``) each unit's threshold is calibrated on
its own null footprint: the z that ``null_false_electrodes`` of its electrodes reach by chance
(at least ``z_threshold``), reported as ``ScanThreshold``.

Area and reach grow with the number of spikes averaged, and the spikes per
unit and configuration differ widely in a scan. By default the noise of an electrode with
more than ``spike_budget`` spikes is scaled to that of an average of ``spike_budget`` spikes
(``noise * sqrt(count / spike_budget)``), the analytic counterpart of subsampling the spikes
to a fixed budget. Electrodes with fewer spikes keep their noise; ``ScanBelowBudgetShare``
says how many there are.

Latency: time of an electrode's trough minus that of the soma electrode (largest
peak-to-peak amplitude). Conduction velocity is measured along the reconstructed axon
(``velocity="tree"``, ``deephys.axon.tree``; off by default while the reconstruction method is
provisional), not over all signal electrodes: on real footprints
most signal electrodes are scattered off the axon, and a fit over all of them has no slope. Features of the null footprints (``null=True``, same electrodes and
soma) should be about 0 or NaN with ``threshold="fixed"``; with ``"null"`` they are calibrated
to about ``null_false_electrodes`` signal electrodes by construction (an independent check
needs a second null draw).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .match import PITCH_UM, electrode_xy
from .tree import TREE_COLUMNS, TREE_QC_COLUMNS, tree_params, unit_tree_features

FOOTPRINT_VERSION = "2"

FOOTPRINT_COLUMNS = (
    "AxonSignalElectrodes", "AxonFootprintArea", "AxonComponentElectrodes", "AxonComponentArea",
    "AxonReach", "AxonMaxDistance", "AxonLatencySpread", "AISOffset", "AISLead", "AxonAnisotropy",
    *TREE_COLUMNS)
SCAN_SOMA_COLUMNS = ("ScanSomaAmplitude", "ScanSomaSNR", "ScanSomaTroughToPeak")
QC_COLUMNS = ("ScanNSpikes", "ScanConfigShare", "ScanRecordedElectrodes", "ScanBelowBudgetShare",
              "ScanThreshold", *TREE_QC_COLUMNS)


@dataclass(frozen=True)
class FootprintParams:
    z_threshold: float = 5.0  # trough / noise of a signal electrode (lower bound with "null")
    threshold: Literal["null", "fixed"] = "null"  # per-unit threshold from the null footprint
    null_false_electrodes: float = 1.0  # expected chance signal electrodes per unit ("null")
    spike_budget: int | None = 200  # None: no equalisation
    component_radius_um: float = 2 * PITCH_UM  # electrodes this close are connected
    reach_quantile: float = 0.95
    # "tree": velocity along the reconstructed axon (provisional until the reconstruction method
    # is settled, so off by default); "none": no tree, the tree columns stay NaN
    velocity: Literal["tree", "none"] = "none"
    velocity_min_cable_mm: float = 0.5  # shorter trees get no velocity
    velocity_min_delay_ms: float = 1.0  # nor trees whose latency spans less (10 samples at 10 kHz)
    tree: dict | None = None  # overrides of deephys.axon.tree.TREE_PARAMS
    latency_quantile: float = 0.95
    ais_radius_um: float = 100.0
    min_config_spikes: int = 10  # a configuration "has" the unit from this many spikes


def _equalised_noise(noise: np.ndarray, counts: np.ndarray, budget: int | None) -> np.ndarray:
    noise = np.asarray(noise, float)
    if budget is None:
        return noise
    counts = np.asarray(counts, float)
    scale = np.sqrt(np.maximum(counts / budget, 1.0))
    return noise * scale


def _trough_to_peak_ms(w: np.ndarray, fs: float, max_ms: float = 1.5) -> float:
    """Trough to the following peak within ``max_ms`` (later maxima are drift, not the spike)."""
    i = int(np.argmin(w))
    end = min(len(w), i + 1 + int(round(max_ms * fs / 1000.0)))
    if i >= len(w) - 1:
        return np.nan
    return (int(np.argmax(w[i:end])) * 1000.0) / fs


def unit_footprint_features(electrodes: np.ndarray, values: np.ndarray, counts: np.ndarray,
                            noise: np.ndarray, soma_electrode: int, sampling_frequency: float,
                            params: FootprintParams = FootprintParams(),
                            null_values: np.ndarray | None = None) -> dict[str, float]:
    """Features of one footprint: ``values`` (samples, electrodes) in uV on ``electrodes``;
    ``null_values`` (same shape): its null footprint, which ``threshold="null"`` needs."""
    out = dict.fromkeys(FOOTPRINT_COLUMNS + SCAN_SOMA_COLUMNS, np.nan)
    electrodes = np.asarray(electrodes, np.int64)
    values = np.asarray(values, float)
    if not len(electrodes):
        out.update(AxonSignalElectrodes=0.0, AxonFootprintArea=0.0, ScanBelowBudgetShare=np.nan)
        return out
    noise_eq = _equalised_noise(noise, counts, params.spike_budget)
    trough = -values.min(axis=0)
    t_trough = values.argmin(axis=0)
    z = np.divide(trough, noise_eq, out=np.zeros_like(trough), where=noise_eq > 0)
    if params.spike_budget is not None:
        out["ScanBelowBudgetShare"] = float(np.mean(np.asarray(counts) < params.spike_budget))
    threshold = params.z_threshold
    if params.threshold == "null":
        if null_values is None:
            raise ValueError('threshold="null" needs the null footprint')
        z_null = np.divide(-np.asarray(null_values, float).min(axis=0), noise_eq,
                           out=np.zeros_like(trough), where=noise_eq > 0)
        q = 1.0 - min(params.null_false_electrodes / len(z_null), 1.0)
        threshold = max(threshold, float(np.quantile(z_null, q)))
    out["ScanThreshold"] = threshold

    hits = np.flatnonzero(electrodes == soma_electrode)
    if len(hits):
        s = int(hits[0])
        w = values[:, s]
        out["ScanSomaAmplitude"] = float(trough[s])
        out["ScanSomaSNR"] = float(z[s])
        out["ScanSomaTroughToPeak"] = _trough_to_peak_ms(w, sampling_frequency)
        t_soma = t_trough[s]
    else:
        t_soma = np.nan

    sig = np.flatnonzero(z >= threshold)
    n = len(sig)
    out["AxonSignalElectrodes"] = float(n)
    out["AxonFootprintArea"] = n * PITCH_UM ** 2
    if not n:
        out["AxonComponentElectrodes"] = 0.0
        out["AxonComponentArea"] = 0.0
        return out
    xy = electrode_xy(electrodes[sig])
    soma_xy = electrode_xy([soma_electrode])[0]
    dist = np.hypot(*(xy - soma_xy).T)

    # Connected component of the signal electrodes that contains (or is nearest to) the soma
    pairs = cKDTree(xy).query_pairs(params.component_radius_um + 1e-6, output_type="ndarray")
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) \
        else coo_matrix((n, n))
    _, comp = connected_components(adj, directed=False)
    seed = int(np.argmin(dist))
    in_comp = comp == comp[seed] if dist[seed] <= params.component_radius_um else np.zeros(n, bool)
    out["AxonComponentElectrodes"] = float(in_comp.sum())
    out["AxonComponentArea"] = float(in_comp.sum()) * PITCH_UM ** 2

    out["AxonReach"] = float(np.quantile(dist, params.reach_quantile))
    out["AxonMaxDistance"] = float(dist.max())
    if n >= 3:
        ev = np.linalg.eigvalsh(np.cov(xy.T))
        out["AxonAnisotropy"] = float(1.0 - ev[0] / ev[1]) if ev[1] > 0 else np.nan

    if np.isfinite(t_soma):
        latency = (t_trough[sig] - t_soma) * 1000.0 / sampling_frequency
        out["AxonLatencySpread"] = float(np.quantile(np.abs(latency), params.latency_quantile))
        near = dist <= params.ais_radius_um
        if near.any():
            j = np.flatnonzero(near)[int(np.argmin(latency[near]))]
            out["AISOffset"] = float(dist[j])
            out["AISLead"] = float(-latency[j])
    return out


def footprint_features(units, params: FootprintParams = FootprintParams(),
                       null: bool = False) -> pd.DataFrame:
    """One row per scan unit (index ``scan_unit``): footprint, tree, scan-soma and QC columns.

    ``units``: a ``ScanUnits`` (or any object with its arrays). ``null=True`` computes the
    features of the null footprints instead, with the units' own soma electrodes (and their
    trees). The tree columns need axon_tracking (``velocity="tree"``).
    """
    source = units.null_values if null else units.values
    if source is None:
        raise ValueError("no null footprints stored")
    if params.threshold == "null" and units.null_values is None:
        raise ValueError('threshold="null" needs null footprints; use threshold="fixed"')
    fs = float(units.sampling_frequency)
    tree = tree_params(params.tree) if params.velocity == "tree" else None
    config_spikes = np.asarray(units.config_spikes)
    rows = []
    for k, uid in enumerate(np.asarray(units.unit_ids)):
        sl = slice(int(units.offsets[k]), int(units.offsets[k + 1]))
        null_k = (np.asarray(units.null_values[sl], np.float32).T if params.threshold == "null"
                  else None)
        row = unit_footprint_features(units.electrodes[sl], np.asarray(source[sl], np.float32).T,
                                      units.counts[sl], units.noise[sl], int(units.soma_electrode[k]),
                                      fs, params, null_values=null_k)
        if tree is not None:
            row.update(unit_tree_features(units.electrodes[sl], np.asarray(source[sl], np.float32).T, fs,
                                          int(units.nbefore), tree, params.velocity_min_cable_mm,
                                          params.velocity_min_delay_ms))
        recorded = np.flatnonzero(config_spikes[k] > 0)
        n_recorded = (len(np.unique(np.concatenate([units.config_electrodes[c] for c in recorded])))
                      if len(recorded) else 0)
        row.update(ScanNSpikes=float(units.n_spikes[k]),
                   ScanConfigShare=float(np.mean(config_spikes[k] >= params.min_config_spikes))
                   if config_spikes.shape[1] else np.nan,
                   ScanRecordedElectrodes=float(n_recorded))
        row["scan_unit"] = int(uid)
        rows.append(row)
    columns = ["scan_unit", *FOOTPRINT_COLUMNS, *SCAN_SOMA_COLUMNS, *QC_COLUMNS]
    return pd.DataFrame(rows, columns=columns).set_index("scan_unit")
