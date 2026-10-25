"""Autocorrelogram family (MATLAB ``CellTypeClassifier.computeACG`` / ``CCG``).

Counting follows the CCGHeart engine: spike times are rounded to samples, pairs closer than
half a bin beyond the last bin edge are counted, and the result is flipped (as ``CCG.m``
does). ACGs are normalised to their peak, as in ``RecordingProcessor.computeUnitFeatures`` and
``ParentSpikeLoader.loadFullACGs``.

Parent ACGs follow the current MATLAB behaviour: one ACG per unit from its full parent train
(units are matched by ID; the template index base is resolved when the parent spikes are
loaded, so no offset is applied here). Units without parent spikes get NaN rows.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .registry import ArrayFeature, FamilyParams, FamilyResult, FeatureContext, register


class ACGParams(FamilyParams):
    bin_size_s: float = 0.0005
    lag_s: float = 0.1
    parent: bool = True


def round_half_away(x):
    """MATLAB ``round``: halves go away from zero."""
    x = np.asarray(x, dtype=float)
    r = np.trunc(x)
    return r + np.sign(x) * (np.abs(x - r) >= 0.5)


@njit(cache=True)
def _ccg_counts(times, bin_size, half_bins):
    n_bins = 2 * half_bins + 1
    counts = np.zeros(n_bins, dtype=np.int64)
    edge = bin_size * (half_bins + 0.5)
    n = times.size
    for c in range(n):
        t1 = times[c]
        j = c - 1
        while j >= 0:
            d = times[j] - t1
            if abs(d) > edge:
                break
            counts[half_bins + int(np.floor(0.5 + d / bin_size))] += 1
            j -= 1
        j = c + 1
        while j < n:
            d = times[j] - t1
            if abs(d) >= edge:
                break
            counts[half_bins + int(np.floor(0.5 + d / bin_size))] += 1
            j += 1
    return counts


def n_bins_of(bin_size_s: float, lag_s: float) -> int:
    return int(round_half_away(lag_s / bin_size_s)) * 2 + 1


def compute_acg(spike_times, bin_size_s: float = 0.0005, lag_s: float = 0.1,
                sampling_rate: float = 20000.0) -> np.ndarray:
    """Raw ACG counts of one spike train (``CellTypeClassifier.computeACG``), length 2*round(lag/bin)+1."""
    n_bins = n_bins_of(bin_size_s, lag_s)
    st = np.asarray(spike_times, dtype=float).ravel()
    if st.size <= 1:
        return np.zeros(n_bins)
    fs = 1.0 / sampling_rate
    duration = lag_s * 2
    half = int(round_half_away(duration / bin_size_s / 2))
    if 2 * half + 1 != n_bins:
        return np.zeros(n_bins)
    t = round_half_away(np.sort(st) / fs)
    bs = float(round_half_away(bin_size_s / fs))
    return _ccg_counts(t, bs, half)[::-1].astype(float)


def peak_normalised_acg(spike_times, bin_size_s: float, lag_s: float, sampling_rate: float) -> np.ndarray:
    a = compute_acg(spike_times, bin_size_s, lag_s, sampling_rate)
    m = a.max()
    return a / m if m > 0 else a


@register("acg", "1", ACGParams, ["unit"])
def acg_family(ctx: FeatureContext, p: ACGParams) -> FamilyResult:
    """Peak-normalised autocorrelograms of each unit (and of its parent train).

    No unit table is returned; array rows follow ``ctx.unit_ids`` order. Coordinates are the
    lags in s.
    """
    n_bins = n_bins_of(p.bin_size_s, p.lag_s)
    half = (n_bins - 1) // 2
    lags = np.arange(-half, half + 1) * p.bin_size_s
    sr = ctx.sampling_frequency
    own = np.vstack([peak_normalised_acg(ctx.spike_times.get(int(u), np.empty(0)), p.bin_size_s,
                                         p.lag_s, sr) for u in ctx.unit_ids]) \
        if len(ctx.unit_ids) else np.empty((0, n_bins))
    arrays = {"acg": ArrayFeature(own, lags, "s")}
    if p.parent and ctx.parent_spike_times is not None:
        rows = []
        for u in ctx.unit_ids:
            t = ctx.parent_spike_times.get(int(u))
            if t is None or np.asarray(t).size == 0:
                rows.append(np.full(n_bins, np.nan))
            else:
                rows.append(peak_normalised_acg(t, p.bin_size_s, p.lag_s, sr))
        arrays["parent_acg"] = ArrayFeature(
            np.vstack(rows) if rows else np.empty((0, n_bins)), lags, "s")
    return FamilyResult(arrays=arrays)
